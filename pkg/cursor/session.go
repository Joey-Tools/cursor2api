package cursor

import (
	"bytes"
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
	"time"
)

const (
	DefaultMCPServerID        = "copilot"
	defaultPausedSessionTTL   = 10 * time.Minute
	defaultSiblingGraceDelay  = 250 * time.Millisecond
	defaultListedFallbackWait = 500 * time.Millisecond
	defaultCheckpointTTL      = 60 * time.Minute
	defaultMaxCheckpoints     = 64
	defaultMaxCheckpointBytes = 32 << 20 // 32 MiB cap for cached KV blobs + checkpoints
)

// StreamOpener opens a bidirectional AgentService/Run stream.
type StreamOpener interface {
	OpenRunStream(ctx context.Context, initial *AgentClientMessage) (Stream, error)
}

// ToolCallRequest represents a single structured tool invocation requested by the Cursor model.
type ToolCallRequest struct {
	ExecNumericID uint32
	ExecID        string
	ToolCallID    string
	ToolName      string
	ArgumentsJSON string
}

// ImageAttachment carries a validated base64-encoded image for user or tool messages.
type ImageAttachment struct {
	DataBase64 string
	MimeType   string
	Width      int
	Height     int
	Filename   string
}

// ToolResult carries the caller's tool execution output back into a paused Cursor stream.
type ToolResult struct {
	ToolCallID string
	Content    string
	Images     []ImageAttachment
	IsError    bool
}

// Usage captures token accounting from Cursor's TurnEndedUpdate.
type Usage struct {
	InputTokens      int64
	OutputTokens     int64
	CacheReadTokens  int64
	CacheWriteTokens int64
	ReasoningTokens  int64
}

// TurnCallbacks receives streaming updates during a turn. Any nil callback is ignored.
type TurnCallbacks struct {
	OnTextDelta     func(text string)
	OnThinkingDelta func(text string)
}

// TurnResult summarizes one completed HTTP turn (either final text or a batch of tool calls).
type TurnResult struct {
	Text         string
	Thinking     string
	ToolCalls    []ToolCallRequest
	Usage        Usage
	FinishReason string // "stop" or "tool_calls"

	// Checkpoint carries the completed turn's Cursor ConversationState + KV blobs
	// when FinishReason == "stop", allowing callers to cache it for prefix-cache reuse
	// on follow-up turns and forked sessions.
	Checkpoint *ConversationCheckpoint
}

// ConversationCheckpoint holds an immutable snapshot of a completed Cursor turn
// (ConversationState + KV blobs) that can be resumed in-place or cloned for forks.
type ConversationCheckpoint struct {
	ConversationID   string
	ClientSessionID  string
	AccountKey       string
	ModelFingerprint string
	SystemPromptHash string
	ToolsHash        string
	State            json.RawMessage
	Blobs            map[string]string
	ByteSize         int
	CreatedAt        time.Time
	LastUsedAt       time.Time
}

// RunTurnInput describes a fresh turn against Cursor AgentService/Run.
type RunTurnInput struct {
	AccountKey      string
	ClientSessionID string
	Model           UsableModel
	SystemPrompt    string
	UserText        string
	Images          []ImageAttachment
	Tools           []McpToolDefinition
	WorkspacePaths  []string
	ConversationID  string
	MaxOutputTokens int

	// Optional prefix-cache continuation fields: when PrefixHistoryHash matches a
	// cached ConversationCheckpoint for the same account/model/systemPrompt/tools,
	// StartTurn resumes from that checkpoint using DeltaUserText/DeltaImages instead
	// of replaying the full conversation history.
	PrefixHistoryHash string
	DeltaUserText     string
	DeltaImages       []ImageAttachment
}

// ContinueInput specifies the matching context and tool outputs for resuming a paused stream.
type ContinueInput struct {
	AccountKey      string
	Model           UsableModel
	SystemPrompt    string
	Tools           []McpToolDefinition
	MaxOutputTokens int
	Results         []ToolResult
}

// SessionManager coordinates live Cursor turns, hot-paused tool-call continuations,
// and content-addressed conversation checkpoints for cross-turn and forked prefix-cache reuse.
type SessionManager struct {
	opener        StreamOpener
	caps          CapabilityStore
	pausedTTL     time.Duration
	checkpointTTL time.Duration
	now           func() time.Time

	mu              sync.Mutex
	paused          map[string]*pausedSession // keyed by sorted tool_call_id signature and individual tool_call_id
	checkpoints     map[string]*ConversationCheckpoint
	checkpointBytes int
}

type pausedSession struct {
	id               string
	clientSessionID  string
	accountKey       string
	modelFingerprint string
	systemPromptHash string
	toolsHash        string
	stream           Stream
	cancel           context.CancelFunc
	blobs            map[string]string
	lastCheckpoint   json.RawMessage
	reqCtx           *RequestContext
	tools            []McpToolDefinition
	pending          map[string]ToolCallRequest // toolCallID -> request metadata
	pausedAt         time.Time
	expireTimer      *time.Timer
	keys             []string
	recvCh           chan recvItem
	doneCh           chan struct{}
	closeOnce        sync.Once
}

type recvItem struct {
	msg *AgentServerMessage
	err error
}

// NewSessionManager creates a SessionManager backed by the given StreamOpener.
func NewSessionManager(opener StreamOpener, pausedTTL time.Duration, caps ...CapabilityStore) *SessionManager {
	if pausedTTL <= 0 {
		pausedTTL = defaultPausedSessionTTL
	}
	var store CapabilityStore
	if len(caps) > 0 && caps[0] != nil {
		store = caps[0]
	} else {
		store = NewMemoryCapabilityStore()
	}
	return &SessionManager{
		opener:        opener,
		caps:          store,
		pausedTTL:     pausedTTL,
		checkpointTTL: defaultCheckpointTTL,
		now:           time.Now,
		paused:        make(map[string]*pausedSession),
		checkpoints:   make(map[string]*ConversationCheckpoint),
	}
}

// SaveCheckpoint stores a completed turn's checkpoint indexed by its content-addressed
// prefix key so both follow-up turns in the same session and forked sessions can reuse
// Cursor's ConversationState + KV blobs for prefix caching.
func (m *SessionManager) SaveCheckpoint(historyHash string, cp *ConversationCheckpoint) {
	if historyHash == "" || cp == nil || len(cp.State) == 0 {
		return
	}
	key := checkpointCacheKey(cp.AccountKey, cp.ModelFingerprint, cp.SystemPromptHash, cp.ToolsHash, historyHash)
	now := m.now()
	cp.CreatedAt = now
	cp.LastUsedAt = now
	cp.ByteSize = estimateCheckpointBytes(cp)
	if cp.ByteSize > defaultMaxCheckpointBytes {
		m.deleteCheckpoint(key)
		return
	}

	m.mu.Lock()
	defer m.mu.Unlock()
	m.evictExpiredCheckpointsLocked(now)
	if old, ok := m.checkpoints[key]; ok {
		m.checkpointBytes -= old.ByteSize
	}
	m.checkpoints[key] = cp
	m.checkpointBytes += cp.ByteSize

	for len(m.checkpoints) > defaultMaxCheckpoints || m.checkpointBytes > defaultMaxCheckpointBytes {
		if !m.evictOldestCheckpointLocked(key) {
			break
		}
	}
}

func (m *SessionManager) lookupCheckpoint(accountKey, modelFP, sysHash, toolsHash, historyHash string) (string, *ConversationCheckpoint) {
	if historyHash == "" {
		return "", nil
	}
	key := checkpointCacheKey(accountKey, modelFP, sysHash, toolsHash, historyHash)
	now := m.now()

	m.mu.Lock()
	defer m.mu.Unlock()
	m.evictExpiredCheckpointsLocked(now)
	cp, ok := m.checkpoints[key]
	if !ok {
		return "", nil
	}
	cp.LastUsedAt = now
	return key, cp
}

func (m *SessionManager) deleteCheckpoint(key string) {
	if key == "" {
		return
	}
	m.mu.Lock()
	if old, ok := m.checkpoints[key]; ok {
		m.checkpointBytes -= old.ByteSize
		delete(m.checkpoints, key)
	}
	m.mu.Unlock()
}

func (m *SessionManager) evictExpiredCheckpointsLocked(now time.Time) {
	cutoff := now.Add(-m.checkpointTTL)
	for k, cp := range m.checkpoints {
		if cp.LastUsedAt.Before(cutoff) {
			m.checkpointBytes -= cp.ByteSize
			delete(m.checkpoints, k)
		}
	}
}

func (m *SessionManager) evictOldestCheckpointLocked(keepKey string) bool {
	var oldestKey string
	var oldestTime time.Time
	for k, cp := range m.checkpoints {
		if k == keepKey {
			continue
		}
		if oldestKey == "" || cp.LastUsedAt.Before(oldestTime) {
			oldestKey = k
			oldestTime = cp.LastUsedAt
		}
	}
	if oldestKey == "" {
		return false
	}
	m.checkpointBytes -= m.checkpoints[oldestKey].ByteSize
	delete(m.checkpoints, oldestKey)
	return true
}

// Capabilities returns the backing per-account CapabilityStore.
func (m *SessionManager) Capabilities() CapabilityStore {
	return m.caps
}

// Close closes all currently paused upstream streams.
func (m *SessionManager) Close() {
	m.mu.Lock()
	seen := make(map[*pausedSession]struct{})
	for k, ps := range m.paused {
		seen[ps] = struct{}{}
		delete(m.paused, k)
	}
	m.mu.Unlock()
	for ps := range seen {
		if ps.expireTimer != nil {
			ps.expireTimer.Stop()
		}
		ps.close()
	}
}

// ProbeCustomSystemPrompt performs a live minimal probe against api2.cursor.sh to test
// whether AgentRunRequest.customSystemPrompt is enabled for accountKey, persisting the
// resulting CapabilitySupported or CapabilityFallback status.
func (m *SessionManager) ProbeCustomSystemPrompt(ctx context.Context, accountKey string, model UsableModel) (AccountCapabilities, error) {
	_, err := m.startTurnOnce(ctx, RunTurnInput{
		AccountKey:   accountKey,
		Model:        model,
		SystemPrompt: "Reply with OK.",
		UserText:     "OK",
	}, TurnCallbacks{}, false, nil)
	now := m.now().UTC()
	if err != nil {
		if IsCustomSystemPromptUnsupported(err) {
			caps := AccountCapabilities{
				CustomSystemPrompt: CapabilityFallback,
				UpdatedAt:          now,
				LastError:          err.Error(),
			}
			_ = m.caps.Set(accountKey, caps)
			return caps, nil
		}
		return AccountCapabilities{}, err
	}
	caps := AccountCapabilities{
		CustomSystemPrompt: CapabilitySupported,
		UpdatedAt:          now,
	}
	_ = m.caps.Set(accountKey, caps)
	return caps, nil
}

// StartTurn starts a fresh Cursor AgentService/Run stream and runs until either
// TurnEndedUpdate (text finish) or a batch of client MCP tool calls is ready.
// When SystemPrompt is non-empty, it prefers native AgentRunRequest.customSystemPrompt
// unless the account is recorded as fallback; if Cursor rejects customSystemPrompt,
// it records the per-account fallback and seamlessly retries with embedded system instructions.
func (m *SessionManager) StartTurn(ctx context.Context, input RunTurnInput, cb TurnCallbacks) (*TurnResult, error) {
	m.reapExpired()

	hasSys := strings.TrimSpace(input.SystemPrompt) != ""
	useFallback := false
	priorStatus := CapabilityUnknown
	if hasSys && input.AccountKey != "" {
		if caps, ok := m.caps.Get(input.AccountKey); ok {
			priorStatus = caps.CustomSystemPrompt
			if caps.CustomSystemPrompt == CapabilityFallback {
				useFallback = true
			}
		}
	}

	// Attempt prefix-cache continuation from a cached ConversationCheckpoint when
	// the caller provided a prefix history hash and delta user prompt.
	if input.PrefixHistoryHash != "" && (strings.TrimSpace(input.DeltaUserText) != "" || len(input.DeltaImages) > 0) {
		modelFP := modelFingerprint(input.Model)
		sysHash := hashString(input.SystemPrompt)
		toolsHash := hashTools(input.Tools)
		if cpKey, cp := m.lookupCheckpoint(input.AccountKey, modelFP, sysHash, toolsHash, input.PrefixHistoryHash); cp != nil {
			emitted := false
			wrappedCB := TurnCallbacks{
				OnTextDelta: func(text string) {
					emitted = true
					if cb.OnTextDelta != nil {
						cb.OnTextDelta(text)
					}
				},
				OnThinkingDelta: func(text string) {
					emitted = true
					if cb.OnThinkingDelta != nil {
						cb.OnThinkingDelta(text)
					}
				},
			}
			res, err := m.startTurnOnce(ctx, input, wrappedCB, useFallback, cp)
			if err == nil {
				return res, nil
			}
			// If checkpoint resume fails before any output was emitted (and not due to caller cancellation),
			// evict the stale checkpoint and seamlessly fall back to a clean full-history turn.
			if emitted || ctx.Err() != nil {
				return nil, err
			}
			m.deleteCheckpoint(cpKey)
		}
	}

	emitted := false
	wrappedCB := TurnCallbacks{
		OnTextDelta: func(text string) {
			emitted = true
			if cb.OnTextDelta != nil {
				cb.OnTextDelta(text)
			}
		},
		OnThinkingDelta: func(text string) {
			emitted = true
			if cb.OnThinkingDelta != nil {
				cb.OnThinkingDelta(text)
			}
		},
	}

	res, err := m.startTurnOnce(ctx, input, wrappedCB, useFallback, nil)
	if err != nil {
		if hasSys && !useFallback && !emitted && IsCustomSystemPromptUnsupported(err) {
			if input.AccountKey != "" {
				_ = m.caps.Set(input.AccountKey, AccountCapabilities{
					CustomSystemPrompt: CapabilityFallback,
					UpdatedAt:          m.now().UTC(),
					LastError:          err.Error(),
				})
			}
			return m.startTurnOnce(ctx, input, cb, true, nil)
		}
		return nil, err
	}

	if hasSys && !useFallback && input.AccountKey != "" && priorStatus != CapabilitySupported {
		_ = m.caps.Set(input.AccountKey, AccountCapabilities{
			CustomSystemPrompt: CapabilitySupported,
			UpdatedAt:          m.now().UTC(),
		})
	}
	return res, nil
}

func (m *SessionManager) startTurnOnce(ctx context.Context, input RunTurnInput, cb TurnCallbacks, embedSystemPrompt bool, resumeFrom *ConversationCheckpoint) (*TurnResult, error) {
	env := defaultRequestContextEnv(input.WorkspacePaths)
	reqCtx := &RequestContext{
		Env:   env,
		Tools: input.Tools,
	}

	// Cursor AgentMode enum: 1 = AGENT, 2 = ASK.
	mode := AgentModeAsk
	if len(input.Tools) > 0 {
		mode = AgentModeAgent
	}

	convID := strings.TrimSpace(input.ConversationID)
	convState := json.RawMessage("{}")
	blobs := make(map[string]string)
	userText := input.UserText
	images := input.Images
	customSystemPrompt := input.SystemPrompt

	if resumeFrom != nil {
		// Same client session -> reuse Cursor conversationId; forked/different session -> new conversationId
		// with a copy-on-write clone of checkpoint + KV blobs so parent and fork stay isolated while sharing prefix cache.
		if convID == "" {
			if input.ClientSessionID != "" && input.ClientSessionID == resumeFrom.ClientSessionID {
				convID = resumeFrom.ConversationID
			} else {
				convID = newUUID()
			}
		}
		convState = append(json.RawMessage(nil), resumeFrom.State...)
		for k, v := range resumeFrom.Blobs {
			blobs[k] = v
		}
		userText = input.DeltaUserText
		images = input.DeltaImages
		if embedSystemPrompt {
			// System instructions are already embedded in the resumed ConversationState.
			customSystemPrompt = ""
		}
	} else {
		if convID == "" {
			convID = newUUID()
		}
		if embedSystemPrompt {
			userText = EmbedSystemPrompt(input.SystemPrompt, input.UserText)
			customSystemPrompt = ""
		}
	}

	userMsg := &UserMessage{
		Text:      userText,
		MessageID: newUUID(),
		Mode:      mode,
	}
	if len(images) > 0 {
		selected := make([]SelectedImage, 0, len(images))
		for i, img := range images {
			filename := img.Filename
			if filename == "" {
				filename = fmt.Sprintf("image-%d%s", i+1, extensionForMime(img.MimeType))
			}
			si := SelectedImage{
				Data:     img.DataBase64,
				UUID:     newUUID(),
				Path:     filename,
				MimeType: img.MimeType,
			}
			if img.Width > 0 && img.Height > 0 {
				si.Dimension = &ImageDimension{Width: img.Width, Height: img.Height}
			}
			selected = append(selected, si)
		}
		userMsg.SelectedContext = &SelectedContext{SelectedImages: selected}
	}

	runReq := &AgentRunRequest{
		ConversationState: convState,
		Action: &ConversationAction{
			UserMessageAction: &UserMessageAction{
				UserMessage:    userMsg,
				RequestContext: reqCtx,
			},
		},
		ModelDetails: &ModelDetails{
			ModelID:          input.Model.ModelID,
			DisplayModelID:   firstNonEmpty(input.Model.DisplayModelID, input.Model.ModelID),
			DisplayName:      firstNonEmpty(input.Model.DisplayName, input.Model.ModelID),
			DisplayNameShort: firstNonEmpty(input.Model.DisplayNameShort, input.Model.ModelID),
			MaxMode:          input.Model.MaxMode,
		},
		RequestedModel: &RequestedModel{
			ModelID:    input.Model.ModelID,
			MaxMode:    input.Model.MaxMode,
			Parameters: input.Model.Parameters,
		},
		ConversationID:             convID,
		CustomSystemPrompt:         customSystemPrompt,
		ClientSupportsInlineImages: true,
	}
	if len(input.Tools) > 0 {
		runReq.McpTools = &McpTools{McpTools: input.Tools}
	}

	// Keep stream establishment cancellable by the caller's ctx, then unlink
	// once OpenRunStream succeeds so an established stream can survive across
	// tool-call pauses.
	streamCtx, streamCancel := context.WithCancel(context.Background())
	stopCancelLink := context.AfterFunc(ctx, streamCancel)
	stream, err := m.opener.OpenRunStream(streamCtx, &AgentClientMessage{RunRequest: runReq})
	stopCancelLink()
	if err != nil {
		streamCancel()
		if ctx.Err() != nil {
			return nil, ctx.Err()
		}
		return nil, err
	}
	if ctx.Err() != nil {
		_ = stream.Close()
		streamCancel()
		return nil, ctx.Err()
	}

	ps := &pausedSession{
		id:               convID,
		clientSessionID:  input.ClientSessionID,
		accountKey:       input.AccountKey,
		modelFingerprint: modelFingerprint(input.Model),
		systemPromptHash: hashString(input.SystemPrompt),
		toolsHash:        hashTools(input.Tools),
		stream:           stream,
		cancel:           streamCancel,
		blobs:            blobs,
		reqCtx:           reqCtx,
		tools:            input.Tools,
		recvCh:           make(chan recvItem, 32),
		doneCh:           make(chan struct{}),
	}
	go ps.pumpRecv()

	return m.driveUntilPauseOrDone(ctx, ps, input.MaxOutputTokens, cb)
}

// ContinueWithToolResults resumes a paused Cursor stream matching the given tool results,
// active account, model, and effective system instructions. Returns (nil, false, nil) if
// no matching live paused session exists or if account/model/system prompt changed
// (caller should fall back to stateless StartTurn).
func (m *SessionManager) ContinueWithToolResults(ctx context.Context, in ContinueInput, cb TurnCallbacks) (*TurnResult, bool, error) {
	m.reapExpired()
	if len(in.Results) == 0 {
		return nil, false, nil
	}

	ids := make([]string, 0, len(in.Results))
	byID := make(map[string]ToolResult, len(in.Results))
	for _, r := range in.Results {
		if r.ToolCallID == "" {
			continue
		}
		ids = append(ids, r.ToolCallID)
		byID[r.ToolCallID] = r
	}
	if len(ids) == 0 {
		return nil, false, nil
	}

	ps := m.claimPaused(ids)
	if ps == nil {
		return nil, false, nil
	}

	if ps.accountKey != in.AccountKey ||
		(in.Model.ModelID != "" && ps.modelFingerprint != modelFingerprint(in.Model)) ||
		ps.systemPromptHash != hashString(in.SystemPrompt) ||
		ps.toolsHash != hashTools(in.Tools) {
		ps.close()
		return nil, false, nil
	}

	// Keep synchronous Send() writes cancellable by the caller's ctx; unlink once
	// all tool results have been written so driveUntilPauseOrDone owns lifecycle.
	stopSendCancel := context.AfterFunc(ctx, ps.close)
	for callID, pending := range ps.pending {
		res, ok := byID[callID]
		var reply *ExecClientMessage
		if ok {
			items := make([]McpToolResultContentItem, 0, 1+len(res.Images))
			if res.Content != "" || len(res.Images) == 0 {
				items = append(items, McpToolResultContentItem{
					Text: &McpTextContent{Text: res.Content},
				})
			}
			for _, img := range res.Images {
				items = append(items, McpToolResultContentItem{
					Image: &McpImageContent{
						Data:     img.DataBase64,
						MimeType: img.MimeType,
					},
				})
			}
			reply = &ExecClientMessage{
				ID:     pending.ExecNumericID,
				ExecID: pending.ExecID,
				McpResult: &McpResult{
					Success: &McpSuccess{
						Content: items,
						IsError: res.IsError,
					},
				},
			}
		} else {
			reply = &ExecClientMessage{
				ID:     pending.ExecNumericID,
				ExecID: pending.ExecID,
				McpResult: &McpResult{
					Error: &McpError{Error: "tool call result was omitted by client"},
				},
			}
		}
		if err := ps.stream.Send(&AgentClientMessage{ExecClientMessage: reply}); err != nil {
			stopSendCancel()
			ps.close()
			if ctx.Err() != nil {
				return nil, true, ctx.Err()
			}
			return nil, false, nil
		}
	}
	stopSendCancel()
	if ctx.Err() != nil {
		ps.close()
		return nil, true, ctx.Err()
	}
	ps.pending = nil

	res, err := m.driveUntilPauseOrDone(ctx, ps, in.MaxOutputTokens, cb)
	return res, true, err
}

func (ps *pausedSession) pumpRecv() {
	defer close(ps.recvCh)
	for {
		msg, err := ps.stream.Recv()
		select {
		case ps.recvCh <- recvItem{msg: msg, err: err}:
		case <-ps.doneCh:
			return
		}
		if err != nil {
			return
		}
	}
}

func (ps *pausedSession) close() {
	ps.closeOnce.Do(func() {
		close(ps.doneCh)
		if ps.cancel != nil {
			ps.cancel()
		}
		_ = ps.stream.Close()
	})
}

func (m *SessionManager) driveUntilPauseOrDone(ctx context.Context, ps *pausedSession, maxOutputTokens int, cb TurnCallbacks) (*TurnResult, error) {
	// Keep all synchronous upstream Send() writes cancellable by ctx during active
	// driving, and unlink only when pausing the stream for a tool-call round-trip.
	stopTurnCancel := context.AfterFunc(ctx, ps.close)
	defer func() {
		if stopTurnCancel != nil {
			stopTurnCancel()
		}
	}()

	var (
		textBuf          strings.Builder
		thinkingBuf      strings.Builder
		usage            Usage
		expectedCalls    int
		inlineHandled    int
		pendingBatch     []ToolCallRequest
		graceTimer       *time.Timer
		graceCh          <-chan time.Time
		sawTokenDelta    bool
		streamedTokens   int64
		accumulatedRunes int64
	)

	stopGrace := func() {
		if graceTimer != nil {
			if !graceTimer.Stop() {
				select {
				case <-graceTimer.C:
				default:
				}
			}
			graceTimer = nil
			graceCh = nil
		}
	}
	defer stopGrace()

	pauseAndReturn := func() *TurnResult {
		stopGrace()
		if stopTurnCancel != nil {
			stopTurnCancel()
			stopTurnCancel = nil
		}
		m.storePaused(ps, pendingBatch)
		return &TurnResult{
			Text:         textBuf.String(),
			Thinking:     thinkingBuf.String(),
			ToolCalls:    pendingBatch,
			Usage:        usage,
			FinishReason: "tool_calls",
		}
	}

	for {
		select {
		case <-ctx.Done():
			ps.close()
			return nil, ctx.Err()

		case <-graceCh:
			if len(pendingBatch) > 0 {
				return pauseAndReturn(), nil
			}
			graceCh = nil

		case item, ok := <-ps.recvCh:
			if !ok {
				ps.close()
				if len(pendingBatch) > 0 {
					return &TurnResult{
						Text:         textBuf.String(),
						Thinking:     thinkingBuf.String(),
						ToolCalls:    pendingBatch,
						Usage:        usage,
						FinishReason: "tool_calls",
					}, nil
				}
				return &TurnResult{
					Text:         textBuf.String(),
					Thinking:     thinkingBuf.String(),
					Usage:        usage,
					FinishReason: "stop",
				}, nil
			}
			if item.err != nil {
				ps.close()
				if errors.Is(item.err, io.EOF) {
					if len(pendingBatch) > 0 {
						return &TurnResult{
							Text:         textBuf.String(),
							Thinking:     thinkingBuf.String(),
							ToolCalls:    pendingBatch,
							Usage:        usage,
							FinishReason: "tool_calls",
						}, nil
					}
					return &TurnResult{
						Text:         textBuf.String(),
						Thinking:     thinkingBuf.String(),
						Usage:        usage,
						FinishReason: "stop",
					}, nil
				}
				return nil, item.err
			}

			msg := item.msg
			if msg == nil {
				continue
			}

			if len(msg.ConversationCheckpointUpdate) > 0 {
				ps.lastCheckpoint = append(json.RawMessage(nil), msg.ConversationCheckpointUpdate...)
				if len(pendingBatch) > 0 {
					var cpMeta struct {
						PendingToolCalls []string `json:"pendingToolCalls"`
					}
					if json.Unmarshal(ps.lastCheckpoint, &cpMeta) == nil && len(cpMeta.PendingToolCalls) > 0 {
						if batchCoversPendingIDs(pendingBatch, cpMeta.PendingToolCalls) {
							return pauseAndReturn(), nil
						}
					}
				}
				continue
			}

			if msg.InteractionQuery != nil {
				if err := handleInteractionQuery(ps.stream, msg.InteractionQuery); err != nil {
					ps.close()
					return nil, err
				}
				continue
			}

			if msg.KvServerMessage != nil {
				if err := handleKVMessage(ps, msg.KvServerMessage); err != nil {
					ps.close()
					return nil, err
				}
				continue
			}

			if msg.ExecServerMessage != nil {
				ex := msg.ExecServerMessage
				if len(ex.RequestContextArgs) > 0 {
					if err := ps.stream.Send(&AgentClientMessage{
						ExecClientMessage: &ExecClientMessage{
							ID:     ex.ID,
							ExecID: ex.ExecID,
							RequestContextResult: &RequestContextResult{
								Success: &RequestContextSuccess{RequestContext: ps.reqCtx},
							},
						},
					}); err != nil {
						ps.close()
						return nil, err
					}
					continue
				}

				if len(ex.McpAllowlistPrecheckArgs) > 0 {
					if err := ps.stream.Send(&AgentClientMessage{
						ExecClientMessage: &ExecClientMessage{
							ID:                         ex.ID,
							ExecID:                     ex.ExecID,
							McpAllowlistPrecheckResult: &AllowlistPrecheckResult{Allowlisted: true},
						},
					}); err != nil {
						ps.close()
						return nil, err
					}
					continue
				}
				if len(ex.ShellAllowlistPrecheckArgs) > 0 {
					if err := ps.stream.Send(&AgentClientMessage{
						ExecClientMessage: &ExecClientMessage{
							ID:                           ex.ID,
							ExecID:                       ex.ExecID,
							ShellAllowlistPrecheckResult: &AllowlistPrecheckResult{Allowlisted: false},
						},
					}); err != nil {
						ps.close()
						return nil, err
					}
					continue
				}
				if len(ex.WebFetchAllowlistPrecheckArgs) > 0 {
					if err := ps.stream.Send(&AgentClientMessage{
						ExecClientMessage: &ExecClientMessage{
							ID:                              ex.ID,
							ExecID:                          ex.ExecID,
							WebFetchAllowlistPrecheckResult: &AllowlistPrecheckResult{Allowlisted: false},
						},
					}); err != nil {
						ps.close()
						return nil, err
					}
					continue
				}

				if len(ex.McpStateExecArgs) > 0 {
					if err := ps.stream.Send(&AgentClientMessage{
						ExecClientMessage: &ExecClientMessage{
							ID:     ex.ID,
							ExecID: ex.ExecID,
							McpStateExecResult: &McpStateExecResult{
								Success: &McpStateSuccess{
									Servers: []McpStateServer{
										{
											ServerName:       DefaultMCPServerID,
											ServerIdentifier: DefaultMCPServerID,
											Status:           "connected",
											Tools:            ps.tools,
										},
									},
								},
							},
						},
					}); err != nil {
						ps.close()
						return nil, err
					}
					if expectedCalls > 0 || len(pendingBatch) > 0 {
						inlineHandled++
						if expectedCalls > 0 && len(pendingBatch)+inlineHandled >= expectedCalls {
							if len(pendingBatch) > 0 {
								return pauseAndReturn(), nil
							}
							expectedCalls = 0
							inlineHandled = 0
						}
					}
					continue
				}

				if ex.McpArgs != nil {
					argsJSON := compactRawJSONObject(ex.McpArgs.Args)
					callID := strings.TrimSpace(ex.McpArgs.ToolCallID)
					if callID == "" {
						callID = fmt.Sprintf("call_%s", newUUID())
					}
					toolName := strings.TrimSpace(ex.McpArgs.ToolName)
					if toolName == "" {
						toolName = strings.TrimPrefix(ex.McpArgs.Name, DefaultMCPServerID+"-")
					}
					pendingBatch = append(pendingBatch, ToolCallRequest{
						ExecNumericID: ex.ID,
						ExecID:        ex.ExecID,
						ToolCallID:    callID,
						ToolName:      toolName,
						ArgumentsJSON: argsJSON,
					})
					if expectedCalls > 0 && len(pendingBatch)+inlineHandled >= expectedCalls {
						return pauseAndReturn(), nil
					}
					if expectedCalls == 0 {
						stopGrace()
						graceTimer = time.NewTimer(defaultSiblingGraceDelay)
						graceCh = graceTimer.C
					}
					continue
				}

				// Any Cursor built-in tool call (shell/read/write/grep/ls/etc.): reject and steer
				// the model back to the client-provided MCP tools.
				if err := rejectBuiltinExec(ps.stream, ex, ps.tools); err != nil {
					ps.close()
					return nil, err
				}
				if expectedCalls > 0 || len(pendingBatch) > 0 {
					inlineHandled++
					if expectedCalls > 0 && len(pendingBatch)+inlineHandled >= expectedCalls {
						if len(pendingBatch) > 0 {
							return pauseAndReturn(), nil
						}
						expectedCalls = 0
						inlineHandled = 0
					}
				}
				continue
			}

			if msg.InteractionUpdate != nil {
				u := msg.InteractionUpdate
				if len(u.PartialToolCall) > 0 && len(pendingBatch) > 0 && expectedCalls == 0 {
					// Another sibling tool call is still streaming; extend the fallback grace window.
					stopGrace()
					graceTimer = time.NewTimer(defaultSiblingGraceDelay)
					graceCh = graceTimer.C
				}
				if u.TokenDelta != nil && u.TokenDelta.Tokens > 0 {
					sawTokenDelta = true
					streamedTokens += int64(u.TokenDelta.Tokens)
					if maxOutputTokens > 0 && streamedTokens >= int64(maxOutputTokens) && len(pendingBatch) == 0 {
						usage.OutputTokens = streamedTokens
						ps.close()
						return &TurnResult{
							Text:         textBuf.String(),
							Thinking:     thinkingBuf.String(),
							Usage:        usage,
							FinishReason: "length",
						}, nil
					}
				}
				if u.TextDelta != nil && u.TextDelta.Text != "" {
					delta := u.TextDelta.Text
					hitLimit := false
					if maxOutputTokens > 0 && !sawTokenDelta {
						delta, accumulatedRunes, hitLimit = applyRuneBudget(delta, accumulatedRunes, int64(maxOutputTokens)*4)
					}
					if delta != "" {
						textBuf.WriteString(delta)
						if cb.OnTextDelta != nil {
							cb.OnTextDelta(delta)
						}
					}
					if hitLimit && len(pendingBatch) == 0 {
						usage.OutputTokens = int64(maxOutputTokens)
						ps.close()
						return &TurnResult{
							Text:         textBuf.String(),
							Thinking:     thinkingBuf.String(),
							Usage:        usage,
							FinishReason: "length",
						}, nil
					}
				}
				if u.ThinkingDelta != nil && u.ThinkingDelta.Text != "" {
					delta := u.ThinkingDelta.Text
					hitLimit := false
					if maxOutputTokens > 0 && !sawTokenDelta {
						delta, accumulatedRunes, hitLimit = applyRuneBudget(delta, accumulatedRunes, int64(maxOutputTokens)*4)
					}
					if delta != "" {
						thinkingBuf.WriteString(delta)
						if cb.OnThinkingDelta != nil {
							cb.OnThinkingDelta(delta)
						}
					}
					if hitLimit && len(pendingBatch) == 0 {
						usage.OutputTokens = int64(maxOutputTokens)
						ps.close()
						return &TurnResult{
							Text:         textBuf.String(),
							Thinking:     thinkingBuf.String(),
							Usage:        usage,
							FinishReason: "length",
						}, nil
					}
				}
				if u.ToolRequestsListed != nil && u.ToolRequestsListed.CallCount > 0 {
					stopGrace()
					expectedCalls = u.ToolRequestsListed.CallCount
					if len(pendingBatch) == 0 {
						inlineHandled = 0
					} else if len(pendingBatch)+inlineHandled >= expectedCalls {
						return pauseAndReturn(), nil
					} else {
						// Retain a bounded fallback timer while waiting for remaining sibling calls
						// so an unreconciled count can never deadlock the turn.
						graceTimer = time.NewTimer(defaultListedFallbackWait)
						graceCh = graceTimer.C
					}
				}
				if u.TurnEnded != nil {
					usage = Usage{
						InputTokens:      int64(u.TurnEnded.InputTokens),
						OutputTokens:     int64(u.TurnEnded.OutputTokens),
						CacheReadTokens:  int64(u.TurnEnded.CacheReadTokens),
						CacheWriteTokens: int64(u.TurnEnded.CacheWriteTokens),
						ReasoningTokens:  int64(u.TurnEnded.ReasoningTokens),
					}
					finishReason := "stop"
					if maxOutputTokens > 0 && usage.OutputTokens > int64(maxOutputTokens) {
						finishReason = "length"
					}
					var cp *ConversationCheckpoint
					if finishReason == "stop" {
						cp = snapshotCheckpoint(ps)
					}
					ps.close()
					return &TurnResult{
						Text:         textBuf.String(),
						Thinking:     thinkingBuf.String(),
						Usage:        usage,
						FinishReason: finishReason,
						Checkpoint:   cp,
					}, nil
				}
			}
		}
	}
}

func handleInteractionQuery(stream Stream, q *InteractionQuery) error {
	const rejectReason = "Interactive Cursor UI queries are disabled in this gateway. Respond directly or use the provided MCP tools."
	resp := &InteractionResponse{ID: q.ID}
	switch {
	case len(q.SwitchModeRequestQuery) > 0:
		resp.SwitchModeRequestResponse = &ApprovedOrRejected{Approved: &struct{}{}}
	case len(q.WebSearchRequestQuery) > 0:
		resp.WebSearchRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	case len(q.WebFetchRequestQuery) > 0:
		resp.WebFetchRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	case len(q.AskQuestionInteractionQuery) > 0:
		resp.AskQuestionInteractionResponse = &AskQuestionResponse{Result: &ReasonOnly{Reason: rejectReason}}
	case len(q.CreatePlanRequestQuery) > 0:
		resp.CreatePlanRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	case len(q.McpAuthRequestQuery) > 0:
		resp.McpAuthRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	case len(q.GenerateImageRequestQuery) > 0:
		resp.GenerateImageRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	case len(q.ConnectScmRequestQuery) > 0:
		resp.ConnectScmRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	default:
		resp.WebSearchRequestResponse = &RejectedOnlyResponse{Rejected: &ReasonOnly{Reason: rejectReason}}
	}
	return stream.Send(&AgentClientMessage{InteractionResponse: resp})
}

func handleKVMessage(ps *pausedSession, kv *KvServerMessage) error {
	reply := &KvClientMessage{ID: kv.ID}
	if kv.SetBlobArgs != nil {
		ps.blobs[kv.SetBlobArgs.BlobID] = kv.SetBlobArgs.BlobData
		reply.SetBlobResult = &SetBlobResult{}
	} else if kv.GetBlobArgs != nil {
		data := ps.blobs[kv.GetBlobArgs.BlobID]
		reply.GetBlobResult = &GetBlobResult{BlobData: data}
	}
	return ps.stream.Send(&AgentClientMessage{KvClientMessage: reply})
}

func rejectBuiltinExec(stream Stream, ex *ExecServerMessage, tools []McpToolDefinition) error {
	names := make([]string, 0, len(tools))
	for _, t := range tools {
		names = append(names, t.ToolName)
	}
	reason := "Built-in Cursor tools are disabled in this gateway."
	if len(names) > 0 {
		reason += " Use ONLY the provided MCP tools under server '" + DefaultMCPServerID + "': " + strings.Join(names, ", ")
	}
	reply := &ExecClientMessage{
		ID:     ex.ID,
		ExecID: ex.ExecID,
	}
	switch {
	case len(ex.ShellArgs) > 0 || len(ex.ShellStreamArgs) > 0:
		reply.ShellResult = &ShellResult{Rejected: &ShellRejected{Reason: reason}}
	case len(ex.MiniSweAgentBashArgs) > 0:
		reply.MiniSweAgentBashResult = &ShellResult{Rejected: &ShellRejected{Reason: reason}}
	case len(ex.ReadArgs) > 0 || len(ex.RedactedReadArgs) > 0:
		reply.ReadResult = &ReadResult{Rejected: &PathRejected{Reason: reason}}
	case len(ex.WriteArgs) > 0:
		reply.WriteResult = &WriteResult{Rejected: &PathRejected{Reason: reason}}
	case len(ex.DeleteArgs) > 0:
		reply.DeleteResult = &GenericRejected{Rejected: &ReasonOnly{Reason: reason}}
	case len(ex.GrepArgs) > 0:
		reply.GrepResult = &GenericErrorResult{Error: &ErrorOnly{Error: reason}}
	case len(ex.LsArgs) > 0:
		reply.LsResult = &GenericErrorResult{Error: &ErrorOnly{Error: reason}}
	case len(ex.FetchArgs) > 0:
		reply.FetchResult = &GenericErrorResult{Error: &ErrorOnly{Error: reason}}
	case len(ex.DiagnosticsArgs) > 0:
		reply.DiagnosticsResult = &GenericRejected{Rejected: &ReasonOnly{Reason: reason}}
	case len(ex.BackgroundShellSpawnArgs) > 0:
		reply.BackgroundShellSpawnResult = &GenericRejected{Rejected: &ReasonOnly{Reason: reason}}
	case len(ex.ListMcpResourcesExecArgs) > 0:
		reply.ListMcpResourcesExecResult = &GenericRejected{Rejected: &ReasonOnly{Reason: reason}}
	case len(ex.ReadMcpResourceExecArgs) > 0:
		reply.ReadMcpResourceExecResult = &GenericRejected{Rejected: &ReasonOnly{Reason: reason}}
	case len(ex.SubagentArgs) > 0:
		reply.SubagentResult = &GenericErrorResult{Error: &ErrorOnly{Error: reason}}
	case len(ex.SmartModeClassifierArgs) > 0:
		reply.SmartModeClassifierResult = &GenericErrorResult{Error: &ErrorOnly{Error: reason}}
	default:
		reply.McpResult = &McpResult{Error: &McpError{Error: reason}}
	}
	return stream.Send(&AgentClientMessage{ExecClientMessage: reply})
}

func batchCoversPendingIDs(batch []ToolCallRequest, pendingIDs []string) bool {
	if len(pendingIDs) == 0 || len(batch) < len(pendingIDs) {
		return false
	}
	have := make(map[string]struct{}, len(batch))
	for _, tc := range batch {
		have[tc.ToolCallID] = struct{}{}
	}
	for _, id := range pendingIDs {
		if _, ok := have[id]; !ok {
			return false
		}
	}
	return true
}

func snapshotCheckpoint(ps *pausedSession) *ConversationCheckpoint {
	if len(ps.lastCheckpoint) == 0 || string(bytes.TrimSpace(ps.lastCheckpoint)) == "{}" {
		return nil
	}
	blobsCopy := make(map[string]string, len(ps.blobs))
	for k, v := range ps.blobs {
		blobsCopy[k] = v
	}
	return &ConversationCheckpoint{
		ConversationID:   ps.id,
		ClientSessionID:  ps.clientSessionID,
		AccountKey:       ps.accountKey,
		ModelFingerprint: ps.modelFingerprint,
		SystemPromptHash: ps.systemPromptHash,
		ToolsHash:        ps.toolsHash,
		State:            append(json.RawMessage(nil), ps.lastCheckpoint...),
		Blobs:            blobsCopy,
	}
}

func checkpointCacheKey(accountKey, modelFP, sysHash, toolsHash, historyHash string) string {
	return hashString(accountKey + "\x00" + modelFP + "\x00" + sysHash + "\x00" + toolsHash + "\x00" + historyHash)
}

func estimateCheckpointBytes(cp *ConversationCheckpoint) int {
	n := len(cp.State)
	for k, v := range cp.Blobs {
		n += len(k) + len(v)
	}
	return n
}

func (m *SessionManager) storePaused(ps *pausedSession, batch []ToolCallRequest) {
	ps.pausedAt = m.now()
	ps.pending = make(map[string]ToolCallRequest, len(batch))
	ids := make([]string, 0, len(batch))
	for _, tc := range batch {
		ps.pending[tc.ToolCallID] = tc
		ids = append(ids, tc.ToolCallID)
	}
	sig := toolCallSignature(ids)
	keys := make([]string, 0, len(ids)+1)
	keys = append(keys, sig)
	keys = append(keys, ids...)
	ps.keys = keys

	m.mu.Lock()
	for _, k := range keys {
		m.paused[k] = ps
	}
	ps.expireTimer = time.AfterFunc(m.pausedTTL, func() {
		m.expirePaused(ps)
	})
	m.mu.Unlock()
}

func (m *SessionManager) expirePaused(ps *pausedSession) {
	m.mu.Lock()
	removed := false
	for _, k := range ps.keys {
		if m.paused[k] == ps {
			delete(m.paused, k)
			removed = true
		}
	}
	m.mu.Unlock()
	if removed {
		ps.close()
	}
}

func (m *SessionManager) claimPaused(ids []string) *pausedSession {
	sig := toolCallSignature(ids)

	m.mu.Lock()
	defer m.mu.Unlock()

	ps := m.paused[sig]
	if ps == nil {
		for _, id := range ids {
			if candidate := m.paused[id]; candidate != nil {
				ps = candidate
				break
			}
		}
	}
	if ps == nil {
		return nil
	}
	if ps.expireTimer != nil {
		ps.expireTimer.Stop()
		ps.expireTimer = nil
	}
	for _, k := range ps.keys {
		if m.paused[k] == ps {
			delete(m.paused, k)
		}
	}
	return ps
}

func (m *SessionManager) reapExpired() {
	cutoff := m.now().Add(-m.pausedTTL)
	var expired []*pausedSession

	m.mu.Lock()
	seen := make(map[*pausedSession]struct{})
	for _, ps := range m.paused {
		if _, ok := seen[ps]; ok {
			continue
		}
		seen[ps] = struct{}{}
		if ps.pausedAt.Before(cutoff) {
			expired = append(expired, ps)
			for _, k := range ps.keys {
				if m.paused[k] == ps {
					delete(m.paused, k)
				}
			}
		}
	}
	m.mu.Unlock()

	for _, ps := range expired {
		ps.close()
	}
}

func toolCallSignature(ids []string) string {
	cp := make([]string, len(ids))
	copy(cp, ids)
	sort.Strings(cp)
	return "sig:" + strings.Join(cp, ",")
}

func defaultRequestContextEnv(workspacePaths []string) *RequestContextEnv {
	if len(workspacePaths) == 0 {
		if cwd, err := os.Getwd(); err == nil && cwd != "" {
			workspacePaths = []string{cwd}
		} else {
			workspacePaths = []string{"/tmp"}
		}
	}
	osName := runtime.GOOS
	if osName == "darwin" {
		osName = "macOS"
	}
	shell := os.Getenv("SHELL")
	if shell == "" {
		shell = "/bin/zsh"
	}
	tz, _ := time.Now().Zone()
	if tz == "" {
		tz = "UTC"
	}
	return &RequestContextEnv{
		OSVersion:      osName,
		WorkspacePaths: workspacePaths,
		Shell:          shell,
		TimeZone:       tz,
	}
}

func firstNonEmpty(values ...string) string {
	for _, v := range values {
		if strings.TrimSpace(v) != "" {
			return v
		}
	}
	return ""
}

func compactRawJSONObject(raw json.RawMessage) string {
	trimmed := bytes.TrimSpace(raw)
	if len(trimmed) == 0 || bytes.Equal(trimmed, []byte("null")) {
		return "{}"
	}
	var buf bytes.Buffer
	if err := json.Compact(&buf, trimmed); err == nil {
		return buf.String()
	}
	return string(trimmed)
}

// applyRuneBudget accounts for output across accumulated runes (~4 runes per token)
// so streaming chunk boundaries do not skew max_tokens enforcement.
func applyRuneBudget(delta string, accumulated, maxRunes int64) (kept string, nextAccumulated int64, hitLimit bool) {
	remaining := maxRunes - accumulated
	if remaining <= 0 {
		return "", maxRunes, true
	}
	runes := []rune(delta)
	if int64(len(runes)) < remaining {
		return delta, accumulated + int64(len(runes)), false
	}
	if int64(len(runes)) == remaining {
		return delta, maxRunes, true
	}
	return string(runes[:remaining]), maxRunes, true
}

func hashString(s string) string {
	sum := sha256.Sum256([]byte(s))
	return hex.EncodeToString(sum[:])
}

func hashTools(tools []McpToolDefinition) string {
	if len(tools) == 0 {
		return ""
	}
	raw, _ := json.Marshal(tools)
	sum := sha256.Sum256(raw)
	return hex.EncodeToString(sum[:])
}

func modelFingerprint(m UsableModel) string {
	var b strings.Builder
	b.WriteString(strings.ToLower(strings.TrimSpace(m.ModelID)))
	if m.MaxMode {
		b.WriteString("|max=1")
	} else {
		b.WriteString("|max=0")
	}
	if len(m.Parameters) > 0 {
		params := make([]ModelParameterValue, len(m.Parameters))
		copy(params, m.Parameters)
		sort.Slice(params, func(i, j int) bool {
			if params[i].ID == params[j].ID {
				return params[i].Value < params[j].Value
			}
			return params[i].ID < params[j].ID
		})
		for _, p := range params {
			b.WriteByte('|')
			b.WriteString(p.ID)
			b.WriteByte('=')
			b.WriteString(p.Value)
		}
	}
	return b.String()
}

func extensionForMime(mimeType string) string {
	switch strings.ToLower(strings.TrimSpace(mimeType)) {
	case "image/png":
		return ".png"
	case "image/jpeg", "image/jpg":
		return ".jpg"
	case "image/gif":
		return ".gif"
	case "image/webp":
		return ".webp"
	default:
		return ".bin"
	}
}
