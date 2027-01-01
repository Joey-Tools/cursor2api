package openai

import (
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"

	"github.com/Joey-Tools/cursor2api/pkg/cursor"
)

// ServerConfig configures the OpenAI-compatible HTTP server.
type ServerConfig struct {
	AuthToken      string
	DefaultModel   string
	ExposeThinking bool
	WorkspacePaths []string
	Catalog        *cursor.ModelCatalog
	Sessions       *cursor.SessionManager
	AuthStatusFunc func(context.Context) cursor.AuthStatus
	AccountKeyFunc func(context.Context) string
	Logger         func(format string, args ...any)
}

// Server serves OpenAI-compatible /v1/models and /v1/chat/completions endpoints backed by Cursor.
type Server struct {
	cfg ServerConfig
	mux *http.ServeMux
}

// NewServer creates a configured HTTP handler for cursor2api.
func NewServer(cfg ServerConfig) *Server {
	if strings.TrimSpace(cfg.DefaultModel) == "" {
		cfg.DefaultModel = cursor.DefaultModelID
	}
	s := &Server{
		cfg: cfg,
		mux: http.NewServeMux(),
	}
	s.mux.HandleFunc("GET /healthz", s.handleHealthz)
	s.mux.HandleFunc("GET /v1/models", s.withAuth(s.handleModels))
	s.mux.HandleFunc("GET /models", s.withAuth(s.handleModels))
	s.mux.HandleFunc("POST /v1/chat/completions", s.withAuth(s.handleChatCompletions))
	s.mux.HandleFunc("POST /chat/completions", s.withAuth(s.handleChatCompletions))
	s.mux.HandleFunc("GET /v1/capabilities", s.withAuth(s.handleCapabilities))
	s.mux.HandleFunc("POST /v1/capabilities/reprobe", s.withAuth(s.handleCapabilitiesReprobe))
	return s
}

func (s *Server) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

func (s *Server) withAuth(next http.HandlerFunc) http.HandlerFunc {
	return func(w http.ResponseWriter, r *http.Request) {
		expected := strings.TrimSpace(s.cfg.AuthToken)
		if expected == "" {
			writeError(w, http.StatusUnauthorized, "authentication_error", "server authentication token is not configured")
			return
		}
		got := extractBearerOrAPIKey(r)
		if subtle.ConstantTimeCompare([]byte(got), []byte(expected)) != 1 {
			writeError(w, http.StatusUnauthorized, "invalid_api_key", "invalid or missing API key")
			return
		}
		next(w, r)
	}
}

func extractBearerOrAPIKey(r *http.Request) string {
	auth := strings.TrimSpace(r.Header.Get("Authorization"))
	if len(auth) >= 7 && strings.EqualFold(auth[:7], "Bearer ") {
		return strings.TrimSpace(auth[7:])
	}
	if key := strings.TrimSpace(r.Header.Get("api-key")); key != "" {
		return key
	}
	return strings.TrimSpace(r.Header.Get("x-api-key"))
}

func (s *Server) handleHealthz(w http.ResponseWriter, r *http.Request) {
	resp := map[string]any{
		"status": "ok",
	}
	if s.cfg.AuthStatusFunc != nil {
		st := s.cfg.AuthStatusFunc(r.Context())
		resp["auth"] = st
	}
	if s.cfg.AccountKeyFunc != nil && s.cfg.Sessions != nil {
		key := s.cfg.AccountKeyFunc(r.Context())
		if caps, ok := s.cfg.Sessions.Capabilities().Get(key); ok {
			resp["account_capabilities"] = caps
		}
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleCapabilities(w http.ResponseWriter, r *http.Request) {
	resp := map[string]any{
		"accounts": s.cfg.Sessions.Capabilities().List(),
	}
	if s.cfg.AccountKeyFunc != nil {
		resp["active_account"] = s.cfg.AccountKeyFunc(r.Context())
	}
	writeJSON(w, http.StatusOK, resp)
}

func (s *Server) handleCapabilitiesReprobe(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()
	var body struct {
		Model string `json:"model"`
	}
	_ = json.NewDecoder(io.LimitReader(r.Body, 1<<16)).Decode(&body)

	accountKey := ""
	if s.cfg.AccountKeyFunc != nil {
		accountKey = s.cfg.AccountKeyFunc(r.Context())
	}
	model := s.cfg.Catalog.Resolve(r.Context(), body.Model, s.cfg.DefaultModel)
	caps, err := s.cfg.Sessions.ProbeCustomSystemPrompt(r.Context(), accountKey, model)
	if err != nil {
		writeUpstreamError(w, err)
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"account":      accountKey,
		"model":        model.ModelID,
		"capabilities": caps,
	})
}

func (s *Server) handleModels(w http.ResponseWriter, r *http.Request) {
	models, err := s.cfg.Catalog.List(r.Context())
	if err != nil {
		writeUpstreamError(w, fmt.Errorf("failed to list Cursor models: %w", err))
		return
	}

	now := time.Now().Unix()
	seen := make(map[string]struct{}, len(models)*2)
	items := make([]ModelItem, 0, len(models)+8)
	add := func(id string) {
		id = strings.TrimSpace(id)
		if id == "" {
			return
		}
		if _, ok := seen[id]; ok {
			return
		}
		seen[id] = struct{}{}
		items = append(items, ModelItem{
			ID:      id,
			Object:  "model",
			Created: now,
			OwnedBy: "cursor",
		})
	}

	for _, m := range models {
		add(m.ModelID)
		for _, alias := range m.Aliases {
			add(alias)
		}
		if strings.HasPrefix(strings.ToLower(m.ModelID), "gemini-4-neon") && !m.MaxMode {
			add(m.ModelID + "-1m")
			for _, alias := range m.Aliases {
				add(alias + "-1m")
			}
		}
	}

	writeJSON(w, http.StatusOK, ModelListResponse{
		Object: "list",
		Data:   items,
	})
}

func (s *Server) handleChatCompletions(w http.ResponseWriter, r *http.Request) {
	defer r.Body.Close()

	var req ChatCompletionRequest
	if err := json.NewDecoder(io.LimitReader(r.Body, maxIncomingRequestBodyBytes)).Decode(&req); err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", fmt.Sprintf("invalid JSON body: %v", err))
		return
	}
	if len(req.Messages) == 0 {
		writeError(w, http.StatusBadRequest, "invalid_request_error", "messages must not be empty")
		return
	}

	resolvedModel := s.cfg.Catalog.ResolveWithEffort(r.Context(), req.Model, s.cfg.DefaultModel, req.ReasoningEffort)
	responseModel := strings.TrimSpace(req.Model)
	if responseModel == "" {
		responseModel = resolvedModel.ModelID
	}

	directive, err := ParseToolChoice(req.ToolChoice)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	cursorTools, toolConstraint, err := ApplyToolChoice(BuildCursorTools(req.Tools), directive)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	maxOutputTokens, err := resolveMaxOutputTokens(req.MaxTokens, req.MaxCompTokens)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	sysPrompt, _, err := BuildSystemPrompt(req.Messages, cursorTools, toolConstraint)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}
	trailingToolResults, err := ExtractTrailingToolResults(req.Messages)
	if err != nil {
		writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
		return
	}

	accountKey := ""
	if s.cfg.AccountKeyFunc != nil {
		accountKey = s.cfg.AccountKeyFunc(r.Context())
	}
	clientSessionID := strings.TrimSpace(r.Header.Get("X-Client-Session-Id"))

	var (
		prefixHash  string
		deltaText   string
		deltaImages []cursor.ImageAttachment
		userPrompt  string
		images      []cursor.ImageAttachment
		lazyFull    bool
	)
	if len(trailingToolResults) > 0 {
		// Hot tool-call continuation only transmits trailingToolResults; defer full-history
		// BuildPrompts so accumulated historical screenshots are neither decoded nor rejected
		// unless the paused stream is gone and we must fall back to a fresh turn.
		lazyFull = true
	} else {
		ph, dt, di, ok, deltaErr := SplitDeltaForCheckpoint(req.Messages)
		if deltaErr != nil {
			writeError(w, http.StatusBadRequest, "invalid_request_error", deltaErr.Error())
			return
		}
		if ok {
			prefixHash = ph
			deltaText = dt
			deltaImages = di
		}
		if prefixHash != "" && s.cfg.Sessions.HasCheckpoint(accountKey, resolvedModel, sysPrompt, cursorTools, prefixHash) {
			if err := validateAggregatePayloadBudget(sysPrompt, deltaText, deltaImages, cursorTools); err != nil {
				writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
				return
			}
			lazyFull = true
		}
	}

	if !lazyFull {
		sysPrompt, userPrompt, images, err = BuildPrompts(req.Messages, cursorTools, toolConstraint)
		if err != nil {
			writeError(w, http.StatusBadRequest, "invalid_request_error", err.Error())
			return
		}
	}

	completionID := "chatcmpl-" + randomHex(12)
	created := time.Now().Unix()

	turnOpts := turnRequestOptions{
		accountKey:          accountKey,
		clientSessionID:     clientSessionID,
		model:               resolvedModel,
		messages:            req.Messages,
		sysPrompt:           sysPrompt,
		userPrompt:          userPrompt,
		images:              images,
		toolConstraint:      toolConstraint,
		prefixHistoryHash:   prefixHash,
		deltaUserText:       deltaText,
		deltaImages:         deltaImages,
		cursorTools:         cursorTools,
		maxOutputTokens:     maxOutputTokens,
		trailingToolResults: trailingToolResults,
	}

	if req.Stream {
		s.handleStreamingCompletion(w, r, completionID, created, responseModel, &req, turnOpts)
		return
	}

	result, err := s.executeTurn(r.Context(), turnOpts, cursor.TurnCallbacks{})
	if err != nil {
		writeUpstreamError(w, err)
		return
	}

	msg := ResponseMessage{
		Role: "assistant",
	}
	if result.Text != "" || len(result.ToolCalls) == 0 {
		txt := result.Text
		msg.Content = &txt
	}
	if s.cfg.ExposeThinking && result.Thinking != "" {
		msg.ReasoningContent = result.Thinking
	}
	if len(result.ToolCalls) > 0 {
		msg.ToolCalls = ConvertToolCalls(result.ToolCalls, false)
	}

	writeJSON(w, http.StatusOK, ChatCompletionResponse{
		ID:      completionID,
		Object:  "chat.completion",
		Created: created,
		Model:   responseModel,
		Choices: []ChatCompletionChoice{
			{
				Index:        0,
				Message:      msg,
				FinishReason: result.FinishReason,
			},
		},
		Usage: convertUsage(result.Usage),
	})
}

type turnRequestOptions struct {
	accountKey          string
	clientSessionID     string
	model               cursor.UsableModel
	messages            []ChatMessage
	sysPrompt           string
	userPrompt          string
	images              []cursor.ImageAttachment
	toolConstraint      string
	prefixHistoryHash   string
	deltaUserText       string
	deltaImages         []cursor.ImageAttachment
	cursorTools         []cursor.McpToolDefinition
	maxOutputTokens     int
	trailingToolResults []cursor.ToolResult
}

type requestValidationError struct {
	err error
}

func (e *requestValidationError) Error() string { return e.err.Error() }
func (e *requestValidationError) Unwrap() error { return e.err }

func (s *Server) handleStreamingCompletion(
	w http.ResponseWriter,
	r *http.Request,
	completionID string,
	created int64,
	responseModel string,
	req *ChatCompletionRequest,
	opts turnRequestOptions,
) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		writeError(w, http.StatusInternalServerError, "server_error", "streaming unsupported by ResponseWriter")
		return
	}

	var (
		writeMu      sync.Mutex
		headersSent  bool
		roleSent     bool
		includeUsage = req.StreamOptions != nil && req.StreamOptions.IncludeUsage
	)

	ensureHeaders := func() {
		if headersSent {
			return
		}
		headersSent = true
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		w.Header().Set("Connection", "keep-alive")
		w.Header().Set("X-Accel-Buffering", "no")
		w.WriteHeader(http.StatusOK)
	}

	emitChunk := func(chunk ChatCompletionChunk) {
		writeMu.Lock()
		defer writeMu.Unlock()
		ensureHeaders()
		raw, err := json.Marshal(chunk)
		if err != nil {
			return
		}
		_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
		flusher.Flush()
	}

	sendRoleIfNeeded := func() {
		writeMu.Lock()
		if roleSent {
			writeMu.Unlock()
			return
		}
		roleSent = true
		ensureHeaders()
		chunk := ChatCompletionChunk{
			ID:      completionID,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   responseModel,
			Choices: []ChunkChoice{
				{
					Index: 0,
					Delta: ChunkDelta{Role: "assistant"},
				},
			},
		}
		if raw, err := json.Marshal(chunk); err == nil {
			_, _ = fmt.Fprintf(w, "data: %s\n\n", raw)
			flusher.Flush()
		}
		writeMu.Unlock()
	}

	cb := cursor.TurnCallbacks{
		OnTextDelta: func(text string) {
			sendRoleIfNeeded()
			emitChunk(ChatCompletionChunk{
				ID:      completionID,
				Object:  "chat.completion.chunk",
				Created: created,
				Model:   responseModel,
				Choices: []ChunkChoice{
					{
						Index: 0,
						Delta: ChunkDelta{Content: text},
					},
				},
			})
		},
		OnThinkingDelta: func(text string) {
			if !s.cfg.ExposeThinking {
				return
			}
			sendRoleIfNeeded()
			emitChunk(ChatCompletionChunk{
				ID:      completionID,
				Object:  "chat.completion.chunk",
				Created: created,
				Model:   responseModel,
				Choices: []ChunkChoice{
					{
						Index: 0,
						Delta: ChunkDelta{ReasoningContent: text},
					},
				},
			})
		},
	}

	result, err := s.executeTurn(r.Context(), opts, cb)
	if err != nil {
		writeMu.Lock()
		alreadyStarted := headersSent
		writeMu.Unlock()
		if !alreadyStarted {
			writeUpstreamError(w, err)
			return
		}
		// Stream already started: emit error payload in SSE and terminate.
		errPayload, _ := json.Marshal(ErrorEnvelope{
			Error: ErrorBody{
				Message: err.Error(),
				Type:    "upstream_error",
			},
		})
		writeMu.Lock()
		_, _ = fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", errPayload)
		flusher.Flush()
		writeMu.Unlock()
		return
	}

	sendRoleIfNeeded()

	if len(result.ToolCalls) > 0 {
		emitChunk(ChatCompletionChunk{
			ID:      completionID,
			Object:  "chat.completion.chunk",
			Created: created,
			Model:   responseModel,
			Choices: []ChunkChoice{
				{
					Index: 0,
					Delta: ChunkDelta{
						ToolCalls: ConvertToolCalls(result.ToolCalls, true),
					},
				},
			},
		})
	}

	finishReason := result.FinishReason
	finalChunk := ChatCompletionChunk{
		ID:      completionID,
		Object:  "chat.completion.chunk",
		Created: created,
		Model:   responseModel,
		Choices: []ChunkChoice{
			{
				Index:        0,
				Delta:        ChunkDelta{},
				FinishReason: &finishReason,
			},
		},
	}
	if includeUsage {
		finalChunk.Usage = convertUsage(result.Usage)
	}
	emitChunk(finalChunk)

	writeMu.Lock()
	_, _ = io.WriteString(w, "data: [DONE]\n\n")
	flusher.Flush()
	writeMu.Unlock()
}

func (s *Server) logf(format string, args ...any) {
	if s.cfg.Logger != nil {
		s.cfg.Logger(format, args...)
	}
}

func (s *Server) executeTurn(
	ctx context.Context,
	opts turnRequestOptions,
	cb cursor.TurnCallbacks,
) (*cursor.TurnResult, error) {
	start := time.Now()
	accountKey := opts.accountKey
	if accountKey == "" && s.cfg.AccountKeyFunc != nil {
		accountKey = s.cfg.AccountKeyFunc(ctx)
	}

	var (
		res   *cursor.TurnResult
		err   error
		route = "fresh"
	)
	if len(opts.trailingToolResults) > 0 {
		var matched bool
		if res, matched, err = s.cfg.Sessions.ContinueWithToolResults(ctx, cursor.ContinueInput{
			AccountKey:      accountKey,
			Model:           opts.model,
			SystemPrompt:    opts.sysPrompt,
			Tools:           opts.cursorTools,
			MaxOutputTokens: opts.maxOutputTokens,
			Results:         opts.trailingToolResults,
		}, cb); matched {
			route = "continue"
			if err == nil && res != nil && res.FinishReason == "stop" && res.Checkpoint != nil {
				s.cfg.Sessions.SaveCheckpoint(HashConversationHistory(opts.messages, res.Text), res.Checkpoint)
			}
			s.logTurnSummary(opts.model.ModelID, route, time.Since(start), res, err)
			return res, err
		}
	}

	var fullPromptFn func() (string, []cursor.ImageAttachment, error)
	if opts.userPrompt == "" && len(opts.images) == 0 {
		fullPromptFn = func() (string, []cursor.ImageAttachment, error) {
			_, up, imgs, buildErr := BuildPrompts(opts.messages, opts.cursorTools, opts.toolConstraint)
			if buildErr != nil {
				return "", nil, &requestValidationError{err: buildErr}
			}
			return up, imgs, nil
		}
	}

	res, err = s.cfg.Sessions.StartTurn(ctx, cursor.RunTurnInput{
		AccountKey:        accountKey,
		ClientSessionID:   opts.clientSessionID,
		Model:             opts.model,
		SystemPrompt:      opts.sysPrompt,
		UserText:          opts.userPrompt,
		Images:            opts.images,
		Tools:             opts.cursorTools,
		WorkspacePaths:    s.cfg.WorkspacePaths,
		MaxOutputTokens:   opts.maxOutputTokens,
		PrefixHistoryHash: opts.prefixHistoryHash,
		DeltaUserText:     opts.deltaUserText,
		DeltaImages:       opts.deltaImages,
		FullPromptFunc:    fullPromptFn,
	}, cb)
	if res != nil && res.ResumedFromCheckpoint {
		route = "checkpoint"
	}
	if err == nil && res != nil && res.FinishReason == "stop" && res.Checkpoint != nil {
		s.cfg.Sessions.SaveCheckpoint(HashConversationHistory(opts.messages, res.Text), res.Checkpoint)
	}
	s.logTurnSummary(opts.model.ModelID, route, time.Since(start), res, err)
	return res, err
}

func (s *Server) logTurnSummary(model, route string, dur time.Duration, res *cursor.TurnResult, err error) {
	if s.cfg.Logger == nil {
		return
	}
	if err != nil {
		s.logf("turn model=%s route=%s dur=%dms err=%v", model, route, dur.Milliseconds(), err)
		return
	}
	if res == nil {
		return
	}
	bridged := 0
	for _, tc := range res.ToolCalls {
		if tc.BridgedKind != "" {
			bridged++
		}
	}
	s.logf("turn model=%s route=%s finish=%s dur=%dms tools=%d bridged=%d in=%d out=%d cache=%d",
		model, route, res.FinishReason, dur.Milliseconds(), len(res.ToolCalls), bridged,
		res.Usage.InputTokens, res.Usage.OutputTokens, res.Usage.CacheReadTokens)
}

func resolveMaxOutputTokens(maxTokens, maxCompTokens *int) (int, error) {
	if maxCompTokens != nil {
		if *maxCompTokens <= 0 {
			return 0, fmt.Errorf("max_completion_tokens must be greater than 0")
		}
		return *maxCompTokens, nil
	}
	if maxTokens != nil {
		if *maxTokens <= 0 {
			return 0, fmt.Errorf("max_tokens must be greater than 0")
		}
		return *maxTokens, nil
	}
	return 0, nil
}

func writeUpstreamError(w http.ResponseWriter, err error) {
	status := http.StatusBadGateway
	errType := "upstream_error"
	errCode := ""

	var rve *requestValidationError
	var ce *cursor.ConnectError
	if errors.As(err, &rve) {
		status = http.StatusBadRequest
		errType = "invalid_request_error"
	} else if errors.Is(err, cursor.ErrAuthReLoginRequired) {
		status = http.StatusUnauthorized
		errType = "authentication_error"
		errCode = "cursor_relogin_required"
	} else if errors.As(err, &ce) {
		errCode = ce.Code
		switch ce.Code {
		case "unauthenticated":
			status = http.StatusUnauthorized
			errType = "authentication_error"
		case "permission_denied":
			status = http.StatusForbidden
			errType = "permission_error"
		case "invalid_argument":
			status = http.StatusBadRequest
			errType = "invalid_request_error"
		case "resource_exhausted":
			status = http.StatusTooManyRequests
			errType = "rate_limit_error"
		}
	} else if errors.Is(err, context.Canceled) {
		status = 499
	} else if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, cursor.ErrStreamStalled) {
		status = http.StatusGatewayTimeout
		errType = "upstream_timeout"
	}

	writeError(w, status, errType, err.Error(), errCode)
}

func writeError(w http.ResponseWriter, status int, errType, message string, code ...string) {
	c := ""
	if len(code) > 0 {
		c = code[0]
	}
	writeJSON(w, status, ErrorEnvelope{
		Error: ErrorBody{
			Message: message,
			Type:    errType,
			Code:    c,
		},
	})
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func randomHex(nBytes int) string {
	b := make([]byte, nBytes)
	_, _ = rand.Read(b)
	return hex.EncodeToString(b)
}
