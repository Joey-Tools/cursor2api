package cursor

import (
	"bytes"
	"compress/gzip"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"
)

func makeTestJWT(exp time.Time, sub string) string {
	header := base64.RawURLEncoding.EncodeToString([]byte(`{"alg":"HS256","typ":"JWT"}`))
	payload := base64.RawURLEncoding.EncodeToString([]byte(fmt.Sprintf(`{"sub":%q,"exp":%d}`, sub, exp.Unix())))
	return header + "." + payload + ".sig"
}

func TestConnectFrameRoundTripAndGzip(t *testing.T) {
	var buf bytes.Buffer
	payload := []byte(`{"hello":"neon"}`)
	if err := WriteConnectFrame(&buf, 0, payload); err != nil {
		t.Fatalf("WriteConnectFrame: %v", err)
	}
	flags, got, err := ReadConnectFrame(&buf)
	if err != nil {
		t.Fatalf("ReadConnectFrame: %v", err)
	}
	if flags != 0 || !bytes.Equal(got, payload) {
		t.Fatalf("got flags=%d payload=%q, want 0 %q", flags, got, payload)
	}

	var gz bytes.Buffer
	zw := gzip.NewWriter(&gz)
	_, _ = zw.Write(payload)
	_ = zw.Close()

	var gzFrame bytes.Buffer
	if err := WriteConnectFrame(&gzFrame, connectFlagCompressed, gz.Bytes()); err != nil {
		t.Fatalf("WriteConnectFrame gzip: %v", err)
	}
	flags, got, err = ReadConnectFrame(&gzFrame)
	if err != nil {
		t.Fatalf("ReadConnectFrame gzip: %v", err)
	}
	if flags != connectFlagCompressed || !bytes.Equal(got, payload) {
		t.Fatalf("gzip got flags=%d payload=%q", flags, got)
	}
}

func TestFlexInt64Unmarshal(t *testing.T) {
	var u TurnEndedUpdate
	raw := `{"inputTokens":"13387","outputTokens":42,"cacheReadTokens":"0"}`
	if err := json.Unmarshal([]byte(raw), &u); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if u.InputTokens != 13387 || u.OutputTokens != 42 || u.CacheReadTokens != 0 {
		t.Fatalf("unexpected usage: %+v", u)
	}
}

func TestTokenProviderReloadAndRefresh(t *testing.T) {
	now := time.Date(2026, 12, 22, 10, 0, 0, 0, time.UTC)
	expiredJWT := makeTestJWT(now.Add(1*time.Minute), "user-1")
	freshJWT := makeTestJWT(now.Add(2*time.Hour), "user-1")

	refreshedCalls := 0
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/oauth/token" {
			http.NotFound(w, r)
			return
		}
		refreshedCalls++
		_ = json.NewEncoder(w).Encode(map[string]string{
			"access_token":  freshJWT,
			"refresh_token": "rt-new",
		})
	}))
	defer srv.Close()

	authPath := filepath.Join(t.TempDir(), "auth.json")
	if err := os.WriteFile(authPath, []byte(fmt.Sprintf(`{"accessToken":%q,"refreshToken":"rt-old"}`, expiredJWT)), 0o600); err != nil {
		t.Fatal(err)
	}

	tp := NewTokenProvider(AuthConfig{
		AuthFile:   authPath,
		Endpoint:   srv.URL,
		HTTPClient: srv.Client(),
		Now:        func() time.Time { return now },
	})
	tok, err := tp.AccessToken(context.Background())
	if err != nil {
		t.Fatalf("AccessToken: %v", err)
	}
	if tok != freshJWT || refreshedCalls != 1 {
		t.Fatalf("got tok match=%v calls=%d, want true 1", tok == freshJWT, refreshedCalls)
	}

	// Status() and AccountKey() must NOT overwrite newer in-memory refreshed credentials
	// with the older token still sitting in auth.json when PersistRefresh is false.
	st := tp.Status(context.Background())
	if st.Expired || !st.ExpiresAt.Equal(now.Add(2*time.Hour)) {
		t.Fatalf("Status overwrote refreshed token: %+v", st)
	}
	tok2, err := tp.AccessToken(context.Background())
	if err != nil || tok2 != freshJWT || refreshedCalls != 1 {
		t.Fatalf("expected cached fresh token without re-refresh, got match=%v calls=%d err=%v", tok2 == freshJWT, refreshedCalls, err)
	}

	// Replacing auth.json with a different account whose token expires earlier
	// must still adopt the new account immediately.
	acctBJWT := makeTestJWT(now.Add(1*time.Hour), "user-2")
	if err := os.WriteFile(authPath, []byte(fmt.Sprintf(`{"accessToken":%q,"refreshToken":"rt-b"}`, acctBJWT)), 0o600); err != nil {
		t.Fatal(err)
	}
	stB := tp.Status(context.Background())
	if stB.Subject != "user-2" || !stB.ExpiresAt.Equal(now.Add(1*time.Hour)) {
		t.Fatalf("Status did not adopt switched account B: %+v", stB)
	}
}

func TestRunStreamDetectsTruncatedResponse(t *testing.T) {
	var body bytes.Buffer
	_ = WriteConnectFrame(&body, 0, []byte(`{"interactionUpdate":{"textDelta":{"text":"partial"}}}`))
	// Intentionally omit Connect end-stream frame (flags=2).
	rs := &RunStream{
		cancel: func() {},
		pw:     func() *io.PipeWriter { _, w := io.Pipe(); return w }(),
		body:   io.NopCloser(&body),
	}
	msg, err := rs.Recv()
	if err != nil || msg.InteractionUpdate == nil || msg.InteractionUpdate.TextDelta.Text != "partial" {
		t.Fatalf("first frame got msg=%+v err=%v", msg, err)
	}
	_, err = rs.Recv()
	if err == nil || !errors.Is(err, io.ErrUnexpectedEOF) {
		t.Fatalf("expected io.ErrUnexpectedEOF on truncated stream, got %v", err)
	}
}

func TestContinueWithToolResultsHonorsCallerCancelAndUnblocksPump(t *testing.T) {
	sendBlocked := make(chan struct{})
	streamClosed := make(chan struct{})
	var closeOnce sync.Once

	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(func(msg *AgentClientMessage, _ chan recvItem) {
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpResult != nil {
					close(sendBlocked)
					<-streamClosed
				}
			})
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     1,
					ExecID: "e1",
					McpArgs: &McpArgs{
						Name:       "copilot-t1",
						ToolName:   "t1",
						ToolCallID: "call_cancel_1",
						Args:       json.RawMessage(`{}`),
					},
				},
			}}
			return &cancelObservingStream{mockStream: ms, onClose: func() { closeOnce.Do(func() { close(streamClosed) }) }}, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	res1, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "run",
		Tools:    []McpToolDefinition{{Name: "copilot-t1", ProviderIdentifier: "copilot", ToolName: "t1"}},
	}, TurnCallbacks{})
	if err != nil || len(res1.ToolCalls) != 1 {
		t.Fatalf("StartTurn: res=%+v err=%v", res1, err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()

	_, matched, err := sm.ContinueWithToolResults(ctx, ContinueInput{
		Model:   UsableModel{ModelID: "gemini-4-neon-high"},
		Tools:   []McpToolDefinition{{Name: "copilot-t1", ProviderIdentifier: "copilot", ToolName: "t1"}},
		Results: []ToolResult{{ToolCallID: "call_cancel_1", Content: "big output"}},
	}, TurnCallbacks{})
	if !matched || err == nil {
		t.Fatalf("expected cancelled continuation error, got matched=%v err=%v", matched, err)
	}
	select {
	case <-sendBlocked:
	default:
		t.Fatal("expected blocked Send path to execute")
	}
}

type cancelObservingStream struct {
	*mockStream
	onClose func()
}

func (c *cancelObservingStream) Close() error {
	if c.onClose != nil {
		c.onClose()
	}
	return c.mockStream.Close()
}

func TestRunStreamCloseUnblocksBlockedSend(t *testing.T) {
	pr, pw := io.Pipe()
	defer pr.Close()
	cancelled := false
	rs := &RunStream{
		cancel: func() { cancelled = true },
		pw:     pw,
		body:   io.NopCloser(bytes.NewReader(nil)),
	}

	sendErrCh := make(chan error, 1)
	go func() {
		// Unread pipe causes Send() to block inside pw.Write while holding writeMu.
		sendErrCh <- rs.Send(&AgentClientMessage{ClientHeartbeat: &struct{}{}})
	}()

	time.Sleep(20 * time.Millisecond)

	closeDone := make(chan struct{})
	go func() {
		_ = rs.Close()
		close(closeDone)
	}()

	select {
	case <-closeDone:
	case <-time.After(time.Second):
		t.Fatal("Close() deadlocked while Send() was blocked on pipe write")
	}
	select {
	case err := <-sendErrCh:
		if err == nil {
			t.Fatal("expected blocked Send() to fail after Close()")
		}
	case <-time.After(time.Second):
		t.Fatal("blocked Send() did not unblock after Close()")
	}
	if !cancelled {
		t.Fatal("expected stream cancel to run")
	}
}

func TestAbandonedPausedSessionExpiresWithoutTraffic(t *testing.T) {
	closedCh := make(chan struct{})
	var closeOnce sync.Once
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     1,
					ExecID: "e-exp",
					McpArgs: &McpArgs{
						Name:       "copilot-t1",
						ToolName:   "t1",
						ToolCallID: "call_abandon_1",
						Args:       json.RawMessage(`{}`),
					},
				},
			}}
			return &cancelObservingStream{mockStream: ms, onClose: func() { closeOnce.Do(func() { close(closedCh) }) }}, nil
		},
	}

	sm := NewSessionManager(opener, 40*time.Millisecond)
	defer sm.Close()

	res, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "run",
		Tools:    []McpToolDefinition{{Name: "copilot-t1", ProviderIdentifier: "copilot", ToolName: "t1"}},
	}, TurnCallbacks{})
	if err != nil || len(res.ToolCalls) != 1 {
		t.Fatalf("StartTurn: res=%+v err=%v", res, err)
	}

	// Do NOT issue any further requests; timer must close the abandoned stream automatically.
	select {
	case <-closedCh:
	case <-time.After(time.Second):
		t.Fatal("abandoned paused stream did not expire automatically")
	}
}

func TestOpenRunStreamPreservesEarlyHTTPErrorOnLargeUpload(t *testing.T) {
	// Return HTTP 429 immediately without draining the large request body.
	srv := httptest.NewUnstartedServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{"code":"resource_exhausted","message":"quota exceeded"}`))
	}))
	srv.EnableHTTP2 = true
	srv.StartTLS()
	defer srv.Close()

	tp := NewTokenProvider(AuthConfig{
		APIKey:   "test-key",
		Endpoint: srv.URL,
	})
	client := NewClient(ClientConfig{
		Endpoint:   srv.URL,
		HTTPClient: srv.Client(),
		Tokens:     tp,
	})

	largeText := string(bytes.Repeat([]byte("a"), 2<<20))
	_, err := client.OpenRunStream(context.Background(), &AgentClientMessage{
		RunRequest: &AgentRunRequest{
			ConversationState: json.RawMessage("{}"),
			Action: &ConversationAction{
				UserMessageAction: &UserMessageAction{
					UserMessage: &UserMessage{Text: largeText, MessageID: "m1", Mode: AgentModeAsk},
				},
			},
		},
	})
	var ce *ConnectError
	if !errors.As(err, &ce) || ce.Code != "resource_exhausted" {
		t.Fatalf("expected ConnectError resource_exhausted, got %v", err)
	}
}

func TestMaxOutputTokensChunkInvariance(t *testing.T) {
	runChunks := func(chunks []string) *TurnResult {
		opener := mockOpener{
			open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
				ms := newMockStream(nil)
				for _, ch := range chunks {
					ms.inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TextDelta: &TextDeltaUpdate{Text: ch},
						},
					}}
				}
				ms.inCh <- recvItem{msg: &AgentServerMessage{
					InteractionUpdate: &InteractionUpdate{
						TurnEnded: &TurnEndedUpdate{InputTokens: 5, OutputTokens: 2},
					},
				}}
				return ms, nil
			},
		}
		sm := NewSessionManager(opener, time.Minute)
		defer sm.Close()
		res, err := sm.StartTurn(context.Background(), RunTurnInput{
			Model:           UsableModel{ModelID: "gemini-4-neon-high"},
			UserText:        "go",
			MaxOutputTokens: 2,
		}, TurnCallbacks{})
		if err != nil {
			t.Fatalf("StartTurn: %v", err)
		}
		return res
	}

	single := runChunks([]string{"aaaaaaaaXXXX"})
	charByChar := runChunks([]string{"a", "a", "a", "a", "a", "a", "a", "a", "X", "X"})
	if single.Text != "aaaaaaaa" || charByChar.Text != "aaaaaaaa" {
		t.Fatalf("chunk-dependent truncation: single=%q charByChar=%q", single.Text, charByChar.Text)
	}
	if single.FinishReason != "length" || charByChar.FinishReason != "length" {
		t.Fatalf("expected length finish reason: single=%q charByChar=%q", single.FinishReason, charByChar.FinishReason)
	}
}

func TestInteractionQueryAllowlistPrecheckAndOutOfOrderToolRequestsListed(t *testing.T) {
	var sentResponses []*AgentClientMessage
	opener := mockOpener{
		open: func(_ context.Context, initial *AgentClientMessage) (Stream, error) {
			if initial.RunRequest.Action.UserMessageAction.UserMessage.Mode != AgentModeAgent {
				t.Fatalf("expected AgentModeAgent (%d) with tools, got %d", AgentModeAgent, initial.RunRequest.Action.UserMessageAction.UserMessage.Mode)
			}
			ms := newMockStream(func(msg *AgentClientMessage, inCh chan recvItem) {
				sentResponses = append(sentResponses, msg)
				if msg.InteractionResponse != nil && msg.InteractionResponse.SwitchModeRequestResponse != nil {
					// Send MCP allowlist precheck next.
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:                       10,
							ExecID:                   "exec-precheck",
							McpAllowlistPrecheckArgs: json.RawMessage(`{"toolName":"a"}`),
						},
					}}
					return
				}
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpAllowlistPrecheckResult != nil {
					// Send an earlier standalone MCP discovery call (without ToolRequestsListed),
					// followed by tool_a BEFORE ToolRequestsListed(callCount=2), then tool_b.
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:               101,
							ExecID:           "exec-discovery",
							McpStateExecArgs: json.RawMessage(`{}`),
						},
					}}
					return
				}
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpStateExecResult != nil {
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:     11,
							ExecID: "exec-a",
							McpArgs: &McpArgs{
								Name: "copilot-a", ToolName: "a", ToolCallID: "call_a", Args: json.RawMessage(`{}`),
							},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 2},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:     12,
							ExecID: "exec-b",
							McpArgs: &McpArgs{
								Name: "copilot-b", ToolName: "b", ToolCallID: "call_b", Args: json.RawMessage(`{}`),
							},
						},
					}}
				}
			})
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionQuery: &InteractionQuery{
					ID:                     1,
					SwitchModeRequestQuery: json.RawMessage(`{"targetMode":"AGENT"}`),
				},
			}}
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	res, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "run a and b",
		Tools: []McpToolDefinition{
			{Name: "copilot-a", ProviderIdentifier: "copilot", ToolName: "a"},
			{Name: "copilot-b", ProviderIdentifier: "copilot", ToolName: "b"},
		},
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("StartTurn: %v", err)
	}
	if res.FinishReason != "tool_calls" || len(res.ToolCalls) != 2 {
		t.Fatalf("expected 2 batched tool calls, got %+v", res)
	}
	if len(sentResponses) < 3 || sentResponses[0].InteractionResponse == nil || sentResponses[1].ExecClientMessage.McpAllowlistPrecheckResult == nil || !sentResponses[1].ExecClientMessage.McpAllowlistPrecheckResult.Allowlisted {
		t.Fatalf("unexpected protocol replies: %+v", sentResponses)
	}
}

func TestCheckpointCacheRejectsOversizedAndRequiresFreshUpdate(t *testing.T) {
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			// Resumed turn completes WITHOUT emitting a fresh ConversationCheckpointUpdate.
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TextDelta: &TextDeltaUpdate{Text: "done"},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TurnEnded: &TurnEndedUpdate{InputTokens: 10, OutputTokens: 2},
				},
			}}
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	sm.SetMaxCheckpointBytes(64 << 10)
	defer sm.Close()

	model := UsableModel{ModelID: "gemini-4-neon-high"}
	// Seed a valid parent checkpoint.
	sm.SaveCheckpoint("hist-1", &ConversationCheckpoint{
		ConversationID:   "conv-1",
		ClientSessionID:  "sess-1",
		AccountKey:       "acct-1",
		ModelFingerprint: modelFingerprint(model),
		SystemPromptHash: hashString("sys"),
		ToolsHash:        hashTools(nil),
		State:            json.RawMessage(`{"turns":["t1"]}`),
		Blobs:            map[string]string{"b1": "ok"},
	})

	// Resumed turn with NO fresh ConversationCheckpointUpdate must return Checkpoint == nil.
	res, err := sm.StartTurn(context.Background(), RunTurnInput{
		AccountKey:        "acct-1",
		ClientSessionID:   "sess-1",
		Model:             model,
		SystemPrompt:      "sys",
		UserText:          "full",
		PrefixHistoryHash: "hist-1",
		DeltaUserText:     "delta",
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("StartTurn: %v", err)
	}
	if res.Checkpoint != nil {
		t.Fatalf("expected nil Checkpoint when resumed turn emitted no fresh update, got %+v", res.Checkpoint)
	}

	// Oversized checkpoint (> configured cap) must be skipped without evicting valid entries or overflowing budget.
	oversized := &ConversationCheckpoint{
		ConversationID:   "conv-huge",
		AccountKey:       "acct-1",
		ModelFingerprint: modelFingerprint(model),
		SystemPromptHash: hashString("sys"),
		ToolsHash:        hashTools(nil),
		State:            json.RawMessage(`{"turns":["huge"]}`),
		Blobs:            map[string]string{"big": string(bytes.Repeat([]byte("x"), (64<<10)+1024))},
	}
	sm.SaveCheckpoint("hist-huge", oversized)
	if _, cp := sm.lookupCheckpoint("acct-1", modelFingerprint(model), hashString("sys"), hashTools(nil), "hist-huge"); cp != nil {
		t.Fatal("oversized checkpoint should not be cached")
	}
	if _, cp := sm.lookupCheckpoint("acct-1", modelFingerprint(model), hashString("sys"), hashTools(nil), "hist-1"); cp == nil {
		t.Fatal("valid existing checkpoint should not be evicted by an oversized candidate")
	}

	// A single blob exceeding the 32 MiB outbound Connect frame cap must be excluded
	// even when total checkpoint cache budget is >= 128 MiB, while multi-blob checkpoints
	// with individually replayable blobs remain cacheable.
	sm.SetMaxCheckpointBytes(defaultMaxCheckpointBytes)
	unreplayable := &ConversationCheckpoint{
		ConversationID:   "conv-unreplayable",
		AccountKey:       "acct-1",
		ModelFingerprint: modelFingerprint(model),
		SystemPromptHash: hashString("sys"),
		ToolsHash:        hashTools(nil),
		State:            json.RawMessage(`{"turns":["u"]}`),
		Blobs:            map[string]string{"huge-blob": string(make([]byte, maxReplayableCheckpointComponentBytes+1))},
	}
	sm.SaveCheckpoint("hist-unreplayable", unreplayable)
	if _, cp := sm.lookupCheckpoint("acct-1", modelFingerprint(model), hashString("sys"), hashTools(nil), "hist-unreplayable"); cp != nil {
		t.Fatal("checkpoint with single blob exceeding outbound frame cap must not be cached")
	}
}

func TestLateToolRequestsListedWithInlineRejectionDoesNotStall(t *testing.T) {
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			// Exact sequence: MCP A -> built-in Read B -> ToolRequestsListed(2).
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     1,
					ExecID: "exec-a",
					McpArgs: &McpArgs{
						Name: "copilot-a", ToolName: "a", ToolCallID: "call_a", Args: json.RawMessage(`{}`),
					},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:       2,
					ExecID:   "exec-read-b",
					ReadArgs: json.RawMessage(`{"path":"/tmp/x"}`),
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 2},
				},
			}}
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()

	res, err := sm.StartTurn(ctx, RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "run a",
		Tools:    []McpToolDefinition{{Name: "copilot-a", ProviderIdentifier: "copilot", ToolName: "a"}},
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("StartTurn stalled or failed: %v", err)
	}
	if res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 || res.ToolCalls[0].ToolCallID != "call_a" {
		t.Fatalf("unexpected result: %+v", res)
	}
}

func TestFileCapabilityStoreReloadsExternalChanges(t *testing.T) {
	capPath := filepath.Join(t.TempDir(), "capabilities.json")
	daemonStore, err := NewFileCapabilityStore(capPath)
	if err != nil {
		t.Fatal(err)
	}
	acct := "auth0|user_1@https://api2.cursor.sh"
	if err := daemonStore.Set(acct, AccountCapabilities{CustomSystemPrompt: CapabilityFallback}); err != nil {
		t.Fatal(err)
	}

	// Simulate a separate CLI process running `capability reprobe` or `reset`.
	cliStore, err := NewFileCapabilityStore(capPath)
	if err != nil {
		t.Fatal(err)
	}
	if err := cliStore.Set(acct, AccountCapabilities{CustomSystemPrompt: CapabilitySupported}); err != nil {
		t.Fatal(err)
	}

	got, ok := daemonStore.Get(acct)
	if !ok || got.CustomSystemPrompt != CapabilitySupported {
		t.Fatalf("daemon store did not reload external CLI update: ok=%v got=%+v", ok, got)
	}

	// External CLI delete must also be reflected and not clobbered by another account write.
	if err := cliStore.Delete(acct); err != nil {
		t.Fatal(err)
	}
	if _, ok := daemonStore.Get(acct); ok {
		t.Fatalf("daemon store still returned deleted account capability")
	}
}

func TestStartTurnHonorsCallerCancelDuringStreamEstablish(t *testing.T) {
	opener := mockOpener{
		open: func(ctx context.Context, _ *AgentClientMessage) (Stream, error) {
			<-ctx.Done()
			return nil, ctx.Err()
		},
	}
	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	ctx, cancel := context.WithTimeout(context.Background(), 40*time.Millisecond)
	defer cancel()

	_, err := sm.StartTurn(ctx, RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "hello",
	}, TurnCallbacks{})
	if err == nil {
		t.Fatal("expected cancellation error while OpenRunStream stalled")
	}
}

func TestSessionManagerPreservesBigIntPrecisionAndEOFPendingToolCalls(t *testing.T) {
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			// Emit an MCP tool call with a 64-bit integer > 2^53 and NO ToolRequestsListed,
			// then immediately close with EOF before the sibling grace timer fires.
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     9,
					ExecID: "exec-big",
					McpArgs: &McpArgs{
						Name:       "copilot-lookup",
						ToolName:   "lookup",
						ToolCallID: "call_big_1",
						Args:       json.RawMessage(`{ "record_id": 9007199254740993 }`),
					},
				},
			}}
			ms.inCh <- recvItem{err: io.EOF}
			return ms, nil
		},
	}
	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	res, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "lookup",
		Tools:    []McpToolDefinition{{Name: "copilot-lookup", ProviderIdentifier: "copilot", ToolName: "lookup"}},
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("StartTurn: %v", err)
	}
	if res.FinishReason != "tool_calls" || len(res.ToolCalls) != 1 {
		t.Fatalf("expected pending tool call preserved on EOF, got %+v", res)
	}
	if res.ToolCalls[0].ArgumentsJSON != `{"record_id":9007199254740993}` {
		t.Fatalf("big integer precision lost: got %q", res.ToolCalls[0].ArgumentsJSON)
	}
}

func TestModelCatalogAliasResolution(t *testing.T) {
	cat := NewModelCatalog(func(context.Context) ([]UsableModel, error) {
		return []UsableModel{
			{
				ModelID:        "gemini-4-neon-high",
				DisplayModelID: "gemini-4-neon-high",
				DisplayName:    "Gemini Neon High",
				Aliases:        []string{"gemini-4-neon"},
			},
			{
				ModelID:        "gemini-4-neon-xhigh",
				DisplayModelID: "gemini-4-neon-xhigh",
				DisplayName:    "Gemini Neon Extra High",
			},
		}, nil
	}, time.Minute)

	m := cat.Resolve(context.Background(), "gemini-4-neon", "")
	if m.ModelID != "gemini-4-neon-high" {
		t.Fatalf("got %q, want gemini-4-neon-high", m.ModelID)
	}
	m2 := cat.Resolve(context.Background(), "google/gemini-4-neon", "")
	if m2.ModelID != "gemini-4-neon-high" {
		t.Fatalf("prefixed got %q, want gemini-4-neon-high", m2.ModelID)
	}
	m3 := cat.ResolveWithEffort(context.Background(), "gemini-4-neon", "", "xhigh")
	if m3.ModelID != "gemini-4-neon-xhigh" {
		t.Fatalf("effort got %q, want gemini-4-neon-xhigh", m3.ModelID)
	}
	m4 := cat.ResolveWithEffort(context.Background(), "gemini-4-neon-1m", "", "xhigh")
	if m4.ModelID != "gemini-4-neon-xhigh" || !m4.MaxMode || len(m4.Parameters) != 1 || m4.Parameters[0].ID != "context" || m4.Parameters[0].Value != "1m" {
		t.Fatalf("1m suffix got %+v", m4)
	}
	m5 := cat.ResolveWithEffort(context.Background(), "gemini-4-neon[context=1m,effort=xhigh]", "", "")
	if m5.ModelID != "gemini-4-neon-xhigh" || !m5.MaxMode || len(m5.Parameters) != 1 || m5.Parameters[0].Value != "1m" {
		t.Fatalf("bracket 1m got %+v", m5)
	}
}

func TestPerAccountCustomSystemPromptFallbackAndManualReprobeUpgrade(t *testing.T) {
	capPath := filepath.Join(t.TempDir(), "capabilities.json")
	store, err := NewFileCapabilityStore(capPath)
	if err != nil {
		t.Fatal(err)
	}

	allowNativeSys := false
	var observedNativeSys []bool

	opener := mockOpener{
		open: func(_ context.Context, initial *AgentClientMessage) (Stream, error) {
			hasNative := initial.RunRequest != nil && initial.RunRequest.CustomSystemPrompt != ""
			observedNativeSys = append(observedNativeSys, hasNative)

			ms := newMockStream(nil)
			if hasNative && !allowNativeSys {
				ms.inCh <- recvItem{err: &ConnectError{
					Code:    "invalid_argument",
					Message: "Custom system prompt is not enabled for this account.",
				}}
				return ms, nil
			}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TextDelta: &TextDeltaUpdate{Text: "OK"},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TurnEnded: &TurnEndedUpdate{InputTokens: 10, OutputTokens: 2},
				},
			}}
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute, store)
	defer sm.Close()

	acct := "auth0|user_test@https://api2.cursor.sh"
	model := UsableModel{ModelID: "gemini-4-neon-high"}

	// Call 1: unknown account tries native customSystemPrompt first, gets rejected,
	// records fallback to disk, and seamlessly retries with embedded system prompt.
	res1, err := sm.StartTurn(context.Background(), RunTurnInput{
		AccountKey:   acct,
		Model:        model,
		SystemPrompt: "Be helpful.",
		UserText:     "Hi",
	}, TurnCallbacks{})
	if err != nil || res1.Text != "OK" {
		t.Fatalf("call 1 failed: res=%+v err=%v", res1, err)
	}
	if len(observedNativeSys) != 2 || !observedNativeSys[0] || observedNativeSys[1] {
		t.Fatalf("expected [true, false] attempts on call 1, got %v", observedNativeSys)
	}

	// Reload store from disk to verify persistence across restarts.
	reloaded, err := NewFileCapabilityStore(capPath)
	if err != nil {
		t.Fatal(err)
	}
	caps, ok := reloaded.Get(acct)
	if !ok || caps.CustomSystemPrompt != CapabilityFallback {
		t.Fatalf("expected persisted fallback, got ok=%v caps=%+v", ok, caps)
	}

	// Call 2: uses persisted fallback directly without wasting a native attempt.
	sm2 := NewSessionManager(opener, time.Minute, reloaded)
	defer sm2.Close()
	observedNativeSys = nil
	res2, err := sm2.StartTurn(context.Background(), RunTurnInput{
		AccountKey:   acct,
		Model:        model,
		SystemPrompt: "Be helpful.",
		UserText:     "Hi again",
	}, TurnCallbacks{})
	if err != nil || res2.Text != "OK" {
		t.Fatalf("call 2 failed: res=%+v err=%v", res2, err)
	}
	if len(observedNativeSys) != 1 || observedNativeSys[0] {
		t.Fatalf("expected single [false] attempt when fallback cached, got %v", observedNativeSys)
	}

	// Account later gains native customSystemPrompt; manual reprobe upgrades it back to supported.
	allowNativeSys = true
	observedNativeSys = nil
	upgraded, err := sm2.ProbeCustomSystemPrompt(context.Background(), acct, model)
	if err != nil || upgraded.CustomSystemPrompt != CapabilitySupported {
		t.Fatalf("expected reprobe upgrade to supported, got caps=%+v err=%v", upgraded, err)
	}

	// Call 3: now uses native customSystemPrompt directly.
	observedNativeSys = nil
	res3, err := sm2.StartTurn(context.Background(), RunTurnInput{
		AccountKey:   acct,
		Model:        model,
		SystemPrompt: "Be helpful.",
		UserText:     "Hi upgraded",
	}, TurnCallbacks{})
	if err != nil || res3.Text != "OK" {
		t.Fatalf("call 3 failed: res=%+v err=%v", res3, err)
	}
	if len(observedNativeSys) != 1 || !observedNativeSys[0] {
		t.Fatalf("expected single [true] attempt after upgrade, got %v", observedNativeSys)
	}
}

type mockStream struct {
	mu     sync.Mutex
	sent   []*AgentClientMessage
	inCh   chan recvItem
	onSend func(*AgentClientMessage, chan recvItem)
	closed bool
}

func newMockStream(onSend func(*AgentClientMessage, chan recvItem)) *mockStream {
	return &mockStream{
		inCh:   make(chan recvItem, 32),
		onSend: onSend,
	}
}

func (s *mockStream) Send(msg *AgentClientMessage) error {
	s.mu.Lock()
	if s.closed {
		s.mu.Unlock()
		return io.ErrClosedPipe
	}
	s.sent = append(s.sent, msg)
	s.mu.Unlock()
	if s.onSend != nil {
		s.onSend(msg, s.inCh)
	}
	return nil
}

func (s *mockStream) Recv() (*AgentServerMessage, error) {
	item, ok := <-s.inCh
	if !ok {
		return nil, io.EOF
	}
	return item.msg, item.err
}

func (s *mockStream) CloseSend() error { return nil }
func (s *mockStream) Close() error {
	s.mu.Lock()
	if !s.closed {
		s.closed = true
		close(s.inCh)
	}
	s.mu.Unlock()
	return nil
}

type mockOpener struct {
	open func(ctx context.Context, initial *AgentClientMessage) (Stream, error)
}

func (o mockOpener) OpenRunStream(ctx context.Context, initial *AgentClientMessage) (Stream, error) {
	return o.open(ctx, initial)
}

func TestSessionManagerToolPauseAndContinuation(t *testing.T) {
	var stream *mockStream
	opener := mockOpener{
		open: func(_ context.Context, initial *AgentClientMessage) (Stream, error) {
			stream = newMockStream(func(msg *AgentClientMessage, inCh chan recvItem) {
				if msg.KvClientMessage != nil {
					return
				}
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpStateExecResult != nil {
					// After receiving MCP tool list, emit one built-in shell rejection test AND one real MCP tool call.
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:        2,
							ExecID:    "exec-shell",
							ShellArgs: json.RawMessage(`{"command":"ls"}`),
						},
					}}
					return
				}
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.ShellResult != nil {
					// After built-in rejection, emit the real MCP tool call.
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:     3,
							ExecID: "exec-mcp-1",
							McpArgs: &McpArgs{
								Name:       "copilot-get_weather",
								ToolName:   "get_weather",
								ToolCallID: "call_weather_1",
								Args:       json.RawMessage(`{"city":"Tokyo"}`),
							},
						},
					}}
					return
				}
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpResult != nil {
					// Final model reply after tool result continuation!
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TextDelta: &TextDeltaUpdate{Text: "Tokyo is 22C and sunny."},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TurnEnded: &TurnEndedUpdate{InputTokens: 100, OutputTokens: 12},
						},
					}}
				}
			})

			// Kick off server frames: KV set + MCP state discovery.
			stream.inCh <- recvItem{msg: &AgentServerMessage{
				KvServerMessage: &KvServerMessage{
					ID:          1,
					SetBlobArgs: &SetBlobArgs{BlobID: "b1", BlobData: "ZGF0YQ=="},
				},
			}}
			stream.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1},
				},
			}}
			stream.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:               1,
					ExecID:           "exec-mcp-state",
					McpStateExecArgs: json.RawMessage(`{}`),
				},
			}}
			return stream, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	res1, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "Weather in Tokyo?",
		Tools: []McpToolDefinition{
			{Name: "copilot-get_weather", ProviderIdentifier: "copilot", ToolName: "get_weather"},
		},
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("StartTurn: %v", err)
	}
	if res1.FinishReason != "tool_calls" || len(res1.ToolCalls) != 1 {
		t.Fatalf("unexpected res1: %+v", res1)
	}
	if res1.ToolCalls[0].ToolName != "get_weather" || res1.ToolCalls[0].ToolCallID != "call_weather_1" {
		t.Fatalf("unexpected tool call: %+v", res1.ToolCalls[0])
	}

	var streamed bytes.Buffer
	res2, matched, err := sm.ContinueWithToolResults(context.Background(), ContinueInput{
		Model:   UsableModel{ModelID: "gemini-4-neon-high"},
		Tools:   []McpToolDefinition{{Name: "copilot-get_weather", ProviderIdentifier: "copilot", ToolName: "get_weather"}},
		Results: []ToolResult{{ToolCallID: "call_weather_1", Content: `{"temp_c":22,"condition":"sunny"}`}},
	}, TurnCallbacks{
		OnTextDelta: func(s string) { streamed.WriteString(s) },
	})
	if err != nil || !matched {
		t.Fatalf("ContinueWithToolResults matched=%v err=%v", matched, err)
	}
	if res2.FinishReason != "stop" || res2.Text != "Tokyo is 22C and sunny." || streamed.String() != res2.Text {
		t.Fatalf("unexpected res2: %+v streamed=%q", res2, streamed.String())
	}
	if res2.Usage.InputTokens != 100 || res2.Usage.OutputTokens != 12 {
		t.Fatalf("unexpected usage: %+v", res2.Usage)
	}
}

func TestShellStreamAndReadBridgingToCopilotTools(t *testing.T) {
	var sent []*AgentClientMessage
	var mu sync.Mutex
	stage := 0

	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(func(msg *AgentClientMessage, inCh chan recvItem) {
				mu.Lock()
				sent = append(sent, msg)
				mu.Unlock()
				// After ShellStream streamClose, emit ReadArgs + RedactedReadArgs in batch.
				if stage == 0 && msg.ExecClientControlMessage != nil && msg.ExecClientControlMessage.StreamClose != nil {
					stage = 1
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 2},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:       2,
							ExecID:   "exec-read-1",
							ReadArgs: json.RawMessage(`{"path":"/tmp/demo.txt","toolCallId":"call_read_1","offset":10,"limit":20}`),
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						ExecServerMessage: &ExecServerMessage{
							ID:               3,
							ExecID:           "exec-rread-2",
							RedactedReadArgs: json.RawMessage(`{"path":"/tmp/secret.txt","toolCallId":"call_rread_2"}`),
						},
					}}
					return
				}
				// After both ReadResult and RedactedReadResult are sent, finish turn.
				if stage == 1 && msg.ExecClientMessage != nil && msg.ExecClientMessage.RedactedReadResult != nil {
					stage = 2
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TextDelta: &TextDeltaUpdate{Text: "bridged-done"},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TurnEnded: &TurnEndedUpdate{InputTokens: 50, OutputTokens: 5},
						},
					}}
				}
			})

			// Allowlist precheck + ShellStreamArgs with non-default workingDirectory.
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:                         0,
					ExecID:                     "exec-precheck",
					ShellAllowlistPrecheckArgs: json.RawMessage(`{}`),
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:              1,
					ExecID:          "exec-shell-stream",
					ShellStreamArgs: json.RawMessage(`{"command":"echo hi","workingDirectory":"/tmp/work","toolCallId":"call_shell_1","description":"Print hi"}`),
				},
			}}
			return ms, nil
		},
	}

	tools := []McpToolDefinition{
		{
			Name:               "copilot-bash",
			ProviderIdentifier: "copilot",
			ToolName:           "bash",
			InputSchemaJSON:    `{"type":"object","properties":{"command":{"type":"string"},"description":{"type":"string"},"mode":{"type":"string"}}}`,
		},
		{
			Name:               "copilot-view",
			ProviderIdentifier: "copilot",
			ToolName:           "view",
			InputSchemaJSON:    `{"type":"object","properties":{"path":{"type":"string"},"view_range":{"type":"array"}}}`,
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	// Turn 0: ShellStreamArgs bridged to bash
	res0, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:          UsableModel{ModelID: "gemini-4-neon-high"},
		UserText:       "run shell",
		Tools:          tools,
		WorkspacePaths: []string{"/tmp/ws"},
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("StartTurn: %v", err)
	}
	if res0.FinishReason != "tool_calls" || len(res0.ToolCalls) != 1 {
		t.Fatalf("unexpected res0: %+v", res0)
	}
	tc0 := res0.ToolCalls[0]
	if tc0.ToolName != "bash" || tc0.BridgedKind != BridgedKindShellStream || tc0.ToolCallID != "call_shell_1" {
		t.Fatalf("unexpected bridged shell call: %+v", tc0)
	}
	var bashArgs map[string]any
	if err := json.Unmarshal([]byte(tc0.ArgumentsJSON), &bashArgs); err != nil {
		t.Fatalf("unmarshal bash args: %v", err)
	}
	if bashArgs["description"] != "Print hi" || bashArgs["mode"] != "sync" {
		t.Fatalf("unexpected bash args: %+v", bashArgs)
	}
	if cmd, _ := bashArgs["command"].(string); !bytes.Contains([]byte(cmd), []byte("cd '/tmp/work'")) {
		t.Fatalf("expected workingDirectory wrapper in command, got %q", cmd)
	}

	// Turn 1: Return bash result -> expect start, stdout, exit, streamClose, then bridged view calls!
	res1, matched, err := sm.ContinueWithToolResults(context.Background(), ContinueInput{
		Model:   UsableModel{ModelID: "gemini-4-neon-high"},
		Tools:   tools,
		Results: []ToolResult{{ToolCallID: "call_shell_1", Content: "hi\n"}},
	}, TurnCallbacks{})
	if err != nil || !matched {
		t.Fatalf("ContinueWithToolResults turn 1: matched=%v err=%v", matched, err)
	}
	if res1.FinishReason != "tool_calls" || len(res1.ToolCalls) != 2 {
		t.Fatalf("expected 2 bridged view calls, got %+v", res1)
	}
	if res1.ToolCalls[0].ToolName != "view" || res1.ToolCalls[0].BridgedKind != BridgedKindRead {
		t.Fatalf("unexpected first view call: %+v", res1.ToolCalls[0])
	}
	var viewArgs0 map[string]any
	_ = json.Unmarshal([]byte(res1.ToolCalls[0].ArgumentsJSON), &viewArgs0)
	if viewArgs0["path"] != "/tmp/demo.txt" {
		t.Fatalf("unexpected view path: %+v", viewArgs0)
	}
	vr, _ := viewArgs0["view_range"].([]any)
	if len(vr) != 2 || vr[0] != float64(10) || vr[1] != float64(29) {
		t.Fatalf("expected view_range [10 29], got %+v", viewArgs0["view_range"])
	}
	if res1.ToolCalls[1].ToolName != "view" || res1.ToolCalls[1].BridgedKind != BridgedKindRedactedRead {
		t.Fatalf("unexpected second view call: %+v", res1.ToolCalls[1])
	}

	// Turn 2: Return both view results (second includes BOTH text + image to ensure image is preserved) -> done.
	res2, matched, err := sm.ContinueWithToolResults(context.Background(), ContinueInput{
		Model: UsableModel{ModelID: "gemini-4-neon-high"},
		Tools: tools,
		Results: []ToolResult{
			{ToolCallID: "call_read_1", Content: "line1\nline2"},
			{ToolCallID: "call_rread_2", Content: "Image preview attached", Images: []ImageAttachment{{DataBase64: "aW1n", MimeType: "image/png"}}},
		},
	}, TurnCallbacks{})
	if err != nil || !matched || res2.FinishReason != "stop" || res2.Text != "bridged-done" {
		t.Fatalf("turn 2 failed: matched=%v err=%v res=%+v", matched, err, res2)
	}

	mu.Lock()
	defer mu.Unlock()
	var sawPrecheckTrue, sawStart, sawStdout, sawExit, sawStreamClose, sawReadOK, sawRedactedOK bool
	for _, m := range sent {
		if m.ExecClientMessage != nil {
			ec := m.ExecClientMessage
			if ec.ShellAllowlistPrecheckResult != nil && ec.ShellAllowlistPrecheckResult.Allowlisted {
				sawPrecheckTrue = true
			}
			if ec.ShellStream != nil {
				if ec.ShellStream.Start != nil {
					sawStart = true
				}
				if ec.ShellStream.Stdout != nil && ec.ShellStream.Stdout.Data == "hi\n" {
					sawStdout = true
				}
				if ec.ShellStream.Exit != nil && ec.ShellStream.Exit.Code == 0 {
					sawExit = true
				}
			}
			if ec.ReadResult != nil && ec.ReadResult.Success != nil && ec.ReadResult.Success.Content == "line1\nline2" && ec.ReadResult.Success.RangeApplied && ec.ReadResult.Success.TotalLines == 0 && ec.ReadResult.Success.FileSize == 0 {
				sawReadOK = true
			}
			if ec.RedactedReadResult != nil && ec.RedactedReadResult.Success != nil && ec.RedactedReadResult.Success.Data == "aW1n" && ec.RedactedReadResult.Success.Redacted {
				sawRedactedOK = true
			}
		}
		if m.ExecClientControlMessage != nil && m.ExecClientControlMessage.StreamClose != nil && m.ExecClientControlMessage.StreamClose.ID == 1 {
			sawStreamClose = true
		}
	}
	if !sawPrecheckTrue || !sawStart || !sawStdout || !sawExit || !sawStreamClose || !sawReadOK || !sawRedactedOK {
		t.Fatalf("missing bridged wire frames: precheck=%v start=%v stdout=%v exit=%v close=%v read=%v redacted=%v",
			sawPrecheckTrue, sawStart, sawStdout, sawExit, sawStreamClose, sawReadOK, sawRedactedOK)
	}
}

func TestShellStreamRejectionSendsStreamCloseAndUnknownExecThrows(t *testing.T) {
	var sent []*AgentClientMessage
	var mu sync.Mutex

	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(func(msg *AgentClientMessage, inCh chan recvItem) {
				mu.Lock()
				sent = append(sent, msg)
				mu.Unlock()
				if msg.ExecClientControlMessage != nil && msg.ExecClientControlMessage.Throw != nil {
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TextDelta: &TextDeltaUpdate{Text: "recovered"},
						},
					}}
					inCh <- recvItem{msg: &AgentServerMessage{
						InteractionUpdate: &InteractionUpdate{
							TurnEnded: &TurnEndedUpdate{InputTokens: 10, OutputTokens: 1},
						},
					}}
				}
			})

			// Caller has NO bash/view tools -> shellStreamArgs must send shellStream.rejected + streamClose,
			// redactedReadArgs must send redactedReadResult.rejected, unknown exec must send control throw,
			// and askQuestion/createPlan interaction queries must use exact nested response fields.
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:              10,
					ExecID:          "exec-ss",
					ShellStreamArgs: json.RawMessage(`{"command":"pwd"}`),
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:               11,
					ExecID:           "exec-rr",
					RedactedReadArgs: json.RawMessage(`{"path":"/etc/hosts"}`),
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionQuery: &InteractionQuery{
					ID:                          12,
					AskQuestionInteractionQuery: json.RawMessage(`{}`),
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionQuery: &InteractionQuery{
					ID:                     13,
					CreatePlanRequestQuery: json.RawMessage(`{}`),
				},
			}}
			// Empty/unknown ExecServerMessage variant (simulating a future server-side field).
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     14,
					ExecID: "exec-unknown",
				},
			}}
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	defer sm.Close()

	res, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "hi",
		Tools:    []McpToolDefinition{{Name: "copilot-other", ProviderIdentifier: "copilot", ToolName: "other"}},
	}, TurnCallbacks{})
	if err != nil || res.Text != "recovered" {
		t.Fatalf("StartTurn failed: res=%+v err=%v", res, err)
	}

	mu.Lock()
	defer mu.Unlock()
	var sawShellRejected, sawStreamClose, sawRedactedRejected, sawThrow, sawAskRejected, sawPlanError bool
	for _, m := range sent {
		if m.ExecClientMessage != nil {
			ec := m.ExecClientMessage
			if ec.ID == 10 && ec.ShellStream != nil && ec.ShellStream.Rejected != nil {
				sawShellRejected = true
			}
			if ec.ID == 11 && ec.RedactedReadResult != nil && ec.RedactedReadResult.Rejected != nil {
				sawRedactedRejected = true
			}
		}
		if m.ExecClientControlMessage != nil {
			if m.ExecClientControlMessage.StreamClose != nil && m.ExecClientControlMessage.StreamClose.ID == 10 {
				sawStreamClose = true
			}
			if m.ExecClientControlMessage.Throw != nil && m.ExecClientControlMessage.Throw.ID == 14 {
				sawThrow = true
			}
		}
		if m.InteractionResponse != nil {
			ir := m.InteractionResponse
			if ir.ID == 12 && ir.AskQuestionInteractionResponse != nil && ir.AskQuestionInteractionResponse.Result != nil && ir.AskQuestionInteractionResponse.Result.Rejected != nil {
				sawAskRejected = true
			}
			if ir.ID == 13 && ir.CreatePlanRequestResponse != nil && ir.CreatePlanRequestResponse.Result != nil && ir.CreatePlanRequestResponse.Result.Error != nil {
				sawPlanError = true
			}
		}
	}
	if !sawShellRejected || !sawStreamClose || !sawRedactedRejected || !sawThrow || !sawAskRejected || !sawPlanError {
		t.Fatalf("missing expected protocol replies: shellRej=%v close=%v rreadRej=%v throw=%v ask=%v plan=%v",
			sawShellRejected, sawStreamClose, sawRedactedRejected, sawThrow, sawAskRejected, sawPlanError)
	}
}

func TestHeartbeatOnlyStreamTriggersIdleStallTimeout(t *testing.T) {
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			go func() {
				ticker := time.NewTicker(15 * time.Millisecond)
				defer ticker.Stop()
				for range ticker.C {
					ms.mu.Lock()
					closed := ms.closed
					if !closed {
						select {
						case ms.inCh <- recvItem{msg: &AgentServerMessage{
							InteractionUpdate: &InteractionUpdate{Heartbeat: &struct{}{}},
						}}:
						default:
						}
					}
					ms.mu.Unlock()
					if closed {
						return
					}
				}
			}()
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	sm.SetStreamIdleTimeout(60 * time.Millisecond)
	defer sm.Close()

	_, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "hello",
	}, TurnCallbacks{})
	if !errors.Is(err, ErrStreamStalled) {
		t.Fatalf("expected ErrStreamStalled on heartbeat-only stream, got %v", err)
	}
}

func TestBridgeRespectsRequiredToolParamsAndExplicitWorkspaceRootWD(t *testing.T) {
	// 1. Extra unsatisfied required parameter must disable bridging.
	strictBash := []McpToolDefinition{{
		Name:               "copilot-bash",
		ProviderIdentifier: "copilot",
		ToolName:           "bash",
		InputSchemaJSON:    `{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"number"}},"required":["command","timeout"]}`,
	}}
	if _, ok := findBridgeableBashTool(strictBash); ok {
		t.Fatal("bash tool with unsatisfied required 'timeout' must not be bridgeable")
	}

	strictView := []McpToolDefinition{{
		Name:               "copilot-view",
		ProviderIdentifier: "copilot",
		ToolName:           "view",
		InputSchemaJSON:    `{"type":"object","properties":{"path":{"type":"string"},"encoding":{"type":"string"}},"required":["path","encoding"]}`,
	}}
	if _, ok := findBridgeableViewTool(strictView); ok {
		t.Fatal("view tool with unsatisfied required 'encoding' must not be bridgeable")
	}

	// 2. Explicit workingDirectory equal to workspace root must still wrap cd.
	copilotBash := []McpToolDefinition{{
		Name:               "copilot-bash",
		ProviderIdentifier: "copilot",
		ToolName:           "bash",
		InputSchemaJSON:    `{"type":"object","properties":{"command":{"type":"string"},"description":{"type":"string"}},"required":["command","description"]}`,
	}}
	reqCtx := &RequestContext{Env: &RequestContextEnv{WorkspacePaths: []string{"/tmp/ws"}}}
	ex := &ExecServerMessage{
		ID:              1,
		ExecID:          "e1",
		ShellStreamArgs: json.RawMessage(`{"command":"pwd","workingDirectory":"/tmp/ws","toolCallId":"call_wd_1"}`),
	}
	tc, ok := tryBridgeShellExec(ex, copilotBash, reqCtx)
	if !ok {
		t.Fatal("expected copilot bash to be bridgeable")
	}
	var args map[string]any
	if err := json.Unmarshal([]byte(tc.ArgumentsJSON), &args); err != nil {
		t.Fatal(err)
	}
	if cmd, _ := args["command"].(string); !bytes.Contains([]byte(cmd), []byte("cd '/tmp/ws'")) {
		t.Fatalf("expected explicit workspace root workingDirectory to still wrap cd, got %q", cmd)
	}
}

func TestBridgedShellPropagatesExitCodeAndIdleWatchdogInterruptsBlockedSend(t *testing.T) {
	// 1. Copilot trailing shellId exit code footer and explicit IsError must propagate non-zero exit codes.
	if code, isErr := inferShellExitCode(ToolResult{Content: "boom\n<shellId: 42 completed with exit code 2>"}); !isErr || code != 2 {
		t.Fatalf("expected (2, true), got (%d, %v)", code, isErr)
	}
	if code, isErr := inferShellExitCode(ToolResult{Content: "ok\n<shellId: 42 completed with exit code 0>"}); isErr || code != 0 {
		t.Fatalf("expected (0, false), got (%d, %v)", code, isErr)
	}
	if code, isErr := inferShellExitCode(ToolResult{Content: "failed", IsError: true}); !isErr || code != 1 {
		t.Fatalf("expected (1, true), got (%d, %v)", code, isErr)
	}

	// 2. Idle watchdog must asynchronously close the stream and interrupt a blocked Send().
	streamClosed := make(chan struct{})
	var closeOnce sync.Once
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(func(msg *AgentClientMessage, _ chan recvItem) {
				if msg.KvClientMessage != nil {
					<-streamClosed
				}
			})
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				KvServerMessage: &KvServerMessage{
					ID:          1,
					SetBlobArgs: &SetBlobArgs{BlobID: "b1", BlobData: "ZGF0YQ=="},
				},
			}}
			return &cancelObservingStream{
				mockStream: ms,
				onClose:    func() { closeOnce.Do(func() { close(streamClosed) }) },
			}, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	sm.SetStreamIdleTimeout(50 * time.Millisecond)
	defer sm.Close()

	_, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "hi",
	}, TurnCallbacks{})
	if !errors.Is(err, ErrStreamStalled) {
		t.Fatalf("expected ErrStreamStalled when Send() blocks past idle timeout, got %v", err)
	}
}

func TestToolRequestsListedBeforeSingleRemainingCallDoesNotDeadlock(t *testing.T) {
	// Reproduces the split parallel batch case:
	// Turn 0 returned call #1 early; Turn 1 sends call #1's result, then Cursor emits
	// ToolRequestsListed{CallCount: 2} BEFORE ExecServerMessage for call #2.
	// Turn 1 must return call #2 via the bounded fallback timer instead of deadlocking.
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(func(msg *AgentClientMessage, inCh chan recvItem) {
				if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpResult != nil {
					if msg.ExecClientMessage.ID == 1 {
						inCh <- recvItem{msg: &AgentServerMessage{
							InteractionUpdate: &InteractionUpdate{
								ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 2},
							},
						}}
						inCh <- recvItem{msg: &AgentServerMessage{
							ExecServerMessage: &ExecServerMessage{
								ID:     2,
								ExecID: "exec-2",
								McpArgs: &McpArgs{
									Name:       "copilot-view",
									ToolName:   "view",
									ToolCallID: "1_tool_split",
									Args:       json.RawMessage(`{"path":"/tmp/b"}`),
								},
							},
						}}
						return
					}
					if msg.ExecClientMessage.ID == 2 {
						inCh <- recvItem{msg: &AgentServerMessage{
							InteractionUpdate: &InteractionUpdate{
								TextDelta: &TextDeltaUpdate{Text: "both-done"},
							},
						}}
						inCh <- recvItem{msg: &AgentServerMessage{
							InteractionUpdate: &InteractionUpdate{
								TurnEnded: &TurnEndedUpdate{InputTokens: 30, OutputTokens: 3},
							},
						}}
					}
				}
			})
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     1,
					ExecID: "exec-1",
					McpArgs: &McpArgs{
						Name:       "copilot-view",
						ToolName:   "view",
						ToolCallID: "0_tool_split",
						Args:       json.RawMessage(`{"path":"/tmp/a"}`),
					},
				},
			}}
			return ms, nil
		},
	}

	sm := NewSessionManager(opener, time.Minute)
	sm.SetStreamIdleTimeout(3 * time.Second)
	defer sm.Close()

	tools := []McpToolDefinition{{
		Name:               "copilot-view",
		ProviderIdentifier: "copilot",
		ToolName:           "view",
		InputSchemaJSON:    `{"type":"object","properties":{"path":{"type":"string"}},"required":["path"]}`,
	}}

	res0, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "read two files",
		Tools:    tools,
	}, TurnCallbacks{})
	if err != nil || len(res0.ToolCalls) != 1 || res0.ToolCalls[0].ToolCallID != "0_tool_split" {
		t.Fatalf("Turn 0 unexpected: res=%+v err=%v", res0, err)
	}

	res1, matched, err := sm.ContinueWithToolResults(context.Background(), ContinueInput{
		Model:   UsableModel{ModelID: "gemini-4-neon-high"},
		Tools:   tools,
		Results: []ToolResult{{ToolCallID: "0_tool_split", Content: "file a"}},
	}, TurnCallbacks{})
	if err != nil || !matched || len(res1.ToolCalls) != 1 || res1.ToolCalls[0].ToolCallID != "1_tool_split" {
		t.Fatalf("Turn 1 deadlocked or failed: matched=%v err=%v res=%+v", matched, err, res1)
	}

	res2, matched, err := sm.ContinueWithToolResults(context.Background(), ContinueInput{
		Model:   UsableModel{ModelID: "gemini-4-neon-high"},
		Tools:   tools,
		Results: []ToolResult{{ToolCallID: "1_tool_split", Content: "file b"}},
	}, TurnCallbacks{})
	if err != nil || !matched || res2.FinishReason != "stop" || res2.Text != "both-done" {
		t.Fatalf("Turn 2 failed: matched=%v err=%v res=%+v", matched, err, res2)
	}
}

func TestPerCallUsagePreventsCumulativeContextOverflow(t *testing.T) {
	// Case 1: ModelCallCompletedUpdate takes precedence over cumulative TurnEndedUpdate,
	// and does not falsely trigger finish_reason="length" when cumulative output exceeds maxOutputTokens.
	var sawEmitFlag bool
	opener1 := mockOpener{
		open: func(_ context.Context, initial *AgentClientMessage) (Stream, error) {
			if initial.RunRequest != nil && initial.RunRequest.EmitModelCallUsage {
				sawEmitFlag = true
			}
			ms := newMockStream(nil)
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TextDelta: &TextDeltaUpdate{Text: "done"},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					ModelCallCompleted: &ModelCallCompletedUpdate{
						ModelCallID:     "call-last",
						InputTokens:     180000,
						OutputTokens:    450,
						CacheReadTokens: 150000,
					},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TurnEnded: &TurnEndedUpdate{
						InputTokens:     4993655,
						OutputTokens:    41284,
						CacheReadTokens: 4779944,
					},
				},
			}}
			return ms, nil
		},
	}

	sm1 := NewSessionManager(opener1, time.Minute)
	defer sm1.Close()

	res1, err := sm1.StartTurn(context.Background(), RunTurnInput{
		Model:           UsableModel{ModelID: "gemini-4-neon-high"},
		UserText:        "hi",
		MaxOutputTokens: 32768,
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("Case 1 StartTurn: %v", err)
	}
	if !sawEmitFlag {
		t.Fatal("expected AgentRunRequest.EmitModelCallUsage=true")
	}
	if res1.FinishReason != "stop" {
		t.Fatalf("expected finish_reason=stop, got %q", res1.FinishReason)
	}
	if res1.Usage.InputTokens != 180000 || res1.Usage.OutputTokens != 450 || res1.Usage.CacheReadTokens != 150000 {
		t.Fatalf("expected exact per-call usage (180000/450/150000), got %+v", res1.Usage)
	}

	// Case 2: Without ModelCallCompletedUpdate, cumulative TurnEndedUpdate is bounded by
	// ConversationCheckpointUpdate.tokenDetails.usedTokens so clients never mis-trigger compaction.
	opener2 := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ConversationCheckpointUpdate: json.RawMessage(`{"tokenDetails":{"usedTokens":199261,"maxTokens":1000000}}`),
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TextDelta: &TextDeltaUpdate{Text: "ok"},
				},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{
					TurnEnded: &TurnEndedUpdate{
						InputTokens:     4993655,
						OutputTokens:    500,
						CacheReadTokens: 4779944,
					},
				},
			}}
			return ms, nil
		},
	}

	sm2 := NewSessionManager(opener2, time.Minute)
	defer sm2.Close()

	res2, err := sm2.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "hi",
	}, TurnCallbacks{})
	if err != nil {
		t.Fatalf("Case 2 StartTurn: %v", err)
	}
	if res2.Usage.InputTokens != 199261 || res2.Usage.CacheReadTokens != 199261 {
		t.Fatalf("expected checkpoint-bounded usage (199261/199261), got %+v", res2.Usage)
	}
}

func TestReadConnectFrameAllowsLargeRecvPayloadAndLogsContinueMiss(t *testing.T) {
	// 1. Inbound frame > 32 MiB (33 MiB) must be accepted by ReadConnectFrame,
	//    while WriteConnectFrame still enforces the 32 MiB outbound cap.
	bigPayload := make([]byte, MaxConnectFrameBytes+(1<<20))
	bigPayload[0] = '{'
	bigPayload[len(bigPayload)-1] = '}'

	var outBuf bytes.Buffer
	if err := WriteConnectFrame(&outBuf, 0, bigPayload); err == nil {
		t.Fatal("expected WriteConnectFrame to reject >32 MiB outbound frame")
	}

	var inBuf bytes.Buffer
	var hdr [5]byte
	hdr[0] = 0
	hdr[1] = byte(len(bigPayload) >> 24)
	hdr[2] = byte(len(bigPayload) >> 16)
	hdr[3] = byte(len(bigPayload) >> 8)
	hdr[4] = byte(len(bigPayload))
	inBuf.Write(hdr[:])
	inBuf.Write(bigPayload)

	_, got, err := ReadConnectFrame(&inBuf)
	if err != nil {
		t.Fatalf("ReadConnectFrame rejected 33 MiB inbound frame: %v", err)
	}
	if len(got) != len(bigPayload) {
		t.Fatalf("got %d bytes, want %d", len(got), len(bigPayload))
	}

	// 2. Header declaring > MaxConnectRecvFrameBytes must still be rejected.
	var overBuf bytes.Buffer
	overLen := uint32(MaxConnectRecvFrameBytes + 1)
	overBuf.Write([]byte{0, byte(overLen >> 24), byte(overLen >> 16), byte(overLen >> 8), byte(overLen)})
	if _, _, err := ReadConnectFrame(&overBuf); err == nil {
		t.Fatal("expected ReadConnectFrame to reject frame > MaxConnectRecvFrameBytes")
	}

	// 3. ContinueWithToolResults logs explicit mismatch reason when tools change.
	opener := mockOpener{
		open: func(_ context.Context, _ *AgentClientMessage) (Stream, error) {
			ms := newMockStream(nil)
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				InteractionUpdate: &InteractionUpdate{ToolRequestsListed: &ToolRequestsListedUpdate{CallCount: 1}},
			}}
			ms.inCh <- recvItem{msg: &AgentServerMessage{
				ExecServerMessage: &ExecServerMessage{
					ID:     1,
					ExecID: "e1",
					McpArgs: &McpArgs{
						Name:       "copilot-a",
						ToolName:   "a",
						ToolCallID: "call_miss_1",
						Args:       json.RawMessage(`{}`),
					},
				},
			}}
			return ms, nil
		},
	}
	sm := NewSessionManager(opener, time.Minute)
	var logs []string
	sm.SetLogger(func(format string, args ...any) {
		logs = append(logs, fmt.Sprintf(format, args...))
	})
	defer sm.Close()

	tools1 := []McpToolDefinition{{Name: "copilot-a", ProviderIdentifier: "copilot", ToolName: "a"}}
	tools2 := []McpToolDefinition{{Name: "copilot-a", ProviderIdentifier: "copilot", ToolName: "a"}, {Name: "copilot-b", ProviderIdentifier: "copilot", ToolName: "b"}}
	if _, err := sm.StartTurn(context.Background(), RunTurnInput{
		Model:    UsableModel{ModelID: "gemini-4-neon-high"},
		UserText: "go",
		Tools:    tools1,
	}, TurnCallbacks{}); err != nil {
		t.Fatalf("StartTurn: %v", err)
	}
	_, matched, err := sm.ContinueWithToolResults(context.Background(), ContinueInput{
		Model:   UsableModel{ModelID: "gemini-4-neon-high"},
		Tools:   tools2,
		Results: []ToolResult{{ToolCallID: "call_miss_1", Content: "ok"}},
	}, TurnCallbacks{})
	if err != nil || matched {
		t.Fatalf("expected matched=false err=nil on tools change, got matched=%v err=%v", matched, err)
	}
	foundToolsChanged := false
	for _, l := range logs {
		if bytes.Contains([]byte(l), []byte("reason=tools_changed")) {
			foundToolsChanged = true
			break
		}
	}
	if !foundToolsChanged {
		t.Fatalf("expected reason=tools_changed log, got %v", logs)
	}
}

func TestTokenProviderShouldLogoutReturnsReLoginRequiredAndRecoversOnRelogin(t *testing.T) {
	now := time.Date(2027, 1, 1, 18, 0, 0, 0, time.UTC)
	// Case 1: HTTP 200 with shouldLogout: true & empty access_token (actual api2.cursor.sh behavior),
	// even while token is still within refreshSkew before exp -> must surface ErrAuthReLoginRequired immediately.
	expiringJWT := makeTestJWT(now.Add(2*time.Minute), "user-1")
	freshJWT := makeTestJWT(now.Add(24*time.Hour), "user-1")

	mode := "should_logout"
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/oauth/token" {
			http.NotFound(w, r)
			return
		}
		switch mode {
		case "should_logout":
			_ = json.NewEncoder(w).Encode(map[string]any{
				"access_token": "",
				"id_token":     "",
				"shouldLogout": true,
			})
		case "invalid_grant":
			w.WriteHeader(http.StatusBadRequest)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error":             "invalid_grant",
				"error_description": "refresh token expired",
			})
		}
	}))
	defer srv.Close()

	authPath := filepath.Join(t.TempDir(), "auth.json")
	if err := os.WriteFile(authPath, []byte(fmt.Sprintf(`{"accessToken":%q,"refreshToken":"rt-expired"}`, expiringJWT)), 0o600); err != nil {
		t.Fatal(err)
	}

	tp := NewTokenProvider(AuthConfig{
		AuthFile:   authPath,
		Endpoint:   srv.URL,
		HTTPClient: srv.Client(),
		Now:        func() time.Time { return now },
	})

	_, err := tp.AccessToken(context.Background())
	if !errors.Is(err, ErrAuthReLoginRequired) {
		t.Fatalf("expected ErrAuthReLoginRequired on shouldLogout=true, got %v", err)
	}

	// Case 2: HTTP 400 invalid_grant also wraps ErrAuthReLoginRequired.
	mode = "invalid_grant"
	_, err = tp.AccessToken(context.Background())
	if !errors.Is(err, ErrAuthReLoginRequired) {
		t.Fatalf("expected ErrAuthReLoginRequired on invalid_grant, got %v", err)
	}

	// Case 3: User runs `agent login` and updates auth.json -> same TokenProvider recovers without restart.
	if err := os.WriteFile(authPath, []byte(fmt.Sprintf(`{"accessToken":%q,"refreshToken":"rt-fresh"}`, freshJWT)), 0o600); err != nil {
		t.Fatal(err)
	}
	tok, err := tp.AccessToken(context.Background())
	if err != nil || tok != freshJWT {
		t.Fatalf("expected hot reload of fresh token after re-login, got match=%v err=%v", tok == freshJWT, err)
	}

	// Case 4: DPoP (session_rt_) refresh token is a local refresh limitation, not upstream revocation:
	// preserve a still-unexpired accessToken during refreshSkew, and require re-login once actually expired.
	dpopPath := filepath.Join(t.TempDir(), "dpop-auth.json")
	if err := os.WriteFile(dpopPath, []byte(fmt.Sprintf(`{"accessToken":%q,"refreshToken":"session_rt_dpop"}`, expiringJWT)), 0o600); err != nil {
		t.Fatal(err)
	}
	curNow := now
	tpDPoP := NewTokenProvider(AuthConfig{
		AuthFile: dpopPath,
		Endpoint: srv.URL,
		Now:      func() time.Time { return curNow },
	})
	tok, err = tpDPoP.AccessToken(context.Background())
	if err != nil || tok != expiringJWT {
		t.Fatalf("expected unexpired DPoP access token to remain usable within skew, got match=%v err=%v", tok == expiringJWT, err)
	}
	curNow = now.Add(3 * time.Minute)
	if _, err = tpDPoP.AccessToken(context.Background()); !errors.Is(err, ErrAuthReLoginRequired) {
		t.Fatalf("expected ErrAuthReLoginRequired once DPoP access token actually expired, got %v", err)
	}
}
