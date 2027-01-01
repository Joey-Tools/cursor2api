package openai

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"image"
	"image/color"
	"image/jpeg"
	"image/png"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/Joey-Tools/cursor2api/pkg/cursor"
)

type fakeStream struct {
	mu     sync.Mutex
	inCh   chan fakeRecv
	onSend func(*cursor.AgentClientMessage, chan fakeRecv)
	closed bool
}

type fakeRecv struct {
	msg *cursor.AgentServerMessage
	err error
}

func (f *fakeStream) Send(msg *cursor.AgentClientMessage) error {
	f.mu.Lock()
	if f.closed {
		f.mu.Unlock()
		return io.ErrClosedPipe
	}
	f.mu.Unlock()
	if f.onSend != nil {
		f.onSend(msg, f.inCh)
	}
	return nil
}

func (f *fakeStream) Recv() (*cursor.AgentServerMessage, error) {
	item, ok := <-f.inCh
	if !ok {
		return nil, io.EOF
	}
	return item.msg, item.err
}

func (f *fakeStream) CloseSend() error { return nil }
func (f *fakeStream) Close() error {
	f.mu.Lock()
	if !f.closed {
		f.closed = true
		close(f.inCh)
	}
	f.mu.Unlock()
	return nil
}

type fakeOpener struct {
	fn func(context.Context, *cursor.AgentClientMessage) (cursor.Stream, error)
}

func (o fakeOpener) OpenRunStream(ctx context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
	return o.fn(ctx, initial)
}

func newTestServer(t *testing.T, token string, opener cursor.StreamOpener) *Server {
	t.Helper()
	cat := cursor.NewModelCatalog(func(context.Context) ([]cursor.UsableModel, error) {
		return []cursor.UsableModel{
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
	sm := cursor.NewSessionManager(opener, time.Minute)
	t.Cleanup(sm.Close)
	return NewServer(ServerConfig{
		AuthToken:      token,
		DefaultModel:   "gemini-4-neon-high",
		ExposeThinking: true,
		Catalog:        cat,
		Sessions:       sm,
	})
}

func TestModelsAndAuthMiddleware(t *testing.T) {
	// Empty configured token must still reject unauthenticated requests (fail-closed).
	noTokSrv := newTestServer(t, "", fakeOpener{})
	rec := httptest.NewRecorder()
	noTokSrv.ServeHTTP(rec, httptest.NewRequest(http.MethodGet, "/v1/models", nil))
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("empty token server got %d, want 401", rec.Code)
	}

	srv := newTestServer(t, "secret-token", fakeOpener{})

	// Missing auth -> 401
	req := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("got %d, want 401", rec.Code)
	}

	// Valid Bearer auth -> 200 with canonical + alias
	req = httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	req.Header.Set("Authorization", "Bearer secret-token")
	rec = httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("got %d, want 200: %s", rec.Code, rec.Body.String())
	}
	var list ModelListResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &list); err != nil {
		t.Fatal(err)
	}
	gotIDs := make(map[string]bool, len(list.Data))
	for _, m := range list.Data {
		gotIDs[m.ID] = true
	}
	for _, want := range []string{"gemini-4-neon-high", "gemini-4-neon", "gemini-4-neon-1m", "gemini-4-neon-high-1m", "gemini-4-neon-xhigh", "gemini-4-neon-xhigh-1m"} {
		if !gotIDs[want] {
			t.Fatalf("missing model %q in /v1/models: %+v", want, list.Data)
		}
	}
}

func TestStreamingToolCallAndContinuation(t *testing.T) {
	openCount := 0
	opener := fakeOpener{
		fn: func(_ context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
			openCount++
			fs := &fakeStream{
				inCh: make(chan fakeRecv, 16),
				onSend: func(msg *cursor.AgentClientMessage, ch chan fakeRecv) {
					if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpResult != nil {
						ch <- fakeRecv{msg: &cursor.AgentServerMessage{
							InteractionUpdate: &cursor.InteractionUpdate{
								ThinkingDelta: &cursor.ThinkingDeltaUpdate{Text: "Checking result."},
							},
						}}
						ch <- fakeRecv{msg: &cursor.AgentServerMessage{
							InteractionUpdate: &cursor.InteractionUpdate{
								TextDelta: &cursor.TextDeltaUpdate{Text: "Done: 42"},
							},
						}}
						ch <- fakeRecv{msg: &cursor.AgentServerMessage{
							InteractionUpdate: &cursor.InteractionUpdate{
								TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 50, OutputTokens: 8},
							},
						}}
					}
				},
			}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					ToolRequestsListed: &cursor.ToolRequestsListedUpdate{CallCount: 1},
				},
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				ExecServerMessage: &cursor.ExecServerMessage{
					ID:     7,
					ExecID: "exec-calc",
					McpArgs: &cursor.McpArgs{
						Name:       "copilot-calc",
						ToolName:   "calc",
						ToolCallID: "call_calc_1",
						Args:       json.RawMessage(`{"expr":"6*7"}`),
					},
				},
			}}
			return fs, nil
		},
	}

	srv := newTestServer(t, "test-tok", opener)

	// Turn 1: streaming request with tool -> returns SSE with tool_calls
	body1 := `{
		"model": "gemini-4-neon",
		"stream": true,
		"messages": [{"role": "user", "content": "Compute 6*7"}],
		"tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
	}`
	req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body1))
	req1.Header.Set("Authorization", "Bearer test-tok")
	rec1 := httptest.NewRecorder()
	srv.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("turn1 status=%d body=%s", rec1.Code, rec1.Body.String())
	}
	sse1 := rec1.Body.String()
	if !strings.Contains(sse1, `"tool_calls"`) || !strings.Contains(sse1, `"call_calc_1"`) || !strings.Contains(sse1, `data: [DONE]`) {
		t.Fatalf("unexpected SSE turn1: %s", sse1)
	}

	// Turn 2: non-streaming request supplying role=tool result -> resumes same live stream!
	body2 := `{
		"model": "gemini-4-neon",
		"stream": false,
		"messages": [
			{"role": "user", "content": "Compute 6*7"},
			{"role": "assistant", "tool_calls": [{"id": "call_calc_1", "type": "function", "function": {"name": "calc", "arguments": "{\"expr\":\"6*7\"}"}}]},
			{"role": "tool", "tool_call_id": "call_calc_1", "content": "42"}
		],
		"tools": [{"type": "function", "function": {"name": "calc", "parameters": {"type": "object"}}}]
	}`
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body2))
	req2.Header.Set("Authorization", "Bearer test-tok")
	rec2 := httptest.NewRecorder()
	srv.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("turn2 status=%d body=%s", rec2.Code, rec2.Body.String())
	}
	if openCount != 1 {
		t.Fatalf("expected hot continuation to reuse 1 stream, opened %d", openCount)
	}
	var resp2 ChatCompletionResponse
	if err := json.Unmarshal(rec2.Body.Bytes(), &resp2); err != nil {
		t.Fatal(err)
	}
	if len(resp2.Choices) != 1 || resp2.Choices[0].Message.Content == nil || *resp2.Choices[0].Message.Content != "Done: 42" {
		t.Fatalf("unexpected turn2 resp: %+v", resp2)
	}
	if resp2.Choices[0].Message.ReasoningContent != "Checking result." {
		t.Fatalf("expected reasoning_content, got %q", resp2.Choices[0].Message.ReasoningContent)
	}
}

func TestToolChoiceConstraints(t *testing.T) {
	var lastReq *cursor.AgentRunRequest
	opener := fakeOpener{
		fn: func(_ context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
			lastReq = initial.RunRequest
			fs := &fakeStream{inCh: make(chan fakeRecv, 4)}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TextDelta: &cursor.TextDeltaUpdate{Text: "ok"},
				},
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 5, OutputTokens: 1},
				},
			}}
			return fs, nil
		},
	}
	srv := newTestServer(t, "test-tok", opener)

	// tool_choice: "none" must strip upstream tools and run in Ask mode (mode=1)
	bodyNone := `{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "hi"}],
		"tools": [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}],
		"tool_choice": "none"
	}`
	rec := httptest.NewRecorder()
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(bodyNone))
	req.Header.Set("Authorization", "Bearer test-tok")
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("tool_choice=none got %d: %s", rec.Code, rec.Body.String())
	}
	if lastReq.McpTools != nil || lastReq.Action.UserMessageAction.UserMessage.Mode != cursor.AgentModeAsk {
		t.Fatalf("expected no tools & Ask mode (%d) for tool_choice=none, got tools=%v mode=%d", cursor.AgentModeAsk, lastReq.McpTools, lastReq.Action.UserMessageAction.UserMessage.Mode)
	}

	// tool_choice: specific function must filter upstream tools to ONLY that function
	bodyFn := `{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "hi"}],
		"tools": [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}],
		"tool_choice": {"type": "function", "function": {"name": "b"}}
	}`
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(bodyFn))
	req.Header.Set("Authorization", "Bearer test-tok")
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("tool_choice=function got %d: %s", rec.Code, rec.Body.String())
	}
	if lastReq.McpTools == nil || len(lastReq.McpTools.McpTools) != 1 || lastReq.McpTools.McpTools[0].ToolName != "b" {
		t.Fatalf("expected only tool 'b', got %+v", lastReq.McpTools)
	}

	// tool_choice: "validated" (used by GitHub Copilot for Gemini models) behaves like "auto"
	bodyValidated := `{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "hi"}],
		"tools": [{"type": "function", "function": {"name": "a"}}, {"type": "function", "function": {"name": "b"}}],
		"tool_choice": "validated"
	}`
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(bodyValidated))
	req.Header.Set("Authorization", "Bearer test-tok")
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("tool_choice=validated got %d: %s", rec.Code, rec.Body.String())
	}
	if lastReq.McpTools == nil || len(lastReq.McpTools.McpTools) != 2 {
		t.Fatalf("expected both tools for tool_choice=validated, got %+v", lastReq.McpTools)
	}

	// Unknown tool_choice must return 400
	bodyBad := `{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "hi"}],
		"tool_choice": "unsupported_mode"
	}`
	rec = httptest.NewRecorder()
	req = httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(bodyBad))
	req.Header.Set("Authorization", "Bearer test-tok")
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for invalid tool_choice, got %d", rec.Code)
	}
}

func TestModelChangeDuringToolResultSkipsPausedStream(t *testing.T) {
	var openedModels []string
	opener := fakeOpener{
		fn: func(_ context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
			modelID := initial.RunRequest.RequestedModel.ModelID
			openedModels = append(openedModels, modelID)
			fs := &fakeStream{inCh: make(chan fakeRecv, 8)}
			if len(openedModels) == 1 {
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						ToolRequestsListed: &cursor.ToolRequestsListedUpdate{CallCount: 1},
					},
				}}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					ExecServerMessage: &cursor.ExecServerMessage{
						ID:     1,
						ExecID: "e1",
						McpArgs: &cursor.McpArgs{
							Name:       "copilot-calc",
							ToolName:   "calc",
							ToolCallID: "call_switch_1",
							Args:       json.RawMessage(`{"expr":"1+1"}`),
						},
					},
				}}
			} else {
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						TextDelta: &cursor.TextDeltaUpdate{Text: "from-xhigh"},
					},
				}}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 10, OutputTokens: 2},
					},
				}}
			}
			return fs, nil
		},
	}
	srv := newTestServer(t, "test-tok", opener)

	// Turn 1 with gemini-4-neon (resolves to gemini-4-neon-high)
	req1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "1+1"}],
		"tools": [{"type": "function", "function": {"name": "calc"}}]
	}`))
	req1.Header.Set("Authorization", "Bearer test-tok")
	rec1 := httptest.NewRecorder()
	srv.ServeHTTP(rec1, req1)
	if rec1.Code != http.StatusOK {
		t.Fatalf("turn1 status=%d body=%s", rec1.Code, rec1.Body.String())
	}

	// Turn 2 switches to gemini-4-neon-xhigh -> must NOT reuse the gemini-4-neon-high stream!
	req2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{
		"model": "gemini-4-neon-xhigh",
		"messages": [
			{"role": "user", "content": "1+1"},
			{"role": "assistant", "tool_calls": [{"id": "call_switch_1", "type": "function", "function": {"name": "calc", "arguments": "{\"expr\":\"1+1\"}"}}]},
			{"role": "tool", "tool_call_id": "call_switch_1", "content": "2"}
		],
		"tools": [{"type": "function", "function": {"name": "calc"}}]
	}`))
	req2.Header.Set("Authorization", "Bearer test-tok")
	rec2 := httptest.NewRecorder()
	srv.ServeHTTP(rec2, req2)
	if rec2.Code != http.StatusOK {
		t.Fatalf("turn2 status=%d body=%s", rec2.Code, rec2.Body.String())
	}
	if len(openedModels) != 2 || openedModels[0] != "gemini-4-neon-high" || openedModels[1] != "gemini-4-neon-xhigh" {
		t.Fatalf("expected fresh stream for switched model, got openedModels=%v", openedModels)
	}
}

func TestMaxTokensEnforcementAndValidation(t *testing.T) {
	opener := fakeOpener{
		fn: func(_ context.Context, _ *cursor.AgentClientMessage) (cursor.Stream, error) {
			fs := &fakeStream{inCh: make(chan fakeRecv, 8)}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TextDelta: &cursor.TextDeltaUpdate{Text: "one two three four five six seven eight"},
				},
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 10, OutputTokens: 8},
				},
			}}
			return fs, nil
		},
	}
	srv := newTestServer(t, "test-tok", opener)

	// Invalid max_tokens <= 0 -> 400
	reqBad := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "count"}],
		"max_tokens": 0
	}`))
	reqBad.Header.Set("Authorization", "Bearer test-tok")
	recBad := httptest.NewRecorder()
	srv.ServeHTTP(recBad, reqBad)
	if recBad.Code != http.StatusBadRequest {
		t.Fatalf("max_tokens=0 got %d, want 400", recBad.Code)
	}

	// max_completion_tokens: 1 must truncate output and return finish_reason="length"
	reqLim := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{
		"model": "gemini-4-neon",
		"messages": [{"role": "user", "content": "count"}],
		"max_completion_tokens": 1
	}`))
	reqLim.Header.Set("Authorization", "Bearer test-tok")
	recLim := httptest.NewRecorder()
	srv.ServeHTTP(recLim, reqLim)
	if recLim.Code != http.StatusOK {
		t.Fatalf("max_completion_tokens=1 got %d: %s", recLim.Code, recLim.Body.String())
	}
	var resp ChatCompletionResponse
	if err := json.Unmarshal(recLim.Body.Bytes(), &resp); err != nil {
		t.Fatal(err)
	}
	if len(resp.Choices) != 1 || resp.Choices[0].FinishReason != "length" {
		t.Fatalf("expected finish_reason=length, got %+v", resp.Choices)
	}
	if resp.Choices[0].Message.Content == nil || len(*resp.Choices[0].Message.Content) >= len("one two three four five six seven eight") {
		t.Fatalf("expected truncated output, got %v", resp.Choices[0].Message.Content)
	}
}

func TestAccountSwitchAndSystemPromptChangeSkipPausedStream(t *testing.T) {
	openCount := 0
	activeAccount := "acct-A"
	opener := fakeOpener{
		fn: func(_ context.Context, _ *cursor.AgentClientMessage) (cursor.Stream, error) {
			openCount++
			fs := &fakeStream{inCh: make(chan fakeRecv, 8)}
			if openCount == 1 || openCount == 3 || openCount == 5 {
				callID := "call_acct_1"
				if openCount == 3 {
					callID = "call_sys_1"
				} else if openCount == 5 {
					callID = "call_tool_schema_1"
				}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						ToolRequestsListed: &cursor.ToolRequestsListedUpdate{CallCount: 1},
					},
				}}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					ExecServerMessage: &cursor.ExecServerMessage{
						ID:     1,
						ExecID: "e1",
						McpArgs: &cursor.McpArgs{
							Name:       "copilot-calc",
							ToolName:   "calc",
							ToolCallID: callID,
							Args:       json.RawMessage(`{}`),
						},
					},
				}}
			} else {
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						TextDelta: &cursor.TextDeltaUpdate{Text: "fresh-stream"},
					},
				}}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 10, OutputTokens: 2},
					},
				}}
			}
			return fs, nil
		},
	}

	cat := cursor.NewModelCatalog(func(context.Context) ([]cursor.UsableModel, error) {
		return []cursor.UsableModel{{ModelID: "gemini-4-neon-high", Aliases: []string{"gemini-4-neon"}}}, nil
	}, time.Minute)
	sm := cursor.NewSessionManager(opener, time.Minute)
	t.Cleanup(sm.Close)
	srv := NewServer(ServerConfig{
		AuthToken:      "test-tok",
		DefaultModel:   "gemini-4-neon-high",
		Catalog:        cat,
		Sessions:       sm,
		AccountKeyFunc: func(context.Context) string { return activeAccount },
	})

	post := func(body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
		req.Header.Set("Authorization", "Bearer test-tok")
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		return rec
	}

	// Case 1: Account switches from acct-A to acct-B between tool call and tool result.
	if rec := post(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"go"}],"tools":[{"type":"function","function":{"name":"calc"}}]}`); rec.Code != 200 {
		t.Fatalf("case1 turn1: %d %s", rec.Code, rec.Body.String())
	}
	activeAccount = "acct-B"
	if rec := post(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"go"},{"role":"assistant","tool_calls":[{"id":"call_acct_1","type":"function","function":{"name":"calc","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_acct_1","content":"ok"}],"tools":[{"type":"function","function":{"name":"calc"}}]}`); rec.Code != 200 {
		t.Fatalf("case1 turn2: %d %s", rec.Code, rec.Body.String())
	}
	if openCount != 2 {
		t.Fatalf("expected account switch to open fresh stream (2), got %d", openCount)
	}

	// Case 2: System message added/modified when submitting tool result.
	if rec := post(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"go2"}],"tools":[{"type":"function","function":{"name":"calc"}}]}`); rec.Code != 200 {
		t.Fatalf("case2 turn1: %d %s", rec.Code, rec.Body.String())
	}
	if rec := post(`{"model":"gemini-4-neon","messages":[{"role":"system","content":"Reply in French."},{"role":"user","content":"go2"},{"role":"assistant","tool_calls":[{"id":"call_sys_1","type":"function","function":{"name":"calc","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_sys_1","content":"ok"}],"tools":[{"type":"function","function":{"name":"calc"}}]}`); rec.Code != 200 {
		t.Fatalf("case2 turn2: %d %s", rec.Code, rec.Body.String())
	}
	if openCount != 4 {
		t.Fatalf("expected changed system prompt to open fresh stream (4), got %d", openCount)
	}

	// Case 3: Tool description/schema changed when submitting tool result.
	if rec := post(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"go3"}],"tools":[{"type":"function","function":{"name":"calc","description":"v1","parameters":{"type":"object","properties":{"a":{"type":"number"}}}}}]}`); rec.Code != 200 {
		t.Fatalf("case3 turn1: %d %s", rec.Code, rec.Body.String())
	}
	if rec := post(`{"model":"gemini-4-neon","messages":[{"role":"user","content":"go3"},{"role":"assistant","tool_calls":[{"id":"call_tool_schema_1","type":"function","function":{"name":"calc","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_tool_schema_1","content":"ok"}],"tools":[{"type":"function","function":{"name":"calc","description":"v2","parameters":{"type":"object","properties":{"b":{"type":"string"}}}}}]}`); rec.Code != 200 {
		t.Fatalf("case3 turn2: %d %s", rec.Code, rec.Body.String())
	}
	if openCount != 6 {
		t.Fatalf("expected changed tool schema to open fresh stream (6), got %d", openCount)
	}
}

func makeTestPNGBase64(t *testing.T, w, h int) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			img.Set(x, y, color.RGBA{R: 255, G: 0, B: 0, A: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}

func TestVisionAnd1MContextForwarding(t *testing.T) {
	var capturedRun *cursor.AgentRunRequest
	var capturedMcpResult *cursor.McpResult
	openCount := 0

	opener := fakeOpener{
		fn: func(_ context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
			openCount++
			capturedRun = initial.RunRequest
			fs := &fakeStream{
				inCh: make(chan fakeRecv, 8),
				onSend: func(msg *cursor.AgentClientMessage, ch chan fakeRecv) {
					if msg.ExecClientMessage != nil && msg.ExecClientMessage.McpResult != nil {
						capturedMcpResult = msg.ExecClientMessage.McpResult
						ch <- fakeRecv{msg: &cursor.AgentServerMessage{
							InteractionUpdate: &cursor.InteractionUpdate{
								TextDelta: &cursor.TextDeltaUpdate{Text: "Saw screenshot"},
							},
						}}
						ch <- fakeRecv{msg: &cursor.AgentServerMessage{
							InteractionUpdate: &cursor.InteractionUpdate{
								TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 20, OutputTokens: 3},
							},
						}}
					}
				},
			}
			if openCount == 1 {
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						TextDelta: &cursor.TextDeltaUpdate{Text: "Red"},
					},
				}}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 20, OutputTokens: 2},
					},
				}}
			} else if openCount == 2 {
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					InteractionUpdate: &cursor.InteractionUpdate{
						ToolRequestsListed: &cursor.ToolRequestsListedUpdate{CallCount: 1},
					},
				}}
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					ExecServerMessage: &cursor.ExecServerMessage{
						ID:     1,
						ExecID: "e-shot",
						McpArgs: &cursor.McpArgs{
							Name:       "copilot-screenshot",
							ToolName:   "screenshot",
							ToolCallID: "call_shot_1",
							Args:       json.RawMessage(`{}`),
						},
					},
				}}
			}
			return fs, nil
		},
	}

	srv := newTestServer(t, "test-tok", opener)
	pngB64 := makeTestPNGBase64(t, 16, 12)

	// 1. User message with PNG data URI + 1M model + reasoning_effort
	body := `{"model":"gemini-4-neon-1m","reasoning_effort":"xhigh","messages":[{"role":"user","content":[{"type":"text","text":"What color?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + pngB64 + `"}}]}]}`
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
	req.Header.Set("Authorization", "Bearer test-tok")
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Fatalf("vision+1m status=%d body=%s", rec.Code, rec.Body.String())
	}
	if capturedRun == nil || !capturedRun.RequestedModel.MaxMode || capturedRun.RequestedModel.ModelID != "gemini-4-neon-xhigh" {
		t.Fatalf("expected 1M xhigh model, got %+v", capturedRun.RequestedModel)
	}
	if len(capturedRun.RequestedModel.Parameters) != 1 || capturedRun.RequestedModel.Parameters[0].ID != "context" || capturedRun.RequestedModel.Parameters[0].Value != "1m" {
		t.Fatalf("expected context=1m parameter, got %+v", capturedRun.RequestedModel.Parameters)
	}
	imgs := capturedRun.Action.UserMessageAction.UserMessage.SelectedContext.SelectedImages
	if len(imgs) != 1 || imgs[0].MimeType != "image/png" || imgs[0].Dimension == nil || imgs[0].Dimension.Width != 16 || imgs[0].Dimension.Height != 12 {
		t.Fatalf("unexpected selected images: %+v", imgs)
	}

	// 2. Remote http(s) image URL must be rejected with HTTP 400 (SSRF protection)
	badBody := `{"model":"gemini-4-neon-1m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.com/pic.png"}}]}]}`
	reqBad := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(badBody))
	reqBad.Header.Set("Authorization", "Bearer test-tok")
	recBad := httptest.NewRecorder()
	srv.ServeHTTP(recBad, reqBad)
	if recBad.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for remote image URL, got %d", recBad.Code)
	}

	// 3. Tool result returning an inline image over hot continuation
	turn1 := `{"model":"gemini-4-neon-1m","messages":[{"role":"user","content":"take shot"}],"tools":[{"type":"function","function":{"name":"screenshot"}}]}`
	reqT1 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(turn1))
	reqT1.Header.Set("Authorization", "Bearer test-tok")
	recT1 := httptest.NewRecorder()
	srv.ServeHTTP(recT1, reqT1)
	if recT1.Code != http.StatusOK {
		t.Fatalf("tool turn1 failed: %d %s", recT1.Code, recT1.Body.String())
	}

	turn2 := `{"model":"gemini-4-neon-1m","messages":[{"role":"user","content":"take shot"},{"role":"assistant","tool_calls":[{"id":"call_shot_1","type":"function","function":{"name":"screenshot","arguments":"{}"}}]},{"role":"tool","tool_call_id":"call_shot_1","content":[{"type":"text","text":"captured"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + pngB64 + `"}}]}],"tools":[{"type":"function","function":{"name":"screenshot"}}]}`
	reqT2 := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(turn2))
	reqT2.Header.Set("Authorization", "Bearer test-tok")
	recT2 := httptest.NewRecorder()
	srv.ServeHTTP(recT2, reqT2)
	if recT2.Code != http.StatusOK {
		t.Fatalf("tool turn2 failed: %d %s", recT2.Code, recT2.Body.String())
	}
	if capturedMcpResult == nil || capturedMcpResult.Success == nil || len(capturedMcpResult.Success.Content) != 2 || capturedMcpResult.Success.Content[1].Image == nil || capturedMcpResult.Success.Content[1].Image.MimeType != "image/png" {
		t.Fatalf("expected tool result image forwarded as McpImageContent, got %+v", capturedMcpResult)
	}

	// 4. Aggregate image payload exceeding the Connect frame budget must fail with HTTP 400 before opening upstream
	prevOpenCount := openCount
	big10MiB := base64.StdEncoding.EncodeToString(make([]byte, 10<<20)) // ~13.3 MiB base64 each -> ~26.6 MiB total > 24 MiB cap
	oversizeBody := `{"model":"gemini-4-neon-1m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,` + big10MiB + `"}},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + big10MiB + `"}}]}]}`
	reqOver := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(oversizeBody))
	reqOver.Header.Set("Authorization", "Bearer test-tok")
	recOver := httptest.NewRecorder()
	srv.ServeHTTP(recOver, reqOver)
	if recOver.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for aggregate oversized images, got %d: %s", recOver.Code, recOver.Body.String())
	}
	if openCount != prevOpenCount {
		t.Fatalf("expected no upstream stream opened for oversized request, got delta=%d", openCount-prevOpenCount)
	}

	// 5. Escaped characters ('<' -> "\u003c") expanding beyond the 32 MiB Connect frame budget must also return HTTP 400
	big13MiB := base64.StdEncoding.EncodeToString(make([]byte, 13<<20)) // ~17.3 MiB base64 (< 24 MiB cap)
	escapedPrompt := strings.Repeat("<", 3<<20)                         // 3 MiB raw -> 18 MiB JSON-escaped (> 31 MiB total)
	escapedBody := `{"model":"gemini-4-neon-1m","messages":[{"role":"user","content":[{"type":"text","text":"` + escapedPrompt + `"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + big13MiB + `"}}]}]}`
	reqEsc := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(escapedBody))
	reqEsc.Header.Set("Authorization", "Bearer test-tok")
	recEsc := httptest.NewRecorder()
	srv.ServeHTTP(recEsc, reqEsc)
	if recEsc.Code != http.StatusBadRequest {
		t.Fatalf("expected 400 for JSON-escaped frame overflow, got %d: %s", recEsc.Code, recEsc.Body.String())
	}
	if openCount != prevOpenCount {
		t.Fatalf("expected no upstream stream opened for escaped overflow, got delta=%d", openCount-prevOpenCount)
	}
}

func TestCheckpointReuseForSameSessionAndFork(t *testing.T) {
	var seenRuns []*cursor.AgentRunRequest
	opener := fakeOpener{
		fn: func(_ context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
			seenRuns = append(seenRuns, initial.RunRequest)
			turnNum := len(seenRuns)
			fs := &fakeStream{inCh: make(chan fakeRecv, 8)}
			if turnNum == 1 {
				fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
					KvServerMessage: &cursor.KvServerMessage{
						ID:          1,
						SetBlobArgs: &cursor.SetBlobArgs{BlobID: "blob-1", BlobData: "b2s="},
					},
				}}
			}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				ConversationCheckpointUpdate: json.RawMessage(`{"turns":["t` + string(rune('0'+turnNum)) + `"]}`),
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TextDelta: &cursor.TextDeltaUpdate{Text: "reply-" + string(rune('0'+turnNum))},
				},
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 100, OutputTokens: 10, CacheReadTokens: 80},
				},
			}}
			return fs, nil
		},
	}

	srv := newTestServer(t, "test-tok", opener)
	post := func(sessionID, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
		req.Header.Set("Authorization", "Bearer test-tok")
		req.Header.Set("X-Client-Session-Id", sessionID)
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		return rec
	}

	// Turn 1 (sess-A): cold start
	rec1 := post("sess-A", `{"model":"gemini-4-neon","messages":[{"role":"system","content":"sys"},{"role":"user","content":"first"}]}`)
	if rec1.Code != http.StatusOK {
		t.Fatalf("turn1: %d %s", rec1.Code, rec1.Body.String())
	}
	var resp1 ChatCompletionResponse
	if err := json.Unmarshal(rec1.Body.Bytes(), &resp1); err != nil {
		t.Fatal(err)
	}
	if resp1.Usage == nil || resp1.Usage.PromptTokensDetails == nil || resp1.Usage.PromptTokensDetails.CachedTokens != 80 {
		t.Fatalf("expected cached_tokens=80 in usage, got %+v", resp1.Usage)
	}

	// Turn 2 (same sess-A): must reuse ConversationID + ConversationState + send ONLY delta "second"
	rec2 := post("sess-A", `{"model":"gemini-4-neon","messages":[{"role":"system","content":"sys"},{"role":"user","content":"first"},{"role":"assistant","content":"reply-1"},{"role":"user","content":"second"}]}`)
	if rec2.Code != http.StatusOK {
		t.Fatalf("turn2: %d %s", rec2.Code, rec2.Body.String())
	}
	if seenRuns[1].ConversationID != seenRuns[0].ConversationID {
		t.Fatalf("same session should reuse conversationId: got %q vs %q", seenRuns[1].ConversationID, seenRuns[0].ConversationID)
	}
	if string(seenRuns[1].ConversationState) != `{"turns":["t1"]}` {
		t.Fatalf("expected resumed checkpoint state, got %s", string(seenRuns[1].ConversationState))
	}
	if seenRuns[1].Action.UserMessageAction.UserMessage.Text != "second" {
		t.Fatalf("expected delta user text 'second', got %q", seenRuns[1].Action.UserMessageAction.UserMessage.Text)
	}

	// Turn 2 FORK (different sess-B, same prefix through reply-1): must clone ConversationState with a NEW ConversationID
	recFork := post("sess-B", `{"model":"gemini-4-neon","messages":[{"role":"system","content":"sys"},{"role":"user","content":"first"},{"role":"assistant","content":"reply-1"},{"role":"user","content":"forked-branch"}]}`)
	if recFork.Code != http.StatusOK {
		t.Fatalf("fork: %d %s", recFork.Code, recFork.Body.String())
	}
	if seenRuns[2].ConversationID == seenRuns[0].ConversationID {
		t.Fatalf("forked session must receive a fresh conversationId, reused %q", seenRuns[2].ConversationID)
	}
	if string(seenRuns[2].ConversationState) != `{"turns":["t1"]}` {
		t.Fatalf("forked session should inherit parent checkpoint state, got %s", string(seenRuns[2].ConversationState))
	}
	if seenRuns[2].Action.UserMessageAction.UserMessage.Text != "forked-branch" {
		t.Fatalf("expected delta user text 'forked-branch', got %q", seenRuns[2].Action.UserMessageAction.UserMessage.Text)
	}
}

func TestStalledUpstreamReturnsGatewayTimeout(t *testing.T) {
	opener := fakeOpener{
		fn: func(_ context.Context, _ *cursor.AgentClientMessage) (cursor.Stream, error) {
			return &fakeStream{inCh: make(chan fakeRecv, 4)}, nil
		},
	}
	cat := cursor.NewModelCatalog(func(context.Context) ([]cursor.UsableModel, error) {
		return []cursor.UsableModel{{ModelID: "gemini-4-neon-high"}}, nil
	}, time.Minute)
	sm := cursor.NewSessionManager(opener, time.Minute)
	sm.SetStreamIdleTimeout(40 * time.Millisecond)
	t.Cleanup(sm.Close)

	srv := NewServer(ServerConfig{
		AuthToken:    "test-tok",
		DefaultModel: "gemini-4-neon-high",
		Catalog:      cat,
		Sessions:     sm,
	})

	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"model":"gemini-4-neon-high","messages":[{"role":"user","content":"ping"}]}`))
	req.Header.Set("Authorization", "Bearer test-tok")
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusGatewayTimeout {
		t.Fatalf("expected 504 on stalled stream, got %d: %s", rec.Code, rec.Body.String())
	}
}

func makeNoisyPNGBase64(t *testing.T, w, h int) string {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	// Deterministic pseudo-random pixel pattern so PNG deflate cannot trivially compress it away.
	var state uint32 = 0x12345678
	for i := 0; i < len(img.Pix); i += 4 {
		state = state*1664525 + 1013904223
		img.Pix[i+0] = byte(state >> 24)
		img.Pix[i+1] = byte(state >> 16)
		img.Pix[i+2] = byte(state >> 8)
		img.Pix[i+3] = 255
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	return base64.StdEncoding.EncodeToString(buf.Bytes())
}

func TestOversizedPNGAutoCompressesAndMultiTurnEvictsOldestImages(t *testing.T) {
	// 1. Real oversized high-res PNG (> 2 MiB base64) is downscaled & JPEG-compressed automatically.
	bigPNG := makeNoisyPNGBase64(t, 1800, 1200)
	if len(bigPNG) <= perImageCompressThresholdB64 {
		t.Fatalf("test fixture PNG base64 unexpectedly small: %d bytes", len(bigPNG))
	}

	var capturedRuns []*cursor.AgentRunRequest
	opener := fakeOpener{
		fn: func(_ context.Context, initial *cursor.AgentClientMessage) (cursor.Stream, error) {
			capturedRuns = append(capturedRuns, initial.RunRequest)
			fs := &fakeStream{inCh: make(chan fakeRecv, 8)}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				ConversationCheckpointUpdate: json.RawMessage(`{"turns":["ok"]}`),
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TextDelta: &cursor.TextDeltaUpdate{Text: "ok"},
				},
			}}
			fs.inCh <- fakeRecv{msg: &cursor.AgentServerMessage{
				InteractionUpdate: &cursor.InteractionUpdate{
					TurnEnded: &cursor.TurnEndedUpdate{InputTokens: 10, OutputTokens: 2},
				},
			}}
			return fs, nil
		},
	}

	srv := newTestServer(t, "test-tok", opener)
	post := func(sessionID, body string) *httptest.ResponseRecorder {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(body))
		req.Header.Set("Authorization", "Bearer test-tok")
		if sessionID != "" {
			req.Header.Set("X-Client-Session-Id", sessionID)
		}
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		return rec
	}

	singleBody := `{"model":"gemini-4-neon-1m","messages":[{"role":"user","content":[{"type":"text","text":"Describe"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + bigPNG + `"}}]}]}`
	rec1 := post("sess-img", singleBody)
	if rec1.Code != http.StatusOK {
		t.Fatalf("expected compressed high-res PNG to succeed, got %d: %s", rec1.Code, rec1.Body.String())
	}
	imgs1 := capturedRuns[0].Action.UserMessageAction.UserMessage.SelectedContext.SelectedImages
	if len(imgs1) != 1 || imgs1[0].MimeType != "image/jpeg" {
		t.Fatalf("expected compressed JPEG image, got %+v", imgs1)
	}
	if len(imgs1[0].Data) >= len(bigPNG) {
		t.Fatalf("expected compressed base64 (%d) < original (%d)", len(imgs1[0].Data), len(bigPNG))
	}
	if imgs1[0].Dimension == nil || imgs1[0].Dimension.Width > 1600 || imgs1[0].Dimension.Height > 1600 {
		t.Fatalf("expected downscaled dimensions <= 1600, got %+v", imgs1[0].Dimension)
	}

	// 2. Cold-start multi-turn history whose earlier turns exceed 32 MiB incoming body AND 24 MiB image cap
	// (simulating the exact wedged-session bug with non-decodable WebP/opaque screenshots) must NOT return 400:
	// oldest historical images are omitted while keeping the newest turn's image intact.
	smallPNG := makeTestPNGBase64(t, 16, 12)
	opaque9MiB := base64.StdEncoding.EncodeToString(make([]byte, 9<<20)) // ~12 MiB base64 each, non-compressible webp
	multiTurnBody := `{"model":"gemini-4-neon-1m","messages":[` +
		`{"role":"user","content":[{"type":"text","text":"turn1"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,` + opaque9MiB + `"}}]},` +
		`{"role":"assistant","content":"ack1"},` +
		`{"role":"user","content":[{"type":"text","text":"turn2"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,` + opaque9MiB + `"}}]},` +
		`{"role":"assistant","content":"ack2"},` +
		`{"role":"user","content":[{"type":"text","text":"turn3"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,` + opaque9MiB + `"}}]},` +
		`{"role":"assistant","content":"ack3"},` +
		`{"role":"user","content":[{"type":"text","text":"latest"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + smallPNG + `"}}]}]}`
	if len(multiTurnBody) <= cursor.MaxConnectFrameBytes {
		t.Fatalf("expected multiTurnBody > 32 MiB to test incoming body limit, got %d bytes", len(multiTurnBody))
	}
	rec2 := post("sess-cold", multiTurnBody)
	if rec2.Code != http.StatusOK {
		t.Fatalf("expected multi-turn historical eviction to succeed instead of wedging with 400, got %d: %s", rec2.Code, rec2.Body.String())
	}
	lastRun := capturedRuns[len(capturedRuns)-1]
	lastMsg := lastRun.Action.UserMessageAction.UserMessage
	if !strings.Contains(lastMsg.Text, "[earlier image omitted due to upstream frame size limit]") {
		t.Fatalf("expected omitted historical image placeholder in prompt, got %q", lastMsg.Text)
	}
	if !strings.Contains(lastMsg.Text, "[attached image #") {
		t.Fatalf("expected retained image reference in prompt, got %q", lastMsg.Text)
	}
	keptImgs := lastMsg.SelectedContext.SelectedImages
	if len(keptImgs) == 0 || keptImgs[len(keptImgs)-1].Data != smallPNG {
		t.Fatalf("expected latest turn's smallPNG to be preserved as the final image, got count=%d", len(keptImgs))
	}

	// 3. Follow-up turn on the SAME session hits cached checkpoint using ONLY delta text,
	// without re-decoding or rejecting the >36 MiB historical images in messages.
	followUpBody := `{"model":"gemini-4-neon-1m","messages":[` +
		`{"role":"user","content":[{"type":"text","text":"turn1"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,` + opaque9MiB + `"}}]},` +
		`{"role":"assistant","content":"ack1"},` +
		`{"role":"user","content":[{"type":"text","text":"turn2"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,` + opaque9MiB + `"}}]},` +
		`{"role":"assistant","content":"ack2"},` +
		`{"role":"user","content":[{"type":"text","text":"turn3"},{"type":"image_url","image_url":{"url":"data:image/webp;base64,` + opaque9MiB + `"}}]},` +
		`{"role":"assistant","content":"ack3"},` +
		`{"role":"user","content":[{"type":"text","text":"latest"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + smallPNG + `"}}]},` +
		`{"role":"assistant","content":"ok"},` +
		`{"role":"user","content":"summarize please"}]}`
	rec3 := post("sess-cold", followUpBody)
	if rec3.Code != http.StatusOK {
		t.Fatalf("checkpoint follow-up with huge image history failed: %d %s", rec3.Code, rec3.Body.String())
	}
	cpRun := capturedRuns[len(capturedRuns)-1]
	if string(cpRun.ConversationState) != `{"turns":["ok"]}` || cpRun.Action.UserMessageAction.UserMessage.Text != "summarize please" {
		t.Fatalf("expected checkpoint resume with delta text only, got state=%s text=%q", string(cpRun.ConversationState), cpRun.Action.UserMessageAction.UserMessage.Text)
	}
}

func makeJPEGWithExifOrientation(t *testing.T, w, h int, orient uint16) []byte {
	t.Helper()
	// Left half red, right half blue so 90° CW (orient=6) puts red on top and blue on bottom.
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			if x < w/2 {
				img.SetRGBA(x, y, color.RGBA{R: 220, G: 20, B: 20, A: 255})
			} else {
				img.SetRGBA(x, y, color.RGBA{R: 20, G: 20, B: 220, A: 255})
			}
		}
	}
	var jpgBuf bytes.Buffer
	if err := jpeg.Encode(&jpgBuf, img, &jpeg.Options{Quality: 100}); err != nil {
		t.Fatal(err)
	}
	raw := jpgBuf.Bytes()
	if len(raw) < 2 || raw[0] != 0xFF || raw[1] != 0xD8 {
		t.Fatalf("unexpected JPEG header")
	}

	// Build minimal APP1 Exif segment (little-endian TIFF with 1 IFD0 entry: tag 0x0112 SHORT).
	var tiff bytes.Buffer
	tiff.WriteString("II")
	_ = binary.Write(&tiff, binary.LittleEndian, uint16(0x002A))
	_ = binary.Write(&tiff, binary.LittleEndian, uint32(8))      // IFD0 offset
	_ = binary.Write(&tiff, binary.LittleEndian, uint16(1))      // 1 entry
	_ = binary.Write(&tiff, binary.LittleEndian, uint16(0x0112)) // Orientation tag
	_ = binary.Write(&tiff, binary.LittleEndian, uint16(3))      // SHORT
	_ = binary.Write(&tiff, binary.LittleEndian, uint32(1))      // count = 1
	_ = binary.Write(&tiff, binary.LittleEndian, orient)         // orientation value
	_ = binary.Write(&tiff, binary.LittleEndian, uint16(0))      // padding
	_ = binary.Write(&tiff, binary.LittleEndian, uint32(0))      // next IFD offset = 0

	app1Payload := append([]byte("Exif\x00\x00"), tiff.Bytes()...)
	var out bytes.Buffer
	out.Write(raw[:2]) // SOI
	out.Write([]byte{0xFF, 0xE1})
	_ = binary.Write(&out, binary.BigEndian, uint16(len(app1Payload)+2))
	out.Write(app1Payload)
	out.Write(raw[2:])
	return out.Bytes()
}

func TestExifOrientationPreservedAndBulkHistoricalEviction(t *testing.T) {
	// 1. Landscape 400x200 JPEG with EXIF Orientation 6 (90° CW) must rotate to portrait 200x400
	//    with red on top and blue on bottom when compressed.
	exifJPG := makeJPEGWithExifOrientation(t, 400, 200, 6)
	att := cursor.ImageAttachment{
		DataBase64: base64.StdEncoding.EncodeToString(exifJPG),
		MimeType:   "image/jpeg",
		Width:      400,
		Height:     200,
	}
	shrunk, ok := tryCompressImage(att, 400, 55)
	if !ok {
		t.Fatal("expected quality-100 EXIF JPEG to compress smaller at quality 55")
	}
	if shrunk.Width != 200 || shrunk.Height != 400 {
		t.Fatalf("expected rotated portrait 200x400, got %dx%d", shrunk.Width, shrunk.Height)
	}
	decBytes, err := base64.StdEncoding.DecodeString(shrunk.DataBase64)
	if err != nil {
		t.Fatal(err)
	}
	decImg, _, err := image.Decode(bytes.NewReader(decBytes))
	if err != nil {
		t.Fatal(err)
	}
	topR, _, topB, _ := decImg.At(100, 50).RGBA()
	botR, _, botB, _ := decImg.At(100, 350).RGBA()
	if !(topR > topB && botB > botR) {
		t.Fatalf("expected red on top and blue on bottom after EXIF orient=6 rotation, got top=(R=%d,B=%d) bot=(R=%d,B=%d)", topR, topB, botR, botB)
	}

	// 2. Bulk historical eviction with 500 historical images must stay linear and retain latest 16.
	tinyPNG := makeTestPNGBase64(t, 1, 1)
	msgs := make([]ChatMessage, 0, 502)
	var histParts []map[string]any
	for i := 0; i < 500; i++ {
		histParts = append(histParts, map[string]any{
			"type":      "image_url",
			"image_url": map[string]string{"url": "data:image/png;base64," + tinyPNG},
		})
	}
	histRaw, _ := json.Marshal(histParts)
	msgs = append(msgs,
		ChatMessage{Role: "user", Content: histRaw},
		ChatMessage{Role: "assistant", Content: json.RawMessage(`"seen"`)},
		ChatMessage{Role: "user", Content: json.RawMessage(`[{"type":"text","text":"latest"},{"type":"image_url","image_url":{"url":"data:image/png;base64,` + makeTestPNGBase64(t, 4, 4) + `"}}]`)},
	)

	start := time.Now()
	_, prompt, kept, err := BuildPrompts(msgs, nil)
	elapsed := time.Since(start)
	if err != nil {
		t.Fatalf("BuildPrompts with 501 images failed: %v", err)
	}
	if len(kept) != maxImagesPerRequest {
		t.Fatalf("expected %d kept images, got %d", maxImagesPerRequest, len(kept))
	}
	if kept[len(kept)-1].Width != 4 || kept[len(kept)-1].Height != 4 {
		t.Fatalf("expected latest 4x4 image preserved last, got %+v", kept[len(kept)-1])
	}
	if strings.Count(prompt, "[earlier image omitted due to upstream frame size limit]") != 501-maxImagesPerRequest {
		t.Fatalf("unexpected omitted count in prompt: %d", strings.Count(prompt, "[earlier image omitted due to upstream frame size limit]"))
	}
	if elapsed > 2*time.Second {
		t.Fatalf("expected linear O(N) bulk eviction (<2s), took %v", elapsed)
	}
}

func TestAuthReLoginRequiredMapsToHTTP401(t *testing.T) {
	reloginErr := cursor.ErrAuthReLoginRequired
	opener := fakeOpener{
		fn: func(_ context.Context, _ *cursor.AgentClientMessage) (cursor.Stream, error) {
			return nil, reloginErr
		},
	}
	cat := cursor.NewModelCatalog(func(context.Context) ([]cursor.UsableModel, error) {
		return nil, reloginErr
	}, time.Minute)
	sm := cursor.NewSessionManager(opener, time.Minute)
	t.Cleanup(sm.Close)

	srv := NewServer(ServerConfig{
		AuthToken:    "test-tok",
		DefaultModel: "gemini-4-neon-high",
		Catalog:      cat,
		Sessions:     sm,
	})

	// 1. /v1/chat/completions returns HTTP 401 + cursor_relogin_required + agent login hint.
	req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewBufferString(`{"model":"gemini-4-neon-high","messages":[{"role":"user","content":"hi"}]}`))
	req.Header.Set("Authorization", "Bearer test-tok")
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusUnauthorized {
		t.Fatalf("chat completions expected 401, got %d: %s", rec.Code, rec.Body.String())
	}
	var env ErrorEnvelope
	if err := json.Unmarshal(rec.Body.Bytes(), &env); err != nil {
		t.Fatal(err)
	}
	if env.Error.Type != "authentication_error" || env.Error.Code != "cursor_relogin_required" || !strings.Contains(env.Error.Message, "agent login") {
		t.Fatalf("unexpected error envelope: %+v", env)
	}

	// 2. /v1/models also returns HTTP 401 when upstream Cursor session needs re-login.
	reqModels := httptest.NewRequest(http.MethodGet, "/v1/models", nil)
	reqModels.Header.Set("Authorization", "Bearer test-tok")
	recModels := httptest.NewRecorder()
	srv.ServeHTTP(recModels, reqModels)
	if recModels.Code != http.StatusUnauthorized {
		t.Fatalf("models expected 401, got %d: %s", recModels.Code, recModels.Body.String())
	}
}
