package openai

import (
	"bytes"
	"context"
	"encoding/json"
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
	if len(list.Data) != 3 || list.Data[0].ID != "gemini-4-neon-high" || list.Data[1].ID != "gemini-4-neon" || list.Data[2].ID != "gemini-4-neon-xhigh" {
		t.Fatalf("unexpected model list: %+v", list.Data)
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
	if lastReq.McpTools != nil || lastReq.Action.UserMessageAction.UserMessage.Mode != 1 {
		t.Fatalf("expected no tools & Ask mode for tool_choice=none, got tools=%v mode=%d", lastReq.McpTools, lastReq.Action.UserMessageAction.UserMessage.Mode)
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
