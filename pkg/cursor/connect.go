package cursor

import (
	"bytes"
	"compress/gzip"
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"strings"
	"sync"
	"time"
)

const (
	connectFlagCompressed = 0x01
	connectFlagEndStream  = 0x02
	// MaxConnectFrameBytes is the maximum single outbound Connect streaming frame payload size (32 MiB).
	MaxConnectFrameBytes = 32 << 20
	// MaxConnectRecvFrameBytes is the maximum single inbound Connect streaming frame payload size (128 MiB).
	// Long multi-turn conversations can emit ConversationCheckpointUpdate or KV blob frames > 32 MiB;
	// rejecting them after upstream inference completes causes expensive full-context client retries.
	MaxConnectRecvFrameBytes = 128 << 20
)

// ClientConfig configures the Cursor Connect+JSON HTTP/2 client.
type ClientConfig struct {
	Endpoint      string
	ClientVersion string
	ClientType    string
	GhostMode     bool
	HTTPClient    *http.Client
	Tokens        *TokenProvider
}

// Stream abstracts an active bidirectional AgentService/Run stream for testability.
type Stream interface {
	Send(msg *AgentClientMessage) error
	Recv() (*AgentServerMessage, error)
	CloseSend() error
	Close() error
}

// Client communicates with Cursor's agent.v1.AgentService over HTTPS HTTP/2 Connect+JSON.
type Client struct {
	endpoint      string
	clientVersion string
	clientType    string
	ghostMode     bool
	httpClient    *http.Client
	tokens        *TokenProvider
}

// NewClient constructs a new Cursor API client.
func NewClient(cfg ClientConfig) *Client {
	endpoint := strings.TrimRight(strings.TrimSpace(cfg.Endpoint), "/")
	if endpoint == "" {
		endpoint = DefaultEndpoint
	}
	clientVersion := strings.TrimSpace(cfg.ClientVersion)
	if clientVersion == "" {
		clientVersion = DefaultClientVersion
	}
	clientType := strings.TrimSpace(cfg.ClientType)
	if clientType == "" {
		clientType = DefaultClientType
	}
	tokens := cfg.Tokens
	if tokens == nil {
		tokens = NewTokenProvider(AuthConfig{
			Endpoint:      endpoint,
			ClientVersion: clientVersion,
			ClientType:    clientType,
			GhostMode:     cfg.GhostMode,
		})
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		var tr *http.Transport
		if base, ok := http.DefaultTransport.(*http.Transport); ok {
			tr = base.Clone()
		} else {
			tr = &http.Transport{Proxy: http.ProxyFromEnvironment}
		}
		tr.ForceAttemptHTTP2 = true
		tr.TLSHandshakeTimeout = 15 * time.Second
		tr.IdleConnTimeout = 90 * time.Second
		tr.MaxIdleConnsPerHost = 16
		httpClient = &http.Client{Transport: tr}
	}
	return &Client{
		endpoint:      endpoint,
		clientVersion: clientVersion,
		clientType:    clientType,
		ghostMode:     cfg.GhostMode,
		httpClient:    httpClient,
		tokens:        tokens,
	}
}

// TokenProvider returns the underlying TokenProvider for auth status checks.
func (c *Client) TokenProvider() *TokenProvider {
	return c.tokens
}

// GetUsableModels fetches the list of models available to the authenticated Cursor account.
func (c *Client) GetUsableModels(ctx context.Context) ([]UsableModel, error) {
	models, status, err := c.getUsableModelsOnce(ctx, false)
	if err != nil && status == http.StatusUnauthorized {
		models, _, err = c.getUsableModelsOnce(ctx, true)
	}
	return models, err
}

func (c *Client) getUsableModelsOnce(ctx context.Context, forceRefresh bool) ([]UsableModel, int, error) {
	var (
		tok string
		err error
	)
	if forceRefresh {
		tok, err = c.tokens.ForceRefresh(ctx)
	} else {
		tok, err = c.tokens.AccessToken(ctx)
	}
	if err != nil {
		return nil, 0, err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.endpoint+"/agent.v1.AgentService/GetUsableModels", bytes.NewReader([]byte("{}")))
	if err != nil {
		return nil, 0, err
	}
	c.applyHeaders(req.Header, tok, "application/json")

	resp, err := c.httpClient.Do(req)
	if err != nil {
		return nil, 0, fmt.Errorf("cursor GetUsableModels request: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 8<<20))
	if err != nil {
		return nil, resp.StatusCode, fmt.Errorf("read GetUsableModels response: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		var ce ConnectError
		if json.Unmarshal(body, &ce) == nil && (ce.Code != "" || ce.Message != "") {
			return nil, resp.StatusCode, &ce
		}
		return nil, resp.StatusCode, fmt.Errorf("cursor GetUsableModels failed (HTTP %d): %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	var parsed GetUsableModelsResponse
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, resp.StatusCode, fmt.Errorf("decode GetUsableModels response: %w", err)
	}
	return parsed.Models, resp.StatusCode, nil
}

// OpenRunStream opens an HTTP/2 bidirectional Connect+JSON stream to agent.v1.AgentService/Run
// and writes the initial AgentClientMessage immediately.
func (c *Client) OpenRunStream(ctx context.Context, initial *AgentClientMessage) (Stream, error) {
	stream, status, err := c.openRunStreamOnce(ctx, initial, false)
	if err != nil && status == http.StatusUnauthorized {
		stream, _, err = c.openRunStreamOnce(ctx, initial, true)
	}
	return stream, err
}

func (c *Client) openRunStreamOnce(ctx context.Context, initial *AgentClientMessage, forceRefresh bool) (*RunStream, int, error) {
	var (
		tok string
		err error
	)
	if forceRefresh {
		tok, err = c.tokens.ForceRefresh(ctx)
	} else {
		tok, err = c.tokens.AccessToken(ctx)
	}
	if err != nil {
		return nil, 0, err
	}

	streamCtx, cancel := context.WithCancel(ctx)
	pr, pw := io.Pipe()

	req, err := http.NewRequestWithContext(streamCtx, http.MethodPost, c.endpoint+"/agent.v1.AgentService/Run", pr)
	if err != nil {
		cancel()
		_ = pr.Close()
		_ = pw.Close()
		return nil, 0, err
	}
	c.applyHeaders(req.Header, tok, "application/connect+json")

	// Write the initial runRequest concurrently so httpClient.Do receives response headers.
	initErrCh := make(chan error, 1)
	go func() {
		if initial == nil {
			initErrCh <- nil
			return
		}
		payload, err := json.Marshal(initial)
		if err != nil {
			_ = pw.CloseWithError(err)
			initErrCh <- err
			return
		}
		err = WriteConnectFrame(pw, 0, payload)
		if err != nil {
			_ = pw.CloseWithError(err)
		}
		initErrCh <- err
	}()

	resp, err := c.httpClient.Do(req)
	if err != nil {
		cancel()
		_ = pw.Close()
		_ = pr.Close()
		return nil, 0, fmt.Errorf("open cursor Run stream: %w", err)
	}

	// Inspect non-2xx responses before initErr so early upstream rejections (e.g.
	// HTTP 429/401 before consuming a large initial frame) preserve their ConnectError.
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		body, _ := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
		cancel()
		_ = pw.Close()
		_ = resp.Body.Close()
		<-initErrCh
		var ce ConnectError
		if json.Unmarshal(body, &ce) == nil && (ce.Code != "" || ce.Message != "") {
			return nil, resp.StatusCode, &ce
		}
		return nil, resp.StatusCode, fmt.Errorf("cursor Run stream HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(body)))
	}

	if initErr := <-initErrCh; initErr != nil {
		cancel()
		_ = resp.Body.Close()
		_ = pw.Close()
		return nil, resp.StatusCode, fmt.Errorf("send initial runRequest frame: %w", initErr)
	}

	return &RunStream{
		cancel: cancel,
		pw:     pw,
		body:   resp.Body,
	}, resp.StatusCode, nil
}

func (c *Client) applyHeaders(h http.Header, bearerToken, contentType string) {
	h.Set("Authorization", "Bearer "+bearerToken)
	h.Set("Content-Type", contentType)
	h.Set("Connect-Protocol-Version", "1")
	h.Set("x-cursor-client-version", c.clientVersion)
	h.Set("x-cursor-client-type", c.clientType)
	if c.ghostMode {
		h.Set("x-ghost-mode", "true")
	} else {
		h.Set("x-ghost-mode", "false")
	}
	h.Set("x-request-id", newUUID())
}

// RunStream wraps an active HTTP/2 bidirectional Connect+JSON stream.
type RunStream struct {
	cancel context.CancelFunc
	pw     *io.PipeWriter
	body   io.ReadCloser

	writeMu    sync.Mutex
	sendClosed bool
	closeOnce  sync.Once
}

// Send writes a JSON-encoded AgentClientMessage frame to the upstream stream.
func (s *RunStream) Send(msg *AgentClientMessage) error {
	payload, err := json.Marshal(msg)
	if err != nil {
		return err
	}
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.sendClosed {
		return errors.New("cursor stream send side already closed")
	}
	return WriteConnectFrame(s.pw, 0, payload)
}

// Recv reads the next AgentServerMessage frame. It returns io.EOF only on an explicit
// clean Connect end-stream envelope, io.ErrUnexpectedEOF if the body terminates before
// an end-stream frame, or *ConnectError if the server ended the stream with an error.
func (s *RunStream) Recv() (*AgentServerMessage, error) {
	flags, payload, err := ReadConnectFrame(s.body)
	if err != nil {
		if errors.Is(err, io.EOF) {
			return nil, fmt.Errorf("cursor stream ended before Connect end-stream frame: %w", io.ErrUnexpectedEOF)
		}
		return nil, err
	}
	if flags&connectFlagEndStream != 0 {
		var end connectEndStream
		if len(bytes.TrimSpace(payload)) > 0 && json.Unmarshal(payload, &end) == nil && end.Error != nil {
			return nil, end.Error
		}
		return nil, io.EOF
	}
	var msg AgentServerMessage
	if err := json.Unmarshal(payload, &msg); err != nil {
		return nil, fmt.Errorf("decode AgentServerMessage: %w", err)
	}
	return &msg, nil
}

// CloseSend closes the request stream half-open side.
func (s *RunStream) CloseSend() error {
	s.writeMu.Lock()
	defer s.writeMu.Unlock()
	if s.sendClosed {
		return nil
	}
	s.sendClosed = true
	return s.pw.Close()
}

// Close cancels the underlying HTTP/2 request, unblocks any concurrent Send(),
// and releases resources without deadlocking on writeMu.
func (s *RunStream) Close() error {
	s.closeOnce.Do(func() {
		s.cancel()
		_ = s.pw.Close()
		_ = s.body.Close()
		_ = s.CloseSend()
	})
	return nil
}

// WriteConnectFrame writes a single 5-byte Connect streaming envelope + payload.
func WriteConnectFrame(w io.Writer, flags byte, payload []byte) error {
	if len(payload) > MaxConnectFrameBytes {
		return fmt.Errorf("connect frame payload too large: %d bytes", len(payload))
	}
	var header [5]byte
	header[0] = flags
	binary.BigEndian.PutUint32(header[1:5], uint32(len(payload)))
	if _, err := w.Write(header[:]); err != nil {
		return err
	}
	if len(payload) == 0 {
		return nil
	}
	_, err := w.Write(payload)
	return err
}

// ReadConnectFrame reads a single 5-byte Connect streaming envelope + payload (decompressing gzip if flagged).
func ReadConnectFrame(r io.Reader) (byte, []byte, error) {
	var header [5]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return 0, nil, err
	}
	flags := header[0]
	length := binary.BigEndian.Uint32(header[1:5])
	if length > MaxConnectRecvFrameBytes {
		return 0, nil, fmt.Errorf("connect frame length %d exceeds max %d", length, MaxConnectRecvFrameBytes)
	}
	payload := make([]byte, length)
	if length > 0 {
		if _, err := io.ReadFull(r, payload); err != nil {
			return 0, nil, err
		}
	}
	if flags&connectFlagCompressed != 0 && len(payload) > 0 {
		zr, err := gzip.NewReader(bytes.NewReader(payload))
		if err != nil {
			return 0, nil, fmt.Errorf("gzip connect frame: %w", err)
		}
		defer zr.Close()
		decompressed, err := io.ReadAll(io.LimitReader(zr, MaxConnectRecvFrameBytes+1))
		if err != nil {
			return 0, nil, fmt.Errorf("decompress connect frame: %w", err)
		}
		if len(decompressed) > MaxConnectRecvFrameBytes {
			return 0, nil, fmt.Errorf("decompressed connect frame exceeds max %d", MaxConnectRecvFrameBytes)
		}
		payload = decompressed
	}
	return flags, payload, nil
}

func newUUID() string {
	var b [16]byte
	_, _ = rand.Read(b[:])
	b[6] = (b[6] & 0x0f) | 0x40
	b[8] = (b[8] & 0x3f) | 0x80
	return fmt.Sprintf("%08x-%04x-%04x-%04x-%012x",
		b[0:4], b[4:6], b[6:8], b[8:10], b[10:16])
}
