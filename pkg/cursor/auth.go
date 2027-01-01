package cursor

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

const (
	DefaultEndpoint      = "https://api2.cursor.sh"
	DefaultClientVersion = "cli-2026.12.10-bbb5732"
	DefaultClientType    = "cli"
	refreshSkew          = 5 * time.Minute
)

// ErrAuthReLoginRequired indicates that the local Cursor session has expired or been
// signed out upstream and requires running `agent login` to obtain fresh credentials.
var ErrAuthReLoginRequired = errors.New("cursor session expired or signed out; run `agent login` to re-authenticate")

// authRefreshError distinguishes an explicit upstream invalidation (e.g. shouldLogout,
// HTTP 401/403, invalid_grant) from local refresh limitations (such as unsupported DPoP
// refresh tokens) so still-unexpired access tokens are only rejected early when upstream
// actually invalidated the session.
type authRefreshError struct {
	err             error
	upstreamRevoked bool
}

func (e *authRefreshError) Error() string { return e.err.Error() }
func (e *authRefreshError) Unwrap() error { return e.err }

// AuthConfig configures how Cursor credentials are loaded and refreshed.
type AuthConfig struct {
	APIKey         string
	AuthFile       string
	Endpoint       string
	ClientVersion  string
	ClientType     string
	GhostMode      bool
	PersistRefresh bool
	HTTPClient     *http.Client
	Now            func() time.Time
}

// AuthStatus summarizes credential state without exposing secret values.
type AuthStatus struct {
	Source          string    `json:"source"`
	AuthFile        string    `json:"auth_file,omitempty"`
	Endpoint        string    `json:"endpoint"`
	Subject         string    `json:"subject,omitempty"`
	Email           string    `json:"email,omitempty"`
	HasRefreshToken bool      `json:"has_refresh_token"`
	ExpiresAt       time.Time `json:"expires_at,omitempty"`
	Expired         bool      `json:"expired"`
	Error           string    `json:"error,omitempty"`
}

type authFilePayload struct {
	AccessToken    string `json:"accessToken"`
	RefreshToken   string `json:"refreshToken"`
	SelectedTeamID int64  `json:"selectedTeamId,omitempty"`
	TokenType      string `json:"tokenType,omitempty"`
}

type oauthRefreshRequest struct {
	GrantType    string `json:"grant_type"`
	RefreshToken string `json:"refresh_token"`
}

type oauthRefreshResponse struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ShouldLogout bool   `json:"shouldLogout"`
	Error        string `json:"error"`
	Description  string `json:"error_description"`
}

// TokenProvider loads, caches, and refreshes Cursor bearer tokens.
type TokenProvider struct {
	cfg        AuthConfig
	httpClient *http.Client
	now        func() time.Time

	mu             sync.Mutex
	source         string
	accessToken    string
	refreshToken   string
	expiresAt      time.Time
	lastDiskAccess string
	diskModTime    time.Time
	diskSize       int64
	hasDiskLoaded  bool
}

// DefaultAuthFilePath returns the default macOS/Unix Cursor CLI auth.json path.
func DefaultAuthFilePath() string {
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return ".cursor/auth.json"
	}
	return filepath.Join(home, ".cursor", "auth.json")
}

// NewTokenProvider constructs a TokenProvider with sensible defaults.
func NewTokenProvider(cfg AuthConfig) *TokenProvider {
	if strings.TrimSpace(cfg.Endpoint) == "" {
		cfg.Endpoint = DefaultEndpoint
	}
	cfg.Endpoint = strings.TrimRight(cfg.Endpoint, "/")
	if strings.TrimSpace(cfg.AuthFile) == "" {
		cfg.AuthFile = DefaultAuthFilePath()
	}
	if strings.TrimSpace(cfg.ClientVersion) == "" {
		cfg.ClientVersion = DefaultClientVersion
	}
	if strings.TrimSpace(cfg.ClientType) == "" {
		cfg.ClientType = DefaultClientType
	}
	httpClient := cfg.HTTPClient
	if httpClient == nil {
		httpClient = &http.Client{Timeout: 20 * time.Second}
	}
	now := cfg.Now
	if now == nil {
		now = time.Now
	}
	return &TokenProvider{
		cfg:        cfg,
		httpClient: httpClient,
		now:        now,
	}
}

// AccessToken returns a valid bearer token, reloading auth.json or refreshing via OAuth when needed.
func (p *TokenProvider) AccessToken(ctx context.Context) (string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if tok, ok := p.resolveStaticAPIKey(); ok {
		p.source = "env_or_config"
		p.accessToken = tok
		p.refreshToken = ""
		p.expiresAt = parseJWTExpiry(tok)
		return tok, nil
	}

	if p.accessToken != "" && !p.isExpiringLocked(p.expiresAt) {
		return p.accessToken, nil
	}

	if err := p.loadFromDiskLocked(); err != nil {
		return "", err
	}
	if p.accessToken != "" && !p.isExpiringLocked(p.expiresAt) {
		return p.accessToken, nil
	}

	if p.refreshToken == "" {
		if p.accessToken != "" && (p.expiresAt.IsZero() || p.now().Before(p.expiresAt)) {
			return p.accessToken, nil
		}
		return "", fmt.Errorf("%w: no refreshToken available", ErrAuthReLoginRequired)
	}

	if err := p.refreshOAuthLocked(ctx); err != nil {
		// If upstream explicitly invalidated the session (e.g. shouldLogout: true, HTTP 401/403,
		// or invalid_grant), surface the re-login error immediately instead of reusing a revoked token.
		var refreshErr *authRefreshError
		if errors.As(err, &refreshErr) && refreshErr.upstreamRevoked {
			return "", err
		}
		// For transient refresh failures or local-only limitations (e.g. unsupported DPoP refresh),
		// still allow the existing token while it has not strictly passed exp yet.
		if p.accessToken != "" && (p.expiresAt.IsZero() || p.now().Before(p.expiresAt)) {
			return p.accessToken, nil
		}
		return "", err
	}
	return p.accessToken, nil
}

// ForceRefresh reloads auth.json and refreshes via OAuth if the disk token matches the rejected token.
func (p *TokenProvider) ForceRefresh(ctx context.Context) (string, error) {
	p.mu.Lock()
	defer p.mu.Unlock()

	if tok, ok := p.resolveStaticAPIKey(); ok {
		return tok, nil
	}

	previous := p.accessToken
	if err := p.loadFromDiskLocked(); err != nil {
		return "", err
	}
	if p.accessToken != "" && p.accessToken != previous && !p.isExpiringLocked(p.expiresAt) {
		return p.accessToken, nil
	}
	if p.refreshToken == "" {
		return "", errors.New("cannot refresh cursor token: missing refreshToken")
	}
	if err := p.refreshOAuthLocked(ctx); err != nil {
		return "", err
	}
	return p.accessToken, nil
}

// Status inspects current credential metadata without returning any secret token strings.
func (p *TokenProvider) Status(_ context.Context) AuthStatus {
	p.mu.Lock()
	defer p.mu.Unlock()

	st := AuthStatus{
		Endpoint: p.cfg.Endpoint,
		AuthFile: p.cfg.AuthFile,
	}

	if tok, ok := p.resolveStaticAPIKey(); ok {
		st.Source = "env_or_config"
		populateClaims(&st, tok, p.now())
		return st
	}

	st.Source = "auth_file"
	if p.accessToken == "" {
		if err := p.loadFromDiskLocked(); err != nil {
			st.Error = err.Error()
			return st
		}
	} else {
		// Opportunistically pick up external auth.json updates without clobbering newer in-memory refreshed tokens.
		_ = p.loadFromDiskIfNewerLocked()
	}
	st.HasRefreshToken = p.refreshToken != ""
	populateClaims(&st, p.accessToken, p.now())
	return st
}

func (p *TokenProvider) resolveStaticAPIKey() (string, bool) {
	if k := strings.TrimSpace(p.cfg.APIKey); k != "" {
		return k, true
	}
	if k := strings.TrimSpace(os.Getenv("CURSOR_API_KEY")); k != "" {
		return k, true
	}
	if k := strings.TrimSpace(os.Getenv("GROK_BUILD_API_KEY")); k != "" {
		return k, true
	}
	return "", false
}

func (p *TokenProvider) isExpiringLocked(exp time.Time) bool {
	if exp.IsZero() {
		return false
	}
	return !p.now().Add(refreshSkew).Before(exp)
}

func (p *TokenProvider) loadFromDiskLocked() error {
	info, err := os.Stat(p.cfg.AuthFile)
	if err != nil {
		return fmt.Errorf("read cursor auth file %q: %w", p.cfg.AuthFile, err)
	}
	raw, err := os.ReadFile(p.cfg.AuthFile)
	if err != nil {
		return fmt.Errorf("read cursor auth file %q: %w", p.cfg.AuthFile, err)
	}
	var payload authFilePayload
	if err := json.Unmarshal(raw, &payload); err != nil {
		return fmt.Errorf("parse cursor auth file %q: %w", p.cfg.AuthFile, err)
	}
	diskAccess := strings.TrimSpace(payload.AccessToken)
	if diskAccess == "" {
		return fmt.Errorf("cursor auth file %q contains empty accessToken", p.cfg.AuthFile)
	}
	diskRefresh := strings.TrimSpace(payload.RefreshToken)
	diskExp := parseJWTExpiry(diskAccess)

	// If auth.json still holds the exact same accessToken we already loaded before
	// an in-memory OAuth refresh (when PersistRefresh is false), keep our refreshed
	// in-memory credentials. If auth.json changed to different credentials (e.g. an
	// external account switch or external refresh), always adopt the new disk tokens.
	if p.accessToken != "" && p.hasDiskLoaded && diskAccess == p.lastDiskAccess && p.accessToken != p.lastDiskAccess {
		p.diskModTime = info.ModTime()
		p.diskSize = info.Size()
		return nil
	}

	p.source = "auth_file"
	p.accessToken = diskAccess
	p.refreshToken = diskRefresh
	p.expiresAt = diskExp
	p.lastDiskAccess = diskAccess
	p.diskModTime = info.ModTime()
	p.diskSize = info.Size()
	p.hasDiskLoaded = true
	return nil
}

func (p *TokenProvider) loadFromDiskIfNewerLocked() error {
	info, err := os.Stat(p.cfg.AuthFile)
	if err != nil {
		return err
	}
	if p.hasDiskLoaded && info.ModTime().Equal(p.diskModTime) && info.Size() == p.diskSize {
		return nil
	}
	return p.loadFromDiskLocked()
}

func (p *TokenProvider) refreshOAuthLocked(ctx context.Context) error {
	if strings.HasPrefix(p.refreshToken, "session_rt_") {
		return fmt.Errorf("%w: DPoP refresh token cannot be refreshed by cursor2api", ErrAuthReLoginRequired)
	}

	reqBody, err := json.Marshal(oauthRefreshRequest{
		GrantType:    "refresh_token",
		RefreshToken: p.refreshToken,
	})
	if err != nil {
		return err
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, p.cfg.Endpoint+"/oauth/token", bytes.NewReader(reqBody))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("x-cursor-client-version", p.cfg.ClientVersion)
	req.Header.Set("x-cursor-client-type", p.cfg.ClientType)

	resp, err := p.httpClient.Do(req)
	if err != nil {
		return fmt.Errorf("refresh cursor oauth token: %w", err)
	}
	defer resp.Body.Close()

	body, err := io.ReadAll(io.LimitReader(resp.Body, 1<<20))
	if err != nil {
		return fmt.Errorf("read refresh response: %w", err)
	}

	var parsed oauthRefreshResponse
	_ = json.Unmarshal(body, &parsed)
	detail := strings.TrimSpace(parsed.Description)
	if detail == "" {
		detail = strings.TrimSpace(parsed.Error)
	}

	if parsed.ShouldLogout {
		if detail != "" {
			return &authRefreshError{
				err:             fmt.Errorf("%w (upstream shouldLogout: %s)", ErrAuthReLoginRequired, detail),
				upstreamRevoked: true,
			}
		}
		return &authRefreshError{
			err:             fmt.Errorf("%w (upstream returned shouldLogout=true)", ErrAuthReLoginRequired),
			upstreamRevoked: true,
		}
	}

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		msg := detail
		if msg == "" {
			msg = http.StatusText(resp.StatusCode)
		}
		if resp.StatusCode == http.StatusUnauthorized || resp.StatusCode == http.StatusForbidden || strings.EqualFold(parsed.Error, "invalid_grant") {
			return &authRefreshError{
				err:             fmt.Errorf("%w (HTTP %d: %s)", ErrAuthReLoginRequired, resp.StatusCode, msg),
				upstreamRevoked: true,
			}
		}
		return fmt.Errorf("refresh cursor oauth token failed (HTTP %d): %s", resp.StatusCode, msg)
	}
	if strings.TrimSpace(parsed.AccessToken) == "" {
		return errors.New("refresh cursor oauth token returned empty access_token")
	}

	p.accessToken = strings.TrimSpace(parsed.AccessToken)
	if strings.TrimSpace(parsed.RefreshToken) != "" {
		p.refreshToken = strings.TrimSpace(parsed.RefreshToken)
	}
	p.expiresAt = parseJWTExpiry(p.accessToken)

	if p.cfg.PersistRefresh && p.source == "auth_file" {
		_ = p.persistAuthFileLocked()
	}
	return nil
}

func (p *TokenProvider) persistAuthFileLocked() error {
	raw, err := os.ReadFile(p.cfg.AuthFile)
	if err != nil {
		return err
	}
	var doc map[string]any
	if err := json.Unmarshal(raw, &doc); err != nil {
		return err
	}
	doc["accessToken"] = p.accessToken
	if p.refreshToken != "" {
		doc["refreshToken"] = p.refreshToken
	}
	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	tmp := p.cfg.AuthFile + ".tmp"
	if err := os.WriteFile(tmp, out, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, p.cfg.AuthFile)
}

type jwtClaims struct {
	Exp   float64 `json:"exp"`
	Sub   string  `json:"sub"`
	Email string  `json:"email"`
}

func parseJWTClaims(token string) (jwtClaims, bool) {
	parts := strings.Split(token, ".")
	if len(parts) < 2 {
		return jwtClaims{}, false
	}
	decoded, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		decoded, err = base64.StdEncoding.DecodeString(parts[1])
		if err != nil {
			return jwtClaims{}, false
		}
	}
	var c jwtClaims
	if err := json.Unmarshal(decoded, &c); err != nil {
		return jwtClaims{}, false
	}
	return c, true
}

func parseJWTExpiry(token string) time.Time {
	c, ok := parseJWTClaims(token)
	if !ok || c.Exp <= 0 {
		return time.Time{}
	}
	return time.Unix(int64(c.Exp), 0).UTC()
}

func populateClaims(st *AuthStatus, token string, now time.Time) {
	c, ok := parseJWTClaims(token)
	if !ok {
		return
	}
	st.Subject = c.Sub
	st.Email = c.Email
	if c.Exp > 0 {
		st.ExpiresAt = time.Unix(int64(c.Exp), 0).UTC()
		st.Expired = !now.Before(st.ExpiresAt)
	}
}
