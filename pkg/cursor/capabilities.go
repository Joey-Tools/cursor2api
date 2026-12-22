package cursor

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"
)

// CapabilityStatus records whether an account supports a Cursor protocol feature.
type CapabilityStatus string

const (
	CapabilityUnknown   CapabilityStatus = ""
	CapabilitySupported CapabilityStatus = "supported"
	CapabilityFallback  CapabilityStatus = "fallback"
)

// AccountCapabilities tracks per-account protocol capabilities learned on this machine.
type AccountCapabilities struct {
	CustomSystemPrompt CapabilityStatus `json:"custom_system_prompt,omitempty"`
	UpdatedAt          time.Time        `json:"updated_at,omitempty"`
	LastError          string           `json:"last_error,omitempty"`
}

// CapabilityStore persists per-account capability state.
// Keeping this as a narrow interface allows standalone JSON persistence in cursor2api
// and DB/Redis account-metadata persistence when upstreamed into sub2api.
type CapabilityStore interface {
	Get(accountKey string) (AccountCapabilities, bool)
	Set(accountKey string, caps AccountCapabilities) error
	Delete(accountKey string) error
	ResetAll() error
	List() map[string]AccountCapabilities
}

// DefaultCapabilitiesFilePath returns the default per-machine capabilities file path.
func DefaultCapabilitiesFilePath() string {
	if xdg := strings.TrimSpace(os.Getenv("XDG_CONFIG_HOME")); xdg != "" {
		return filepath.Join(xdg, "cursor2api", "capabilities.json")
	}
	home, err := os.UserHomeDir()
	if err != nil || home == "" {
		return "capabilities.json"
	}
	return filepath.Join(home, ".config", "cursor2api", "capabilities.json")
}

type capabilitiesFileDoc struct {
	Version  int                            `json:"version"`
	Accounts map[string]AccountCapabilities `json:"accounts"`
}

// FileCapabilityStore persists per-account capabilities to a local JSON file
// and reloads external updates made by separate CLI processes.
type FileCapabilityStore struct {
	path string

	mu       sync.Mutex
	accounts map[string]AccountCapabilities
	modTime  time.Time
	size     int64
	loaded   bool
}

// NewFileCapabilityStore loads (or initializes) a FileCapabilityStore at path.
func NewFileCapabilityStore(path string) (*FileCapabilityStore, error) {
	if strings.TrimSpace(path) == "" {
		path = DefaultCapabilitiesFilePath()
	}
	s := &FileCapabilityStore{
		path:     path,
		accounts: make(map[string]AccountCapabilities),
	}
	if err := s.loadLocked(); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	return s, nil
}

// Path returns the backing JSON file path.
func (s *FileCapabilityStore) Path() string {
	return s.path
}

func (s *FileCapabilityStore) Get(accountKey string) (AccountCapabilities, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadIfChangedLocked()
	v, ok := s.accounts[accountKey]
	return v, ok
}

func (s *FileCapabilityStore) Set(accountKey string, caps AccountCapabilities) error {
	if strings.TrimSpace(accountKey) == "" {
		return nil
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadIfChangedLocked()
	s.accounts[accountKey] = caps
	return s.saveLocked()
}

func (s *FileCapabilityStore) Delete(accountKey string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadIfChangedLocked()
	delete(s.accounts, accountKey)
	return s.saveLocked()
}

func (s *FileCapabilityStore) ResetAll() error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.accounts = make(map[string]AccountCapabilities)
	return s.saveLocked()
}

func (s *FileCapabilityStore) List() map[string]AccountCapabilities {
	s.mu.Lock()
	defer s.mu.Unlock()
	_ = s.reloadIfChangedLocked()
	out := make(map[string]AccountCapabilities, len(s.accounts))
	for k, v := range s.accounts {
		out[k] = v
	}
	return out
}

func (s *FileCapabilityStore) reloadIfChangedLocked() error {
	info, err := os.Stat(s.path)
	if err != nil {
		if errors.Is(err, os.ErrNotExist) {
			if s.loaded {
				s.accounts = make(map[string]AccountCapabilities)
				s.modTime = time.Time{}
				s.size = 0
				s.loaded = false
			}
			return nil
		}
		return err
	}
	if s.loaded && info.ModTime().Equal(s.modTime) && info.Size() == s.size {
		return nil
	}
	return s.loadLocked()
}

func (s *FileCapabilityStore) loadLocked() error {
	info, err := os.Stat(s.path)
	if err != nil {
		return err
	}
	raw, err := os.ReadFile(s.path)
	if err != nil {
		return err
	}
	next := make(map[string]AccountCapabilities)
	if len(strings.TrimSpace(string(raw))) > 0 {
		var doc capabilitiesFileDoc
		if err := json.Unmarshal(raw, &doc); err != nil {
			return fmt.Errorf("parse capabilities file %q: %w", s.path, err)
		}
		if doc.Accounts != nil {
			next = doc.Accounts
		}
	}
	s.accounts = next
	s.modTime = info.ModTime()
	s.size = info.Size()
	s.loaded = true
	return nil
}

func (s *FileCapabilityStore) saveLocked() error {
	dir := filepath.Dir(s.path)
	if err := os.MkdirAll(dir, 0o700); err != nil {
		return fmt.Errorf("mkdir %q: %w", dir, err)
	}
	doc := capabilitiesFileDoc{
		Version:  1,
		Accounts: s.accounts,
	}
	out, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		return err
	}
	out = append(out, '\n')
	tmp := s.path + ".tmp"
	if err := os.WriteFile(tmp, out, 0o600); err != nil {
		return err
	}
	if err := os.Rename(tmp, s.path); err != nil {
		return err
	}
	if info, err := os.Stat(s.path); err == nil {
		s.modTime = info.ModTime()
		s.size = info.Size()
		s.loaded = true
	}
	return nil
}

// MemoryCapabilityStore is an in-memory CapabilityStore suitable for tests and ephemeral use.
type MemoryCapabilityStore struct {
	mu       sync.RWMutex
	accounts map[string]AccountCapabilities
}

func NewMemoryCapabilityStore() *MemoryCapabilityStore {
	return &MemoryCapabilityStore{accounts: make(map[string]AccountCapabilities)}
}

func (m *MemoryCapabilityStore) Get(accountKey string) (AccountCapabilities, bool) {
	m.mu.RLock()
	defer m.mu.RUnlock()
	v, ok := m.accounts[accountKey]
	return v, ok
}

func (m *MemoryCapabilityStore) Set(accountKey string, caps AccountCapabilities) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.accounts[accountKey] = caps
	return nil
}

func (m *MemoryCapabilityStore) Delete(accountKey string) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	delete(m.accounts, accountKey)
	return nil
}

func (m *MemoryCapabilityStore) ResetAll() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.accounts = make(map[string]AccountCapabilities)
	return nil
}

func (m *MemoryCapabilityStore) List() map[string]AccountCapabilities {
	m.mu.RLock()
	defer m.mu.RUnlock()
	out := make(map[string]AccountCapabilities, len(m.accounts))
	for k, v := range m.accounts {
		out[k] = v
	}
	return out
}

// AccountKey returns a stable, non-secret identifier for the active Cursor account + endpoint.
func (p *TokenProvider) AccountKey(ctx context.Context) string {
	st := p.Status(ctx)
	if st.Subject != "" {
		return st.Subject + "@" + st.Endpoint
	}
	if st.Email != "" {
		return st.Email + "@" + st.Endpoint
	}
	tok, err := p.AccessToken(ctx)
	if err == nil && tok != "" {
		sum := sha256.Sum256([]byte(tok))
		return "key:" + hex.EncodeToString(sum[:8]) + "@" + st.Endpoint
	}
	return "default@" + st.Endpoint
}

// IsCustomSystemPromptUnsupported reports whether err indicates that Cursor rejected
// AgentRunRequest.customSystemPrompt for the current account/team.
func IsCustomSystemPromptUnsupported(err error) bool {
	var ce *ConnectError
	if !errors.As(err, &ce) {
		return false
	}
	if ce.Code != "invalid_argument" && ce.Code != "permission_denied" {
		return false
	}
	msg := strings.ToLower(ce.Message)
	return strings.Contains(msg, "custom system prompt") &&
		(strings.Contains(msg, "not enabled") || strings.Contains(msg, "not allowed") || strings.Contains(msg, "disabled"))
}

// EmbedSystemPrompt formats system instructions cleanly at the top of a user message
// when falling back from AgentRunRequest.customSystemPrompt.
func EmbedSystemPrompt(systemPrompt, userText string) string {
	sys := strings.TrimSpace(systemPrompt)
	if sys == "" {
		return userText
	}
	if strings.TrimSpace(userText) == "" {
		return "<system_instructions>\n" + sys + "\n</system_instructions>"
	}
	return "<system_instructions>\n" + sys + "\n</system_instructions>\n\n" + userText
}
