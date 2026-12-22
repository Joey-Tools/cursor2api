package main

import (
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"net/http"
	"os"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"time"

	"github.com/Joey-Tools/cursor2api/internal/openai"
	"github.com/Joey-Tools/cursor2api/pkg/cursor"
)

var version = "0.1.0-dev"

func main() {
	if len(os.Args) > 1 {
		switch os.Args[1] {
		case "serve":
			runServe(os.Args[2:])
			return
		case "models":
			runModels(os.Args[2:])
			return
		case "status":
			runStatus(os.Args[2:])
			return
		case "capability", "capabilities":
			runCapability(os.Args[2:])
			return
		case "version", "--version", "-v":
			fmt.Println("cursor2api", version)
			return
		case "help", "--help", "-h":
			printUsage()
			return
		}
	}
	// Default command is serve so flags can be passed directly (e.g. cursor2api --addr ...).
	runServe(os.Args[1:])
}

func printUsage() {
	fmt.Fprintf(os.Stderr, `cursor2api - Local OpenAI-compatible bridge for Cursor CLI / Grok Build quota

Usage:
  cursor2api [serve] [flags]               Start the local OpenAI-compatible HTTP server
  cursor2api models  [flags]               List usable Cursor models from api2.cursor.sh
  cursor2api status  [flags]               Check Cursor credential and capability status
  cursor2api capability show    [flags]    Show persisted per-account capability state
  cursor2api capability reprobe [flags]    Re-probe customSystemPrompt capability for the active account
  cursor2api capability reset   [flags]    Clear cached capability state (--all for all accounts)
  cursor2api version                       Print version

Environment variables:
  CURSOR2API_ADDR                Listen address (default: 127.0.0.1:8788)
  CURSOR2API_TOKEN               Bearer token required by clients (auto-loaded/generated at CURSOR2API_TOKEN_FILE if unset)
  CURSOR2API_TOKEN_FILE          Path to local bearer token file (default: ~/.config/cursor2api/token)
  CURSOR2API_AUTH_FILE           Path to Cursor auth.json (default: ~/.cursor/auth.json)
  CURSOR2API_CAPABILITIES_FILE   Per-machine capability state JSON (default: ~/.config/cursor2api/capabilities.json)
  CURSOR2API_ENDPOINT            Cursor API base URL (default: https://api2.cursor.sh)
  CURSOR2API_DEFAULT_MODEL       Fallback model ID (default: gemini-4-neon-high)
  CURSOR2API_EXPOSE_THINKING     Emit reasoning_content deltas (default: true)
  CURSOR2API_STREAM_IDLE_TIMEOUT Fail fast after upstream silence/heartbeat-only stall (default: 90s)
  CURSOR_API_KEY / GROK_BUILD_API_KEY  Optional direct Cursor bearer token override
`)
}

type commonFlags struct {
	authFile         string
	capabilitiesFile string
	endpoint         string
	clientVersion    string
	persistRefresh   bool
}

func registerCommonFlags(fs *flag.FlagSet) *commonFlags {
	cf := &commonFlags{}
	fs.StringVar(&cf.authFile, "auth-file", envOr("CURSOR2API_AUTH_FILE", cursor.DefaultAuthFilePath()), "Path to Cursor auth.json")
	fs.StringVar(&cf.capabilitiesFile, "capabilities-file", envOr("CURSOR2API_CAPABILITIES_FILE", cursor.DefaultCapabilitiesFilePath()), "Path to per-account capabilities JSON file")
	fs.StringVar(&cf.endpoint, "endpoint", envOr("CURSOR2API_ENDPOINT", cursor.DefaultEndpoint), "Cursor API endpoint URL")
	fs.StringVar(&cf.clientVersion, "client-version", envOr("CURSOR2API_CLIENT_VERSION", cursor.DefaultClientVersion), "x-cursor-client-version header")
	fs.BoolVar(&cf.persistRefresh, "persist-refresh", envBool("CURSOR2API_PERSIST_REFRESH", false), "Write refreshed OAuth tokens back to auth-file")
	return cf
}

func buildClient(cf *commonFlags) *cursor.Client {
	tokens := cursor.NewTokenProvider(cursor.AuthConfig{
		AuthFile:       cf.authFile,
		Endpoint:       cf.endpoint,
		ClientVersion:  cf.clientVersion,
		GhostMode:      true,
		PersistRefresh: cf.persistRefresh,
	})
	return cursor.NewClient(cursor.ClientConfig{
		Endpoint:      cf.endpoint,
		ClientVersion: cf.clientVersion,
		GhostMode:     true,
		Tokens:        tokens,
	})
}

func runServe(args []string) {
	fs := flag.NewFlagSet("serve", flag.ExitOnError)
	cf := registerCommonFlags(fs)
	addr := fs.String("addr", envOr("CURSOR2API_ADDR", "127.0.0.1:8788"), "HTTP listen address")
	token := fs.String("token", os.Getenv("CURSOR2API_TOKEN"), "Bearer token required by clients (auto-loaded/generated at --token-file if omitted)")
	tokenFile := fs.String("token-file", envOr("CURSOR2API_TOKEN_FILE", defaultTokenFilePath()), "Path to local bearer token file (0600) used when --token/CURSOR2API_TOKEN is empty")
	defaultModel := fs.String("default-model", envOr("CURSOR2API_DEFAULT_MODEL", cursor.DefaultModelID), "Default Cursor model ID")
	exposeThinking := fs.Bool("expose-thinking", envBool("CURSOR2API_EXPOSE_THINKING", true), "Expose thinking deltas as reasoning_content")
	pausedTTL := fs.Duration("paused-ttl", 10*time.Minute, "Max lifetime for a paused tool-call stream waiting for tool results")
	idleTimeoutDefault := 90 * time.Second
	if raw := strings.TrimSpace(os.Getenv("CURSOR2API_STREAM_IDLE_TIMEOUT")); raw != "" {
		if parsed, err := time.ParseDuration(raw); err == nil {
			idleTimeoutDefault = parsed
		}
	}
	streamIdleTimeout := fs.Duration("stream-idle-timeout", idleTimeoutDefault, "Fail fast if upstream Cursor sends no substantive event (excluding heartbeats) for this duration (0 disables)")
	_ = fs.Parse(args)

	authToken := strings.TrimSpace(*token)
	if authToken == "" {
		loaded, created, err := loadOrCreateTokenFile(*tokenFile)
		if err != nil {
			log.Fatalf("resolve bearer token from %q: %v (or pass --token / CURSOR2API_TOKEN)", *tokenFile, err)
		}
		authToken = loaded
		if created {
			log.Printf("generated local bearer token at %s (mode 0600)", *tokenFile)
		} else {
			log.Printf("loaded local bearer token from %s", *tokenFile)
		}
	}

	client := buildClient(cf)
	capStore, err := cursor.NewFileCapabilityStore(cf.capabilitiesFile)
	if err != nil {
		log.Fatalf("load capabilities file %q: %v", cf.capabilitiesFile, err)
	}
	catalog := cursor.NewModelCatalog(client.GetUsableModels, 5*time.Minute)
	sessions := cursor.NewSessionManager(client, *pausedTTL, capStore)
	sessions.SetStreamIdleTimeout(*streamIdleTimeout)
	sessions.SetLogger(log.Printf)
	defer sessions.Close()

	srvHandler := openai.NewServer(openai.ServerConfig{
		AuthToken:      authToken,
		DefaultModel:   *defaultModel,
		ExposeThinking: *exposeThinking,
		Catalog:        catalog,
		Sessions:       sessions,
		AuthStatusFunc: client.TokenProvider().Status,
		AccountKeyFunc: client.TokenProvider().AccountKey,
		Logger:         log.Printf,
	})

	httpSrv := &http.Server{
		Addr:              *addr,
		Handler:           srvHandler,
		ReadHeaderTimeout: 15 * time.Second,
	}

	errCh := make(chan error, 1)
	go func() {
		log.Printf("cursor2api %s listening on http://%s (default_model=%s, endpoint=%s)", version, *addr, *defaultModel, cf.endpoint)
		if err := httpSrv.ListenAndServe(); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- err
		}
		close(errCh)
	}()

	sigCh := make(chan os.Signal, 1)
	signal.Notify(sigCh, syscall.SIGINT, syscall.SIGTERM)

	select {
	case err := <-errCh:
		if err != nil {
			log.Fatalf("server error: %v", err)
		}
	case sig := <-sigCh:
		log.Printf("received %s, shutting down...", sig)
		ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		_ = httpSrv.Shutdown(ctx)
	}
}

func runModels(args []string) {
	fs := flag.NewFlagSet("models", flag.ExitOnError)
	cf := registerCommonFlags(fs)
	filter := fs.String("filter", "", "Case-insensitive substring filter on model ID or display name")
	asJSON := fs.Bool("json", false, "Output raw JSON")
	_ = fs.Parse(args)

	client := buildClient(cf)
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()

	models, err := client.GetUsableModels(ctx)
	if err != nil {
		log.Fatalf("GetUsableModels failed: %v", err)
	}

	needle := strings.ToLower(strings.TrimSpace(*filter))
	filtered := make([]cursor.UsableModel, 0, len(models))
	for _, m := range models {
		if needle != "" {
			hay := strings.ToLower(m.ModelID + " " + m.DisplayName + " " + strings.Join(m.Aliases, " "))
			if !strings.Contains(hay, needle) {
				continue
			}
		}
		filtered = append(filtered, m)
	}

	if *asJSON {
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(filtered)
		return
	}

	for _, m := range filtered {
		aliasStr := ""
		if len(m.Aliases) > 0 {
			aliasStr = " (aliases: " + strings.Join(m.Aliases, ", ") + ")"
		}
		fmt.Printf("%-36s %s%s\n", m.ModelID, m.DisplayName, aliasStr)
	}
}

func runStatus(args []string) {
	fs := flag.NewFlagSet("status", flag.ExitOnError)
	cf := registerCommonFlags(fs)
	_ = fs.Parse(args)

	client := buildClient(cf)
	ctx := context.Background()
	st := client.TokenProvider().Status(ctx)
	accountKey := client.TokenProvider().AccountKey(ctx)

	out := map[string]any{
		"auth":              st,
		"account_key":       accountKey,
		"capabilities_file": cf.capabilitiesFile,
	}
	if capStore, err := cursor.NewFileCapabilityStore(cf.capabilitiesFile); err == nil {
		if caps, ok := capStore.Get(accountKey); ok {
			out["account_capabilities"] = caps
		}
	}

	enc := json.NewEncoder(os.Stdout)
	enc.SetIndent("", "  ")
	_ = enc.Encode(out)
	if st.Error != "" {
		os.Exit(1)
	}
}

func runCapability(args []string) {
	sub := "show"
	rest := args
	if len(args) > 0 && !strings.HasPrefix(args[0], "-") {
		sub = args[0]
		rest = args[1:]
	}

	fs := flag.NewFlagSet("capability "+sub, flag.ExitOnError)
	cf := registerCommonFlags(fs)
	modelFlag := fs.String("model", envOr("CURSOR2API_DEFAULT_MODEL", cursor.DefaultModelID), "Model ID to use for live reprobe")
	resetAll := fs.Bool("all", false, "Reset recorded capabilities for all accounts")
	_ = fs.Parse(rest)

	capStore, err := cursor.NewFileCapabilityStore(cf.capabilitiesFile)
	if err != nil {
		log.Fatalf("load capabilities file %q: %v", cf.capabilitiesFile, err)
	}

	client := buildClient(cf)
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()
	accountKey := client.TokenProvider().AccountKey(ctx)

	switch sub {
	case "show", "list":
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{
			"capabilities_file": cf.capabilitiesFile,
			"active_account":    accountKey,
			"accounts":          capStore.List(),
		})
	case "reprobe", "upgrade":
		catalog := cursor.NewModelCatalog(client.GetUsableModels, 5*time.Minute)
		sessions := cursor.NewSessionManager(client, time.Minute, capStore)
		defer sessions.Close()
		model := catalog.Resolve(ctx, *modelFlag, cursor.DefaultModelID)
		caps, err := sessions.ProbeCustomSystemPrompt(ctx, accountKey, model)
		if err != nil {
			log.Fatalf("reprobe failed: %v", err)
		}
		enc := json.NewEncoder(os.Stdout)
		enc.SetIndent("", "  ")
		_ = enc.Encode(map[string]any{
			"capabilities_file": cf.capabilitiesFile,
			"account":           accountKey,
			"model":             model.ModelID,
			"capabilities":      caps,
		})
	case "reset":
		if *resetAll {
			if err := capStore.ResetAll(); err != nil {
				log.Fatalf("reset all capabilities: %v", err)
			}
			fmt.Printf("Cleared all recorded capabilities in %s\n", cf.capabilitiesFile)
			return
		}
		if err := capStore.Delete(accountKey); err != nil {
			log.Fatalf("reset capability for %s: %v", accountKey, err)
		}
		fmt.Printf("Cleared recorded capabilities for %s in %s\n", accountKey, cf.capabilitiesFile)
	default:
		log.Fatalf("unknown capability subcommand %q (expected: show, reprobe, reset)", sub)
	}
}

func envOr(key, fallback string) string {
	if v := strings.TrimSpace(os.Getenv(key)); v != "" {
		return v
	}
	return fallback
}

func envBool(key string, fallback bool) bool {
	v := strings.ToLower(strings.TrimSpace(os.Getenv(key)))
	switch v {
	case "1", "true", "yes", "on":
		return true
	case "0", "false", "no", "off":
		return false
	default:
		return fallback
	}
}

func defaultTokenFilePath() string {
	return filepath.Join(filepath.Dir(cursor.DefaultCapabilitiesFilePath()), "token")
}

func loadOrCreateTokenFile(path string) (token string, created bool, err error) {
	if raw, readErr := os.ReadFile(path); readErr == nil {
		if tok := strings.TrimSpace(string(raw)); tok != "" {
			return tok, false, nil
		}
	} else if !errors.Is(readErr, os.ErrNotExist) {
		return "", false, readErr
	}

	var b [24]byte
	if _, err := rand.Read(b[:]); err != nil {
		return "", false, err
	}
	tok := hex.EncodeToString(b[:])
	if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
		return "", false, err
	}
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, []byte(tok+"\n"), 0o600); err != nil {
		return "", false, err
	}
	if err := os.Rename(tmp, path); err != nil {
		return "", false, err
	}
	return tok, true, nil
}
