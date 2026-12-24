# cursor2api

Local, zero-dependency Go bridge that exposes your local Cursor CLI / Grok Build subscription (`https://api2.cursor.sh`, including `gemini-4-neon-*`) as a standard OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`) for GitHub Copilot Desktop, Copilot CLI, and future `sub2api` integration.

## Features

- **Direct HTTP/2 Connect+JSON upstream**: Speaks `agent.v1.AgentService/GetUsableModels` and bidirectional `agent.v1.AgentService/Run` directly using Go's standard library (zero external Go dependencies).
- **Session & fork prefix-cache reuse**: Caches completed turn `ConversationCheckpointUpdate` snapshots and KV blobs keyed by `(account, model, systemPrompt, tools, conversationPrefixHash)` alongside `X-Client-Session-Id`. Same-session follow-ups reuse the upstream `conversationId` and cached state (sending only delta user turns), while forked sessions clone the parent checkpoint under a fresh `conversationId` to preserve prefix caching and report `usage.prompt_tokens_details.cached_tokens`.
- **Full structured tool-calling fidelity & built-in bridging**: Runs tool-enabled requests in Cursor `AgentModeAgent` (`1`, Ask mode `2` only when tools are disabled), handles all `InteractionQuery`, allowlist prechecks, and `ExecServerMessage` variants (including `shellStream` + `execClientControlMessage.streamClose` and generic `throw` fallback) without stalling, transparently bridges Cursor built-in `Shell`/`Read` (`shellStreamArgs`, `shellArgs`, `readArgs`, `redactedReadArgs`) directly to client `bash`/`view` tools when declared, maps all other OpenAI `tools` to Cursor `McpToolDefinition`s, batches parallel tool calls using `ToolRequestsListed` + checkpoint `pendingToolCalls`, hot-continues the live HTTP/2 stream on `role: "tool"` results, and guards against heartbeat-only upstream stalls via `--stream-idle-timeout` (`CURSOR2API_STREAM_IDLE_TIMEOUT`, default `90s`).
- **Per-account `customSystemPrompt` capability probing & fallback**: Prefers native `AgentRunRequest.customSystemPrompt`. If an account rejects it (`Custom system prompt is not enabled`), `cursor2api` records the downgrade per account (`<subject>@<endpoint>`) in `~/.config/cursor2api/capabilities.json` and seamlessly retries with `<system_instructions>` embedded in the user message. Users can manually upgrade at any time by re-probing (`cursor2api capability reprobe` or `POST /v1/capabilities/reprobe`).
- **1M context & reasoning effort routing**: Resolves `gemini-4-neon` + OpenAI `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) directly to `gemini-4-neon-{low,medium,high,xhigh}`, and supports `-1m` suffixes (e.g. `gemini-4-neon-1m`, `gemini-4-neon-xhigh-1m`) and Cursor bracket syntax (`gemini-4-neon[context=1m,effort=high]`) to enable `maxMode: true` + `context=1m`.
- **Vision / image input**: Forwards base64 `data:image/{png,jpeg,gif,webp};base64,...` attachments in both user messages (`UserMessage.selectedContext.selectedImages`) and tool results (`McpImageContent`) with automatic dimension decoding, transparent downscaling/JPEG compression for oversized decodable screenshots, oldest-historical-image eviction on cold multi-turn replays so long vision sessions never permanently wedge on the 32 MiB upstream Connect frame cap, and lazy full-history skipping on hot tool-call continuations and checkpoint hits; remote `http(s)://` image URLs are rejected to prevent SSRF.
- **Upstream-ready layout for `sub2api`**: Core auth, protocol framing, capability store, model catalog, and session state machine live in `pkg/cursor` with zero HTTP-server or database coupling, matching `sub2api`'s `backend/internal/pkg/<provider>` pattern.

## Prerequisites

- macOS (or Linux) with Go 1.24+
- An authenticated Cursor CLI (`agent status`) or `CURSOR_API_KEY` / `GROK_BUILD_API_KEY`

## Quick Start

```bash
# Build
go build -o ~/.local/bin/cursor2api ./cmd/cursor2api

# Verify credentials and available Gemini Neon models
cursor2api status
cursor2api models --filter neon

# Start locally on 127.0.0.1:8788
export CURSOR2API_TOKEN="$(openssl rand -hex 24)"
cursor2api serve --addr 127.0.0.1:8788
```

### Persistent macOS Install (`launchd`)

Each Mac (for example P62J and Joey's Mac mini) can run its own independent local `cursor2api` instance:

```bash
./scripts/install-macos.sh
```

This builds `~/.local/bin/cursor2api`, generates a local bearer token at `~/.config/cursor2api/token` (`0600`), and installs `~/Library/LaunchAgents/io.github.joey-tools.cursor2api.plist` listening on `127.0.0.1:8788`.

## GitHub Copilot Desktop / CLI BYOK Setup

### GitHub Copilot Desktop App

GitHub Copilot Desktop manages custom providers in its own Settings UI (`Settings → Model Providers`, stored in `~/.copilot/data.db` and macOS Keychain rather than `providers.json`). Add an **OpenAI-compatible** provider with:

- **Base URL**: `http://127.0.0.1:8788/v1`
- **Wire API**: `completions` (Chat Completions)
- **API Key**: contents of `~/.config/cursor2api/token` (`pbcopy < ~/.config/cursor2api/token`)
- **Model ID**: `gemini-4-neon-1m` (1M context window) or `gemini-4-neon` (300K default); `gemini-4-neon-{low,medium,high,xhigh}-1m` are also listed on `/v1/models`
- **Max Prompt / Output Tokens**: `1000000` / `65536` for `-1m` (or `260000` / `32768` for 300K)
- **Vision / Image Input**: enabled

### GitHub Copilot CLI (`~/.copilot/providers.json`)

Add `cursor2api` to `~/.copilot/providers.json` (preserving any existing `providers` / `models` entries):

```json
{
  "providers": [
    {
      "name": "cursor2api",
      "type": "openai",
      "wireApi": "completions",
      "baseUrl": "http://127.0.0.1:8788/v1",
      "apiKey": "<contents of ~/.config/cursor2api/token>"
    }
  ],
  "models": [
    {
      "id": "gemini-4-neon-1m",
      "provider": "cursor2api",
      "modelId": "gemini-4-neon",
      "wireModel": "gemini-4-neon-1m",
      "maxPromptTokens": 1000000,
      "maxOutputTokens": 65536,
      "capabilities": {
        "supports": {
          "vision": true
        }
      }
    },
    {
      "id": "gemini-4-neon",
      "provider": "cursor2api",
      "modelId": "gemini-4-neon",
      "wireModel": "gemini-4-neon",
      "maxPromptTokens": 260000,
      "maxOutputTokens": 32768,
      "capabilities": {
        "supports": {
          "vision": true
        }
      }
    }
  ]
}
```

Then run `copilot --model cursor2api/gemini-4-neon-1m` (or select it via `/model`).

## Per-Account Capability Management (`customSystemPrompt`)

Each machine persists account capabilities in `~/.config/cursor2api/capabilities.json` (overridable via `--capabilities-file` or `CURSOR2API_CAPABILITIES_FILE`):

```bash
# Inspect recorded capabilities
cursor2api capability show

# Manually upgrade by re-probing whether Cursor now enables customSystemPrompt
cursor2api capability reprobe

# Or trigger a live re-probe against the running daemon
curl -X POST http://127.0.0.1:8788/v1/capabilities/reprobe \
  -H "Authorization: Bearer $(cat ~/.config/cursor2api/token)"

# Clear cached capability state (re-probes lazily on the next request)
cursor2api capability reset
```

## Compatibility with `codex-delegate`

`cursor2api` operates purely at the local HTTP LLM inference layer (`127.0.0.1:8788` and `~/.config/cursor2api/`). It does not modify `~/.cursor/mcp.json`, `~/.grok/`, `~/.codex-delegate/`, or `~/.copilot/data.db`, and preserves structured OpenAI tool calls so GitHub Copilot Desktop can invoke `codex-delegate` via `bash` or stdio MCP without interference.

## Development & Tests

```bash
gofmt -l .
go vet ./...
go test -race -v ./...
```
