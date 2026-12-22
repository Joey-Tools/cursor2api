# cursor2api

Local, zero-dependency Go bridge that exposes your local Cursor CLI / Grok Build subscription (`https://api2.cursor.sh`, including `gemini-4-neon-*`) as a standard OpenAI-compatible HTTP API (`/v1/models`, `/v1/chat/completions`) for GitHub Copilot Desktop, Copilot CLI, and future `sub2api` integration.

## Features

- **Direct HTTP/2 Connect+JSON upstream**: Speaks `agent.v1.AgentService/GetUsableModels` and bidirectional `agent.v1.AgentService/Run` directly using Go's standard library (zero external Go dependencies).
- **Full structured tool-calling fidelity**: Maps OpenAI `tools` to Cursor `McpToolDefinition`s, intercepts `mcpArgs` tool invocations, pauses the live HTTP/2 stream, and hot-continues the exact same turn when the client posts back `role: "tool"` results (with automatic stateless fallback if a paused stream expires). Built-in Cursor tools (`shell`, `read`, `write`, `grep`, etc.) are rejected so the client retains full control over local execution.
- **Per-account `customSystemPrompt` capability probing & fallback**: Prefers native `AgentRunRequest.customSystemPrompt`. If an account rejects it (`Custom system prompt is not enabled`), `cursor2api` records the downgrade per account (`<subject>@<endpoint>`) in `~/.config/cursor2api/capabilities.json` and seamlessly retries with `<system_instructions>` embedded in the user message. Users can manually upgrade at any time by re-probing (`cursor2api capability reprobe` or `POST /v1/capabilities/reprobe`).
- **Reasoning effort & alias routing**: Resolves `gemini-4-neon` + OpenAI `reasoning_effort` (`low`, `medium`, `high`, `xhigh`) directly to `gemini-4-neon-{low,medium,high,xhigh}`.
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
      "id": "gemini-4-neon",
      "provider": "cursor2api",
      "modelId": "gemini-4-neon",
      "wireModel": "gemini-4-neon",
      "maxPromptTokens": 200000,
      "maxOutputTokens": 32768
    },
    {
      "id": "gemini-4-neon-xhigh",
      "provider": "cursor2api",
      "modelId": "gemini-4-neon",
      "wireModel": "gemini-4-neon-xhigh",
      "maxPromptTokens": 200000,
      "maxOutputTokens": 32768
    }
  ]
}
```

Then restart GitHub Copilot Desktop (or CLI) and select `cursor2api/gemini-4-neon` from the model picker (or run `copilot --model cursor2api/gemini-4-neon`).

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
