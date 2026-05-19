# codex-proxy

A lightweight local proxy that enables [OpenAI Codex CLI](https://github.com/openai/codex) to work with any OpenAI-compatible API provider (One-API, New-API, etc.) that only supports the Chat Completions endpoint.

## Problem

Codex CLI v0.1+ exclusively uses the [Responses API](https://platform.openai.com/docs/api-reference/responses) (`/v1/responses`) via WebSocket and HTTP. Third-party OpenAI-compatible providers (One-API, LiteLLM, etc.) only implement `/v1/chat/completions`. This makes Codex unusable with these providers.

## Solution

codex-proxy sits between Codex CLI and your upstream provider, performing real-time protocol conversion:

```
Codex CLI ──WebSocket/HTTP──▶ codex-proxy (localhost:15800)
                                    │
                          Protocol Conversion
                    Responses API → Chat Completions
                                    │
                                    ▼
                         Upstream Provider (/v1/chat/completions)
```

## Features

- **WebSocket support** — handles Codex's primary WebSocket transport for lowest latency
- **HTTP SSE fallback** — also handles POST `/v1/responses` with Server-Sent Events
- **Streaming** — full streaming support, token-by-token
- **Tool calls** — complete function calling / tool use conversion
- **One-API index bug workaround** — handles the common One-API bug where tool_call argument chunks are sent with incorrect index values
- **Lightweight** — single Python file, ~25MB memory footprint
- **Zero config for Codex** — just set `openai_base_url` in Codex config

## Quick Start

### Prerequisites

- Python 3.10+
- An OpenAI-compatible API endpoint (One-API, New-API, LiteLLM, etc.)

### Install

```bash
git clone https://github.com/youruser/codex-proxy.git
cd codex-proxy
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### Run

```bash
python proxy.py --port 15800 --upstream http://your-api:port/v1 --api-key sk-your-key
```

### Configure Codex

Edit `~/.codex/config.toml`:

```toml
model = "gpt-4.1"
provider = "openai"
openai_base_url = "http://127.0.0.1:15800/v1"
```

Set your API key:

```bash
export OPENAI_API_KEY="sk-your-key"
```

### Test

```bash
cd /tmp && mkdir test && cd test && git init
codex exec "create hello.py that prints hello world" --sandbox workspace-write
```

## Usage

```
usage: proxy.py [-h] [--port PORT] [--host HOST] [--upstream UPSTREAM]
                [--api-key API_KEY] [--debug]

Codex Responses→Chat Completions Proxy

options:
  -h, --help           show this help message and exit
  --port PORT          Listen port (default: 15800)
  --host HOST          Listen address (default: 127.0.0.1)
  --upstream UPSTREAM  Upstream Chat Completions API base URL
  --api-key API_KEY    Default API key for upstream
  --debug              Enable debug logging
```

## Systemd Service (Linux)

```bash
cp codex-proxy.service ~/.config/systemd/user/
# Edit the service file to set your --upstream and --api-key
systemctl --user daemon-reload
systemctl --user enable --now codex-proxy
```

## Protocol Conversion Details

### Request Conversion (Responses → Chat Completions)

| Responses API | Chat Completions |
|---|---|
| `instructions` | System message |
| `input` (array of items) | `messages` array |
| `input[].type = "function_call"` | Assistant message with `tool_calls` |
| `input[].type = "function_call_output"` | `role: "tool"` message |
| `max_output_tokens` | `max_tokens` |
| `tools` (function type) | `tools` |

### Response Conversion (Chat Completions → Responses API Events)

| Chat Completions Chunk | Responses API Event |
|---|---|
| `delta.content` | `response.output_text.delta` |
| `delta.tool_calls[].function.name` | `response.output_item.added` (function_call) |
| `delta.tool_calls[].function.arguments` | `response.function_call_arguments.delta` |
| `finish_reason: "stop"` | `response.completed` |

## Known Limitations

- Does not support image/audio input (multimodal)
- Does not support `web_search` or `file_search` built-in tools (only function tools)
- Reasoning/thinking tokens are not forwarded (model-dependent)
- Non-streaming mode is supported but rarely used by Codex

## One-API Compatibility Notes

This proxy includes a workaround for a common One-API streaming bug where tool_call argument chunks are sent with `index: 1` instead of `index: 0`. The proxy detects orphaned indices (no id/name) and merges them into the correct tool call.

## License

MIT
