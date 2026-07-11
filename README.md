# ⚡ Olympus

A **featherweight, LM Studio-style local LLM studio** written in Rust with a
[Slint](https://slint.dev) GUI. Pull open-source GGUF models from the Hugging
Face Hub, chat with them locally, and serve them over an **OpenAI-compatible
HTTP API** — all from one small native binary.

- **Tiny footprint** — native Rust + Slint (no Electron, no Chromium, no
  Python). The UI idles at a few tens of MB; total memory is essentially
  just the quantized model you load.
- **Fast** — inference runs on [candle](https://github.com/huggingface/candle)
  with quantized (Q4_K_M etc.) GGUF weights, streaming tokens as they decode.
- **Everything is a config file** — every setting lives in one TOML file
  (`config.toml`). The GUI's Settings page is just an editor for it.
- **Server-grade headless mode** — `olympus serve` runs the API without any
  GUI, reloads config on `SIGHUP`, and fits nicely in a container.

## Features

| Area | What you get |
|---|---|
| Model library | Curated registry of small open models (Qwen 2.5, Llama 3.2, SmolLM2, TinyLlama, Mistral 7B) + any custom GGUF via config |
| Pulling | Streaming downloads with progress, resume (HTTP Range), HF mirrors and gated-repo tokens |
| Inference | CPU-friendly quantized inference (llama & qwen2 GGUF architectures), chat templates (ChatML, Llama 2/3, Mistral, Gemma, Zephyr), repeat penalty, stop strings, seeding |
| API | `POST /v1/chat/completions` (SSE streaming + non-streaming), `POST /v1/completions`, `GET /v1/models`, `GET /health` — drop-in for OpenAI clients |
| Management API | `GET /api/status`, `GET /api/models`, `POST /api/models/{id}/pull`, `…/load`, `…/unload`, `DELETE /api/models/{id}` |
| Context memory | Long-term semantic memory per chat model, backed by an embedded LanceDB database — see [Context memory](#context-memory) |
| GUI | Model manager with progress bars, streaming chat playground, server control panel, Memory page, live TOML settings editor |
| Security | Optional Bearer-token auth, configurable CORS |

## Prerequisites

**One-command setup — Linux & macOS:**

```bash
./scripts/install-prereqs.sh              # current stable Rust + system packages
./scripts/install-prereqs.sh --previous   # pin Rust to the previous stable (latest − 1)
./scripts/install-prereqs.sh --dry-run    # show what would be installed
```

**One-command setup — Windows** (PowerShell; installs the VS 2022 Build
Tools C++ workload via winget/Chocolatey and Rust via rustup):

```powershell
powershell -ExecutionPolicy Bypass -File scripts\install-prereqs.ps1            # current stable
powershell -ExecutionPolicy Bypass -File scripts\install-prereqs.ps1 -Previous  # latest − 1
powershell -ExecutionPolicy Bypass -File scripts\install-prereqs.ps1 -DryRun    # preview only
```

Both scripts install everything below using **stable versions only**: system
packages come from your distro's stable repositories (or Microsoft's stable
Build Tools channel on Windows), and Rust comes from rustup's *stable*
channel (never beta/nightly). The `--previous` / `-Previous` flag pins the
newest patch release of the previous stable minor instead. The Linux script
detects apt/dnf/pacman/zypper/apk; macOS uses the Xcode Command Line Tools.
Both are idempotent and verify the result (compiler present, fontconfig
headers findable on Linux, Rust ≥ 1.85 and on a stable release).

Prefer manual setup? Here is what it installs:

**Build-time (all platforms)**

- **Rust** stable toolchain via [rustup](https://rustup.rs) — 1.85+ recommended (developed and tested with 1.94).
- **A C compiler** — gcc or clang on Linux/macOS, MSVC Build Tools on Windows. (Used by the `tokenizers` regex engine and the TLS stack; there is **no** cmake, Python, or CUDA requirement.)
- **`protoc`** (the Protocol Buffers compiler) — required by `lancedb`'s build script (context memory's embedded vector store). On Fedora/RHEL the well-known `.proto` includes ship in a *separate* `protobuf-devel` package from the `protoc` binary itself (`protobuf-compiler`) — both are needed.

**Build-time (Linux only)**

Slint's text rendering links against fontconfig/freetype, so the dev headers and `pkg-config` must be present, alongside `protoc`:

```bash
# Debian / Ubuntu
sudo apt install build-essential pkg-config libfontconfig1-dev protobuf-compiler

# Fedora
sudo dnf install gcc pkg-config fontconfig-devel protobuf-compiler protobuf-devel

# Arch
sudo pacman -S base-devel pkgconf fontconfig protobuf
```

macOS needs the Xcode Command Line Tools (`xcode-select --install`) plus `brew install protobuf`; Windows needs the MSVC Build Tools plus `protoc` (see the installer script, or `winget install Google.Protobuf`).

**Run-time**

- **GUI mode (Linux)**: a desktop session (X11 or Wayland), OpenGL/EGL drivers, `libxkbcommon`, and system fonts. These are loaded dynamically at startup — nothing extra is needed on a normal desktop install. macOS and Windows need nothing extra.
- **Headless mode** (`olympus serve`): none of the above — it runs fine in a bare container.
- **Network**: outbound HTTPS to `huggingface.co` (or the mirror set in `download.hf_endpoint`) to pull models. Gated repos additionally need `download.hf_token`. Once models are on disk, Olympus runs fully offline.
- **Hardware**: CPU only, no GPU required. RAM roughly equals the GGUF file you load plus a small overhead — from ~0.6 GB (Qwen 2.5 0.5B Q4) up to ~5 GB (Mistral 7B Q4). The app itself idles under ~20 MB.
- **Disk**: enough space under `models.dir` for the models you pull (see sizes in `olympus list`).

## Quick start

```bash
# build (release strongly recommended for inference speed)
cargo build --release

# launch the GUI
./target/release/olympus

# …or go fully headless
./target/release/olympus pull qwen2.5-0.5b-instruct
./target/release/olympus serve --model qwen2.5-0.5b-instruct --port 1998
```

Talk to it with any OpenAI client:

```bash
curl http://127.0.0.1:1998/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen2.5-0.5b-instruct",
    "messages": [{"role": "user", "content": "Write a haiku about Rust."}],
    "stream": true
  }'
```

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:1998/v1", api_key="unused")
r = client.chat.completions.create(
    model="qwen2.5-0.5b-instruct",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(r.choices[0].message.content)
```

## Configuration

Olympus reads **one TOML file** and nothing else. Resolution order:

1. `--config <path>`
2. `./config.toml`
3. `~/.olympus/config.toml` (auto-created with defaults on first run)

See [`config.example.toml`](config.example.toml) for the full annotated
reference. Highlights:

| Section | Settings |
|---|---|
| `[server]` | `host`, `port`, `autostart`, `api_key`, `cors_allowed_origins`, `auto_load_on_request`, `max_queue` |
| `[models]` | `dir`, `default_model`, `[[models.custom]]` entries for any GGUF on the Hub |
| `[inference]` | `context_length`, `temperature`, `top_p`, `max_tokens`, `repeat_penalty`, `repeat_last_n`, `seed`, `threads`, `system_prompt`, `stop` |
| `[download]` | `hf_endpoint` (mirrors), `hf_token` (gated repos), `resume`, `timeout_secs` |
| `[memory]` | `enabled`, `dir`, `embedding_model`, `top_k`, `min_score`, `[[memory.custom_embedding_models]]` |
| `[ui]` | `width`, `height`, `accent` color |
| `[log]` | tracing filter, e.g. `olympus=debug` |

Apply changes at runtime:

- **GUI**: Settings page → *Save & apply* (or *Reload from disk*).
- **Headless**: `kill -HUP <pid>`.

### Adding your own model

Any GGUF with a `llama` or `qwen2` architecture works:

```toml
[[models.custom]]
id = "my-hermes"
repo = "NousResearch/Hermes-2-Pro-Llama-3-8B-GGUF"
file = "Hermes-2-Pro-Llama-3-8B-Q4_K_M.gguf"
tokenizer_repo = "NousResearch/Hermes-2-Pro-Llama-3-8B"
template = "chatml"
```

`tokenizer_repo` is the repo containing the model's `tokenizer.json`
(usually the original, non-GGUF repo). For gated repos set
`download.hf_token`.

## Context memory

Olympus can give each chat model **long-term semantic memory**: every chat
turn is embedded with a small local sentence-embedding model and stored in
an embedded [LanceDB](https://lancedb.com) database (a Rust-native vector
store — no separate server process, just a directory on disk). On future
requests, the most relevant past turns for that specific model are retrieved
by similarity and merged into the system prompt automatically. Memory is
per-model (each chat model id gets its own LanceDB table) and accumulates
across all sessions until you clear it.

Enable it in `config.toml` (or the GUI's **Memory** page):

```toml
[memory]
enabled = true
dir = "~/.olympus/lancedb"
embedding_model = "bge-small-en-v1.5"  # ~130 MB, downloaded like any other model
top_k = 5
min_score = 0.0
```

Then, from the Memory page, click **Setup context memory** — this pulls the
embedding model (if not already on disk) and opens the database. From then
on, `/v1/chat/completions` and the GUI chat page both retrieve and store
memory transparently; `/v1/completions` (raw prompts) is unaffected. The
Memory page also shows a per-model turn count and a **Clear** button.

Switching `embedding_model` after memory has been recorded changes the
vector dimension, so existing tables become incompatible — clear a model's
memory before switching embedders for it.

## CLI

```
olympus              # GUI
olympus serve        # headless API server (--port/--host/--model overrides)
olympus pull <id>    # download a model
olympus list         # show registry + download state
olympus --config x.toml …   # use a specific config file
```

## API summary

| Method & path | Description |
|---|---|
| `GET /health` | liveness + loaded model (never requires auth) |
| `GET /v1/models` | downloaded models, OpenAI list format |
| `POST /v1/chat/completions` | chat, `"stream": true` for SSE chunks |
| `POST /v1/completions` | raw text completion |
| `GET /api/status` | engine/queue/download status |
| `GET /api/models` | full registry with download/load state |
| `POST /api/models/{id}/pull` | start a background download |
| `POST /api/models/{id}/load` / `…/unload` | manage the in-memory model |
| `DELETE /api/models/{id}` | remove a model from disk |

With `server.api_key` set, all endpoints except `/health` require
`Authorization: Bearer <key>`.

## Architecture

```
┌───────────┐   ┌──────────────┐   ┌────────────────────────┐
│ Slint GUI │   │ axum HTTP    │   │ engine thread          │
│ (main     │──▶│ server       │──▶│ candle GGUF runner     │
│  thread)  │   │ /v1 + /api   │   │ (one model in memory,  │
└───────────┘   └──────────────┘   │  streaming generation) │
      │                ▲           └────────────────────────┘
      ▼                │
┌─────────────────────────────┐
│ tokio runtime: downloads,   │
│ config reload, server tasks │
└─────────────────────────────┘
```

Both the GUI and the HTTP server submit jobs to a single engine thread that
owns the loaded model, so only one copy of the weights is ever resident.
Dropped HTTP connections cancel generation automatically.

When context memory is enabled, a second worker thread owns a small BERT
embedding model, and chat turns are additionally read from / written to an
embedded LanceDB database (`src/memory/`) — see [Context memory](#context-memory).

## License

MIT
