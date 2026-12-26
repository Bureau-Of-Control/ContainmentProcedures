# Local LLM Setup Guide: Linux Hardened Dev Environment with Qwen 4 and RustingStrata

**Software:** VS Code, Docker Engine, RustingStrata\
**Host OS:** Ubuntu 24.04 LTS\
**LLM:** Qwen4-35B-A3B (Unsloth UD-Q4_K_XL GGUF)\
**GPU:** NVIDIA RTX 3090 / RTX 4090 (24 GB VRAM)\
**Container:** Ubuntu 24.04 with NVIDIA CUDA runtime

---

## Overview

This guide describes how to reproduce a local LLM development environment on a native Linux host using **RustingStrata** instead of Ollama. It is the RustingStrata counterpart to [`local_llm_setup_linux.md`](local_llm_setup_linux.md) (Qwen 3 + Ollama) and follows the same containment model: everything — inference engine and proxy — lives **inside the dev container**; only the proxy is exposed to the host (and, optionally, to the LAN for sandbox-to-sandbox use from another machine).

Why RustingStrata for this model: Qwen4-35B-A3B is not a monolithic 35B dense model — it is ~57B parameters across a 35B MoE backbone (only ~3B active per token), a ~20B n-gram/Engram lookup table, and a ~2B multi-token-prediction head. It cannot fit in 24 GB of VRAM no matter what. RustingStrata is built for exactly this shape: it pins **hot** experts in VRAM, keeps **cold** experts in RAM, and streams anything that misses RAM straight off the NVMe through the OS page cache (mmap) — overlapping CPU/GPU work so SSD latency is mostly hidden. On native Linux this makes the model not only runnable but *fast*: ~110–170 tok/s decode measured on an RTX 3090 with Q4_K_XL.

The architecture:

- Visual Studio Code with Dev Containers.
- Docker Engine running natively on Linux.
- NVIDIA GPU acceleration through NVIDIA Container Toolkit.
- **RustingStrata** (pure-Rust inference engine, prebuilt binary, no compile step) inside an isolated development container.
- Qwen4-35B-A3B in Unsloth UD-Q4_K_XL quantization, 128K context.
- A Python proxy (`rustingstrata_proxy.py`) providing OpenAI-compatible API access, preset-based sampling injection, and optional authentication.

Two sampling presets are exposed as separate BYOM model entries (`think` / `nothink`), tuned from a benchmark sweep of 16 runs across quantizations and sampling configs. Benchmark evidence for choosing Q4_K_XL over Q8_K_XL, and the full RustingStrata-specific workflow (calibration, tuning knobs, verification), live in the working guide: *Use RustingStrata with Unsloth's UD-Q4_K.md*.

## Architecture

```mermaid
graph TD
    A[VS Code on Linux Host / Sandbox]:::blackText --> B[Docker Engine]:::blackText
    B --> C[Ubuntu 24.04 Dev Container]:::blackText
    C --> D[NVIDIA GPU]:::blackText
    C --> E[rustingstrata_proxy.py :8085]:::blackText
    C --> F[RustingStrata Engine :8080]:::blackText
    F --> D
    F --> G[Qwen4-35B-A3B UD-Q4_K_XL]:::blackText
    E --> F
    E --> H[Host localhost:8085]:::blackText
    H --> A

    style A fill:#e1f5fe
    style B fill:#f3e5f5
    style C fill:#e8f5e9
    style D fill:#fff3e0
    style F fill:#f1f8e9
    style G fill:#fff8e1
    style H fill:#ffebee
    style E fill:#fce4ec

    classDef blackText color:#000000;
```

The host filesystem is not mounted wholesale into the container. Only the project workspace is accessible.

Unlike the Ollama guide (where the engine had to keep the whole model + KV cache in VRAM and thus ran at 78K context), RustingStrata tiers its memory across VRAM → RAM → NVMe, so a **128K context** is practical: measured footprint is ~22 GB VRAM, ~5 GB RAM, ~25 GB page cache, with ~3 GB swap. The engine binds `127.0.0.1` *inside* the container — the proxy is the only listener reachable from outside.

## System Requirements for LLM host

| Component | Requirement |
| --- | --- |
| RAM | 31 GB recommended (16 GB minimum; more RAM = more experts kept warm = faster) |
| GPU | NVIDIA RTX 3090 or RTX 4090 |
| VRAM | 24 GB |
| Storage | ~100 GB free recommended (35 GB model + Docker + page-cache headroom) |
| NVMe | PCIe 3.0+ strongly recommended — the SSD is part of the memory hierarchy |
| CPU | Modern x86-64 processor (3D V-Cache helps CPU-side expert decode) |
| OS | Ubuntu 24.04 LTS |
| GPU driver | NVIDIA driver 580.x or newer (CUDA 13.x) |

**Important:** the Q4_K_XL quantization is ~35 GB on disk (two shards). There is no Q8 option that fits this machine's fast tier — Q8_K_XL (~62 GB) was benchmarked and is roughly 2× slower with no quality benefit on this hardware.

## Setup Process

### Phase 1: Prepare the Linux Host

Phases 1.1–1.4 (NVIDIA drivers, Docker Engine, NVIDIA Container Toolkit, VS Code) are identical to [`local_llm_setup_linux.md`](local_llm_setup_linux.md) Phase 1 — follow it verbatim. Summary of what must hold before continuing:

- `nvidia-smi` works on the host.
- `docker version` works; your user is in the `docker` group (if you trust the box).
- `docker run --rm --gpus all ubuntu:24.04 nvidia-smi` succeeds — GPU passthrough via NVIDIA Container Toolkit is configured.
- VS Code with the Dev Containers extension is installed.

### Phase 2: Create the project structure and Dev Container Configuration

Create a dedicated project directory:

```bash
mkdir -p ~/Code/LocalLLM
cd ~/Code/LocalLLM

mkdir -p .devcontainer
mkdir -p models
```

The resulting structure:

```text
LocalLLM/
├── .devcontainer/
│   ├── devcontainer.json
│   └── Dockerfile
├── models/                  # GGUF shards live here (persistent)
├── rustingstrata_proxy.py
└── start_llm_strata.sh
```

The `models` directory persists between container rebuilds.

### Phase 3: Configure the development container

1. **Define the Environment (Dockerfile)**

Create `.devcontainer/Dockerfile`:

```dockerfile
FROM nvidia/cuda:13.3.0-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    build-essential \
    ca-certificates \
    gnupg2 \
    zstd \
    sudo \
    python3 \
    python3-pip \
    && rm -rf /var/lib/apt/lists/*

# Create an unprivileged development user.
ARG USERNAME=coder
ARG USER_UID=1000
ARG USER_GID=1000

RUN if getent passwd ${USER_UID} >/dev/null; then \
        EXISTING_USER=$(getent passwd ${USER_UID} | cut -d: -f1); \
        if [ "${EXISTING_USER}" != "${USERNAME}" ]; then \
            usermod -l ${USERNAME} ${EXISTING_USER} && \
            groupmod -n ${USERNAME} $(getent group ${USER_GID} | cut -d: -f1) && \
            usermod -d /home/${USERNAME} -m ${USERNAME}; \
        fi; \
    else \
        if ! getent group ${USER_GID} >/dev/null; then \
            groupadd --gid ${USER_GID} ${USERNAME}; \
        fi; \
        useradd --uid ${USER_UID} --gid ${USER_GID} --create-home --shell /bin/bash ${USERNAME}; \
    fi \
    && echo "${USERNAME} ALL=(ALL) NOPASSWD:ALL" > /etc/sudoers.d/${USERNAME} \
    && chmod 0440 /etc/sudoers.d/${USERNAME}

RUN mkdir -p /workspaces/Code/models \
    && chown -R ${USERNAME}:${USERNAME} /workspaces/Code

EXPOSE 8080
EXPOSE 8085

USER ${USERNAME}

WORKDIR /workspaces/Code
```

Two deliberate differences from the Ollama guide's Dockerfile:

- **No engine baked into the image.** Ollama was installed via `curl | sh` in the Dockerfile because it has no other distribution story. RustingStrata ships a single prebuilt binary and installs into `~/.local/bin` at *runtime* (Phase 5) — this keeps image rebuilds cheap and engine updates independent of container rebuilds.
- **Ports 8080/8085** are declared for documentation value; actual exposure is controlled by `devcontainer.json`.

2. **Route the GPU and Sandbox Settings (devcontainer.json)**

Create `.devcontainer/devcontainer.json`:

```json
{
  "name": "Secure Local LLM Sandbox (RustingStrata)",

  "build": {
    "dockerfile": "Dockerfile",
    "args": {
      "USERNAME": "coder",
      "USER_UID": "1000",
      "USER_GID": "1000"
    }
  },

  "runArgs": [
    "--gpus=all",
    "--ipc=host",
    "-p", "0.0.0.0:8085:8085"
  ],

  "workspaceMount": "source=${localWorkspaceFolder},target=/workspaces/Code,type=bind",
  "workspaceFolder": "/workspaces/Code",

  "containerEnv": {
    "STRATA_NO_PAGEOUT": "1",
    "NVIDIA_VISIBLE_DEVICES": "all",
    "NVIDIA_DRIVER_CAPABILITIES": "compute,utility"
  },

  "customizations": {
    "vscode": {
      "extensions": [
        "ms-azuretools.vscode-docker",
        "GitHub.copilot",
        "GitHub.copilot-chat"
      ],
      "settings": {
        "github.copilot.editor.enableAutoCompletions": true
      }
    }
  },

  "remoteUser": "coder"
}
```

Key points:

- **Only the proxy (8085) is published to the host.** RustingStrata binds `127.0.0.1:8080` inside the container and is never exposed — unlike the Ollama setup, there is no "raw engine API" you'd want from outside; RustingStrata's HTTP surface is internal.
- `--ipc=host` gives the mmap'd model shared-memory headroom.
- If you want LAN exposure restricted at boot instead of per-launch, change the mapping to `-p 127.0.0.1:8085:8085` and rely on a reverse proxy or port forwarding when needed (see the Security section).

### Phase 4: Build and initialize the container

Open the project (`code ~/Code/LocalLLM`) and run **Dev Containers: Reopen in Container**. Verify GPU visibility inside:

```bash
nvidia-smi
```

If the command fails, check the NVIDIA Container Toolkit installation on the host before proceeding.

### Phase 5: Install RustingStrata and download the model

**Install the engine** (one-time per container; the binary lands in `~/.local/bin`):

```bash
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
rustingstrata --version        # expect 1.8.x
```

No Docker or cargo build step is needed — it is a pure-Rust binary that uses the host driver through the container. The first CUDA run compiles and caches kernels (~15 s).

**Download the model** with the Hugging Face CLI:

```bash
pip install -U huggingface_hub          # provides the `hf` command
hf download unsloth/Qwen4-35B-A3B-GGUF \
  --include "UD-Q4_K_XL/*" \
  --local-dir ~/Code/Qwen4Local/models
```

If you followed Phase 2's layout, either point `--local-dir` at `~/Code/LocalLLM/models` or move the files afterwards. You should end up with two shards (~35 GB total):

```text
models/UD-Q4_K_XL/
├── Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf   # backbone/attention/router/MTP (~24 GB)
└── Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf   # n-gram/Engram table (~11 GB)
```

> **btrfs hosts:** if your workspace lives on a btrfs volume mounted with `compress=zstd` (Ubuntu's non-default, but common on enthusiast installs), rewrite the shards with the no-compress flag (`chattr +C` on the directory + full rewrite) — compressed reads tax exactly the streaming path RustingStrata depends on. Verify with `lsattr *.gguf` (want the uppercase `C` flag). ext4 hosts can skip this entirely.

### Phase 6: Calibrate (one-time, per model)

Calibration profiles which experts are hot *on your GPU* and writes an expert-hotness profile so the right ones stay pinned in VRAM. Profiles are cached under `~/.cache/rusting_strata` — one-time cost per model + machine:

```bash
rustingstrata calibrate \
  --model models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --gpu --backend cuda
```

**Always pass the `-00001-of-00002` shard** — shard 2 is the n-gram table and lives in RAM/page cache by design.

There is no Modelfile step in this setup. The Ollama guide needed one because Ollama's sampling knobs were limited and the Qwen 3 base model was loop-prone on stock settings. Qwen4-35B-A3B does not show that pathology, and RustingStrata honors full sampling parameters per request — so the equivalent tuning lives in the **proxy presets** instead (Phase 8), selected per BYOM entry by model ID.

### Phase 7: Configure the proxy

Copy the proxy from this repository:

```bash
curl -fL \
  https://raw.githubusercontent.com/Bureau-Of-Control/ContainmentProcedures/main/utility/rustingstrata_proxy.py \
  -o rustingstrata_proxy.py
```

What the proxy (`rustingstrata_proxy.py`, stdlib-only Python 3) does:

1. **Forces all requests to one fixed model.** Whatever `model` ID the client sends, it gets rewritten to the real RustingStrata model (`qwen4-35b-a3b`). Several BYOM entries with different IDs all hit the same local model.
2. **Decodes preset directives from the BYOM model ID.** The ID carries a preset name — `think` or `nothink` — which the proxy expands into a *complete* sampling parameter set (unlike Ollama, which only honours `reasoning_effort`; RustingStrata takes temperature, top_p, top_k, and penalties too). The presets are benchmark winners (Q4_K_XL):

   | Preset | reasoning_effort | temp | top_p | top_k | pres_pen | rep_pen | Bench result |
   |------|------|------|------|------|------|------|------|
   | `think` | medium | 1.0 | 0.95 | 20 | 0.0 | 1.0 | 8.5/10 C++, deep analysis |
   | `nothink` | none | 0.7 | 0.80 | 20 | 1.5 | 1.0 | 8.5/10 both tasks, ~160 tok/s |

   An optional trailing effort level can be appended to any preset ID (`-think-none|low|medium|high|max`, likewise `-nothink-<level>`). It overrides **only** `reasoning_effort`; every other preset parameter still applies. So `qwen4-think` keeps the preset default `reasoning_effort=medium`, while `qwen4-think-high` injects the same `think` sampling parameters but with `reasoning_effort=high`.

3. **Robustness for long thinking phases.** RustingStrata serves a single generation slot; the proxy is built around keeping long silent reasoning phases alive against socket timeouts and client aborts.
4. **Optionally strips Windows-native tools** (`--filter-windows-tools`) so a Linux-sandboxed model never sees PowerShell tool definitions.
5. **Optional shared-secret authentication** (`--password`, `--auth-user`) — this is the knob that makes LAN exposure from an external sandboxed dev environment acceptable; see Phase 10.

It also duplicates all logs (including crash tracebacks) to `--log-file`, and serves live monitoring web UIs at `/_log` (log viewer) and `/_status` (GPU + process info) on the same port, protected by HTTP Basic auth when a password is set. The `/_status` page has a **"Shut down setup"** button (`POST /_shutdown`) that cleanly stops RustingStrata *and* the proxy in one click, releasing all VRAM.

Full proxy documentation lives in [`rustingstrata_proxy.md`](utility/rustingstrata_proxy.md).

### Phase 8: Create the launcher

Create `start_llm_strata.sh`:

```bash
#!/usr/bin/env bash
# start_llm_strata.sh — launch RustingStrata + rustingstrata_proxy.py together.
# Ctrl-C stops both. Logs: /tmp/rustingstrata.log, /tmp/rustingstrata_proxy.log

set -euo pipefail

cd "$(dirname "$0")"

# ─── RustingStrata environment ────────────────────────────────────────────────
export STRATA_NO_PAGEOUT=1              # keep mmap'd model weights in page cache (prevents eviction under pressure)
# export STRATA_PRELOAD=0               # disable background preload (enable if RAM is tight)
# export STRATA_DS_GPU_EXPERTS=24       # cap VRAM budget for weights + expert cache (GB)
# export STRATA_DS_CPU_SHARE=0          # share of missed experts the CPU takes (0 = all to GPU)
# export STRATA_DS_PROF=1               # print prefill/decode timings (debug)

# ─── Configuration ────────────────────────────────────────────────────────────
# Path to the backbone shard (-00001-of-00002). Adjust to your layout; the
# sibling shard (-00002) must live in the same directory.
MODEL_PATH="${HOME}/Code/LocalLLM/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
MODEL_NAME="qwen4-35b-a3b"
BACKEND_PORT=8080
PROXY_PORT=8085
CTX=131072                              # 128K context window

# Optional shared-secret auth for the proxy. Leave PROXY_PASSWORD empty for an
# unauthenticated local-only setup (the default). Set it if you expose the port
# on a LAN/tunnel — then VS Code BYOM must use this value as its API key, and
# the web UI (/_log, /_status) asks for username PROXY_AUTH_USER + this password.
PROXY_PASSWORD=""          # e.g. 's3cr3t-pw' to enable auth; empty = disabled
PROXY_AUTH_USER="proxy"    # Basic-auth username shown in the browser pop-up

AUTH_ARGS=()
if [ -n "$PROXY_PASSWORD" ]; then
    AUTH_ARGS=(--password "$PROXY_PASSWORD" --auth-user "$PROXY_AUTH_USER")
fi

# ─── Start RustingStrata ──────────────────────────────────────────────────────
# Uses the prebuilt binary installed to ~/.local/bin (see guide, Phase 5).
# Falls back to whatever is on PATH if you installed it elsewhere.
STRATA_BIN="${HOME}/.local/bin/rustingstrata"
[ -x "$STRATA_BIN" ] || STRATA_BIN="$(command -v rustingstrata)"

"$STRATA_BIN" serve \
    --gpu --backend cuda \
    --pin \
    --model "$MODEL_PATH" \
    --addr "127.0.0.1:${BACKEND_PORT}" \
    --ctx "$CTX" \
    --parallel 1 \
    > /tmp/rustingstrata.log 2>&1 &

STRATA_PID=$!
PROXY_PID=""

cleanup() {
    if [ -n "$PROXY_PID" ]; then
        kill "$PROXY_PID" 2>/dev/null || true
    fi
    kill "$STRATA_PID" 2>/dev/null || true
}

trap cleanup EXIT INT TERM

# ─── Wait for RustingStrata to become available ──────────────────────────────
READY=0

for i in $(seq 1 120); do
    if curl -sf "http://127.0.0.1:${BACKEND_PORT}/v1/models" \
        > /dev/null; then
        READY=1
        break
    fi

    sleep 1
done

if [ "$READY" -ne 1 ]; then
    echo "RustingStrata failed to start. Check /tmp/rustingstrata.log"
    exit 1
fi

echo "✅ RustingStrata ready at http://127.0.0.1:${BACKEND_PORT} (ctx=${CTX})"

# ─── Start the proxy ──────────────────────────────────────────────────────────
python3 -u rustingstrata_proxy.py \
    --model "$MODEL_NAME" \
    --backend-url "http://127.0.0.1:${BACKEND_PORT}" \
    --port "$PROXY_PORT" \
    --default-preset think \
    --filter-windows-tools \
    "${AUTH_ARGS[@]}" \
    --log-file /tmp/rustingstrata_proxy.log \
    > /dev/null 2>&1 &

PROXY_PID=$!

echo "✅ Proxy ready at http://127.0.0.1:${PROXY_PORT}"
echo ""
echo "  Backend:  http://127.0.0.1:${BACKEND_PORT}  (RustingStrata, ctx=${CTX})"
echo "  Proxy:    http://127.0.0.1:${PROXY_PORT}    (VS Code BYOM endpoint)"
echo "  Model:    ${MODEL_NAME}"
echo "  Log:      /tmp/rustingstrata.log, /tmp/rustingstrata_proxy.log"
[ -n "$PROXY_PASSWORD" ] && echo "  Auth:     ENABLED — use '${PROXY_AUTH_USER}' + your PROXY_PASSWORD as the BYOM API key." || echo "  Auth:     disabled (no PROXY_PASSWORD set)."
echo ""
echo "Press Ctrl-C to stop."

wait "$STRATA_PID"
```

Make it executable and start the stack:

```bash
chmod +x start_llm_strata.sh
./start_llm_strata.sh
```

Notes on the flags:

- `--pin` keeps the calibrated hot experts pinned in VRAM.
- `--ctx 131072` — 128K context. Because RustingStrata tiers memory (VRAM → RAM → NVMe), this is practical where the Ollama guide had to settle for 78K. Lower it if you want more expert headroom.
- `--parallel 1` — single generation slot; the proxy handles queuing and timeout robustness around it.
- Backend binds `127.0.0.1` — container-internal only. The proxy on `0.0.0.0:8085` (container) → `8085` (host) is the sole external surface.

Logs:

```text
/tmp/rustingstrata.log         # engine output (model loading, kernel cache, CUDA)
/tmp/rustingstrata_proxy.log   # per-request proxy logs + crash tracebacks; live at http://localhost:8085/_log
```

### Phase 9: Verify GPU utilization

In another terminal inside the container:

```bash
nvidia-smi
```

Expected behavior on a 24 GB card:

- `rustingstrata` process holding **~22 GB of VRAM** (pinned weights + hot experts + partial KV).
- `free -h`: ~5 GB RAM used by the engine, ~25 GB in buff/cache (the page cache tier — that's the SSD streaming working as intended, not a leak).
- A small amount of swap (~3 GB) is normal.
- GPU utilization stays low between requests — that's fine; the model is resident, and decode runs 110–170 tok/s when busy.

Backend sanity check:

```bash
curl -sf http://127.0.0.1:8080/v1/models
```

If VRAM is exhausted (engine won't start or thrashes), lower `CTX` in the launcher and restart.

### Phase 10: Configure VS Code clients

The GitHub Copilot custom-endpoint flow is the same as in [`local_llm_setup_linux.md`](local_llm_setup_linux.md) Phase 10 (stay signed out; select "Main Agent Model" as the BYOK default; add a Custom Endpoint group with API type "Chat Completions"). Two differences: the **API key must match `PROXY_PASSWORD`** whenever the proxy has auth enabled (the proxy rejects mismatched keys), and the URLs/ports differ.

**Which URL to put in `"url"`?** It depends on where the VS Code client is running relative to the LLM container:

- **Local use (client in a dev container on the LLM host machine itself)** — use `http://localhost:8085`, the proxy's container port. Ready-made config: [`utility/byok_qwen4_local.json`](utility/byok_qwen4_local.json).
- **Remote use (sandbox-to-sandbox: your dev laptop runs its own sandboxed dev container and connects over LAN to this LLM host)** — use `http://<host_machine_ip>:8085`. Do NOT use `localhost` here — it would resolve inside the *client's* container, not the LLM host. Ready-made config: [`utility/byok_qwen4_remote.json`](utility/byok_qwen4_remote.json) (replace the placeholder IP). **This topology requires `PROXY_PASSWORD` to be set** — the proxy port is reachable from your LAN, and the shared secret is the only thing standing between it and any device on the segment.

#### Local sample config (`utility/byok_qwen4_local.json`)

```json
{
    "name": "Qwen4 Local (RustingStrata)",
    "vendor": "customendpoint",
    "apiKey": "${input:chat.lm.secret.-6b58fa7e}",
    "apiType": "chat-completions",
    "models": [
        {
            "id": "qwen4-nothink",
            "name": "Qwen4 35B - No thinking (log triage, quick patches)",
            "url": "http://localhost:8085",
            "toolCalling": true,
            "vision": false,
            "maxInputTokens": 122000,
            "maxOutputTokens": 6000
        },
        {
            "id": "qwen4-think",
            "name": "Qwen4 35B - Deep thinking (analysis, architecture)",
            "url": "http://localhost:8085",
            "toolCalling": true,
            "vision": false,
            "maxInputTokens": 96000,
            "maxOutputTokens": 32000
        }
    ]
}
```

#### Remote sample config (`utility/byok_qwen4_remote.json`)

Identical except for the URL — point it at the LLM host's LAN address and the mapped port:

```json
{
    "name": "Qwen4 LLM Host (RustingStrata)",
    "vendor": "customendpoint",
    "apiKey": "${input:chat.lm.secret.-6b58fa7e}",
    "apiType": "chat-completions",
    "models": [
        {
            "id": "qwen4-nothink",
            "name": "Qwen4 35B - No thinking (log triage, quick patches)",
            "url": "http://192.168.10.10:8085",
            "toolCalling": true,
            "vision": false,
            "maxInputTokens": 122000,
            "maxOutputTokens": 6000
        },
        {
            "id": "qwen4-think",
            "name": "Qwen4 35B - Deep thinking (analysis, architecture)",
            "url": "http://192.168.10.10:8085",
            "toolCalling": true,
            "vision": false,
            "maxInputTokens": 96000,
            "maxOutputTokens": 32000
        }
    ]
}
```

**Understanding the model IDs.** The `"id"` values are not real engine model names — they're preset directives decoded by the proxy. Both entries hit the same underlying model (`qwen4-35b-a3b`), because the proxy rewrites every request's `model` field anyway. `qwen4-nothink` → `nothink` preset (no hidden reasoning; fast, cheap, ideal for triage); `qwen4-think` → `think` preset (reasoning enabled, Unsloth-tuned, `reasoning_effort=medium`). Any ID without a recognized directive falls through to `--default-preset` (the launcher sets `think`).

To change just the thinking depth without touching the tuning, append an effort level to an ID: `qwen4-think-high` (max depth), `qwen4-think-low` (lighter reasoning), `qwen4-think-none`, or the matching `-nothink-<level>` forms. Valid levels: `none`, `low`, `medium`, `high`, `max`. Registering e.g. an extra entry with id `qwen4-think-high` gives you a deeper-reasoning variant with identical sampling parameters — no proxy or engine changes needed.

**Understanding the token budgets.** The backend runs a 128K window; keep each entry's `maxInputTokens + maxOutputTokens` slightly under it. As in the Ollama guide, "slightly less" is literal and intentional — prompt results vary in size, and growing past the exact buffer limit truncates output or triggers "request body too big" errors, wasting a perfectly good answer. Note the per-preset split: no-thinking requests need little output room (6K) so they can afford a huge input window (122K); the thinking preset reserves more for output (32K) because hidden reasoning consumes completion tokens. If you lowered `CTX` in the launcher, scale both configs down to match.

**Recommendation from the benchmarks:** use `qwen4-nothink` for routine edits and log triage (it tied on quality with thinking and runs ~160 tok/s); reserve `qwen4-think` for hard, multi-step problems.

The same URL logic applies to Cline ("OpenAI Compatible" provider): `http://localhost:8085/v1` locally, `http://<host-ip>:8085/v1` remotely, with `PROXY_PASSWORD` as the API key and preset IDs as the model ID.

## Optional: Adding vision (image input)

> **Status: not enabled by default.** The setup above is text + tools only. RustingStrata 1.8.x supports image input for Qwen4-35B-A3B, and enabling it is a download + launcher-flag change — no engine or proxy rewrite. This section captures the plan so it can be picked up later.

Qwen4-35B-A3B shares its vision projector (`qwen3vl_merger` family, projection_dim 2560) with Qwen3.8-Flash-Next. The engine needs one extra file — the **mmproj projector GGUF** — and the `serve` endpoint then accepts OpenAI `image_url` content parts (base64 data URLs or public http(s) URLs) and Anthropic `image` blocks.

### What it takes

1. **Download the projector** (~1–2 GB) from the same Unsloth repo as the model shards:

   ```bash
   hf download unsloth/Qwen4-35B-A3B-GGUF \
       --include "mmproj-F16.gguf" \
       --local-dir models
   ```

2. **Launch the engine with the projector.** Add `--mmproj` to the `rustingstrata serve` invocation in the launcher (or simply place `mmproj*.gguf` next to the model shards — it is auto-detected):

   ```bash
   rustingstrata serve \
       --gpu --backend cuda --pin \
       --model "$MODEL_PATH" \
       --mmproj models/mmproj-F16.gguf \
       --addr "127.0.0.1:${BACKEND_PORT}" \
       --ctx "$CTX" --parallel 1
   ```

3. **Proxy:** `rustingstrata_proxy.py` forwards request bodies with only targeted mutations (`model`, `stream`, `tools`, presets) — `image_url` content parts pass through unmodified, and the response path is unaffected. Before relying on it, verify image parts survive a proxied request end-to-end and add a couple of integration tests to `test_rustingstrata_proxy.py`.

4. **Client configs:** flip `"vision": true` on the BYOM entries in `utility/byok_qwen4_*.json` once the backend accepts images. Note that whether VS Code BYOM actually *attaches* images to requests for a custom endpoint depends on the client — validate with a direct `curl` (or RustingStrata's own chat page, which has attach/paste built in) before testing the editor path.

### Resource and behavior notes

- **Token cost:** a 1920×1080 screenshot takes ~2,000 input tokens (aspect ratio kept, no downscale). Many images per turn add up against the 128K window — scale `maxInputTokens` down or cap image size with `STRATA_IMAGE_MIN_TOKENS` / `STRATA_IMAGE_MAX_TOKENS` (fewer tokens = cheaper prefill, worse small-text legibility).
- **VRAM interplay:** the setup already commits nearly all 24 GB to weights + expert cache. When GPU free VRAM is short, the engine temporarily shrinks the MoE expert cache while images encode and restores it afterward — automatic, but the expert hit rate may briefly dip after an image turn. Watch the `expert hit rate` field in `/tmp/rustingstrata.log`.
- **Encoder speed:** with `--gpu` a 1024×768 image encodes in ~4 s on CUDA (vs ~24 s on CPU); on transient out-of-VRAM the engine falls back to CPU for that image and retries the GPU later.
- **URL safety:** http(s) image URLs are fetched only from public addresses — loopback/private/link-local/reserved ranges are refused. For a trusted local setup that must fetch from a private address, `STRATA_ALLOW_PRIVATE_IMAGE_URLS=1` disables the check (use with care; it weakens an SSRF guard).
- **Verification:** `curl` a minimal chat-completions request with a small base64 `image_url` part against the proxy and confirm a description of the image comes back.

Upstream reference: https://github.com/RustingStudio/RustingStrata/blob/main/docs/VISION.md

## Security analysis and hardening

The containment model is unchanged from the Ollama guide (isolated container, workspace-only mount, unprivileged `coder` user, only the proxy exposed), with two RustingStrata-specific notes:

- **The engine has no external surface at all.** RustingStrata binds `127.0.0.1:8080` inside the container and there is no raw-API port to expose — every external request goes through the proxy, which means every request is logged and (when `PROXY_PASSWORD` is set) authenticated.
- **Model files carry no integrity guarantee like Ollama's content-addressed blobs.** GGUF shards downloaded via `hf` are plain files. After calibration you can lock them down: `chmod -R a-w models/`. If you run anything beyond public Unsloth quants, mount proprietary weights read-only into the container.

The remote (sandbox-to-sandbox) topology additionally requires:

1. **Always set `PROXY_PASSWORD`** when port 8085 is published on `0.0.0.0`. The proxy rejects any request without the exact secret.
2. **Restrict by source IP.** Give the LLM host a DHCP reservation, then:
   ```bash
   sudo ufw allow from 192.168.10.50 to any port 8085 proto tcp comment "LLM proxy - dev sandbox only"
   sudo ufw deny 8085/tcp
   ```
3. **Keep the web UIs credentialed.** `/_log` and `/_status` use the same `PROXY_PASSWORD` + `PROXY_AUTH_USER` Basic auth — never leave them open.
4. **Prefer an SSH tunnel on untrusted networks.** `ssh -L 8085:localhost:8085 user@llm-host` plus a `127.0.0.1:8085:8085` Docker mapping means nothing is exposed even if the password leaks.

Full risk assessment (network exposure, data leakage, container escape, Docker daemon privileges) is identical to [`local_llm_setup_linux.md`](local_llm_setup_linux.md) → "Security analysis and hardening" and is not repeated here.

## Troubleshooting

### Engine fails to start / VRAM errors

```bash
cat /tmp/rustingstrata.log
nvidia-smi
```

Most common cause: a **stale process from a previous run still holding VRAM** (`ps aux | grep rustingstrata`). Kill it and relaunch. Second cause: `CTX` too high for your card — lower it.

### Slow decode / disk thrash

Check the model shards aren't on a compressing btrfs mount (see Phase 5 note):

```bash
lsattr models/UD-Q4_K_XL/*.gguf   # want the uppercase C flag
```

Also verify `STRATA_NO_PAGEOUT=1` is exported (launcher does this) so page-cached weights aren't evicted.

### Proxy is unavailable

```bash
cat /tmp/rustingstrata_proxy.log
curl -sf http://127.0.0.1:8085/_status    # add -u proxy:$PROXY_PASSWORD if auth is on
```

### 401 from the proxy in VS Code

The BYOM `apiKey` doesn't match `PROXY_PASSWORD`. Fix the config, or clear `PROXY_PASSWORD` **only** if the port is bound to localhost.

### Calibration seems stale

Profiles cache under `~/.cache/rusting_strata` keyed to model + machine. After changing GPUs or model files, re-run `rustingstrata calibrate`.

---

## Final checklist

- [ ] NVIDIA driver installed on host; `nvidia-smi` works.
- [ ] Docker Engine + NVIDIA Container Toolkit configured; GPU test container passes.
- [ ] VS Code + Dev Containers extension installed.
- [ ] Project workspace + Dockerfile + devcontainer.json created.
- [ ] Container builds; GPU visible inside.
- [ ] RustingStrata binary installed (`rustingstrata --version`).
- [ ] Qwen4 UD-Q4_K_XL shards downloaded (2 files, ~35 GB) to persistent storage.
- [ ] (btrfs hosts) no-compress flags verified on shards.
- [ ] `rustingstrata calibrate` completed.
- [ ] Proxy script in place.
- [ ] Launcher script working; backend ready message appears.
- [ ] `nvidia-smi` shows ~22 GB VRAM held by rustingstrata.
- [ ] VS Code BYOM config added (local or remote sample).
- [ ] `PROXY_PASSWORD` set if the port is LAN-exposed.
- [ ] Firewall restricted to the client machine(s).

## Conclusion

The resulting deployment keeps the containment architecture of the original guides — VS Code, Docker, isolated dev container, restricted network exposure — while swapping Ollama for RustingStrata and Qwen 3 27B for Qwen4-35B-A3B. The payoff is a model that couldn't run on 24 GB under a conventional runtime running at interactive-to-fast speeds (110–170 tok/s) with a 128K context, because the engine treats VRAM, RAM, and NVMe as one memory hierarchy instead of demanding everything fit in VRAM.

The system should be treated as a development sandbox rather than a fully secure execution boundary. Additional isolation is advisable when handling untrusted repositories, code, or agent-generated commands.

---

## References

- [`local_llm_setup_linux.md`](local_llm_setup_linux.md) — the Ollama/Qwen 3 sibling guide (host prep, security analysis, Copilot caveats)
- [`local_llm_setup.md`](local_llm_setup.md) — the original Windows/WSL2 guide (remote sandbox-to-sandbox topology)
- [`utility/rustingstrata_proxy.md`](utility/rustingstrata_proxy.md) — full proxy documentation
- [`utility/byok_qwen4_local.json`](utility/byok_qwen4_local.json) — BYOK sample, local use
- [`utility/byok_qwen4_remote.json`](utility/byok_qwen4_remote.json) — BYOK sample, remote sandbox-to-sandbox use
- RustingStrata: https://github.com/RustingStudio/RustingStrata
- Model: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF