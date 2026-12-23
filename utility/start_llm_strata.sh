#!/usr/bin/env bash
# start_llm_strata.sh — launch RustingStrata + rustingstrata_proxy.py together.
# Ctrl-C stops both. Logs: /tmp/rustingstrata.log, /tmp/rustingstrata_proxy.log

set -euo pipefail

cd "$(dirname "$0")"

# ─── RustingStrata environment ────────────────────────────────────────────────
export STRATA_NO_PAGEOUT=1              # keep mmap'd model weights in page cache (prevents eviction under pressure)
export STRATA_PLE_TILE=1024             # reduce prefill memory for PLE models (Qwen4 n-gram/Engram table);
                                        # freed VRAM goes to pinned experts (verified: +276 experts, prefill 1166->758 MB)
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

# Persistent prompt cache (RustingStrata 1.8.3+): KV/recurrent prefix states
# survive engine and container restarts, so a big system prompt (~84K tokens
# for VS Code BYOM) stops re-prefilling from scratch on every restart.
PROMPT_CACHE_DIR="${HOME}/Code/LocalLLM/prompt_cache"
mkdir -p "$PROMPT_CACHE_DIR"

"$STRATA_BIN" serve \
    --gpu --backend cuda \
    --pin \
    --model "$MODEL_PATH" \
    --addr "127.0.0.1:${BACKEND_PORT}" \
    --ctx "$CTX" \
    --parallel 1 \
    --prompt-cache "$PROMPT_CACHE_DIR" \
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
