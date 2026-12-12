#!/usr/bin/env bash
# ctx_sweep.sh — sweep OLLAMA_CONTEXT_LENGTH × OLLAMA_KV_CACHE_TYPE and log
# VRAM usage (nvidia-smi) + CPU spillover (ollama ps) for every combination.
#
# HOW IT WORKS
#   For each KV cache type, and for each context window:
#     1. Kill ALL ollama processes (server + llama-server workers)
#     2. Wait for VRAM to actually release
#     3. Start ollama with OLLAMA_CONTEXT_LENGTH=<ctx> + OLLAMA_KV_CACHE_TYPE=<kv>
#     4. Load model + send a "hello" generate to force full KV cache allocation
#     5. Record VRAM used (nvidia-smi) and CPU spillover (ollama ps text)
#   At the end, print a results table: rows = context size, cols = KV type.
#
# WARNING: restarting ollama will terminate any active chat session
#          (including the one you're using to talk to the model).
#          Run this from a separate terminal and expect the session to drop.
#
# ASSUMPTIONS
#   - ollama runs as a plain process (not systemd/docker).
#   - nvidia-smi is available on PATH.

set -uo pipefail

MODEL="qwen3-coder"
WINDOWS=(96000 80000 76000 72000 68000 64000 56000 48000 40000 32000 28000 24000 20000 16000 12000)
KV_TYPES=("F16" "q8_0" "q4_0")
LOG="ctx_sweep_$(date +%Y%m%d_%H%M%S).log"
API="http://127.0.0.1:11434"

# Internal results dict: RESULTS["<ctx>|<kv>"] = "<vram_used_gb>|<cpu_spill_pct>|<free_mib>"
declare -A RESULTS

total_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' '; }
free_mib()  { nvidia-smi --query-gpu=memory.free  --format=csv,noheader,nounits | tr -d ' '; }

# Kill ALL ollama-related processes and verify they are gone.
# Order matters: kill workers FIRST (they hold VRAM), then the API server.
kill_ollama() {
  # Phase 1: SIGTERM (graceful)
  pkill -f "llama-server" 2>/dev/null || true
  pkill -f "ollama serve" 2>/dev/null || true
  pkill -x ollama 2>/dev/null || true

  # Phase 2: wait up to 5s for graceful exit
  local i=0
  while [ $i -lt 5 ]; do
    if ! pgrep -f "llama-server" >/dev/null 2>&1 && \
       ! pgrep -f "ollama serve" >/dev/null 2>&1; then
      break
    fi
    sleep 1
    ((i++))
  done

  # Phase 3: SIGKILL anything still alive
  pkill -9 -f "llama-server" 2>/dev/null || true
  pkill -9 -f "ollama serve" 2>/dev/null || true
  pkill -9 -x ollama 2>/dev/null || true

  # Phase 4: final verification
  sleep 1
  if pgrep -f "llama-server" >/dev/null 2>&1; then
    echo "  !! WARNING: llama-server survived SIGKILL" >&2
    return 1
  fi
  return 0
}

# Wait until VRAM drops back to near baseline (baseline + 256 MiB tolerance).
wait_vram_release() {
  local tolerance=256   # MiB above baseline we accept as "released"
  local target=$(( BASELINE_USED_MIB + tolerance ))
  local timeout=30
  local elapsed=0
  while [ $elapsed -lt $timeout ]; do
    local used=$(( $(total_mib) - $(free_mib) ))
    if [ "$used" -le "$target" ]; then
      return 0
    fi
    sleep 1
    ((elapsed++))
  done
  echo "  !! VRAM did not release in ${timeout}s (used=$((used / 1024)) GB, baseline=$((BASELINE_USED_MIB / 1024)) GB)" >&2
  return 1
}

wait_for_api() {
  for _ in $(seq 1 60); do
    curl -sf "$API/api/version" >/dev/null 2>&1 && return 0
    sleep 1
  done
  echo "  !! ollama API did not come up in 60s" >&2
  return 1
}

# Load model + force full KV cache allocation with a short generate.
load_and_warm() {
  # Initial load (triggers weight loading + KV pre-allocation).
  curl -sf "$API/api/generate" -d "{
    \"model\": \"$MODEL\",
    \"prompt\": \"hi\",
    \"stream\": false,
    \"options\": { \"num_predict\": 1 }
  }" >/dev/null 2>&1 || return 1

  # Second call: forces full KV cache to be materialized (some backends
  # lazily allocate on first real token generation).
  curl -sf "$API/api/generate" -d "{
    \"model\": \"$MODEL\",
    \"prompt\": \"hello\",
    \"stream\": false,
    \"options\": { \"num_predict\": 8 }
  }" >/dev/null 2>&1 || return 1

  return 0
}

# Parse CPU spillover percentage from `ollama ps` plain text.
# Returns "0" if 100% GPU, or the CPU percentage number otherwise.
cpu_spill_pct() {
  local line
  line=$(ollama ps 2>/dev/null | grep -i "$MODEL" | head -1)
  if [ -z "$line" ]; then
    echo "0"
    return
  fi
  # PROCESSOR column looks like: "100% GPU" or "80% GPU, 20% CPU"
  local cpu_pct
  cpu_pct=$(echo "$line" | grep -oP '\d+(?=%\s*CPU)' || true)
  echo "${cpu_pct:-0}"
}

# Ensure we don't leave a stale ollama behind if the script is interrupted.
trap 'kill_ollama 2>/dev/null || true' EXIT INT TERM

TOTAL_MIB=$(total_mib)

# Measure baseline VRAM usage (GUI, drivers, etc.) before any ollama is running.
# Kill any lingering ollama first so the baseline is clean.
kill_ollama
if pgrep -f "llama-server|ollama serve" >/dev/null 2>&1; then
  echo "!! ollama processes still alive after kill, retrying..." | tee -a "$LOG"
  sleep 2
  pkill -9 -f "llama-server" 2>/dev/null || true
  pkill -9 -f "ollama serve" 2>/dev/null || true
  pkill -9 -x ollama 2>/dev/null || true
  sleep 2
fi
# Wait for VRAM to settle (no baseline yet, just wait a few seconds).
sleep 3
BASELINE_USED_MIB=$(( TOTAL_MIB - $(free_mib) ))

echo "Model: $MODEL" | tee "$LOG"
echo "KV types: ${KV_TYPES[*]}" | tee -a "$LOG"
echo "Contexts: ${WINDOWS[*]}" | tee -a "$LOG"
echo "Total VRAM: $((TOTAL_MIB / 1024)) GB" | tee -a "$LOG"
echo "Baseline (idle) VRAM: $((BASELINE_USED_MIB / 1024)) GB ($BASELINE_USED_MIB MiB)" | tee -a "$LOG"
echo "----------------------------------------" | tee -a "$LOG"

for kv in "${KV_TYPES[@]}"; do
  for ctx in "${WINDOWS[@]}"; do
    echo "=== kv=$kv ctx=$ctx ===" | tee -a "$LOG"

    # Kill everything and verify no ollama processes remain.
    if ! kill_ollama; then
      echo "  !! kill_ollama failed, retrying..." | tee -a "$LOG"
      sleep 2
      pkill -9 -f "llama-server" 2>/dev/null || true
      pkill -9 -f "ollama serve" 2>/dev/null || true
      pkill -9 -x ollama 2>/dev/null || true
      sleep 2
    fi

    # Double-check: no ollama/llama-server processes should be alive.
    if pgrep -f "llama-server|ollama serve" >/dev/null 2>&1; then
      echo "  !! ollama processes still alive, aborting this case" | tee -a "$LOG"
      RESULTS["$ctx|$kv"]="FAIL|0|0"
      continue
    fi

    # Wait for VRAM to actually release.
    if ! wait_vram_release; then
      RESULTS["$ctx|$kv"]="FAIL|0|0"
      echo "  SKIPPED (VRAM not released)" | tee -a "$LOG"
      continue
    fi

    # Start fresh server with target context + KV type.
    OLLAMA_CONTEXT_LENGTH=$ctx OLLAMA_KV_CACHE_TYPE=$kv nohup ollama serve >/tmp/ollama_serve.log 2>&1 &
    if ! wait_for_api; then
      RESULTS["$ctx|$kv"]="FAIL|0|0"
      echo "  FAILED_TO_START" | tee -a "$LOG"
      continue
    fi

    # Load + warm to force full KV allocation.
    if load_and_warm; then
      sleep 2
      free=$(free_mib)
      # Subtract baseline so the table shows only model-attributable VRAM.
      model_used_mib=$(( TOTAL_MIB - free - BASELINE_USED_MIB ))
      [ $model_used_mib -lt 0 ] && model_used_mib=0
      used_gb=$(awk "BEGIN {printf \"%.2f\", $model_used_mib / 1024}")
      cpu_pct=$(cpu_spill_pct)
      RESULTS["$ctx|$kv"]="$used_gb|$cpu_pct|$free"
      printf "  vram_used=%6s GB  cpu_spill=%3s%%  free=%s MiB\n" "$used_gb" "$cpu_pct" "$free" | tee -a "$LOG"
    else
      RESULTS["$ctx|$kv"]="LOADFAIL|0|0"
      echo "  LOAD_FAILED (see /tmp/ollama_serve.log)" | tee -a "$LOG"
    fi
  done
done

# ---- Final results table ----
echo "" | tee -a "$LOG"
echo "RESULTS TABLE  (VRAM used per context window, by KV cache type)" | tee -a "$LOG"
echo "----------------------------------------" | tee -a "$LOG"

header=$(printf "%-14s" "context")
for kv in "${KV_TYPES[@]}"; do header+=$(printf "  %-14s" "$kv"); done
echo "$header" | tee -a "$LOG"
echo "----------------------------------------" | tee -a "$LOG"

for ctx in "${WINDOWS[@]}"; do
  row=$(printf "%-14s" "$ctx")
  for kv in "${KV_TYPES[@]}"; do
    val="${RESULTS[$ctx|$kv]:-n/a}"
    IFS='|' read -r used cpu free <<< "$val"
    if [ "$used" = "n/a" ] || [ "$used" = "FAIL" ] || [ "$used" = "LOADFAIL" ]; then
      cell="n/a"
    elif awk "BEGIN {exit !($cpu > 0)}"; then
      cell="${used}GB (${cpu}%CPU)"
    else
      cell="${used}GB"
    fi
    row+=$(printf "  %-14s" "$cell")
  done
  echo "$row" | tee -a "$LOG"
done

echo "----------------------------------------" | tee -a "$LOG"
echo "Legend: <GB> = VRAM used; (<N>%CPU) = fraction of model on CPU RAM." | tee -a "$LOG"
echo "Log: $LOG"
