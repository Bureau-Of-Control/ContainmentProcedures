#!/usr/bin/env bash
# ctx_sweep_strata.sh — sweep RustingStrata --ctx context window sizes and
# log the real cost of each: VRAM used, RAM/page-cache pressure, prefill
# speed, decode speed, and expert hit rate — measured from a COLD start
# (no prompt cache) with a synthetic filler prompt.
#
# HOW IT WORKS
#   For each context window size:
#     1. Kill ALL rustingstrata processes (engine + proxy) and wait for VRAM
#        to actually release
#     2. Restart the RustingStrata ENGINE ONLY with --ctx <size> (no proxy,
#        no other clients — the engine serves a single slot)
#     3. Send a WARMUP request (short prompt) — this forces full KV cache
#        allocation, calibration load, and CUDA kernel warm-up. Warmup is
#        DISCARDED and NOT measured.
#     4. Send a FILLER request sized so the prompt lands at ~<ctx> * 0.85
#        tokens (cold: 0 cached) and measure:
#          - prefill tok/s   (engine log "prefill N tok/s")
#          - decode tok/s    (engine log "decode N tok/s")
#          - expert hit rate (engine log "expert hit rate N%")
#          - VRAM used       (nvidia-smi during generation)
#          - RAM used / swap (free)
#     5. Record everything, print a results table at the end.
#   At the end the stack is left DOWN (you must restart start_llm_strata.sh).
#
# WARNING: this kills any chat session using the model and restarts the
#          engine repeatedly. Run it when you don't need the LLM.
#          A full sweep at 32K steps up to 256K takes ~20-40 minutes
#          (prefill of ~110-220K tokens at ~2000 tok/s dominates).
#
# DATA SOURCES
#   - Engine log (/tmp/rustingstrata.log): authoritative per-request metrics
#     (decode/prefill tok/s, expert hit rate, cached prompt tokens).
#     The log is ROTATED per engine restart (fresh log each iteration).
#   - nvidia-smi / free: sampled around the filler request.
#
# ASSUMPTIONS
#   - Engine binary at ~/.local/bin/rustingstrata (launcher fallback honored).
#   - Model shards at the MODEL_PATH below (adjust if your layout differs).
#   - curl available; nvidia-smi on PATH.

set -uo pipefail

# ─── Configuration ─────────────────────────────────────────────────────────────
# Model shard path — must match the launcher (start_llm_strata.sh). Override
# with: MODEL_PATH=/some/other/shard.gguf ./ctx_sweep_strata.sh
MODEL_PATH="${MODEL_PATH:-/workspaces/Code/Qwen4Local/models/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
MODEL_NAME="qwen4-35b-a3b"
# Use a SEPARATE port and log file so the sweep never collides with a
# running start_llm_strata.sh stack (which owns 8080 + /tmp/rustingstrata.log).
BACKEND_PORT=8081
API="http://127.0.0.1:${BACKEND_PORT}"
ENGINE_LOG="/tmp/rustingstrata_sweep.log"
SWEEP_LOG="ctx_sweep_strata_$(date +%Y%m%d_%H%M%S).log"

# Context windows to sweep, ascending (smallest first so early failures
# don't waste time on large contexts that may not fit).
WINDOWS=(32768 65536 98304 131072 163840 196608 229376 262144)

# Filler request targets a fraction of the window (leave room for the
# response and token-estimate error). Response is capped to keep the sweep fast.
MAX_TOKENS=64
WARMUP_MAX_TOKENS=8

# Chars-per-token for the synthetic filler. MEASURED from engine log:
# 131,000 chars of bash-generated filler -> 47,151 tokens = ~2.78 chars/tok.
# We use a conservative 2.5 to stay UNDER the window (overflow = engine stops).
# The true prompt token count is read from the engine log and reported, so
# exactness isn't critical — staying under the window is.
CHARS_PER_TOKEN=2.5
# Safety margin: target this fraction of the window so token-estimate error
# can't push us over the edge.
FILLER_SAFETY_NUM=75
FILLER_SAFETY_DEN=100

# ─── Helpers ──────────────────────────────────────────────────────────────────
log() { echo "$@" | tee -a "$SWEEP_LOG"; }

total_mib() { nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | tr -d ' '; }
free_mib()  { nvidia-smi --query-gpu=memory.free  --format=csv,noheader,nounits | tr -d ' '; }
used_mib()  { echo $(( $(total_mib) - $(free_mib) )); }

# Kill only the SWEEP's engine/proxy (port 8081 + sweep log), NOT the real
# stack on port 8080. Patterns are anchored so this script never matches itself.
KILL_PATTERNS=("rustingstrata serve.*8081" "rustingstrata_proxy.py.*8085")

engine_running() {
  local p
  for p in "${KILL_PATTERNS[@]}"; do
    pgrep -f "$p" >/dev/null 2>&1 && return 0
  done
  return 1
}

kill_engine() {
  local p
  for p in "${KILL_PATTERNS[@]}"; do
    pkill -f "$p" 2>/dev/null || true
  done
  local i=0
  while [ $i -lt 10 ]; do
    if ! engine_running; then
      break
    fi
    sleep 1
    ((i++))
  done
  for p in "${KILL_PATTERNS[@]}"; do
    pkill -9 -f "$p" 2>/dev/null || true
  done
  sleep 1
  if engine_running; then
    log "  !! WARNING: sweep engine survived SIGKILL" >&2
    return 1
  fi
}

# Warn if the real stack (port 8080) is running — the sweep won't kill it,
# but VRAM contention could affect measurements.
warn_if_real_stack_running() {
  if pgrep -f "rustingstrata serve.*8080" >/dev/null 2>&1; then
    log "  !! WARNING: real stack (port 8080) is running — VRAM may be contended."
    log "     The sweep uses port 8081 and will NOT kill the real stack."
    log "     For clean measurements, stop it first: pkill -f 'rustingstrata serve.*8080'"
  fi
}

# Wait until VRAM drops back to near baseline (baseline + tolerance).
wait_vram_release() {
  local tolerance=512   # MiB above baseline we accept as "released"
  local target=$(( BASELINE_USED_MIB + tolerance ))
  local timeout=60
  local elapsed=0
  local used
  while [ $elapsed -lt $timeout ]; do
    used=$(used_mib)
    if [ "$used" -le "$target" ]; then
      return 0
    fi
    sleep 1
    ((elapsed++))
  done
  log "  !! VRAM did not release in ${timeout}s (used=$((used / 1024)) GB, baseline=$((BASELINE_USED_MIB / 1024)) GB)" >&2
  return 1
}

wait_for_api() {
  local timeout=180
  local elapsed=0
  while [ $elapsed -lt $timeout ]; do
    if curl -sf "$API/v1/models" >/dev/null 2>&1; then
      return 0
    fi
    sleep 1
    ((elapsed++))
  done
  return 1
}

# Start the engine with a given ctx. Rotates the engine log so each sweep
# iteration only sees its own request metrics.
start_engine() {
  local ctx="$1"
  # Rotate old log (keep last 5 for forensics)
  if [ -f "$ENGINE_LOG" ]; then
    mkdir -p /tmp/ctx_sweep_logs
    mv "$ENGINE_LOG" "/tmp/ctx_sweep_logs/rustingstrata_${ctx}_$(date +%H%M%S).log" 2>/dev/null || true
    ls -1t /tmp/ctx_sweep_logs/rustingstrata_*.log 2>/dev/null | tail -n +6 | xargs -r rm -f
  fi

  local strata_bin="${HOME}/.local/bin/rustingstrata"
  [ -x "$strata_bin" ] || strata_bin="$(command -v rustingstrata)"

  STRATA_NO_PAGEOUT=1 \
  "$strata_bin" serve \
      --gpu --backend cuda \
      --pin \
      --model "$MODEL_PATH" \
      --addr "127.0.0.1:${BACKEND_PORT}" \
      --ctx "$ctx" \
      --parallel 1 \
      >> "$ENGINE_LOG" 2>&1 &
  ENGINE_PID=$!
}

# Pull the metrics of the LAST "done:" line in the engine log.
last_done_metrics() {
  grep "done:" "$ENGINE_LOG" 2>/dev/null | tail -1
}

# Parse engine-log metrics for the filler request.
extract_prefill() {
  local line; line=$(last_done_metrics)
  echo "$line" | grep -oE 'prefill [0-9.]+ tok/s' | grep -oE '[0-9.]+' | head -1
}
extract_decode() {
  local line; line=$(last_done_metrics)
  echo "$line" | grep -oE 'decode [0-9.]+ tok/s' | grep -oE '[0-9.]+' | head -1
}
extract_hitrate() {
  local line; line=$(last_done_metrics)
  echo "$line" | grep -oE 'expert hit rate [0-9.]+%' | grep -oE '[0-9.]+' | head -1
}
extract_cached() {
  local line; line=$(last_done_metrics)
  echo "$line" | grep -oE '\([0-9]+ cached\)' | grep -oE '[0-9]+' | head -1
}
extract_prompt_tokens() {
  local line; line=$(last_done_metrics)
  echo "$line" | grep -oE 'prompt=[0-9]+ tok' | grep -oE '[0-9]+' | head -1
}

# Grab the engine's allocation line for this ctx (KV size, experts pinned).
# The engine log hard-wraps lines at 80 chars, so we join all lines into one
# stream first, then extract the key facts with flexible patterns.
# Waits up to 10s for the alloc line to appear (engine may still be loading).
extract_alloc_line() {
  local joined kv exp gmem
  local i=0
  while [ $i -lt 10 ]; do
    joined=$(tr '\n' ' ' < "$ENGINE_LOG" 2>/dev/null | tr -s ' ')
    gmem=$(echo "$joined" | grep -oE 'GPU memory: [0-9]+ MB' | head -1)
    if [ -n "$gmem" ]; then
      break
    fi
    sleep 1
    ((i++))
  done
  kv=$(echo "$joined" | grep -oE 'KV [0-9]+ MB for [0-9]+ tokens' | head -1)
  exp=$(echo "$joined" | grep -oE '[0-9]+ of [0-9]+ experts on the GPU' | head -1)
  echo "${gmem:-?} | ${kv:-?} | ${exp:-?}"
}

# Build a synthetic filler prompt of ~$1 tokens.
# Uses awk for fast string generation (bash ${#out} is O(n) per iteration).
# CHARS_PER_TOKEN can be fractional (e.g. 2.5), so we compute target chars
# with awk and generate until we hit it.
build_filler_prompt() {
  local target_tokens="$1"
  # target_chars = target_tokens * CHARS_PER_TOKEN (fractional OK)
  local target_chars
  target_chars=$(awk "BEGIN { printf \"%d\", $target_tokens * $CHARS_PER_TOKEN }")
  awk -v target="$target_chars" 'BEGIN {
    split("alpha bravo charlie delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu", w, " ")
    n = 30
    i = 0
    out = ""
    while (length(out) < target) {
      out = out "the " w[(i % n) + 1] " " w[((i * 7 + 3) % n) + 1] " token " i " "
      i++
    }
    print out
  }'
}

# Send a chat-completions request with a given prompt and max_tokens.
# The prompt is passed via stdin to python3 (not argv) to avoid the Linux
# ~128 KB argument-list limit for large filler prompts.
send_request() {
  local prompt="$1"
  local max_tokens="$2"
  printf '%s' "$prompt" | python3 -c "
import json, sys
prompt = sys.stdin.read()
max_tokens = int('$max_tokens')
model = '$MODEL_NAME'
payload = json.dumps({
    'model': model,
    'messages': [{'role': 'user', 'content': prompt}],
    'max_tokens': max_tokens,
    'stream': False,
    'temperature': 0,
})
sys.stdout.write(payload)
" > /tmp/ctx_sweep_payload.json
  curl -sf -X POST "$API/v1/chat/completions" \
      -H "Content-Type: application/json" \
      -d @/tmp/ctx_sweep_payload.json \
      -o /tmp/ctx_sweep_response.json \
      --max-time 1800
}

# Sample VRAM/RAM during a long request (background).
monitor_while_running() {
  local outprefix="$1"
  (
    local peak=0
    while :; do
      local u; u=$(used_mib)
      [ "$u" -gt "$peak" ] && peak=$u
      sleep 2
    done
  ) &
  MONITOR_PID=$!
}
stop_monitor() {
  [ -n "${MONITOR_PID:-}" ] && kill "$MONITOR_PID" 2>/dev/null || true
}

# ─── Main ─────────────────────────────────────────────────────────────────────
log "============================================================"
log " RustingStrata context-window sweep"
log " model:  $MODEL_PATH"
log " sizes:  ${WINDOWS[*]}"
log " filler: ~<ctx>*${FILLER_SAFETY_NUM}/${FILLER_SAFETY_DEN} tokens, ${MAX_TOKENS} output"
log " log:    $SWEEP_LOG"
log "============================================================"

warn_if_real_stack_running

BASELINE_USED_MIB=$(used_mib)
log "VRAM baseline: $((BASELINE_USED_MIB / 1024)) GB"

# Results table rows: CTX|status|prompt_tok|cached_tok|prefill|decode|hitrate|vram_peak|ram_used|swap_used|alloc
declare -A RESULTS

for CTX in "${WINDOWS[@]}"; do
  log ""
  log "────────────────────────────────────────────────────────────"
  log " CTX = $CTX  ($(( CTX / 1024 ))K)"
  log "────────────────────────────────────────────────────────────"

  # 1. Tear down
  kill_engine || { RESULTS[$CTX]="FAIL:kill"; continue; }
  wait_vram_release || { RESULTS[$CTX]="FAIL:vram"; continue; }

  # 2. Start engine with this ctx
  start_engine "$CTX"
  if ! wait_for_api; then
    log "  !! engine did not come up (check $ENGINE_LOG)"
    RESULTS[$CTX]="FAIL:startup"
    continue
  fi
  log "  engine up, ctx=$CTX"

  # Give the engine a moment to flush its allocation lines before reading them.
  sleep 2

  # Record the engine's allocation report for this ctx
  ALLOC=$(extract_alloc_line)
  log "  alloc: ${ALLOC:-<not found in log>}"

  # VERIFY the engine actually picked up the requested ctx. The calibration
  # profile can override --ctx; if the engine reports a different ctx than
  # requested, this size is invalid and we skip it.
  ENGINE_CTX=$(grep -oE 'settings: ctx [0-9]+' "$ENGINE_LOG" 2>/dev/null | grep -oE '[0-9]+' | head -1)
  if [ -n "$ENGINE_CTX" ] && [ "$ENGINE_CTX" != "$CTX" ]; then
    log "  !! ctx MISMATCH: requested=$CTX but engine reports=$ENGINE_CTX (calibration override?)"
    log "     Skipping this size. Check: ~/.cache/rusting_strata/*.json"
    RESULTS[$CTX]="FAIL:ctx_override"
    kill_engine || true
    continue
  fi

  # 3. Warmup (discarded) — forces KV allocation + kernel cache
  log "  warmup request..."
  if ! send_request "Say OK." "$WARMUP_MAX_TOKENS"; then
    log "  !! warmup failed"
    RESULTS[$CTX]="FAIL:warmup"
    kill_engine
    continue
  fi
  sleep 1

  # 4. Filler request — cold, sized to FILLER_SAFETY% of the window.
  #    The bash generator's chars/token ratio is imperfect, so we target a
  #    conservative fraction and let the engine log report the TRUE count.
  TARGET_FILLER=$(( CTX * FILLER_SAFETY_NUM / FILLER_SAFETY_DEN ))
  log "  filler request: target ~${TARGET_FILLER} tokens (cold, safety ${FILLER_SAFETY_NUM}% of window)..."
  FILLER_PROMPT=$(build_filler_prompt "$TARGET_FILLER")

  # Sample RAM/swap before
  RAM_USED_BEFORE_KB=$(awk '/^Mem:/{print $3}' /proc/meminfo)
  SWAP_USED_BEFORE_KB=$(awk '/^Swap:/{print $3}' /proc/meminfo)

  monitor_while_running "$CTX"
  T0=$(date +%s)
  if ! send_request "$FILLER_PROMPT" "$MAX_TOKENS"; then
    log "  !! filler request failed"
    stop_monitor
    RESULTS[$CTX]="FAIL:filler"
    kill_engine
    continue
  fi
  T1=$(date +%s)
  stop_monitor

  # 5. Collect metrics
  PROMPT_TOK=$(extract_prompt_tokens)
  CACHED_TOK=$(extract_cached)
  PREFILL=$(extract_prefill)
  DECODE=$(extract_decode)
  HITRATE=$(extract_hitrate)
  VRAM_PEAK=$(used_mib)
  RAM_USED_KB=$(awk '/^Mem:/{print $3}' /proc/meminfo)
  SWAP_USED_KB=$(awk '/^Swap:/{print $3}' /proc/meminfo)

  # RAM/swap deltas (KB -> MB)
  RAM_DELTA_MB=$(( (RAM_USED_KB - RAM_USED_BEFORE_KB) / 1024 ))
  SWAP_DELTA_MB=$(( (SWAP_USED_KB - SWAP_USED_BEFORE_KB) / 1024 ))

  log "  prompt=${PROMPT_TOK:-?} tok (cached=${CACHED_TOK:-?})  wall=$((T1 - T0))s"
  log "  prefill=${PREFILL:-?} tok/s  decode=${DECODE:-?} tok/s  hit=${HITRATE:-?}%"
  log "  vram_peak=$((VRAM_PEAK / 1024)) GB  ram_delta=${RAM_DELTA_MB} MB  swap_delta=${SWAP_DELTA_MB} MB"

  RESULTS[$CTX]="OK|${PROMPT_TOK:-?}|${CACHED_TOK:-?}|${PREFILL:-?}|${DECODE:-?}|${HITRATE:-?}|$((VRAM_PEAK / 1024))GB|${RAM_DELTA_MB}MB|${SWAP_DELTA_MB}MB"

  # Tear down before next size
  kill_engine || true
done

# ─── Results table ────────────────────────────────────────────────────────────
log ""
log "============================================================"
log " RESULTS"
log "============================================================"
printf "%-8s | %-6s | %-9s | %-7s | %-9s | %-8s | %-6s | %-9s | %-8s | %-8s\n" \
    "CTX" "STATUS" "PROMPT" "CACHED" "PREFILL" "DECODE" "HIT%" "VRAM" "RAM_Δ" "SWAP_Δ" >> "$SWEEP_LOG"
printf "%-8s-+-%-6s-+-%-9s-+-%-7s-+-%-9s-+-%-8s-+-%-6s-+-%-9s-+-%-8s-+-%-8s\n" \
    "--------" "------" "---------" "-------" "---------" "--------" "------" "---------" "--------" "--------" >> "$SWEEP_LOG"

for CTX in "${WINDOWS[@]}"; do
  r="${RESULTS[$CTX]:-N/A}"
  if [[ "$r" == OK\|* ]]; then
    IFS='|' read -r _ st pt ct pf dc hr vr rm sw <<< "$r"
    printf "%-8s | %-6s | %-9s | %-7s | %-9s | %-8s | %-6s | %-9s | %-8s | %-8s\n" \
        "$CTX" "$st" "$pt" "$ct" "$pf" "$dc" "$hr" "$vr" "$rm" "$sw" >> "$SWEEP_LOG"
  else
    printf "%-8s | %-6s | %s\n" "$CTX" "FAIL" "$r" >> "$SWEEP_LOG"
  fi
done

log ""
log "Full table written to: $SWEEP_LOG"
log "Engine logs rotated under: /tmp/ctx_sweep_logs/"
log ""
log "Stack left DOWN. Restart with: ./start_llm_strata.sh"
