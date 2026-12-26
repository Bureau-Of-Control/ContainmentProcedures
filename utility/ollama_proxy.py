#!/usr/bin/env python3
"""Ollama VS Code BYOM payload proxy.

Rewrites every incoming request so that it always targets a single fixed
model, regardless of the model ID the client (VS Code BYOM) sends. This lets
you register multiple BYOM entries pointing at this proxy with different
model IDs while all hit the same local Ollama model — only the per-entry
parameters differ.

Thinking depth: VS Code BYOM sends the entry "id" as the request "model", so
the ID itself can carry a directive that the proxy decodes into
reasoning_effort (the parameter Ollama's OpenAI-compat endpoint actually
honours — top-level "think" is silently ignored there):
    qwen3-coder-nothink      -> reasoning_effort "none"
    qwen3-coder-think-low    -> "low"   (also medium / high / max)

Optional: filters Windows-native tools out of POST /v1/chat/completions
payloads so they never enter the model context (Linux-only environments).

Web UI (stdlib only, black console theme):
    http://localhost:<port>/_log     live log viewer (polls every 2s)
    http://localhost:<port>/_status  GPU (nvidia-smi) + loaded models
                                     (ollama ps), auto-refreshes every 5s,
                                     plus a "Shut down setup" button
    POST /_shutdown (or the status-page button)
                                     clean shutdown of the whole setup:
                                     SIGTERM the Ollama backend, wait for
                                     it to exit, then stop the proxy
                                     (releases all VRAM)

Usage:
    python3 ollama_proxy.py --model qwen3-coder \
        [--ollama-url http://127.0.0.1:11434] \
        [--port 8085] \
        [--default-effort none|low|medium|high|max] \
        [--filter-windows-tools] \
        [--password <secret>] \
        [--auth-user proxy] \
        [--log-file ollama_proxy.log]

Optional shared-secret authentication (--password): when set, every proxied
request must present the secret as its API key ("Authorization: Bearer <pw>" or
"x-api-key: <pw>") — VS Code BYOK puts it in the model group's "apiKey" field —
and the web UI endpoints (/_log, /_status) require HTTP Basic auth (username =
--auth-user, default "proxy"; password = --password). Omit --password to run with no protection.

All log output (per-request lines, config banner, crash tracebacks) is
duplicated to --log-file in addition to the console.
"""

import argparse
import base64
import hmac
import json
import os
import queue
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import traceback
import uuid
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request
import urllib.error


class _PrependReader:
    """Read wrapper that re-delivers a previously-read byte before the rest.

    Used by handle_one_request: we read 1 byte to detect TLS, and if it's
    not TLS we need to hand it back to BaseHTTPRequestHandler which reads
    the request line from self.rfile. This class prepends that byte.
    """
    def __init__(self, prepend: bytes, underlying):
        self._buf = prepend
        self._underlying = underlying

    def read(self, size=-1):
        if self._buf:
            data = self._buf
            self._buf = b""
            return data[:size] if size >= 0 else data
        return self._underlying.read(size)

    def readline(self, length=None):
        if self._buf:
            first_byte = self._buf
            self._buf = b""
            rest = self._underlying.readline(length)
            return first_byte + rest
        return self._underlying.readline(length)

    def __getattr__(self, name):
        return getattr(self._underlying, name)


class _Tee:
    """Write to several streams (console + log file), flushing each write so
    crashes are never lost in a buffer."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
            except Exception:
                pass
        # Flush immediately so log lines (and crash tracebacks) are on disk
        # even if the process dies before a buffer would drain naturally.
        self.flush()
        return len(s)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass

# Hop-by-hop headers that must not be forwarded between client and backend.
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
}

# Windows-native tool patterns (case-insensitive, word-bounded so that e.g.
# "command" or "cmdline" are NOT matched).
WINDOWS_TOOL_PATTERNS = re.compile(
    r"\b(powershell|pwsh|cmd(?:\.exe)?|win32|windows)\b", re.IGNORECASE
)

# Thinking-depth directives encoded into the BYOM model ID (VS Code sends the
# entry "id" as the request "model"). Examples:
#   qwen3-coder-nothink      -> reasoning_effort "none"
#   qwen3-coder-think-low    -> "low"  (also medium / high / max)
THINK_DIRECTIVE = re.compile(
    r"[-_](nothink|think[-_](none|low|medium|high|max))$", re.IGNORECASE
)

VALID_EFFORTS = ("none", "low", "medium", "high", "max")

# Default username shown in the web UI's HTTP Basic-auth prompt when --password
# is set. The password itself always comes from --password; this is only the
# account name the browser asks for alongside it. Override with --auth-user.
DEFAULT_AUTH_USER = "proxy"

# Socket timeout (seconds) for the upstream Ollama connection during CONNECT
# and HEADER phases. Once headers arrive, _iter_upstream_lines switches the
# socket to blocking mode (no timeout), so long thinking silences in the body
# phase are simply "no data yet" — client liveness is polled instead. This
# matters when the CLIENT has gone away (aborted request): without it the
# handler thread would sit blocked in urlopen() forever, holding its place in
# Ollama's single-slot queue and starving every new request behind it.
UPSTREAM_READ_TIMEOUT = float(os.environ.get("PROXY_UPSTREAM_TIMEOUT", "30"))

# How many times to retry a failed upstream connection (Ollama down, socket
# reset while queued) before giving up. Retries only happen BEFORE any response
# byte has been sent to the client — once streaming starts we cannot re-issue
# the request. Also bounds kill-and-respawn attempts for non-streaming requests
# whose reader worker dies before any data arrived (see do_POST).
UPSTREAM_RETRY_ATTEMPTS = int(os.environ.get("PROXY_UPSTREAM_RETRIES", "3"))
UPSTREAM_RETRY_BACKOFF = float(os.environ.get("PROXY_UPSTREAM_BACKOFF", "1.0"))

# Patient retry for "slot busy" responses (429 / 5xx) in the HEADER phase.
# Ollama runs single-slot here; when a previous generation is still finishing
# and an overlapping request arrives, it rejects the new one with 503. Rather
# than surfacing that to VS Code immediately, keep the client waiting and
# re-issue until the slot frees up. Bounded by a total budget (kept under VS
# Code's ~150s idle timeout — beyond that it disconnects regardless) and an
# interval between attempts; aborted early if the client leaves. 0 disables
# patient retry (falls back to surfacing the error right away).
BUSY_RETRY_BUDGET = float(os.environ.get("PROXY_BUSY_RETRY_BUDGET", "120"))
BUSY_RETRY_INTERVAL = float(os.environ.get("PROXY_BUSY_RETRY_INTERVAL", "30"))

# Max time (seconds) to wait for Ollama's response HEADERS before giving up.
# This bounds the "queue wait" phase only — NOT generation duration (streaming
# is unbounded, as always). With a single slot, Ollama ACCEPTS an overlapping
# request and silently queues it behind the running generation (observed: a
# compaction request queued 120s+ behind a 4m28s generation), so this deadline
# must comfortably exceed typical long-generation durations or we fail the
# request with a bare 503 while the slot frees up moments later. The wait loop
# polls client liveness every 0.5s and bails early if the client leaves, so a
# generous value costs nothing when the client's own header timeout is shorter.
# Keep it at/under the client's headers timeout (undici default: 300s).
# 0 disables the limit.
MAX_QUEUE_WAIT = float(os.environ.get("PROXY_MAX_QUEUE_WAIT", "300"))

# Generous receive buffer for upstream sockets. After a long thinking phase
# Ollama flushes the entire answer in one burst; a larger SO_RCVBUF lets the
# kernel absorb it without backpressure stalling our read loop. 4 MB is well
# within "reasonable" for a local proxy and covers even very long responses.
UPSTREAM_RCVBUF = int(os.environ.get("PROXY_UPSTREAM_RCVBUF", str(4 * 1024 * 1024)))

# Keep-alive ping interval (seconds) for the CLIENT-facing SSE stream. During
# deep thinking / context compaction Ollama can emit no bytes for minutes; a
# client with an idle timeout (VS Code ~150s) will then close its connection,
# which makes us abort the in-flight generation and lose the answer. Emitting
# an SSE comment line (`: keep-alive`) every KEEPALIVE_INTERVAL seconds of
# upstream silence resets the client's idle timer so it stays connected while
# Ollama works. Comment lines are ignored by conforming SSE parsers, so they
# never corrupt the stream. 0 disables pings. Must be well under the client's
# idle timeout (15s is safely below typical 30-150s limits without spamming).
KEEPALIVE_INTERVAL = float(os.environ.get("PROXY_KEEPALIVE_INTERVAL", "15"))

# --- Reasoning-chunk coalescing --------------------------------------------
# Ollama emits one SSE event per reasoning token: {"delta":{"content":"","reasoning":"The"}}
# then {"delta":{"reasoning":" user"}}, etc. VS Code / Copilot treats every SSE event
# carrying `delta.reasoning` as a SEPARATE discrete thinking block ("Thought for Xs"),
# not an incremental append to the current one. So sending N small events during thinking
# produces N separate blocks in the UI, each showing only 2-5 words — which looks broken/
# stuttery regardless of how fast or smoothly we stream them.
#
# Fix: buffer consecutive reasoning-only chunks and emit them as ONE merged SSE event.
# The buffer is flushed when ANY of these happens (whichever comes first):
#   - a non-reasoning chunk arrives (content token, tool_call, finish_reason) → immediate flush, no waiting
#   - [DONE] / stream end → final drain before closing
#   - REASONING_FLUSH_INTERVAL seconds elapsed since last flush (default: 5 s) → periodic flush so long thoughts produce visible progress cards AND runaway n-gram loops are spotted early instead of only after hitting the context ceiling
#   - REASONING_FLUSH_CHARS characters accumulated (default: 1000) → size-based safety valve so fast token cadence can't outrun the time window either
# During the buffering window we send periodic keep-alive comment lines (`: keep-alive\n`)
# to the client so VS Code doesn't drop us on its idle timeout while Ollama is actively
# streaming tokens but we haven't forwarded anything yet.
#
# Tunables (env vars):
#   PROXY_REASONING_FLUSH_INTERVAL – max seconds between forced flushes (default: 5)
#   PROXY_REASONING_FLUSH_CHARS    – max chars before forced mid-thinking flush (default: 1000)
#   Set BOTH to 0 for pure passthrough (no merging at all; legacy behaviour).
#
# Why these defaults? VS Code renders each SSE event carrying delta.reasoning as a SEPARATE "Thought for Xs" card. Without coalescing, Ollama's per-token streaming produces dozens of tiny cards. With INTERVAL=5 / CHARS=1000 you get one readable card every ~5s or ~1k chars — enough granularity to spot Qwen n-gram recursion loops in real time without drowning in fragments. Bump both higher (e.g. 30/999999) if you prefer fewer, larger cards and don't need loop monitoring.
REASONING_FLUSH_CHARS = int(os.environ.get("PROXY_REASONING_FLUSH_CHARS", "1000"))
REASONING_FLUSH_INTERVAL = float(os.environ.get("PROXY_REASONING_FLUSH_INTERVAL", "5"))



def _chunk_is_reasoning_only(chunk):
    """True when an SSE chat.completion.chunk's sole payload is reasoning text.

    A chunk qualifies if: exactly one choice, its delta has non-empty `reasoning`,
    and the delta has no other *meaningful* keys (empty-string content / role are
    tolerated — Ollama emits them alongside every reasoning token). Tool calls,
    finish_reason set on this chunk, or a real content string disqualify it so we
    never merge across semantic boundaries.
    """
    if not isinstance(chunk, dict):
        return False
    choices = chunk.get("choices")
    if not isinstance(choices, list) or len(choices) != 1:
        return False
    ch = choices[0]
    if not isinstance(ch, dict):
        return False
    delta = ch.get("delta")
    if not isinstance(delta, dict):
        return False
    rsn = delta.get("reasoning")
    if not (isinstance(rsn, str) and rsn):
        return False
    # Any other meaningful key in the delta means this is NOT a pure reasoning tick.
    # Tolerated keys: role (Ollama bundles the assistant-role announcement with the FIRST reasoning token — semantically neutral), plus any value that's an empty placeholder. Without tolerating `role`, the very first thinking token always escapes buffering and VS Code renders it as its own separate card before the merged block begins.
    for k, v in delta.items():
        if k == "reasoning" or k == "role":
            continue
        if v in ("", None, []):  # tolerate empty placeholders Ollama emits alongside reasoning
            continue
        return False
    if ch.get("finish_reason"):
        return False
    return True


def _extract_reasoning_piece(chunk):
    """Return the reasoning string from a qualifying chunk, or None."""
    try:
        d = chunk["choices"][0].get("delta")
        rsn = d.get("reasoning") if isinstance(d, dict) else None
        return rsn if (isinstance(rsn, str) and rsn) else None
    except (KeyError, IndexError, TypeError):
        return None


def _merge_reasoning_chunks(first_chunk: dict, pieces: list[str], part_id: str | None = None) -> bytes:
    """Build one SSE `data:` line whose payload is `first_chunk` with its single
    choice's delta.reasoning replaced by "".join(pieces). If part_id is given, it is
    injected into multiple plausible locations so VS Code can group consecutive
    reasoning events into ONE thinking block instead of creating a new UI card per event.

    Returns encoded UTF-8."""
    import copy as _copy  # local to avoid a top-level import for this small helper
    merged = _copy.deepcopy(first_chunk)
    choices = merged["choices"]
    delta = choices[0]["delta"]
    # Preserve any other keys the first chunk carried (role etc.); just replace reasoning.
    delta["reasoning"] = "".join(pieces)

    # Stable part ID — tells VS Code these chunks belong to the same thinking session.
    # We inject in several likely-read locations since we don't know exactly which field
    # the BYOM parser checks. Harmless if ignored by other clients.
    if part_id:
        delta["reasoning_part_id"] = part_id       # inside delta (most natural spot)
        merged["reasoning_part_id"] = part_id      # top-level on the chunk object

    return ("data: " + json.dumps(merged, ensure_ascii=False) + "\n\n").encode("utf-8")


def _inject_reasoning_part_id(chunk_dict: dict, part_id: str) -> bytes:
    """For passthrough (non-buffered) reasoning chunks: inject a stable part ID so VS Code groups them. Returns encoded SSE line."""
    import copy as _copy  # local to avoid a top-level import for this small helper
    c = _copy.deepcopy(chunk_dict)
    try:
        delta = c["choices"][0]["delta"]
        delta["reasoning_part_id"] = part_id
        c["reasoning_part_id"] = part_id
    except (KeyError, IndexError, TypeError):
        pass  # malformed — emit as-is without injection
    return ("data: " + json.dumps(c, ensure_ascii=False) + "\n\n").encode("utf-8")


class _UpstreamHTTPHandler(urllib.request.HTTPHandler):
    """urllib handler that sets a generous SO_RCVBUF on upstream sockets."""

    def http_open(self, req):
        resp = super().http_open(req)
        try:
            sock = None
            fp = getattr(resp, "fp", None)
            if fp is not None:
                raw = getattr(fp, "raw", None)
                if raw is not None:
                    sock = getattr(raw, "_sock", None)
            if sock is not None:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, UPSTREAM_RCVBUF)
        except (AttributeError, OSError):
            pass  # best-effort; never break the request over buffer tuning
        return resp


_UPSTREAM_OPENER = urllib.request.build_opener(_UpstreamHTTPHandler())

# Registry of in-flight upstream connections (for /_abort and graceful
# shutdown). Thread-safe: only mutated under _ACTIVE_LOCK.
_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CONNECTIONS: dict[str, urllib.response.addinfourl] = {}

# --- Auto-recovery from a wedged upstream ---------------------------------
# With OLLAMA_NUM_PARALLEL=1 a single abandoned generation can hold the only
# slot, so every later request queues until MAX_QUEUE_WAIT and fails — even
# after Ollama itself recovers. We track consecutive failed requests; once the
# streak crosses a threshold we proactively abort ALL in-flight upstreams to
# free any wedged slot (the "re-establish connectivity with Ollama" path). A
# successful request resets the streak.
_UPSTREAM_FAIL_STREAK = 0
_UPSTREAM_FAIL_LOCK = threading.Lock()
RECOVERY_FAIL_THRESHOLD = int(os.environ.get("PROXY_RECOVERY_FAILS", "3"))

# Process start time (epoch seconds) — reported as uptime_s in /_health & /_status/data.
START_TIME = time.time()


def _log(msg: str) -> None:
    """Emit one timestamped [proxy] log line.

    Every proxy log entry is prefixed with a local date+time so that entries
    from different requests (and restarts) can be correlated in the log file
    without guessing at ordering. stdout is tee'd to --log-file, so this lands
    on both the console and disk.
    """
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [proxy] {msg}")


def _note_upstream_failure():
    """Record a failed upstream attempt; returns True if recovery (abort-all)
    should be triggered this time."""
    global _UPSTREAM_FAIL_STREAK
    with _UPSTREAM_FAIL_LOCK:
        _UPSTREAM_FAIL_STREAK += 1
        streak = _UPSTREAM_FAIL_STREAK
    if streak >= RECOVERY_FAIL_THRESHOLD:
        _log(f"{streak} consecutive upstream failures — "
             f"aborting in-flight upstreams to free any wedged Ollama slot")
        abort_all_upstreams("auto-recovery after repeated failures")
        return True
    return False


def _note_upstream_success():
    global _UPSTREAM_FAIL_STREAK
    with _UPSTREAM_FAIL_LOCK:
        if _UPSTREAM_FAIL_STREAK:
            _log(f"upstream recovered (was {_UPSTREAM_FAIL_STREAK} failed in a row)")
        _UPSTREAM_FAIL_STREAK = 0


def abort_all_upstreams(reason):
    """Close every in-flight upstream connection so Ollama aborts its
    generation(s) and frees the slot immediately. Returns count closed."""
    with _ACTIVE_LOCK:
        conns = list(_ACTIVE_CONNECTIONS.items())
        _ACTIVE_CONNECTIONS.clear()
    for rid, resp in conns:
        try:
            resp.close()
        except Exception:
            pass
    if conns:
        _log(f"aborted {len(conns)} upstream connection(s): {reason}")
    return len(conns)


def _health_payload():
    """Build the /_health JSON dict. Shared by GET /_health and /_status/data so
    both always report identical runtime state (active upstreams, fail streak)."""
    with _ACTIVE_LOCK:
        active = len(_ACTIVE_CONNECTIONS)
    with _UPSTREAM_FAIL_LOCK:
        streak = _UPSTREAM_FAIL_STREAK
    return {
        "status": "ok",
        "uptime_s": int(time.time() - START_TIME),
        "active_upstreams": active,
        "fail_streak": streak,
        "recovery_threshold": RECOVERY_FAIL_THRESHOLD,
    }


def think_directive(model_id):
    """Decode a thinking-depth directive from a BYOM model ID, or None."""
    m = THINK_DIRECTIVE.search(str(model_id))
    if not m:
        return None
    if m.group(1).lower() == "nothink":
        return "none"
    return (m.group(2) or "none").lower()


def parse_args():
    parser = argparse.ArgumentParser(
        description="Proxy that forces all requests to a single Ollama model."
    )
    parser.add_argument(
        "--ollama-url",
        default="http://127.0.0.1:11434",
        help="Base URL of the backend Ollama service "
             "(default: http://127.0.0.1:11434)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8085,
        help="Port this proxy listens on (default: 8085)",
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Target model ID to force into every request (mandatory)",
    )
    parser.add_argument(
        "--filter-windows-tools",
        action="store_true",
        default=False,
        help="Strip Windows-native tools (*powershell*, *cmd*, *win32*) from "
             "POST /v1/chat/completions payloads; keep Linux/POSIX tools only",
    )
    parser.add_argument(
        "--default-effort",
        choices=VALID_EFFORTS,
        default=None,
        help="reasoning_effort to inject when the model ID carries no "
             "-nothink / -think-<level> directive (default: none injected)",
    )
    parser.add_argument(
        "--log-file",
        default="ollama_proxy.log",
        help="Duplicate all log output (stdout+stderr) to this file, "
             "including crash tracebacks (default: ollama_proxy.log; "
             "pass /dev/null to disable)",
    )
    parser.add_argument(
        "--password",
        default="",
        help="Shared secret that clients must present as their API key "
             "(VS Code BYOK 'apiKey') and as the HTTP Basic-auth password for "
             "the web UI. Empty (default) disables all authentication.",
    )
    parser.add_argument(
        "--auth-user",
        default=DEFAULT_AUTH_USER,
        help=f"Username for the web UI's HTTP Basic auth prompt when --password "
             f"is set (default: {DEFAULT_AUTH_USER})",
    )
    return parser.parse_args()


def tool_is_windows(tool):
    """Return True if a tool definition matches Windows-native patterns."""
    if not isinstance(tool, dict):
        return False
    # OpenAI/Ollama schema nests the function under "function"; also accept
    # top-level name/description for robustness.
    fn = tool.get("function")
    if not isinstance(fn, dict):
        fn = {}
    name = str(tool.get("name", "") or fn.get("name", ""))
    desc = str(tool.get("description", "") or fn.get("description", ""))
    return bool(WINDOWS_TOOL_PATTERNS.search(name)
                or WINDOWS_TOOL_PATTERNS.search(desc))


def filter_windows_tools(payload):
    """Remove Windows-native tools from a chat-completions payload in place."""
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return 0

    kept = [t for t in tools if not tool_is_windows(t)]
    removed = len(tools) - len(kept)
    if removed == 0:
        return 0

    payload["tools"] = kept
    # If nothing is left, drop the field entirely and any tool_choice that
    # references a now-missing Windows tool. Handles both dict-form ({"type":
    # "function", ...}) and list-form (["name1", "name2"]) tool_choice.
    if not kept:
        payload.pop("tools", None)
        val = payload.get("tool_choice")
        if isinstance(val, dict):
            fn = val.get("function")
            name = str(val.get("name", "") or (fn.get("name", "") if isinstance(fn, dict) else ""))
            if WINDOWS_TOOL_PATTERNS.search(name):
                payload.pop("tool_choice", None)
        elif isinstance(val, list):
            # Drop entries that name a Windows tool; remove the field entirely
            # if nothing remains (mirrors the dict-form behaviour above).
            kept_choices = [e for e in val
                            if not (isinstance(e, str) and WINDOWS_TOOL_PATTERNS.search(e))]
            if len(kept_choices) == 0:
                payload.pop("tool_choice", None)
            else:
                payload["tool_choice"] = kept_choices
    return removed


# --- Web UI endpoints: /_log and /_status ----------------------------------
# Both are stdlib-only. The pages are self-contained HTML (inline CSS/JS, no
# external assets); the browser polls small JSON endpoints that this process
# serves. Log tailing reads from the END of the log file (seek + backward
# scan) so it stays O(lines) regardless of file size; GPU/model data comes
# from nvidia-smi and `ollama ps` via subprocess.

LOG_TAIL_MAX_LINES = 2000   # cap on lines returned per /_log/tail poll


def _tail_log_lines(path, max_lines):
    """Return the last up-to-max_lines lines of a text file (no full read).

    Scans backward from EOF collecting newline offsets. Tolerates a missing
    or truncated file (returns []). The final line may lack a trailing
    newline (log still being written) — that's fine, we return it as-is.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return []
            # Read in chunks from the end until we have enough newlines.
            chunk = 64 * 1024
            pos = size
            count = 0
            while pos > 0 and count <= max_lines:
                step = min(chunk, pos)
                f.seek(pos - step)
                data = f.read(step)
                # Count newlines in this chunk (scan from the end).
                for i in range(len(data) - 1, -1, -1):
                    if data[i] == 0x0A:
                        count += 1
                        if count > max_lines:
                            break
                pos -= step
            # We now know where line (max_lines+1)-th-from-end starts; read
            # from there to EOF and split.
            f.seek(pos)
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = tail.splitlines()
    return lines[-max_lines:]


def _run_cmd(cmd, timeout=10):
    """Run a command, return (returncode, stdout_text). Never raises."""
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or ""
    except (OSError, subprocess.SubprocessError) as e:
        return -1, f"error: {e}"


def _gpu_status():
    """Query nvidia-smi for per-GPU name/temp/power/memory. Stdlib only."""
    rc, out = _run_cmd([
        "nvidia-smi",
        "--query-gpu=name,temperature.gpu,power.draw,memory.used,memory.total",
        "--format=csv,noheader,nounits",
    ])
    if rc != 0:
        return {"available": False, "error": out.strip() or "nvidia-smi failed"}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        def _num(s):
            try:
                v = float(s)
                return int(v) if v == int(v) else v
            except ValueError:
                return s
        gpus.append({
            "name": parts[0],
            "temp_c": _num(parts[1]),
            "power_w": _num(parts[2]),
            "mem_used_mib": _num(parts[3]),
            "mem_total_mib": _num(parts[4]),
        })
    return {"available": True, "gpus": gpus}


def _ollama_ps():
    """Parse `ollama ps` into a list of loaded-model rows. Stdlib only."""
    rc, out = _run_cmd(["ollama", "ps"])
    if rc != 0:
        return {"available": False, "error": out.strip() or "ollama ps failed"}
    lines = [l for l in out.splitlines() if l.strip()]
    if not lines:
        return {"available": True, "models": []}
    # Header line is the first; data rows are separated by 2+ spaces (values
    # like "17 GB" contain single spaces and must stay intact). `ollama ps`
    # columns: NAME ID SIZE PROCESSOR CONTEXT RUNNER UNTIL. A row with fewer
    # fields than the header is a wrapped continuation of the previous row's
    # last column (narrow terminal) — append it there.
    def _split_row(line):
        return [p.strip() for p in re.split(r"\s{2,}", line.strip()) if p.strip()]

    header = _split_row(lines[0])
    models = []
    for row in lines[1:]:
        parts = _split_row(row)
        if not parts:
            continue
        if len(parts) < len(header):
            # Continuation of the previous row's last column.
            if models:
                key = header[-1]
                models[-1][key] += " " + " ".join(parts)
            continue
        if len(parts) > len(header):
            # Keep everything from the second-to-last column onward together
            # (the final column, e.g. UNTIL, may contain spaces).
            head = parts[:len(header) - 1]
            tail = " ".join(parts[len(header) - 1:])
            parts = head + [tail]
        models.append(dict(zip(header, parts)))
    return {"available": True, "models": models}


# --- Clean shutdown ----------------------------------------------------------
# POST /_shutdown (Basic-auth protected like the rest of the web UI): cleanly
# stop the whole setup — send SIGTERM to the Ollama backend process, wait for
# it to exit (polling the backend's /api/version), then abort in-flight
# upstreams and shut the proxy down. The backend PID is discovered via the
# listening socket on the backend port (/proc/net/tcp), so no process-group or
# parent-PID assumptions are needed — this also works when the proxy was
# started by a launcher script.

BACKEND_SHUTDOWN_TIMEOUT = float(
    os.environ.get("PROXY_SHUTDOWN_TIMEOUT", "60"))  # seconds to wait for the backend to exit


def _listener_pids_on_port(port):
    """PIDs of processes with a LISTEN socket bound to this host's port."""
    hex_port = f"{port:04X}"
    pids = set()

    def _collect(path):
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as f:
                next(f, None)  # header line
                for line in f:
                    parts = line.split()
                    if len(parts) < 10 or parts[3] != "0A":
                        continue  # 0A = TCP_LISTEN
                    local = parts[1]
                    inode = parts[9]
                    if not local.endswith(":" + hex_port):
                        continue
                    try:
                        with os.scandir("/proc") as scan:
                            for ent in scan:
                                if not ent.name.isdigit():
                                    continue
                                try:
                                    for fd in os.listdir(f"/proc/{ent.name}/fd"):
                                        try:
                                            if os.readlink(f"/proc/{ent.name}/fd/{fd}") == f"socket:[{inode}]":
                                                pids.add(int(ent.name))
                                                return
                                        except OSError:
                                            continue
                                except OSError:
                                    continue
                    except OSError:
                        continue
        except OSError:
            pass

    _collect("/proc/net/tcp")
    _collect("/proc/net/tcp6")
    return pids


def _backend_up(timeout=2.0):
    """True when the backend still answers /api/version."""
    try:
        req = urllib.request.Request(f"{RewriteProxyHandler.ollama_url}/api/version", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            resp.read()
        return True
    except Exception:
        return False


def _kill_backend():
    """SIGTERM the process(es) listening on the backend port.

    Returns the sorted list of PIDs signalled (empty if none found).
    """
    try:
        port = int(urllib.parse.urlsplit(RewriteProxyHandler.ollama_url).port or 80)
    except ValueError:
        port = 0
    pids = sorted(_listener_pids_on_port(port)) if port else []
    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError as e:
            _log(f"could not SIGTERM backend pid {pid}: {e}")
    return pids


def _wait_backend_exit(timeout=BACKEND_SHUTDOWN_TIMEOUT):
    """Poll until the backend stops answering; True if it went away."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if not _backend_up(timeout=2.0):
            return True
        time.sleep(1.0)
    return False


def _shutdown_setup(reason):
    """Cleanly stop the whole setup: SIGTERM the backend, wait for it to
    exit, then abort in-flight upstreams and shut the proxy down."""
    _log(f"clean shutdown requested ({reason}) — sending SIGTERM to backend "
         f"{RewriteProxyHandler.ollama_url}")
    pids = _kill_backend()
    if pids:
        _log(f"SIGTERM sent to backend pid(s): {', '.join(map(str, pids))}; "
             f"waiting up to {BACKEND_SHUTDOWN_TIMEOUT:.0f}s for it to exit")
    else:
        _log("no backend listener found on the backend port — is it running?")
    if _wait_backend_exit():
        _log("backend has exited — releasing proxy resources")
    else:
        _log(f"WARNING: backend did not exit within {BACKEND_SHUTDOWN_TIMEOUT:.0f}s — "
             f"shutting the proxy down anyway")
    abort_all_upstreams("clean shutdown")
    hook = RewriteProxyHandler.shutdown_server
    if hook:
        threading.Thread(target=hook, daemon=True).start()


# --- HTML pages (self-contained, black console theme) -----------------------

_LOG_PAGE_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Ollama Proxy — Log</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin:0; padding:0; height:100%; background:#0a0e14; }
  body { display:flex; flex-direction:column; font-family:"Cascadia Code","JetBrains Mono",Consolas,"DejaVu Sans Mono",monospace; }
  header { display:flex; align-items:center; gap:12px; padding:8px 14px; background:#0d1320; border-bottom:1px solid #1e2a3a; color:#9fb3c8; font-size:13px; }
  header .dot { width:9px; height:9px; border-radius:50%; background:#3fb950; box-shadow:0 0 6px #3fb950; }
  header .dot.stale { background:#d29922; box-shadow:0 0 6px #d29922; }
  header a { color:#58a6ff; text-decoration:none; margin-left:auto; font-size:13px; }
  header a:hover { text-decoration:underline; }
  #wrap { flex:1 1 auto; overflow-y:auto; padding:10px 14px; line-height:1.5; font-size:13px; white-space:pre-wrap; word-break:break-word; }
  .ln { color:#c9d1d9; }
  .ts { color:#6e7f8f; }
  .err, .warn { color:#ff7b72; }
  .warn { color:#ffa657; }
  .ok { color:#3fb950; }
  .info { color:#58a6ff; }
</style></head>
<body>
<header>
  <span class="dot" id="dot"></span><span>Ollama Proxy — live log (polls every 2s)</span>
  <a href="/_status">/_status</a>
</header>
<div id="wrap"></div>
<script>
const wrap = document.getElementById('wrap');
const dot = document.getElementById('dot');
let lastCount = -1;
async function poll() {
  try {
    const r = await fetch('/_log/tail?lines=2000');
    const j = await r.json();
    if (!j.ok) throw new Error(j.error || 'bad response');
    dot.classList.remove('stale');
    const stick = wrap.scrollTop + wrap.clientHeight >= wrap.scrollHeight - 40;
    let html = '';
    for (const line of j.lines) {
      // Colour by content: timestamp dim, errors red, warnings amber.
      let cls = 'ln';
      if (/\\b(error|exception|traceback|failed|fatal)\\b/i.test(line)) cls = 'err';
      else if (/\\b(warning|warn)\\b/i.test(line)) cls = 'warn';
      const esc = line.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
      // Dim the leading [YYYY-MM-DD HH:MM:SS] timestamp.
      html += '<span class="' + cls + '">' + esc.replace(/^\\[[^\\]]*\\]/, m => '</span><span class="ts">' + m + '<span class="' + cls + '">') + '</span>\\n';
    }
    wrap.innerHTML = html;
    if (stick || j.lines.length !== lastCount) wrap.scrollTop = wrap.scrollHeight;
    lastCount = j.lines.length;
  } catch (e) {
    dot.classList.add('stale');
  }
}
poll();
setInterval(poll, 2000);
</script>
</body></html>
"""

_STATUS_PAGE_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Ollama Proxy — Status</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  html, body { margin:0; padding:0; min-height:100%; background:#0a0e14; }
  body { font-family:"Cascadia Code","JetBrains Mono",Consolas,"DejaVu Sans Mono",monospace; color:#c9d1d9; padding:16px; }
  header { display:flex; align-items:center; gap:12px; margin-bottom:18px; }
  header .dot { width:9px; height:9px; border-radius:50%; background:#3fb950; box-shadow:0 0 6px #3fb950; }
  header .dot.stale { background:#d29922; box-shadow:0 0 6px #d29922; }
  header a { color:#58a6ff; text-decoration:none; margin-left:auto; font-size:13px; }
  h2 { color:#58a6ff; font-size:14px; margin:22px 0 8px; border-bottom:1px solid #1e2a3a; padding-bottom:5px; text-transform:uppercase; letter-spacing:.08em; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th, td { text-align:left; padding:6px 10px; border-bottom:1px solid #141d2b; white-space:nowrap; }
  th { color:#8b98a9; font-weight:normal; text-transform:uppercase; font-size:11px; letter-spacing:.05em; }
  td.num, th.num { text-align:right; }
  .ok { color:#3fb950; } .bad { color:#ff7b72; } .dim { color:#6e7f8f; }
  .bar { display:inline-block; width:120px; height:8px; background:#141d2b; border-radius:4px; overflow:hidden; vertical-align:middle; margin-right:8px; }
  .bar > i { display:block; height:100%; background:#3fb950; }
  .bar > i.hot { background:#ff7b72; }
  #stamp { color:#6e7f8f; font-size:12px; margin-left:auto; }
  #sdwrap { display:flex; align-items:center; gap:12px; flex-wrap:wrap; margin:6px 0 4px; }
  #shutdownBtn { background:#3d1418; color:#ff7b72; border:1px solid #6e2b31; border-radius:6px; padding:8px 18px; font:inherit; font-size:13px; cursor:pointer; }
  #shutdownBtn:hover { background:#582026; }
  #shutdownBtn:disabled { opacity:.5; cursor:default; }
  #sdMsg { font-size:12px; color:#ffa657; }
</style></head>
<body>
<header>
  <span class="dot" id="dot"></span><span>Ollama Proxy — status (auto-refresh 5s)</span>
  <span id="stamp"></span>
  <a href="/_log">/_log</a>
</header>

<div id="sdwrap">
  <button id="shutdownBtn" onclick="shutdownSetup()">⏻ Shut down setup</button>
  <span id="sdMsg" class="dim">SIGTERMs the Ollama backend, waits for it to exit, then stops the proxy. Releases all VRAM.</span>
</div>

<h2>Runtime state (<a href="/_health">/_health</a>)</h2>
<div id="runtime"><span class="dim">loading…</span></div>

<h2>Proxy configuration (CLI parameters)</h2>
<div id="cli"><span class="dim">loading…</span></div>

<h2>GPU (nvidia-smi)</h2>
<div id="gpu"><span class="dim">loading…</span></div>

<h2>Loaded models (ollama ps)</h2>
<div id="models"><span class="dim">loading…</span></div>

<script>
const dot = document.getElementById('dot');
function esc(s){ return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;'); }
function bar(pct){ const p = Math.max(0, Math.min(100, pct)); const hot = p > 85 ? 'hot' : ''; return '<span class="bar"><i class="'+hot+'" style="width:'+p+'%"></i></span>' + p.toFixed(0) + '%'; }
async function load() {
  try {
    const r = await fetch('/_status/data');
    const j = await r.json();
    if (!j.ok) throw new Error(j.error || 'bad response');
    dot.classList.remove('stale');
    document.getElementById('stamp').textContent = 'updated ' + new Date().toLocaleTimeString();

    // Runtime state — same data as GET /_health (uptime, active upstreams, fail streak)
    let rt = '<span class="dim">unavailable</span>';
    if (j.status !== undefined) {
      const up = j.uptime_s == null ? '' : Math.floor(j.uptime_s / 3600) + 'h ' + Math.floor((j.uptime_s % 3600) / 60) + 'm';
      const rows = [
        ['status', j.status],
        ['active_upstreams', String(j.active_upstreams)],
        // Red when the proxy is currently in a failed-upstream streak — worth attention.
        ['fail_streak', String(j.fail_streak), Number(j.fail_streak) > 0 ? 'bad' : ''],
        ['recovery_threshold', String(j.recovery_threshold)],
        ['uptime', up],
      ].map(([k, v, cls]) => '<tr><td class="dim">' + esc(k) + '</td><td class="' + (cls||'') + '">' + esc(v) + '</td></tr>').join('');
      rt = '<table>' + rows + '</table>';
    }
    document.getElementById('runtime').innerHTML = rt;

    // CLI parameters the proxy was started with
    let c = '<span class="dim">unavailable</span>';
    if (j.cli) {
      const rows = [
        ['argv', j.cli.argv ? j.cli.argv.join(' ') : ''],
        ['model', j.cli.model],
        ['port', j.cli.port],
        ['ollama_url', j.cli.ollama_url],
        ['default_effort', j.cli.default_effort == null ? '(none)' : j.cli.default_effort],
        ['filter_windows_tools', String(j.cli.filter_windows_tools)],
        ['log_file', j.cli.log_file],
      ].map(([k, v]) => '<tr><td class="dim">' + esc(k) + '</td><td>' + esc(v) + '</td></tr>').join('');
      c = '<table><tr><th>Parameter</th><th>Value</th></tr>' + rows + '</table>';
    }
    document.getElementById('cli').innerHTML = c;

    // GPU table
    let g = '<span class="dim">nvidia-smi unavailable</span>';
    if (j.gpu && j.gpu.available) {
      const rows = j.gpu.gpus.map(x => {
        const memPct = x.mem_total_mib ? (x.mem_used_mib / x.mem_total_mib * 100) : 0;
        return '<tr><td>' + esc(x.name) + '</td>'
          + '<td class="num">' + esc(x.temp_c) + ' °C</td>'
          + '<td class="num">' + esc(x.power_w) + ' W</td>'
          + '<td>' + bar(memPct) + ' <span class="dim">(' + esc(x.mem_used_mib) + '/' + esc(x.mem_total_mib) + ' MiB)</span></td></tr>';
      }).join('');
      g = '<table><tr><th>GPU</th><th class="num">Temp</th><th class="num">Power</th><th>Memory</th></tr>' + rows + '</table>';
    } else if (j.gpu && j.gpu.error) {
      g = '<span class="bad">' + esc(j.gpu.error) + '</span>';
    }
    document.getElementById('gpu').innerHTML = g;

    // Models table
    let m = '<span class="dim">no models loaded</span>';
    if (j.ollama && j.ollama.available) {
      if (j.ollama.models.length) {
        const cols = Object.keys(j.ollama.models[0]);
        const head = cols.map(c => c === 'NAME' ? '<th>' + esc(c) + '</th>' : '<th class="num">' + esc(c) + '</th>').join('');
        const rows = j.ollama.models.map(row => {
          return '<tr>' + cols.map(c => {
            const v = row[c] == null ? '' : row[c];
            return (c === 'NAME') ? '<td class="ok">' + esc(v) + '</td>' : '<td class="num">' + esc(v) + '</td>';
          }).join('') + '</tr>';
        }).join('');
        m = '<table><tr>' + head + '</tr>' + rows + '</table>';
      }
    } else if (j.ollama && j.ollama.error) {
      m = '<span class="bad">' + esc(j.ollama.error) + '</span>';
    }
    document.getElementById('models').innerHTML = m;
  } catch (e) {
    dot.classList.add('stale');
  }
}
load();
setInterval(load, 5000);

async function shutdownSetup() {
  const btn = document.getElementById('shutdownBtn');
  const msg = document.getElementById('sdMsg');
  if (!confirm('Shut down the whole setup? Ollama will be stopped (VRAM released) and the proxy will exit afterwards. All in-flight requests are aborted.')) return;
  btn.disabled = true;
  msg.textContent = 'shutting down…';
  try {
    const r = await fetch('/_shutdown', { method: 'POST' });
    const j = await r.json();
    if (!j.ok) throw new Error(j.error || 'bad response');
    msg.textContent = 'shutdown started — this page will go offline shortly';
  } catch (e) {
    btn.disabled = false;
    msg.textContent = 'shutdown failed: ' + e.message;
  }
}
</script>
</body></html>
"""


class RewriteProxyHandler(BaseHTTPRequestHandler):
    # Config injected from the CLI (set on the class before serving).
    target_model = "qwen3-coder"
    ollama_url = "http://127.0.0.1:11434"
    filter_windows_tools_enabled = False
    default_effort = None
    log_file_path = "ollama_proxy.log"  # absolute path, set in main()
    listen_port = 0  # port the proxy was started with; set in main()
    # Optional shared secret + Basic-auth username (set from --password / --auth-user).
    # An empty password disables authentication entirely.
    password = ""
    auth_user = DEFAULT_AUTH_USER
    shutdown_server = None  # set in main(): server.shutdown

    # Web UI paths that use HTTP Basic auth (browser pop-up) rather than the
    # shared-secret API key used by proxied upstream calls.
    _WEB_UI_PATHS = {"/_log", "/_log/tail", "/_status", "/_status/data", "/_shutdown"}

    # Generous I/O buffers for the client-facing socket (default wbufsize is
    # 0 = unbuffered, one syscall per line). A larger write buffer batches
    # bursty token output into fewer syscalls; we still flush after every SSE
    # line in the streaming loop so tokens reach VS Code immediately.
    rbufsize = 1024 * 1024   # 1 MiB read buffer (request bodies)
    wbufsize = 256 * 1024   # 256 KiB write buffer (response streaming)

    # ── CORS ──────────────────────────────────────────────────────────────────
    # Mobile/web clients (e.g. Chatbox on Android) run in WebView contexts and
    # send CORS preflights (OPTIONS) before POST /v1/chat/completions. Answer
    # preflights here — the backend never sees them and wouldn't answer them
    # anyway. Origin is echoed rather than '*': a wildcard is rejected when the
    # request carries credentials/Authorization, and echoing keeps the auth
    # header usable by any client origin. API-key auth is unchanged.
    CORS_HEADERS = {
        "Access-Control-Allow-Origin": "*",
        "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
        "Access-Control-Allow-Headers": (
            "Authorization, Content-Type, X-Api-Key, x-api-key, "
            "Accept, Origin"
        ),
        "Access-Control-Max-Age": "86400",
    }

    def _cors_headers(self):
        """CORS response headers, echoing the requesting Origin when present."""
        origin = self.headers.get("Origin")
        headers = dict(self.CORS_HEADERS)
        if origin:
            # Echo the requesting origin; required when credentials are sent.
            headers["Access-Control-Allow-Origin"] = origin
            headers["Vary"] = "Origin"
        return headers

    def _is_sse_response(self) -> bool:
        """True when the response we're about to write is a streaming SSE body.

        SSE needs special connection handling: no Content-Length framing and
        no keep-alive reuse — some clients (e.g. mobile WebView apps) choke on
        a kept-alive SSE connection and drop it immediately.
        """
        ctype = ""
        try:
            ctype = (self._pending_content_type or "").lower()
        except AttributeError:
            pass
        if not ctype:
            ctype = (self.headers.get("Accept") or "").lower()
        return "text/event-stream" in ctype

    def _write_stream_headers(self, status, extra_headers=None):
        """Send response headers for an SSE stream.

        Disables HTTP keep-alive for the connection: the SSE loop below writes
        chunks without Content-Length, and a persistent connection with an
        undetermined length confuses some clients (they see 'chunked-ish' data
        with no framing and hang up). 'Connection: close' + HTTP/1.0-style
        termination is the safest framing for SSE through a proxy.
        """
        self.send_response(status)
        self.send_header("Content-Type", self._pending_content_type
                         or "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        for k, v in self._cors_headers().items():
            self.send_header(k, v)
        self.send_header("Connection", "close")
        self.end_headers()

    def do_OPTIONS(self):
        # CORS preflight — answered locally, never forwarded, never auth-gated
        # (preflights by spec never carry credentials; the real request that
        # follows does).
        try:
            self.send_response(204)
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.send_header("Content-Length", "0")
            self.end_headers()
            _log(f"{self.address_string()} - CORS preflight OK for {self.path}")
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _forward_headers(self):
        # Drop hop-by-hop headers, Host, and Content-Length (urllib recomputes
        # it from the actual body — forwarding the client's value would be
        # wrong whenever we rewrite the payload). Also drop the client's
        # Accept-Encoding: this proxy reads/reassembles the upstream body as
        # text, so a compressed response (gzip/deflate) would arrive as opaque
        # bytes and silently break SSE reassembly. We then force identity
        # encoding explicitly — urllib auto-adds "Accept-Encoding: identity"
        # when the header is absent, but setting it here makes the intent
        # explicit and deterministic regardless of client headers.
        skip = HOP_BY_HOP | {"host", "content-length", "accept-encoding"}
        fwd = {k: v for k, v in self.headers.items() if k.lower() not in skip}
        fwd["Accept-Encoding"] = "identity"
        return fwd

    def _is_chat_completions(self) -> bool:
        """True when the request targets POST /v1/chat/completions (trailing
        slash tolerated). Centralised so the path check isn't duplicated."""
        return self.path.rstrip("/").endswith("/v1/chat/completions")

    # --- Optional shared-secret authentication -----------------------------
    # Enabled only when --password was passed at startup. Two mechanisms:
    #   * Proxied upstream calls (VS Code BYOK): the password is presented as
    #     the API key — either `Authorization: Bearer <pw>` or `x-api-key: <pw>`.
    #   * Web UI endpoints (/_log, /_status...): standard HTTP Basic auth with a
    #     browser pop-up; username = --auth-user (default "proxy"), password = --password.

    @classmethod
    def _auth_enabled(cls) -> bool:
        return bool(cls.password)

    @staticmethod
    def _extract_api_key(headers) -> str | None:
        """Pull the client's API key out of common header shapes.

        VS Code BYOK sends its configured apiKey as an Authorization bearer
        token; some clients use x-api-key instead. Returns the raw value or
        None if neither header is present/parseable."""
        auth = headers.get("Authorization", "")
        if isinstance(auth, str) and auth.strip():
            parts = auth.split(None, 1)
            if len(parts) == 2 and parts[0].lower() in ("bearer", "basic"):
                return parts[1].strip()
            if len(parts) == 1 and parts[0].lower() not in ("bearer", "basic"):
                return parts[0].strip()  # bare-token form, be permissive
        xkey = headers.get("x-api-key") or headers.get("X-Api-Key")
        if isinstance(xkey, str) and xkey.strip():
            return xkey.strip()
        return None

    def _check_api_key(self):
        """Return True when authentication is disabled OR the request carries a
        matching API key. On mismatch, send a 401 with WWW-Authenticate hinting
        at both accepted schemes and return False (caller must stop)."""
        if not self._auth_enabled():
            return True
        provided = self._extract_api_key(self.headers)
        expected = self.password.encode("utf-8")
        ok = provided is not None and hmac.compare_digest(
            provided.encode("utf-8"), expected)
        if not ok:
            _log(f"{self.address_string()} - rejected {self.command} {self.path}: "
                 f"missing or invalid API key")
            body = json.dumps({
                "error": {"message": (
                    "Invalid or missing API key. When --password is set on the "
                    "proxy, clients must present it as their API key — e.g. "
                    "'Authorization: Bearer <password>' or 'x-api-key: <password>'.")}
            }).encode("utf-8")
            try:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("WWW-Authenticate", 'Bearer realm="ollama-proxy"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass  # client already gone — nothing to deliver.
        return ok

    def _check_basic_auth(self):
        """HTTP Basic auth gate for web UI endpoints. Returns True when auth is
        disabled OR credentials match; otherwise sends 401 + WWW-Authenticate so
        browsers show the standard username/password pop-up."""
        if not self._auth_enabled():
            return True
        provided = self.headers.get("Authorization", "")
        expected_user = self.auth_user.encode("utf-8")
        expected_pw = self.password.encode("utf-8")
        ok = False
        if isinstance(provided, str) and provided.lower().startswith("basic "):
            token = provided[6:].strip()
            try:
                decoded = base64.b64decode(token).decode("utf-8", "replace")
                user, _, pw = decoded.partition(":")
                ok = (hmac.compare_digest(user.encode("utf-8"), expected_user)
                      and hmac.compare_digest(pw.encode("utf-8"), expected_pw))
            except Exception:
                ok = False  # malformed base64 / non-UTF8 → treat as failure
        if not ok:
            _log(f"{self.address_string()} - rejected {self.command} {self.path}: "
                 f"missing or invalid Basic auth credentials")
            msg = ("Authentication required. Use HTTP Basic auth with username "
                   f"'{self.auth_user}' and the proxy password.")
            body = json.dumps({"error": {"message": msg}}).encode("utf-8")
            try:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                realm = (self.auth_user or "ollama-proxy").replace('"', "")[:64]
                self.send_header("WWW-Authenticate", f'Basic realm="{realm}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass  # client already gone — nothing to deliver.
        return ok

    @classmethod
    def _redact_argv(cls) -> list[str]:
        """Copy of sys.argv with any entry equal to the shared secret replaced by
        REDACTED so /_status never leaks it."""
        if not cls.password:
            return list(sys.argv)
        pw = cls.password
        out = []
        for i, a in enumerate(sys.argv):
            if a == pw or (i > 0 and sys.argv[i - 1] in ("--password", "-p") and a):
                out.append("REDACTED")
            else:
                out.append(a)
        return out

    def _send_error_body(self, code, message):
        body = json.dumps({"error": {"message": message}}).encode("utf-8")
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            # Client already gone — nothing to deliver.
            pass

    def _send_html(self, html: str):
        """Serve a self-contained HTML page (web UI endpoints)."""
        body = html.encode("utf-8")
        try:
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_json(self, obj, status=200):
        body = json.dumps(obj).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _client_alive(self):
        """Best-effort check that the client socket still has a connection.

        Returns True when we cannot tell (treat as alive — never drop a live
        request on a false negative). A non-blocking peek of 1 byte is safe:
        it does not consume data, and EOF/error means the peer closed or
        reset the connection.

        CRITICAL: this probe must NEVER raise. It runs inside the request
        path (queue-wait join loop, streaming liveness poll); an uncaught
        exception here used to escape as AttributeError ('NoneType' ... 'peek')
        and kill the handler thread mid-flight, wedging the proxy. So we guard
        a None/closed socket and swallow every other error, defaulting to a
        safe answer (dead -> abort upstream; unknown -> alive).
        """
        sock = self.connection
        if sock is None:
            return False  # handler already torn down — treat as gone
        try:
            old_flags = sock.getblocking() if hasattr(sock, "getblocking") else None
            try:
                sock.setblocking(False)
                data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            finally:
                if old_flags is not None:
                    sock.setblocking(old_flags)
            return data != b""  # b"" == clean EOF — client closed the connection
        except (BlockingIOError, InterruptedError):
            return True       # no pending data — normal for an idle keep-alive
        except Exception:     # noqa: BLE001 — a probe must never raise into the request path
            return False      # RST / dead / closed socket — treat as gone

    def _iter_upstream_lines(self, response, poll_interval=5.0):
        """Yield upstream body lines while the client stays alive.

        Reads happen in a background worker thread with NO socket read
        timeout: a long thinking silence is simply "no data yet", and —
        critically — a buffered reader that times out mid-read gets poisoned
        (the next read raises OSError('cannot read from timed out object'),
        which crashed handler threads in the old design). The main loop polls
        client liveness every poll_interval seconds; if the client is gone it
        stops consuming, and the caller's finally-block closes the upstream
        response — aborting Ollama's generation and freeing its slot.

        While the client stays alive but Ollama is silent (deep thinking /
        context compaction), a 'ping' sentinel is yielded every
        KEEPALIVE_INTERVAL seconds so the caller can emit an SSE keep-alive to
        reset the client's idle timer and prevent it from dropping us mid-
        generation.

        Yields (kind, value) where kind is 'line' | 'error' | 'done' | 'ping'.
        """
        def _clear_read_timeout(resp):
            # Best-effort: drop the upstream socket read timeout now that
            # headers have arrived, so thinking silence blocks forever
            # instead of raising. (addinfourl.fp -> HTTPResponse.fp ->
            # BufferedReader.raw._sock for plain-HTTP Ollama.)
            target = resp.fp if hasattr(resp, "fp") else resp
            try:
                sock = target.fp.raw._sock  # noqa: SLF001
                if sock is not None:
                    sock.settimeout(None)
            except (AttributeError, OSError):
                pass  # keep existing timeout; the error path still recovers

        _clear_read_timeout(response)

        q: "queue.Queue" = queue.Queue()

        def _reader():
            try:
                for raw in response:  # HTTPResponse iterates by lines
                    q.put(("line", raw))
                q.put(("done", None))
            except BaseException as e:  # noqa: BLE001 — report to main thread
                q.put(("error", e))

        threading.Thread(target=_reader, daemon=True).start()
        last_activity = time.monotonic()
        while True:
            try:
                kind, value = q.get(timeout=poll_interval)
            except queue.Empty:
                if not self._client_alive():
                    _log(f"no upstream data for {poll_interval:.0f}s "
                         f"and client gone; aborting to free the Ollama slot")
                    return
                # Still thinking / compacting — keep waiting, socket stays healthy.
                # But if we've been silent long enough that a client with an idle
                # timeout (VS Code ~150s) would drop us, emit a keep-alive ping so
                # the caller can reset the client's timer and keep the connection
                # alive while Ollama works. Without this, VS Code closes its side
                # mid-generation, we see EOF, abort upstream, and lose the answer.
                if (KEEPALIVE_INTERVAL > 0
                        and (time.monotonic() - last_activity) >= KEEPALIVE_INTERVAL):
                    yield ("ping", None)
                    last_activity = time.monotonic()
                continue
            last_activity = time.monotonic()
            yield kind, value
            if kind in ("done", "error"):
                return

    def _consume_sse_as_nonstream(self, response):
        """Drain a forced-streaming upstream SSE body and reassemble it into
        the single JSON body a non-streaming client expects.

        Used when we rewrote stream=false -> stream=true (see do_POST) so that
        long thinking phases happen in the streaming phase instead of blocking
        the header phase. Returns (status, body_bytes, interrupted). On any
        read error or client disconnect the upstream is aborted (caller's
        finally closes it); `interrupted` tells the caller whether a fresh
        re-issue is worth attempting (nothing had been accumulated yet).

        Reasoning text (`delta.reasoning`) emitted by Ollama during its thinking
        phase is preserved as message["reasoning"] on the final JSON — without
        this, an all-reasoning response would be silently dropped and reported
        as 502 "upstream stream interrupted".
        """
        content_parts: list[str] = []
        tool_calls: dict[int, dict] = {}
        finish_reason = None
        usage = None
        model_name = self.target_model
        stream_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        saw_sse_data = False
        reasoning_parts: list[str] = []

        def _accumulate(chunk):
            nonlocal finish_reason, usage, model_name
            if not isinstance(chunk, dict):
                return
            if chunk.get("model"):
                model_name = chunk["model"]
            if isinstance(chunk.get("usage"), dict):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
                delta = choice.get("delta")
                if not isinstance(delta, dict):
                    continue
                piece = delta.get("content")
                if isinstance(piece, str) and piece:
                    content_parts.append(piece)
                rsn_piece = delta.get("reasoning")
                if isinstance(rsn_piece, str) and rsn_piece:
                    reasoning_parts.append(rsn_piece)
                for tc in delta.get("tool_calls") or []:
                    if not isinstance(tc, dict):
                        continue
                    idx = int(tc.get("index", 0))
                    slot = tool_calls.setdefault(idx, {"id": "", "type": "function",
                                                      "function": {"name": "", "arguments": ""}})
                    if tc.get("id"):
                        slot["id"] = tc["id"]
                    fn = tc.get("function")
                    if isinstance(fn, dict):
                        if fn.get("name"):
                            slot["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            slot["function"]["arguments"] += fn["arguments"]

        raw_line = b""
        interrupted = False
        for kind, value in self._iter_upstream_lines(response):
            if kind == "done":
                break  # sentinel — upstream stream finished cleanly
            if kind == "error":
                _log(f"upstream read error: {type(value).__name__}: {value}")
                interrupted = True
                break
            if kind == "ping":
                continue  # keep-alive sentinel — nothing to accumulate
            line = value.decode("utf-8", "replace").strip()
            raw_line = value
            if not line.startswith("data:"):
                continue  # skip event:/id:/comment/blank lines
            data = line[5:].strip()
            if data == "[DONE]":
                break
            saw_sse_data = True
            try:
                _accumulate(json.loads(data))
            except ValueError:
                pass  # tolerate keep-alive or malformed chunks

        aborted = (finish_reason is None and not content_parts
                   and not tool_calls and not reasoning_parts)
        if aborted and not saw_sse_data and response.status >= 400:
            # Ollama answered with a plain error body, not an SSE stream —
            # surface its real status code instead of masking it as 502.
            return (response.status,
                    raw_line or b'{"error": {"message": "upstream error"}}',
                    False)
        if aborted:
            return (502, json.dumps(
                {"error": {"message": "upstream stream interrupted during "
                                      "non-streaming reassembly"}},
                ensure_ascii=False).encode("utf-8"),
                interrupted)

        message: dict = {"role": "assistant", "content": "".join(content_parts)}
        if reasoning_parts:
            # Preserve Ollama's thinking text so non-stream clients (e.g., VS Code BYOM with stream=false) can surface it instead of losing it entirely.
            message["reasoning"] = "".join(reasoning_parts)
        if tool_calls:
            message["tool_calls"] = [tool_calls[i] for i in sorted(tool_calls)]
        body_obj = {
            "id": stream_id,
            "object": "chat.completion",
            "created": created,
            "model": model_name,
            "choices": [{"index": 0, "message": message,
                         "finish_reason": finish_reason or "stop"}],
        }
        if usage:
            body_obj["usage"] = usage
        return (response.status,
                json.dumps(body_obj, ensure_ascii=False).encode("utf-8"),
                False)  # completed cleanly — no re-issue needed

    def _forward_with_retry(self, req_factory):
        """Open the upstream request (see _forward_with_retry_inner), and feed
        the outcome into the auto-recovery tracker: a failure increments the
        consecutive-failure streak (triggering an abort-all once it crosses
        RECOVERY_FAIL_THRESHOLD to free any wedged Ollama slot); a success
        resets it."""
        resp = self._forward_with_retry_inner(req_factory)
        if resp is None:
            _note_upstream_failure()
        else:
            _note_upstream_success()
        return resp

    def _forward_with_retry_inner(self, req_factory):
        """Open the upstream request, retrying connection-level failures.

        Only called BEFORE any response byte is sent to the client, so a
        re-issue is safe. Retries cover: Ollama briefly unreachable (restart)
        and connection reset while queued. Body reads DURING streaming are
        handled separately by _iter_upstream_lines (background worker with no
        socket timeout + client-liveness polling), so they never surface here.

        Returns an open HTTPResponse on success, or None if all attempts
        failed (an error response has already been sent to the client).
        """
        last_exc = None
        for attempt in range(1, UPSTREAM_RETRY_ATTEMPTS + 1):
            try:
                if MAX_QUEUE_WAIT > 0:
                    # Overall deadline for getting response HEADERS (the
                    # "queue wait" phase). urlopen blocks until headers arrive;
                    # a per-read socket timeout alone would let it stall
                    # indefinitely across many slow reads. Run in a worker
                    # thread and join with the remaining budget. If we time
                    # out, the worker is abandoned (daemon) — Ollama will
                    # either serve it (harmless; steering preempts it) or drop
                    # it when its client connection dies.
                    box: dict = {}

                    def _open():
                        try:
                            # Socket timeout must cover the full queue wait +
                            # header read so the join budget below governs,
                            # not a premature socket timeout.
                            box["resp"] = _UPSTREAM_OPENER.open(
                                req_factory(),
                                timeout=MAX_QUEUE_WAIT + UPSTREAM_READ_TIMEOUT)
                        except BaseException as e:  # noqa: BLE001 — report to main thread
                            box["exc"] = e

                    worker = threading.Thread(target=_open, daemon=True)
                    worker.start()
                    deadline = time.monotonic() + MAX_QUEUE_WAIT
                    while worker.is_alive():
                        if not self._client_alive():
                            # Client gone — abandon our place in the queue and
                            # free the slot. No error body to send (no one's
                            # listening).
                            _log("client disconnected during queue "
                                 "wait; abandoning upstream slot")
                            abort_all_upstreams("client disconnected (queue wait)")
                            worker.join(timeout=2)
                            return None
                        if time.monotonic() > deadline:
                            break
                        worker.join(timeout=0.5)
                    if "resp" in box:
                        return box["resp"]
                    if "exc" in box:
                        raise box["exc"]
                    # Still no headers after MAX_QUEUE_WAIT — give up. Log it:
                    # this path previously emitted a bare 503 with zero markers,
                    # which made "queued behind a long generation" indistinguishable
                    # from other failures in the log.
                    _log(f"upstream did not respond within "
                         f"{MAX_QUEUE_WAIT:.0f}s — request was likely queued "
                         f"behind an in-flight generation (single slot); "
                         f"surfacing 503 to client")
                    self._send_error_body(
                        503, f"upstream did not respond within {MAX_QUEUE_WAIT:.0f}s; "
                             f"a generation may be holding the slot — steer or /_abort")
                    return None
                return _UPSTREAM_OPENER.open(req_factory(), timeout=UPSTREAM_READ_TIMEOUT)
            except urllib.error.HTTPError as e:
                # Transient server errors (429 / 5xx) — Ollama returns these
                # when the slot is busy or it aborts a queued request. Retry
                # with backoff; the long generation will finish and free the
                # slot. Client errors (4xx other than 429) are permanent —
                # surface immediately, retrying just wastes time.
                if e.code == 429 or e.code >= 500:
                    last_exc = e
                    # Single-slot "busy" case: Ollama rejects an overlapping
                    # request with a hard 5xx while a previous generation is
                    # still finishing. This is the common failure, so it gets
                    # its own handler (independent of the fast-retry attempt
                    # count). Quick backoff first; if that doesn't clear it and
                    # the client is still waiting, fall to a slow patient retry
                    # until the slot frees — bounded by a total budget (kept
                    # under the client's ~150s idle timeout) and aborted early
                    # if the client leaves.
                    if attempt < UPSTREAM_RETRY_ATTEMPTS and self._client_alive():
                        delay = UPSTREAM_RETRY_BACKOFF * attempt
                        _log(f"upstream {e.code} (attempt "
                             f"{attempt}/{UPSTREAM_RETRY_ATTEMPTS}) — retrying in {delay:.1f}s")
                        time.sleep(delay)
                        continue
                    if BUSY_RETRY_BUDGET > 0 and self._client_alive():
                        deadline = time.monotonic() + BUSY_RETRY_BUDGET
                        _log(f"upstream {e.code} — slot busy; patient "
                             f"retry up to {BUSY_RETRY_BUDGET:.0f}s (every "
                             f"{BUSY_RETRY_INTERVAL:.0f}s) while client waits")
                        while time.monotonic() < deadline:
                            if not self._client_alive():
                                # Our client left. The busy slot belongs to
                                # another connection's generation — leave it
                                # alone (it may be a live one) and just stop
                                # waiting; it will free up on its own.
                                _log("client left during patient retry; stopping wait")
                                return None
                            time.sleep(BUSY_RETRY_INTERVAL)
                            try:
                                resp = _UPSTREAM_OPENER.open(
                                    req_factory(), timeout=MAX_QUEUE_WAIT + UPSTREAM_READ_TIMEOUT)
                                _log(f"patient retry succeeded (status={resp.status})")
                                return resp
                            except urllib.error.HTTPError as e2:
                                last_exc = e2  # still busy — keep waiting
                            except (urllib.error.URLError, socket.timeout,
                                    ConnectionError, TimeoutError, OSError) as e2:
                                last_exc = e2  # transient — keep waiting
                        _log(f"patient retry budget ({BUSY_RETRY_BUDGET:.0f}s) "
                             f"exhausted on {last_exc}")
                    break  # permanent error, or retries+budget exhausted
                # Permanent error (4xx other than 429) — surface it.
                body = e.read()
                self.send_response(e.code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                try:
                    self.wfile.write(body)
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass
                return None
            except (urllib.error.URLError, socket.timeout,
                    ConnectionError, TimeoutError, OSError) as e:
                last_exc = e
                if attempt < UPSTREAM_RETRY_ATTEMPTS and self._client_alive():
                    delay = UPSTREAM_RETRY_BACKOFF * attempt
                    _log(f"upstream error (attempt {attempt}/{UPSTREAM_RETRY_ATTEMPTS}): "
                         f"{type(e).__name__}: {e} — retrying in {delay:.1f}s")
                    time.sleep(delay)
                else:
                    reason = ("client gone" if not self._client_alive()
                              else f"retries exhausted ({UPSTREAM_RETRY_ATTEMPTS})")
                    _log(f"giving up on upstream request: "
                         f"{type(e).__name__}: {e} — {reason}")
                    break
        self._send_error_body(502, f"upstream Ollama unreachable after retries: {last_exc}")
        return None

    def do_POST(self):
        # --- Authentication gate (only active when --password was set). ---
        # /_abort and /_shutdown are control/web endpoints → HTTP Basic auth;
        # proxied calls → API key.
        if not self._auth_enabled():
            pass  # no password configured — allow everything through unchanged
        elif self.path.rstrip("/") in ("/_abort", "/_shutdown"):
            if not self._check_basic_auth():
                return
        else:
            if not self._check_api_key():
                return

        # --- Control endpoint: cleanly shut down the whole setup. ---
        if self.path.rstrip("/") == "/_shutdown":
            self._send_json({
                "ok": True,
                "message": "clean shutdown started — backend will be "
                           "SIGTERMed, then the proxy exits",
            })
            _log(f"{self.address_string()} - clean shutdown requested via web UI")
            threading.Thread(target=_shutdown_setup,
                             args=("web UI POST /_shutdown",),
                             daemon=True).start()
            return

        # --- Control endpoint: abort all in-flight upstream requests. ---
        if self.path.rstrip("/") == "/_abort":
            n = abort_all_upstreams("manual /_abort request")
            body = json.dumps({"aborted": n}).encode("utf-8")
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return

        # --- Request identity + timing (for log correlation with ollama.log). ---
        rid = uuid.uuid4().hex[:8]
        t_received = time.monotonic()

        # Chunked request bodies are not supported: without a Content-Length
        # we would read 0 bytes and forward an empty body (confusing Ollama
        # 400). Fail loudly instead. VS Code / Node always send Content-Length
        # for JSON POSTs, so this is defensive only.
        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            self._send_error_body(411, "chunked transfer-encoding not supported")
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            self._send_error_body(400, "missing or invalid Content-Length header")
            return
        post_data = self.rfile.read(content_length)

        # True when we forced stream=true upstream for a client that asked for
        # a single (non-streaming) JSON body — the response must then be
        # reassembled from SSE chunks before being sent back.
        forced_stream = False

        modified_data = post_data
        try:
            payload = json.loads(post_data.decode("utf-8"))
            if isinstance(payload, dict):
                # Decode a thinking-depth directive from the BYOM model ID
                # (e.g. qwen3-coder-nothink, qwen3-coder-think-low), then force
                # the real model name Ollama expects.
                requested = payload.get("model")
                if isinstance(requested, str):
                    effort = think_directive(requested) or self.default_effort
                    if effort:
                        payload["reasoning_effort"] = effort
                        _log(f"thinking directive from {requested!r} "
                             f"-> reasoning_effort={effort}")

                # Force the model to be exactly what Ollama expects.
                if "model" in payload:
                    payload["model"] = self.target_model

                # Per-request correlation line — grep by rid in ollama.log to
                # trace a single request end-to-end (requested -> target, stream
                # flag, tool count). Cheap and always emitted for JSON chat calls.
                _log(f"{rid} {self.path} requested={requested!r} "
                     f"-> target={self.target_model!r} "
                     f"stream={bool(payload.get('stream'))} "
                     f"tools={len(payload.get('tools') or [])}")

                # KEY FIX (long-thinking stall): when the client asks for a
                # NON-streaming chat completion, Ollama generates the ENTIRE
                # reply — including all internal thinking tokens — before
                # sending a single byte back. That silence in the HEADER phase
                # is what killed the old proxy: three "TimeoutError" aborts at
                # 30.029s while Ollama was happily thinking for ~1m44s, and it
                # would also trip MAX_QUEUE_WAIT on longer thoughts.
                #
                # Forcing stream=true makes Ollama send HTTP headers IMMEDIATELY
                # on request acceptance, so the header phase is always fast and
                # the long thinking silence then happens in the streaming body
                # phase — where _iter_upstream_lines reads with no socket
                # timeout (background worker) and only polls client liveness.
                # We reassemble the SSE chunks into the single JSON body the
                # client expects.
                if self._is_chat_completions() and not payload.get("stream"):
                    payload["stream"] = True
                    forced_stream = True

                # Strip Windows-native tools for chat completions only.
                if (self.filter_windows_tools_enabled
                        and self._is_chat_completions()):
                    removed = filter_windows_tools(payload)
                    if removed:
                        _log(f"filtered {removed} Windows tool(s)")

            # ensure_ascii=False keeps non-ASCII log content byte-for-byte
            # instead of inflating it into \uXXXX escapes; output is UTF-8.
            modified_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (ValueError, UnicodeDecodeError):
            # Not JSON — forward untouched.
            pass

        # Rebuild the Request on every attempt: urllib consumes the data
        # buffer, so a retry needs a fresh object with the same body.
        def _make_request():
            return urllib.request.Request(
                f"{self.ollama_url}{self.path}",
                data=modified_data,
                headers=self._forward_headers(),
                method="POST",
            )

        response = self._forward_with_retry(_make_request)
        if response is None:
            return  # error already delivered to the client

        t_headers = time.monotonic()
        queue_wait = t_headers - t_received
        _log(f"{rid} headers in {queue_wait:.1f}s (status={response.status})")

        # Register for /_abort and graceful shutdown.
        with _ACTIVE_LOCK:
            _ACTIVE_CONNECTIONS[rid] = response

        try:
            if forced_stream:
                # We rewrote stream=false -> stream=true upstream (see above).
                # Drain the whole SSE body — tolerating long thinking silences
                # via _client_alive() — then deliver ONE JSON body, exactly
                # what a non-streaming client asked for.
                #
                # Kill-and-respawn: if the reader worker dies before ANY data
                # arrived (poisoned socket, Ollama dropped us mid-queue), we
                # have sent nothing to the client yet — so re-issue the request
                # fresh instead of failing it. Bounded by UPSTREAM_RETRY_ATTEMPTS.
                status = body = None
                for attempt in range(1, UPSTREAM_RETRY_ATTEMPTS + 1):
                    status, body, interrupted = self._consume_sse_as_nonstream(response)
                    if not interrupted:
                        # Clean completion, client gone, or a real HTTP error from
                        # upstream (all of which return interrupted=False). Only an
                        # interrupted reassembly — reader worker died before anything
                        # usable arrived — is safe to re-issue. (Note: the interrupted
                        # path returns status 502, so a `status >= 400` guard here
                        # would make the respawn below unreachable.)
                        break
                    _log(f"{rid} worker died before any data "
                         f"(attempt {attempt}/{UPSTREAM_RETRY_ATTEMPTS}) — respawning")
                    with _ACTIVE_LOCK:
                        _ACTIVE_CONNECTIONS.pop(rid, None)
                    response.close()  # aborts the dead upstream, frees its slot
                    if not self._client_alive():
                        break
                    time.sleep(UPSTREAM_RETRY_BACKOFF * attempt)
                    response = self._forward_with_retry(_make_request)
                    if response is None:
                        return  # error already delivered to the client
                    with _ACTIVE_LOCK:
                        _ACTIVE_CONNECTIONS[rid] = response
                try:
                    self.send_response(status)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    for k, v in self._cors_headers().items():
                        self.send_header(k, v)
                    self.end_headers()
                    self.wfile.write(body)
                    self.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    _log(f"{rid} client gone before final body; "
                         f"aborting upstream to free the Ollama slot")
            else:
                # Remember the upstream content type so _is_sse_response() can
                # decide on connection handling below.
                self._pending_content_type = response.headers.get("Content-Type", "")
                if self._is_sse_response():
                    # SSE stream: write headers with Connection: close so the
                    # client doesn't try to reuse a connection whose body has
                    # no Content-Length framing (some WebView clients hang up
                    # immediately otherwise). Also flag the handler so the
                    # socket is actually closed after the stream ends.
                    self._write_stream_headers(response.status)
                    self.close_connection = True
                else:
                    self.send_response(response.status)
                    for k, v in response.getheaders():
                        if k.lower() not in HOP_BY_HOP and k.lower() != "content-length":
                            self.send_header(k, v)
                    for k, v in self._cors_headers().items():
                        self.send_header(k, v)
                    self.end_headers()

            if forced_stream:
                pass  # body already delivered above as a single JSON response
            else:
                # Stream line-by-line so SSE events are never split mid-chunk.
                # Reads happen in the background worker (no socket timeout),
                # so long thinking silences can't poison the reader; we only
                # poll client liveness between chunks.
                #
                # Reasoning coalescing state — see REASONING_FLUSH_* constants.
                rsn_first_chunk = None   # first qualifying chunk's parsed dict (shape template)
                rsn_pieces: list[str] = []  # accumulated reasoning strings to merge into it
                rsn_since_flush = time.monotonic()       # when the current buffer started accumulating
                rsn_last_client_write = time.monotonic() # last time we sent ANY bytes to the client (reasoning flush, keep-alive, or passthrough chunk)

                # Stable part ID for VS Code BYOM grouping. VS Code 1.145+ has a regression where every SSE event carrying delta.reasoning becomes its own UI card unless chunks share a stable identifier. We generate ONE UUID per "thinking session" (from first reasoning token until the first non-reasoning token breaks the sequence) and attach it to every emitted reasoning event so VS Code groups them into one expandable block. Reset on each new thinking phase (e.g., if model thinks again after emitting content).
                rsn_part_id: str | None = None

                def _flush_reasoning_buffer():
                    """Emit any buffered reasoning as ONE merged SSE event with the stable part ID, then reset."""
                    nonlocal rsn_first_chunk, rsn_pieces, rsn_since_flush, rsn_last_client_write
                    if not rsn_pieces or rsn_first_chunk is None:
                        return True  # nothing pending; treat as success
                    payload = _merge_reasoning_chunks(rsn_first_chunk, rsn_pieces, part_id=rsn_part_id)
                    try:
                        self.wfile.write(payload)
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        raise
                    finally:
                        rsn_first_chunk = None
                        rsn_pieces = []
                        rsn_since_flush = time.monotonic()
                        rsn_last_client_write = time.monotonic()

                def _maybe_time_or_size_flush():
                    """Flush the reasoning buffer when it has grown large enough OR been
                    sitting long enough that VS Code would otherwise look stalled. Returns True on flush."""
                    nonlocal rsn_since_flush
                    if not rsn_pieces or REASONING_FLUSH_CHARS <= 0 and REASONING_FLUSH_INTERVAL <= 0:
                        return False
                    now = time.monotonic()
                    size_ok = (REASONING_FLUSH_CHARS > 0
                               and sum(len(p) for p in rsn_pieces) >= REASONING_FLUSH_CHARS)
                    time_ok = (REASONING_FLUSH_INTERVAL > 0
                               and (now - rsn_since_flush) >= REASONING_FLUSH_INTERVAL)
                    if size_ok or time_ok:
                        _flush_reasoning_buffer()
                        return True
                    return False

                def _send_keepalive_if_stale():
                    """If we've buffered reasoning but haven't sent anything to the client in a while, emit an SSE comment line so VS Code doesn't drop us on its idle timeout. Ollama is actively streaming tokens during this window (so upstream 'ping' events don't fire), meaning without this the client sees zero bytes for up to REASONING_FLUSH_INTERVAL seconds."""
                    nonlocal rsn_last_client_write
                    if KEEPALIVE_INTERVAL <= 0:
                        return True  # keepalives disabled; treat as success (no-op)
                    elapsed = time.monotonic() - rsn_last_client_write
                    if elapsed < KEEPALIVE_INTERVAL:
                        return True  # not stale yet; nothing to do
                    try:
                        self.wfile.write(b": keep-alive\n")
                        self.wfile.flush()
                        rsn_last_client_write = time.monotonic()
                        return True
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        raise

                try:
                    for kind, value in self._iter_upstream_lines(response):
                        # Periodic flush + keep-alive so VS Code keeps seeing live updates even while Ollama is still emitting reasoning tokens and we're buffering them.
                        _maybe_time_or_size_flush()

                        if kind == "done":
                            break  # sentinel — upstream stream finished cleanly; final flush below drains any remainder
                        if kind == "error":
                            _log(f"{rid} upstream read error: "
                                 f"{type(value).__name__}: {value}")
                            break
                        if kind == "ping":
                            # Upstream is silent (thinking/compacting) but the client
                            # is still connected. Emit an SSE comment line — ignored by
                            # conforming parsers, but it resets the client's idle timer
                            # so VS Code doesn't drop us mid-generation and force Ollama
                            # to abort a perfectly good in-flight answer. Also drain any pending reasoning buffer first so we don't lose ordering with subsequent events.
                            _flush_reasoning_buffer()  # no-op when empty; raises on broken pipe like below
                            try:
                                self.wfile.write(b": keep-alive\n")
                                self.wfile.flush()
                                rsn_last_client_write = time.monotonic()  # reset stale-keepalive clock — we just sent bytes to the client
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                _log(f"{rid} client gone during keep-alive; "
                                     f"aborting upstream to free the Ollama slot")
                                break
                            continue

                        line = value if isinstance(value, bytes) else str(value).encode("utf-8", "replace")
                        text = line.decode("utf-8", "replace").strip()

                        # Blank / whitespace-only lines are SSE event separators (the \n\n between events). They carry no semantic content — forward them through but do NOT treat them as a boundary that ends a thinking phase. Without this guard, every blank line would flush our reasoning buffer and reset the part ID, defeating coalescing entirely.
                        if not text:
                            try:
                                self.wfile.write(line if isinstance(line, bytes) else b"\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                _log(f"{rid} client gone on blank-line passthrough; aborting upstream")
                                break
                            continue

                        # Try to parse as a chat.completion.chunk and decide whether it's reasoning-only.
                        parsed_chunk = None
                        is_reasoning_only = False
                        piece_text = None
                        if text.startswith("data:"):
                            data_str = text[5:].lstrip()
                            if data_str != "[DONE]":
                                try:
                                    candidate = json.loads(data_str)
                                    if _chunk_is_reasoning_only(candidate):
                                        p = _extract_reasoning_piece(candidate)
                                        if p is not None:
                                            parsed_chunk = candidate
                                            is_reasoning_only = True
                                            piece_text = p
                                except ValueError:
                                    pass  # malformed — fall through to raw passthrough

                        # Kill-switch: PROXY_REASONING_FLUSH_CHARS=0 AND PROXY_REASONING_FLUSH_INTERVAL=0 → pure passthrough (legacy behaviour), no buffering at all. Any non-zero knob enables coalescing.
                        _coalesce_enabled = not (REASONING_FLUSH_CHARS <= 0 and REASONING_FLUSH_INTERVAL <= 0)

                        if is_reasoning_only and _coalesce_enabled:
                            # Buffer this reasoning tick; flush happens on size OR time OR non-reasoning/[DONE]. Ollama streams steadily (~45 ms cadence, 2–6 tokens per TCP segment — verified against Ollama 0.40.14 directly), so we accumulate for up to REASONING_FLUSH_INTERVAL seconds before emitting one merged event. VS Code renders that as a single clean "Thought for Xs" block instead of dozens of tiny fragments.
                            if rsn_first_chunk is None:
                                rsn_first_chunk = parsed_chunk
                                rsn_since_flush = time.monotonic()
                                # New thinking session begins — generate a stable part ID that all reasoning events in THIS phase will share. VS Code 1.145+ uses this to group consecutive reasoning chunks into ONE expandable block instead of creating a new UI card per event.
                                rsn_part_id = uuid.uuid4().hex[:16]
                            rsn_pieces.append(piece_text)
                            _maybe_time_or_size_flush()  # fires when either threshold trips; no-op otherwise

                            # Keep-alive during the buffering window: Ollama is actively streaming (so upstream 'ping' events don't fire), but we haven't forwarded anything yet. Without this, the client sees zero bytes for up to REASONING_FLUSH_INTERVAL seconds and may drop us on its idle timeout.
                            _send_keepalive_if_stale()
                            continue

                        # Reasoning-only but coalescing DISABLED (kill-switch mode): still inject a stable part ID so VS Code groups them into one block even in pure-passthrough mode.
                        if is_reasoning_only and parsed_chunk is not None:
                            if rsn_part_id is None:
                                rsn_part_id = uuid.uuid4().hex[:16]
                            try:
                                self.wfile.write(_inject_reasoning_part_id(parsed_chunk, rsn_part_id))
                                self.wfile.flush()
                                rsn_last_client_write = time.monotonic()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                _log(f"{rid} client disconnected mid-stream; aborting upstream")
                                break
                            continue

                        # Non-reasoning chunk (or unparseable line): drain any pending reasoning first so ordering stays correct. Thinking phase ends here — reset part_id so the NEXT thinking phase gets a fresh one.
                        _flush_reasoning_buffer()
                        rsn_part_id = None  # thinking session over; next reasoning burst will get a new ID

                        out_line = line if isinstance(line, bytes) else b"" + str(value).encode("utf-8", "replace")
                        if not out_line.endswith(b"\n"):
                            out_line += b"\n"
                        try:
                            self.wfile.write(out_line)
                            self.wfile.flush()  # deliver each SSE chunk immediately
                            rsn_last_client_write = time.monotonic()  # reset stale-keepalive clock — we just sent real data to the client
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            # Client disconnected mid-stream. Break out immediately so
                            # the finally closes the upstream response — that aborts
                            # Ollama's generation and frees its slot for the next
                            # request instead of holding it until the model finishes
                            # a response nobody is reading.
                            _log(f"{rid} client disconnected mid-stream; "
                                 f"aborting upstream to free the Ollama slot")
                            break

                    # Stream ended cleanly or via [DONE] sentinel: drain any remaining reasoning buffer before we close.
                    if rsn_pieces:
                        try:
                            _flush_reasoning_buffer()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass  # client already gone — nothing more to deliver
                finally:
                    # Safety net on exception paths too: best-effort flush so no buffered thought is silently dropped when a non-client error unwinds us.
                    if rsn_pieces and rsn_first_chunk is not None:
                        try:
                            self.wfile.write(_merge_reasoning_chunks(rsn_first_chunk, rsn_pieces))
                            self.wfile.flush()
                        except Exception:  # noqa: BLE001 — teardown path; never mask the real error
                            pass

        finally:
            with _ACTIVE_LOCK:
                _ACTIVE_CONNECTIONS.pop(rid, None)
            if response is not None:
                response.close()
            total = time.monotonic() - t_received
            _log(f"{rid} done in {total:.1f}s "
                 f"(queue_wait={t_headers - t_received:.1f}s)")

    def do_GET(self):
        path = self.path.split("?", 1)[0].rstrip("/") or "/"

        # --- Authentication gate (only active when --password was set). ---
        # /_health stays open so external monitors can probe liveness without a secret;
        # everything else requires either Basic auth (web UI) or an API key (proxied GETs).
        if path != "/_health":
            if path in self._WEB_UI_PATHS:
                if not self._check_basic_auth():
                    return
            elif not self._check_api_key():
                return

        # --- Web UI: live log viewer. ---
        if path == "/_log":
            self._send_html(_LOG_PAGE_HTML)
            return
        if path == "/_log/tail":
            try:
                n = int(self.path.split("lines=", 1)[1].split("&", 1)[0])
            except (IndexError, ValueError):
                n = LOG_TAIL_MAX_LINES
            n = max(1, min(n, LOG_TAIL_MAX_LINES))
            self._send_json({"ok": True, "lines": _tail_log_lines(self.log_file_path, n)})
            return

        # --- Web UI: GPU + loaded-model status. ---
        if path == "/_status":
            self._send_html(_STATUS_PAGE_HTML)
            return
        if path == "/_status/data":
            self._send_json({
                "ok": True,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                # Runtime state — identical to GET /_health (shared builder) so the two endpoints never disagree.
                **_health_payload(),
                # CLI parameters the proxy was started with: raw argv (secret redacted) plus parsed values in effect.
                "cli": {
                    "argv": self._redact_argv(),
                    "password_set": bool(self.password),
                    "auth_user": self.auth_user if self.password else None,
                    "model": self.target_model,
                    "port": self.listen_port,
                    "ollama_url": self.ollama_url,
                    "default_effort": self.default_effort,
                    "filter_windows_tools": bool(self.filter_windows_tools_enabled),
                    "log_file": self.log_file_path,
                },
                "gpu": _gpu_status(),
                "ollama": _ollama_ps(),
            })
            return

        # Proxy liveness endpoint — does NOT touch Ollama, so it works even
        # when the upstream is wedged. Handy for monitoring / auto-restart:
        #   curl http://localhost:8050/_health
        if self.path == "/_health":
            payload = json.dumps(_health_payload()).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            for k, v in self._cors_headers().items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        # Pass through GET requests (e.g. /api/tags, /v1/models).
        req = urllib.request.Request(
            f"{self.ollama_url}{self.path}", method="GET"
        )
        try:
            with _UPSTREAM_OPENER.open(req, timeout=UPSTREAM_READ_TIMEOUT) as response:
                self.send_response(response.status)
                for k, v in response.getheaders():
                    if k.lower() not in HOP_BY_HOP and k.lower() != "content-length":
                        self.send_header(k, v)
                for k, v in self._cors_headers().items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(response.read())
        except urllib.error.HTTPError as e:
            body = e.read()
            self.send_response(e.code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

    def finish(self):
        """Override socketserver's finish() to suppress BrokenPipeError.

        When the client disconnects mid-stream (aborted request, VS Code
        timeout, etc.), we break out of the streaming loop and log a clean
        message. But then socketserver calls wfile.close(), which tries to
        flush remaining buffered bytes into a dead socket — raising
        BrokenPipeError that propagates through process_request_thread and
        dumps a full traceback via sys.excepthook. The disconnect is already
        logged by our streaming loop; the traceback adds nothing but noise.
        """
        try:
            super().finish()
        except (BrokenPipeError, ConnectionResetError):
            pass  # client already gone — expected, already logged

    def handle_one_request(self):
        """Override to detect TLS bytes sent to this plain-HTTP proxy.

        VS Code (or a retry mechanism) occasionally sends an HTTPS/TLS
        ClientHello to our HTTP port. The first byte of a TLS record is
        0x16 (handshake) or 0x17 (application data). Without detection,
        BaseHTTPRequestHandler tries to parse it as an HTTP request line,
        fails, and logs the raw binary garbage as a 400 — polluting the log
        with unreadable bytes. We detect the TLS magic, send a clean 426
        (Upgrade Required) response, and close the connection quietly.

        Implementation: read the first byte; if it's not TLS, wrap rfile so
        that byte is re-delivered before the rest of the stream, then call
        super().handle_one_request() as normal.
        """
        try:
            first = self.rfile.read(1)
        except (ConnectionResetError, OSError):
            return  # client already gone
        if not first:
            return  # clean EOF — nothing to do
        if first[0] in (0x16, 0x17):
            # TLS record — this is an HTTPS client hitting our HTTP port.
            _log(f"{self.address_string()} - received TLS bytes on plain-HTTP "
                 f"port; sending 426 Upgrade Required")
            try:
                # send_response() needs requestline + request_version, which are
                # normally set by parsing the HTTP request line. Since we never
                # parsed a valid request, initialize them manually.
                self.requestline = b"<TLS>"
                self.request_version = "HTTP/1.1"
                self.send_response(426)
                self.send_header("Content-Type", "text/plain")
                body = b"This proxy speaks plain HTTP. Use http:// not https://"
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass  # client already gone
            # Prevent the parent handle() loop from trying to read another
            # request line on this connection.
            self.close_connection = True
            return
        # Not TLS — re-deliver the byte and proceed normally.
        self.rfile = _PrependReader(first, self.rfile)
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            # Client disconnected while we were flushing the response. This is
            # expected on mid-stream aborts; the disconnect is already logged
            # by our streaming loop. Swallow it to avoid a traceback dump.
            pass

    def log_message(self, fmt, *args):
        _log(f"{self.address_string()} - {fmt % args}")


def main():
    args = parse_args()

    # Duplicate stdout/stderr to the log file so crashes and per-request logs
    # survive even when the console is gone. Every write flushes, so a crash
    # mid-line still lands in the file.
    try:
        log_file = open(args.log_file, "a", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, log_file)
        sys.stderr = _Tee(sys.__stderr__, log_file)
    except OSError as e:
        # Tee setup failed, so write straight to the real stderr with a manual
        # timestamp (same format _log uses) for consistency.
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [proxy] WARNING: "
              f"could not open log file {args.log_file!r}: {e}",
              file=sys.__stderr__)

    # Record uncaught exceptions (per-request handler crashes included) with
    # full tracebacks instead of just the one-line summary.
    def _excepthook(exc_type, exc_value, exc_tb):
        # Route through the (possibly tee'd) stderr so tracebacks also land
        # in the log file.
        sys.stderr.write("".join(traceback.format_exception(
            exc_type, exc_value, exc_tb)))
        sys.stderr.flush()

    sys.excepthook = _excepthook

    RewriteProxyHandler.target_model = args.model
    RewriteProxyHandler.ollama_url = args.ollama_url.rstrip("/")
    RewriteProxyHandler.filter_windows_tools_enabled = args.filter_windows_tools
    RewriteProxyHandler.default_effort = args.default_effort
    # Optional shared-secret auth (empty password disables it entirely).
    RewriteProxyHandler.password = args.password or ""
    RewriteProxyHandler.auth_user = args.auth_user or DEFAULT_AUTH_USER
    # Absolute path so /_log tailing works regardless of the CWD the proxy
    # was started from.
    RewriteProxyHandler.log_file_path = os.path.abspath(args.log_file)
    RewriteProxyHandler.listen_port = args.port

    server = ThreadingHTTPServer(("0.0.0.0", args.port), RewriteProxyHandler)
    # Let handler threads die with the process instead of blocking shutdown
    # on a stuck client connection.
    server.daemon_threads = True

    # Graceful shutdown: on SIGTERM/SIGINT, actively close every in-flight
    # upstream connection so Ollama aborts its generation(s) immediately and
    # frees the slot — instead of letting daemon threads die while Ollama
    # keeps generating for a dead client until it notices the RST.
    _shutdown_started = {"flag": False}

    def _handle_shutdown(signum, frame):
        if _shutdown_started["flag"]:
            return  # second Ctrl-C — let the default handler kill us hard
        _shutdown_started["flag"] = True
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] [proxy] signal "
              f"{signum} received — aborting upstreams and shutting down")
        abort_all_upstreams(f"signal {signum}")
        # shutdown() must be called from a different thread than serve_forever.
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)
    # Expose server.shutdown to the /_shutdown control endpoint.
    RewriteProxyHandler.shutdown_server = server.shutdown
    # Timestamp the banner so restarts are easy to find in the log; the
    # indented sub-lines below are continuations of this line.
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] Ollama VS Code BYOM proxy "
          f"running on 0.0.0.0:{args.port}")
    print(f"  -> backend:      {RewriteProxyHandler.ollama_url}")
    print(f"  -> target model: {args.model}")
    print(f"  -> default reasoning_effort: "
          f"{args.default_effort or '(none, only via -nothink/-think-<level> ID)'}")
    print(f"  -> filter Windows tools: {args.filter_windows_tools}")
    if args.password:
        print(f"  -> authentication: ENABLED (API key + Basic auth user '{args.auth_user}')")
    else:
        print(f"  -> authentication: disabled (no --password supplied)")
    if args.log_file != "/dev/null":
        print(f"  -> log file:       {args.log_file} (stdout+stderr duplicated)")
    print(f"  -> web UI:         http://localhost:{args.port}/_log   "
          f"http://localhost:{args.port}/_status")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
