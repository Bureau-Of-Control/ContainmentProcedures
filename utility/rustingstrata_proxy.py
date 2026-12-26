#!/usr/bin/env python3
"""RustingStrata VS Code BYOM payload proxy.

Rewrites every incoming request so that it always targets a single fixed
model served by RustingStrata, regardless of the model ID the client
(VS Code BYOM) sends. This lets you register multiple BYOM entries pointing
at this proxy with different model IDs while all hit the same local model —
only the per-entry sampling parameters differ.

Presets: VS Code BYOM sends the entry "id" as the request "model", so the
ID itself carries a preset name that the proxy decodes into a full set of
sampling parameters (temperature, top_p, top_k, penalties, reasoning_effort):

    qwen4-think          -> "think" preset (reasoning_effort "medium")
    qwen4-think-high     -> "think" preset with reasoning_effort "high"
    qwen4-nothink        -> "nothink" preset (no reasoning, Unsloth-tuned)

A trailing effort level (-none/-low/-medium/-high/-max) on a preset name
overrides just the reasoning_effort of that preset; all other preset
parameters still apply:

    qwen4-think-low      -> think preset, reasoning_effort "low"
    qwen4-think-max      -> think preset, reasoning_effort "max"

The presets are hardcoded below (PRESETS dict) and can be overridden via
CLI flags for individual parameters. Defaults come from bench results:
  - think:   temp=1.0, top_p=0.95, top_k=20, rep_pen=1.0,  effort=medium
  - nothink: temp=0.7, top_p=0.80, top_k=20, pres_pen=1.5, effort=none

Web UI (stdlib only, black console theme):
    http://localhost:<port>/_log     live log viewer (polls every 2s)
    http://localhost:<port>/_status  GPU (nvidia-smi) + process info,
                                     auto-refreshes every 5s, plus a
                                     "Shut down setup" button
    POST /_shutdown (or the status-page button)
                                     clean shutdown of the whole setup:
                                     SIGTERM the RustingStrata backend,
                                     wait for it to exit, then stop the
                                     proxy (releases all VRAM)

Usage:
    python3 rustingstrata_proxy.py --model qwen4-35b-a3b \
        [--backend-url http://127.0.0.1:8080] \
        [--port 8085] \
        [--default-preset think|nothink] \
        [--filter-windows-tools] \
        [--password <secret>] \
        [--auth-user proxy] \
        [--log-file rustingstrata_proxy.log]

Optional shared-secret authentication (--password): when set, every proxied
request must present the secret as its API key ("Authorization: Bearer <pw>"
or "x-api-key: <pw>") — VS Code BYOK puts it in the model group's "apiKey"
field — and the web UI endpoints (/_log, /_status) require HTTP Basic auth
(username = --auth-user, default "proxy"; password = --password). Omit
--password to run with no protection.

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
import urllib.parse
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import urllib.request
import urllib.error


# ─── Presets ──────────────────────────────────────────────────────────────────
# Hardcoded sampling presets. Each preset is a dict of parameters that get
# injected into the request payload. The client's own values for these keys
# are OVERRIDDEN by the preset (the preset is authoritative).
#
# Defaults come from bench_qwen4.py results (Q4_K_XL, best quality/speed):
#   "think"   = Config 1 (Think + Unsloth): 8.5/10 C++, 6-8.5/10 Rust
#   "nothink" = Config 3 (NoThink + Unsloth): 8.5/10 both tasks, fastest
#
# To add a new preset, just add a key to this dict with its parameter set.
# The model ID directive in VS Code BYOM maps directly to the key name.
PRESETS: dict[str, dict] = {
    "think": {
        # RustingStrata 1.8.5+ vocabulary: off/low/medium/high/xhigh/max
        # (its /v1/models advertises off/low/high/xhigh, but medium/max are
        # also honored; "none" is an accepted alias for "off").
        "reasoning_effort": "medium",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "nothink": {
        "reasoning_effort": "off",
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
}

# Default preset applied when the model ID carries no recognised directive.
DEFAULT_PRESET = "nothink"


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

# Windows-native tool patterns (case-insensitive, word-bounded).
WINDOWS_TOOL_PATTERNS = re.compile(
    r"\b(powershell|pwsh|cmd(?:\.exe)?|win32|windows)\b", re.IGNORECASE
)

# Preset directives encoded into the BYOM model ID. The proxy matches the
# trailing token(s) after the last hyphens/underscores against PRESETS keys,
# optionally followed by an effort level that overrides only the preset's
# reasoning_effort (all other preset parameters still apply).
# Examples:
#   qwen4-think          -> "think" preset (reasoning_effort "medium")
#   qwen4-nothink        -> "nothink" preset (reasoning_effort "none")
#   qwen4-think-high     -> "think" preset with reasoning_effort "high"
#   qwen4-think-low      -> "think" preset with reasoning_effort "low"
PRESET_DIRECTIVE = re.compile(
    r"[-_](" + "|".join(re.escape(k) for k in PRESETS) + r")"
    r"(?:[-_](none|off|low|medium|high|xhigh|max))?$",
    re.IGNORECASE,
)

VALID_PRESETS = tuple(PRESETS.keys())

# Reasoning-effort levels accepted as a trailing directive on a preset name.
# RustingStrata 1.8.5+ honors: off/none (no reasoning), low, medium, high,
# xhigh, max (increasing depth). Values are passed through as-is.
VALID_EFFORTS = ("none", "off", "low", "medium", "high", "xhigh", "max")

DEFAULT_AUTH_USER = "proxy"

UPSTREAM_READ_TIMEOUT = float(os.environ.get("PROXY_UPSTREAM_TIMEOUT", "30"))
UPSTREAM_RETRY_ATTEMPTS = int(os.environ.get("PROXY_UPSTREAM_RETRIES", "3"))
UPSTREAM_RETRY_BACKOFF = float(os.environ.get("PROXY_UPSTREAM_BACKOFF", "1.0"))
BUSY_RETRY_BUDGET = float(os.environ.get("PROXY_BUSY_RETRY_BUDGET", "120"))
BUSY_RETRY_INTERVAL = float(os.environ.get("PROXY_BUSY_RETRY_INTERVAL", "30"))
MAX_QUEUE_WAIT = float(os.environ.get("PROXY_MAX_QUEUE_WAIT", "300"))
UPSTREAM_RCVBUF = int(os.environ.get("PROXY_UPSTREAM_RCVBUF", str(4 * 1024 * 1024)))
KEEPALIVE_INTERVAL = float(os.environ.get("PROXY_KEEPALIVE_INTERVAL", "15"))

REASONING_FLUSH_CHARS = int(os.environ.get("PROXY_REASONING_FLUSH_CHARS", "1000"))
REASONING_FLUSH_INTERVAL = float(os.environ.get("PROXY_REASONING_FLUSH_INTERVAL", "5"))


def _chunk_is_reasoning_only(chunk):
    """True when an SSE chat.completion.chunk's sole payload is reasoning text."""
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
    for k, v in delta.items():
        if k == "reasoning" or k == "role":
            continue
        if v in ("", None, []):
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
    """Build one SSE `data:` line with merged reasoning text."""
    import copy as _copy
    merged = _copy.deepcopy(first_chunk)
    choices = merged["choices"]
    delta = choices[0]["delta"]
    delta["reasoning"] = "".join(pieces)
    if part_id:
        delta["reasoning_part_id"] = part_id
        merged["reasoning_part_id"] = part_id
    return ("data: " + json.dumps(merged, ensure_ascii=False) + "\n\n").encode("utf-8")


def _inject_reasoning_part_id(chunk_dict: dict, part_id: str) -> bytes:
    """For passthrough reasoning chunks: inject a stable part ID."""
    import copy as _copy
    c = _copy.deepcopy(chunk_dict)
    try:
        delta = c["choices"][0]["delta"]
        delta["reasoning_part_id"] = part_id
        c["reasoning_part_id"] = part_id
    except (KeyError, IndexError, TypeError):
        pass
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
            pass
        return resp


_UPSTREAM_OPENER = urllib.request.build_opener(_UpstreamHTTPHandler())

_ACTIVE_LOCK = threading.Lock()
_ACTIVE_CONNECTIONS: dict[str, urllib.response.addinfourl] = {}

_UPSTREAM_FAIL_STREAK = 0
_UPSTREAM_FAIL_LOCK = threading.Lock()
RECOVERY_FAIL_THRESHOLD = int(os.environ.get("PROXY_RECOVERY_FAILS", "3"))

START_TIME = time.time()


def _log(msg: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [proxy] {msg}")


def _note_upstream_failure():
    global _UPSTREAM_FAIL_STREAK
    with _UPSTREAM_FAIL_LOCK:
        _UPSTREAM_FAIL_STREAK += 1
        streak = _UPSTREAM_FAIL_STREAK
    if streak >= RECOVERY_FAIL_THRESHOLD:
        _log(f"{streak} consecutive upstream failures — "
             f"aborting in-flight upstreams to free any wedged slot")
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
    """Close every in-flight upstream connection."""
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


def preset_directive(model_id):
    """Decode (preset_name, effort) from a BYOM model ID, or (None, None).

    `preset_name` is the matched preset key (lowercased); `effort` is the
    trailing effort level (lowercased) if one was given, else None (the
    preset's own reasoning_effort applies).
    """
    m = PRESET_DIRECTIVE.search(str(model_id))
    if not m:
        return None, None
    return m.group(1).lower(), (m.group(2).lower() if m.group(2) else None)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Proxy that forces all requests to a single RustingStrata model "
                    "with preset-based sampling parameters."
    )
    parser.add_argument(
        "--backend-url",
        default="http://127.0.0.1:8080",
        help="Base URL of the RustingStrata serve endpoint "
             "(default: http://127.0.0.1:8080)",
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
        help="Target model name to force into every request (mandatory)",
    )
    parser.add_argument(
        "--default-preset",
        choices=VALID_PRESETS,
        default=DEFAULT_PRESET,
        help=f"Preset to apply when the model ID carries no recognised directive "
             f"(default: {DEFAULT_PRESET})",
    )
    parser.add_argument(
        "--filter-windows-tools",
        action="store_true",
        default=False,
        help="Strip Windows-native tools from POST /v1/chat/completions payloads",
    )
    parser.add_argument(
        "--log-file",
        default="rustingstrata_proxy.log",
        help="Duplicate all log output to this file (default: rustingstrata_proxy.log; "
             "pass /dev/null to disable)",
    )
    parser.add_argument(
        "--password",
        default="",
        help="Shared secret for API key auth + web UI Basic auth. Empty disables auth.",
    )
    parser.add_argument(
        "--auth-user",
        default=DEFAULT_AUTH_USER,
        help=f"Username for web UI Basic auth (default: {DEFAULT_AUTH_USER})",
    )
    return parser.parse_args()


def tool_is_windows(tool):
    if not isinstance(tool, dict):
        return False
    fn = tool.get("function")
    if not isinstance(fn, dict):
        fn = {}
    name = str(tool.get("name", "") or fn.get("name", ""))
    desc = str(tool.get("description", "") or fn.get("description", ""))
    return bool(WINDOWS_TOOL_PATTERNS.search(name)
                or WINDOWS_TOOL_PATTERNS.search(desc))


def filter_windows_tools(payload):
    tools = payload.get("tools")
    if not isinstance(tools, list) or not tools:
        return 0
    kept = [t for t in tools if not tool_is_windows(t)]
    removed = len(tools) - len(kept)
    if removed == 0:
        return 0
    payload["tools"] = kept
    if not kept:
        payload.pop("tools", None)
        val = payload.get("tool_choice")
        if isinstance(val, dict):
            fn = val.get("function")
            name = str(val.get("name", "") or (fn.get("name", "") if isinstance(fn, dict) else ""))
            if WINDOWS_TOOL_PATTERNS.search(name):
                payload.pop("tool_choice", None)
        elif isinstance(val, list):
            kept_choices = [e for e in val
                            if not (isinstance(e, str) and WINDOWS_TOOL_PATTERNS.search(e))]
            if len(kept_choices) == 0:
                payload.pop("tool_choice", None)
            else:
                payload["tool_choice"] = kept_choices
    return removed


# --- Web UI endpoints ─────────────────────────────────────────────────────────

LOG_TAIL_MAX_LINES = 2000


def _tail_log_lines(path, max_lines):
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return []
            chunk = 64 * 1024
            pos = size
            count = 0
            while pos > 0 and count <= max_lines:
                step = min(chunk, pos)
                f.seek(pos - step)
                data = f.read(step)
                for i in range(len(data) - 1, -1, -1):
                    if data[i] == 0x0A:
                        count += 1
                        if count > max_lines:
                            break
                pos -= step
            f.seek(pos)
            tail = f.read().decode("utf-8", errors="replace")
    except OSError:
        return []
    lines = tail.splitlines()
    return lines[-max_lines:]


def _run_cmd(cmd, timeout=10):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return p.returncode, p.stdout or ""
    except (OSError, subprocess.SubprocessError) as e:
        return -1, f"error: {e}"


def _gpu_status():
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


# --- Clean shutdown ───────────────────────────────────────────────────────────
# POST /_shutdown (Basic-auth protected like the rest of the web UI): cleanly
# stop the whole setup — send SIGTERM to the RustingStrata backend process,
# wait for it to exit (polling the backend's /v1/models), then abort in-flight
# upstreams and shut the proxy down. The backend PID is discovered via the
# listening socket on the backend port (/proc/net/tcp), so no process-group or
# parent-PID assumptions are needed — this also works when the proxy was
# started by a launcher script like start_llm_strata.sh.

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
    """True when the backend still answers /v1/models."""
    try:
        req = urllib.request.Request(f"{RewriteProxyHandler.backend_url}/v1/models", method="GET")
        with _UPSTREAM_OPENER.open(req, timeout=timeout) as resp:
            resp.read()
        return True
    except Exception:
        return False


def _kill_backend():
    """SIGTERM the process(es) listening on the backend port.

    Returns the sorted list of PIDs signalled (empty if none found).
    """
    try:
        port = int(urllib.parse.urlsplit(RewriteProxyHandler.backend_url).port or 80)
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
         f"{RewriteProxyHandler.backend_url}")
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


def _strata_status():
    """Check if the RustingStrata backend is reachable and report basic info."""
    try:
        req = urllib.request.Request(
            f"{RewriteProxyHandler.backend_url}/v1/models", method="GET"
        )
        with _UPSTREAM_OPENER.open(req, timeout=5) as resp:
            data = json.loads(resp.read())
            models = data.get("data", [])
            return {
                "available": True,
                "models": [m.get("id", "?") for m in models],
            }
    except Exception as e:
        return {"available": False, "error": str(e)}


# --- HTML pages ───────────────────────────────────────────────────────────────

_LOG_PAGE_HTML = """<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>RustingStrata Proxy — Log</title>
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
  <span class="dot" id="dot"></span><span>RustingStrata Proxy — live log (polls every 2s)</span>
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
      let cls = 'ln';
      if (/\\b(error|exception|traceback|failed|fatal)\\b/i.test(line)) cls = 'err';
      else if (/\\b(warning|warn)\\b/i.test(line)) cls = 'warn';
      const esc = line.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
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
<html><head><meta charset="utf-8"><title>RustingStrata Proxy — Status</title>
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
  <span class="dot" id="dot"></span><span>RustingStrata Proxy — status (auto-refresh 5s)</span>
  <span id="stamp"></span>
  <a href="/_log">/_log</a>
</header>

<div id="sdwrap">
  <button id="shutdownBtn" onclick="shutdownSetup()">⏻ Shut down setup</button>
  <span id="sdMsg" class="dim">SIGTERMs the RustingStrata backend, waits for it to exit, then stops the proxy. Releases all VRAM.</span>
</div>

<h2>Runtime state (<a href="/_health">/_health</a>)</h2>
<div id="runtime"><span class="dim">loading…</span></div>

<h2>Proxy configuration</h2>
<div id="cli"><span class="dim">loading…</span></div>

<h2>Presets</h2>
<div id="presets"><span class="dim">loading…</span></div>

<h2>GPU (nvidia-smi)</h2>
<div id="gpu"><span class="dim">loading…</span></div>

<h2>Backend (RustingStrata)</h2>
<div id="backend"><span class="dim">loading…</span></div>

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

    let rt = '<span class="dim">unavailable</span>';
    if (j.status !== undefined) {
      const up = j.uptime_s == null ? '' : Math.floor(j.uptime_s / 3600) + 'h ' + Math.floor((j.uptime_s % 3600) / 60) + 'm';
      const rows = [
        ['status', j.status],
        ['active_upstreams', String(j.active_upstreams)],
        ['fail_streak', String(j.fail_streak), Number(j.fail_streak) > 0 ? 'bad' : ''],
        ['recovery_threshold', String(j.recovery_threshold)],
        ['uptime', up],
      ].map(([k, v, cls]) => '<tr><td class="dim">' + esc(k) + '</td><td class="' + (cls||'') + '">' + esc(v) + '</td></tr>').join('');
      rt = '<table>' + rows + '</table>';
    }
    document.getElementById('runtime').innerHTML = rt;

    let c = '<span class="dim">unavailable</span>';
    if (j.cli) {
      const rows = [
        ['model', j.cli.model],
        ['port', j.cli.port],
        ['backend_url', j.cli.backend_url],
        ['default_preset', j.cli.default_preset],
        ['filter_windows_tools', String(j.cli.filter_windows_tools)],
        ['log_file', j.cli.log_file],
      ].map(([k, v]) => '<tr><td class="dim">' + esc(k) + '</td><td>' + esc(v) + '</td></tr>').join('');
      c = '<table><tr><th>Parameter</th><th>Value</th></tr>' + rows + '</table>';
    }
    document.getElementById('cli').innerHTML = c;

    let p = '<span class="dim">unavailable</span>';
    if (j.presets) {
      const rows = Object.entries(j.presets).map(([name, params]) => {
        const detail = Object.entries(params).map(([k,v]) => k+'='+v).join(', ');
        return '<tr><td class="ok">' + esc(name) + '</td><td>' + esc(detail) + '</td></tr>';
      }).join('');
      p = '<table><tr><th>Preset</th><th>Parameters</th></tr>' + rows + '</table>';
    }
    document.getElementById('presets').innerHTML = p;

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

    let b = '<span class="dim">unavailable</span>';
    if (j.backend) {
      if (j.backend.available) {
        b = '<span class="ok">connected</span> — models: ' + j.backend.models.map(esc).join(', ');
      } else {
        b = '<span class="bad">' + esc(j.backend.error) + '</span>';
      }
    }
    document.getElementById('backend').innerHTML = b;
  } catch (e) {
    dot.classList.add('stale');
  }
}
load();
setInterval(load, 5000);

async function shutdownSetup() {
  const btn = document.getElementById('shutdownBtn');
  const msg = document.getElementById('sdMsg');
  if (!confirm('Shut down the whole setup? RustingStrata will be stopped (VRAM released) and the proxy will exit afterwards. All in-flight requests are aborted.')) return;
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
    target_model = "qwen4-35b-a3b"
    backend_url = "http://127.0.0.1:8080"
    filter_windows_tools_enabled = False
    default_preset = DEFAULT_PRESET
    log_file_path = "rustingstrata_proxy.log"
    listen_port = 0
    password = ""
    auth_user = DEFAULT_AUTH_USER
    shutdown_server = None  # set in main(): server.shutdown

    _WEB_UI_PATHS = {"/_log", "/_log/tail", "/_status", "/_status/data", "/_shutdown"}

    rbufsize = 1024 * 1024
    wbufsize = 256 * 1024

    # ── CORS ──────────────────────────────────────────────────────────────────
    # Mobile/web clients (e.g. Chatbox on Android) run in WebView contexts and
    # send CORS preflights (OPTIONS) before POST /v1/chat/completions. Answer
    # preflights here — the backend never sees them and wouldn't answer them
    # anyway. Origin is echoed rather than '*': a wildcard is rejected when the
    # request carries credentials/Authorization, and echoing keeps the auth
    # header usable by any client origin. Browsers still enforce same-origin
    # for non-browser clients, and API-key auth is unchanged.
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
        skip = HOP_BY_HOP | {"host", "content-length", "accept-encoding"}
        fwd = {k: v for k, v in self.headers.items() if k.lower() not in skip}
        fwd["Accept-Encoding"] = "identity"
        return fwd

    def _is_chat_completions(self) -> bool:
        return self.path.rstrip("/").endswith("/v1/chat/completions")

    @classmethod
    def _auth_enabled(cls) -> bool:
        return bool(cls.password)

    @staticmethod
    def _extract_api_key(headers) -> str | None:
        auth = headers.get("Authorization", "")
        if isinstance(auth, str) and auth.strip():
            parts = auth.split(None, 1)
            if len(parts) == 2 and parts[0].lower() in ("bearer", "basic"):
                return parts[1].strip()
            if len(parts) == 1 and parts[0].lower() not in ("bearer", "basic"):
                return parts[0].strip()
        xkey = headers.get("x-api-key") or headers.get("X-Api-Key")
        if isinstance(xkey, str) and xkey.strip():
            return xkey.strip()
        return None

    def _check_api_key(self):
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
                    "proxy, clients must present it as their API key.")}
            }).encode("utf-8")
            try:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("WWW-Authenticate", 'Bearer realm="strata-proxy"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        return ok

    def _check_basic_auth(self):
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
                ok = False
        if not ok:
            _log(f"{self.address_string()} - rejected {self.command} {self.path}: "
                 f"missing or invalid Basic auth credentials")
            msg = ("Authentication required. Use HTTP Basic auth with username "
                   f"'{self.auth_user}' and the proxy password.")
            body = json.dumps({"error": {"message": msg}}).encode("utf-8")
            try:
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                realm = (self.auth_user or "strata-proxy").replace('"', "")[:64]
                self.send_header("WWW-Authenticate", f'Basic realm="{realm}"')
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
        return ok

    @classmethod
    def _redact_argv(cls) -> list[str]:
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
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass

    def _send_html(self, html: str):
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
        sock = self.connection
        if sock is None:
            return False
        try:
            old_flags = sock.getblocking() if hasattr(sock, "getblocking") else None
            try:
                sock.setblocking(False)
                data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
            finally:
                if old_flags is not None:
                    sock.setblocking(old_flags)
            return data != b""
        except (BlockingIOError, InterruptedError):
            return True
        except Exception:
            return False

    def _iter_upstream_lines(self, response, poll_interval=5.0):
        """Yield upstream body lines while the client stays alive."""
        def _clear_read_timeout(resp):
            target = resp.fp if hasattr(resp, "fp") else resp
            try:
                sock = target.fp.raw._sock
                if sock is not None:
                    sock.settimeout(None)
            except (AttributeError, OSError):
                pass

        _clear_read_timeout(response)

        q: "queue.Queue" = queue.Queue()

        def _reader():
            try:
                for raw in response:
                    q.put(("line", raw))
                q.put(("done", None))
            except BaseException as e:
                q.put(("error", e))

        threading.Thread(target=_reader, daemon=True).start()
        last_activity = time.monotonic()
        while True:
            try:
                kind, value = q.get(timeout=poll_interval)
            except queue.Empty:
                if not self._client_alive():
                    _log(f"no upstream data for {poll_interval:.0f}s "
                         f"and client gone; aborting to free the slot")
                    return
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
        """Drain a forced-streaming upstream SSE body into a single JSON body."""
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
                break
            if kind == "error":
                _log(f"upstream read error: {type(value).__name__}: {value}")
                interrupted = True
                break
            if kind == "ping":
                continue
            line = value.decode("utf-8", "replace").strip()
            raw_line = value
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            saw_sse_data = True
            try:
                _accumulate(json.loads(data))
            except ValueError:
                pass

        aborted = (finish_reason is None and not content_parts
                   and not tool_calls and not reasoning_parts)
        if aborted and not saw_sse_data and response.status >= 400:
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
                False)

    def _forward_with_retry(self, req_factory):
        resp = self._forward_with_retry_inner(req_factory)
        if resp is None:
            _note_upstream_failure()
        else:
            _note_upstream_success()
        return resp

    def _forward_with_retry_inner(self, req_factory):
        last_exc = None
        for attempt in range(1, UPSTREAM_RETRY_ATTEMPTS + 1):
            try:
                if MAX_QUEUE_WAIT > 0:
                    box: dict = {}

                    def _open():
                        try:
                            box["resp"] = _UPSTREAM_OPENER.open(
                                req_factory(),
                                timeout=MAX_QUEUE_WAIT + UPSTREAM_READ_TIMEOUT)
                        except BaseException as e:
                            box["exc"] = e

                    worker = threading.Thread(target=_open, daemon=True)
                    worker.start()
                    deadline = time.monotonic() + MAX_QUEUE_WAIT
                    while worker.is_alive():
                        if not self._client_alive():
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
                    _log(f"upstream did not respond within "
                         f"{MAX_QUEUE_WAIT:.0f}s — surfacing 503 to client")
                    self._send_error_body(
                        503, f"upstream did not respond within {MAX_QUEUE_WAIT:.0f}s")
                    return None
                return _UPSTREAM_OPENER.open(req_factory(), timeout=UPSTREAM_READ_TIMEOUT)
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    last_exc = e
                    if attempt < UPSTREAM_RETRY_ATTEMPTS and self._client_alive():
                        delay = UPSTREAM_RETRY_BACKOFF * attempt
                        _log(f"upstream {e.code} (attempt "
                             f"{attempt}/{UPSTREAM_RETRY_ATTEMPTS}) — retrying in {delay:.1f}s")
                        time.sleep(delay)
                        continue
                    if BUSY_RETRY_BUDGET > 0 and self._client_alive():
                        deadline = time.monotonic() + BUSY_RETRY_BUDGET
                        _log(f"upstream {e.code} — busy; patient "
                             f"retry up to {BUSY_RETRY_BUDGET:.0f}s")
                        while time.monotonic() < deadline:
                            if not self._client_alive():
                                _log("client left during patient retry; stopping wait")
                                return None
                            time.sleep(BUSY_RETRY_INTERVAL)
                            try:
                                resp = _UPSTREAM_OPENER.open(
                                    req_factory(), timeout=MAX_QUEUE_WAIT + UPSTREAM_READ_TIMEOUT)
                                _log(f"patient retry succeeded (status={resp.status})")
                                return resp
                            except urllib.error.HTTPError as e2:
                                last_exc = e2
                            except (urllib.error.URLError, socket.timeout,
                                    ConnectionError, TimeoutError, OSError) as e2:
                                last_exc = e2
                        _log(f"patient retry budget ({BUSY_RETRY_BUDGET:.0f}s) "
                             f"exhausted on {last_exc}")
                    break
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
        self._send_error_body(502, f"upstream RustingStrata unreachable after retries: {last_exc}")
        return None

    def do_POST(self):
        if not self._auth_enabled():
            pass
        elif self.path.rstrip("/") in ("/_abort", "/_shutdown"):
            if not self._check_basic_auth():
                return
        else:
            if not self._check_api_key():
                return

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

        rid = uuid.uuid4().hex[:8]
        t_received = time.monotonic()

        if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
            self._send_error_body(411, "chunked transfer-encoding not supported")
            return

        try:
            content_length = int(self.headers.get("Content-Length", 0))
        except (TypeError, ValueError):
            self._send_error_body(400, "missing or invalid Content-Length header")
            return
        post_data = self.rfile.read(content_length)

        forced_stream = False

        modified_data = post_data
        try:
            payload = json.loads(post_data.decode("utf-8"))
            if isinstance(payload, dict):
                # Decode preset (and optional effort override) from the BYOM
                # model ID. An explicit effort level in the ID (e.g.
                # qwen4-think-high) overrides only the preset's
                # reasoning_effort; other preset params still apply.
                requested = payload.get("model")
                preset_name = None
                effort = None
                if isinstance(requested, str):
                    preset_name, effort = preset_directive(requested)
                    if preset_name is None:
                        preset_name = self.default_preset

                # Apply preset parameters (override client values)
                if preset_name and preset_name in PRESETS:
                    preset = dict(PRESETS[preset_name])
                    if effort:
                        preset["reasoning_effort"] = effort
                    for key, val in preset.items():
                        payload[key] = val
                    _log(f"preset '{preset_name}' applied"
                         + (f" with effort override '{effort}'" if effort else "")
                         + f": {json.dumps(preset)}")
                else:
                    _log(f"no preset matched for {requested!r}; using defaults")

                # Force the model name
                if "model" in payload:
                    payload["model"] = self.target_model

                _log(f"{rid} {self.path} requested={requested!r} "
                     f"-> target={self.target_model!r} preset={preset_name!r} "
                     f"stream={bool(payload.get('stream'))} "
                     f"tools={len(payload.get('tools') or [])}")

                # Force stream=true for non-streaming clients (long thinking fix)
                if self._is_chat_completions() and not payload.get("stream"):
                    payload["stream"] = True
                    forced_stream = True

                # Strip Windows-native tools
                if (self.filter_windows_tools_enabled
                        and self._is_chat_completions()):
                    removed = filter_windows_tools(payload)
                    if removed:
                        _log(f"filtered {removed} Windows tool(s)")

            modified_data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        except (ValueError, UnicodeDecodeError):
            pass

        def _make_request():
            return urllib.request.Request(
                f"{self.backend_url}{self.path}",
                data=modified_data,
                headers=self._forward_headers(),
                method="POST",
            )

        response = self._forward_with_retry(_make_request)
        if response is None:
            return

        t_headers = time.monotonic()
        queue_wait = t_headers - t_received
        _log(f"{rid} headers in {queue_wait:.1f}s (status={response.status})")

        with _ACTIVE_LOCK:
            _ACTIVE_CONNECTIONS[rid] = response

        try:
            if forced_stream:
                status = body = None
                for attempt in range(1, UPSTREAM_RETRY_ATTEMPTS + 1):
                    status, body, interrupted = self._consume_sse_as_nonstream(response)
                    if not interrupted:
                        break
                    _log(f"{rid} worker died before any data "
                         f"(attempt {attempt}/{UPSTREAM_RETRY_ATTEMPTS}) — respawning")
                    with _ACTIVE_LOCK:
                        _ACTIVE_CONNECTIONS.pop(rid, None)
                    response.close()
                    if not self._client_alive():
                        break
                    time.sleep(UPSTREAM_RETRY_BACKOFF * attempt)
                    response = self._forward_with_retry(_make_request)
                    if response is None:
                        return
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
                    _log(f"{rid} client gone before final body; aborting upstream")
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
                pass
            else:
                rsn_first_chunk = None
                rsn_pieces: list[str] = []
                rsn_since_flush = time.monotonic()
                rsn_last_client_write = time.monotonic()
                rsn_part_id: str | None = None

                def _flush_reasoning_buffer():
                    nonlocal rsn_first_chunk, rsn_pieces, rsn_since_flush, rsn_last_client_write
                    if not rsn_pieces or rsn_first_chunk is None:
                        return True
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
                    nonlocal rsn_last_client_write
                    if KEEPALIVE_INTERVAL <= 0:
                        return True
                    elapsed = time.monotonic() - rsn_last_client_write
                    if elapsed < KEEPALIVE_INTERVAL:
                        return True
                    try:
                        self.wfile.write(b": keep-alive\n")
                        self.wfile.flush()
                        rsn_last_client_write = time.monotonic()
                        return True
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        raise

                try:
                    for kind, value in self._iter_upstream_lines(response):
                        _maybe_time_or_size_flush()

                        if kind == "done":
                            break
                        if kind == "error":
                            _log(f"{rid} upstream read error: "
                                 f"{type(value).__name__}: {value}")
                            break
                        if kind == "ping":
                            _flush_reasoning_buffer()
                            try:
                                self.wfile.write(b": keep-alive\n")
                                self.wfile.flush()
                                rsn_last_client_write = time.monotonic()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                _log(f"{rid} client gone during keep-alive; aborting upstream")
                                break
                            continue

                        line = value if isinstance(value, bytes) else str(value).encode("utf-8", "replace")
                        text = line.decode("utf-8", "replace").strip()

                        if not text:
                            try:
                                self.wfile.write(line if isinstance(line, bytes) else b"\n")
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                _log(f"{rid} client gone on blank-line passthrough; aborting upstream")
                                break
                            continue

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
                                    pass

                        _coalesce_enabled = not (REASONING_FLUSH_CHARS <= 0 and REASONING_FLUSH_INTERVAL <= 0)

                        if is_reasoning_only and _coalesce_enabled:
                            if rsn_first_chunk is None:
                                rsn_first_chunk = parsed_chunk
                                rsn_since_flush = time.monotonic()
                                rsn_part_id = uuid.uuid4().hex[:16]
                            rsn_pieces.append(piece_text)
                            _maybe_time_or_size_flush()
                            _send_keepalive_if_stale()
                            continue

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

                        _flush_reasoning_buffer()
                        rsn_part_id = None

                        out_line = line if isinstance(line, bytes) else b"" + str(value).encode("utf-8", "replace")
                        if not out_line.endswith(b"\n"):
                            out_line += b"\n"
                        try:
                            self.wfile.write(out_line)
                            self.wfile.flush()
                            rsn_last_client_write = time.monotonic()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            _log(f"{rid} client disconnected mid-stream; aborting upstream")
                            break

                    if rsn_pieces:
                        try:
                            _flush_reasoning_buffer()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            pass
                finally:
                    if rsn_pieces and rsn_first_chunk is not None:
                        try:
                            self.wfile.write(_merge_reasoning_chunks(rsn_first_chunk, rsn_pieces))
                            self.wfile.flush()
                        except Exception:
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

        if path != "/_health":
            if path in self._WEB_UI_PATHS:
                if not self._check_basic_auth():
                    return
            elif not self._check_api_key():
                return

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

        if path == "/_status":
            self._send_html(_STATUS_PAGE_HTML)
            return
        if path == "/_status/data":
            self._send_json({
                "ok": True,
                "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                **_health_payload(),
                "cli": {
                    "argv": self._redact_argv(),
                    "password_set": bool(self.password),
                    "auth_user": self.auth_user if self.password else None,
                    "model": self.target_model,
                    "port": self.listen_port,
                    "backend_url": self.backend_url,
                    "default_preset": self.default_preset,
                    "filter_windows_tools": bool(self.filter_windows_tools_enabled),
                    "log_file": self.log_file_path,
                },
                "presets": PRESETS,
                "gpu": _gpu_status(),
                "backend": _strata_status(),
            })
            return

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

        # Pass through GET requests (e.g. /v1/models).
        req = urllib.request.Request(
            f"{self.backend_url}{self.path}", method="GET"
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
        try:
            super().finish()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def handle_one_request(self):
        try:
            first = self.rfile.read(1)
        except (ConnectionResetError, OSError):
            return
        if not first:
            return
        if first[0] in (0x16, 0x17):
            _log(f"{self.address_string()} - received TLS bytes on plain-HTTP "
                 f"port; sending 426 Upgrade Required")
            try:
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
                pass
            self.close_connection = True
            return
        self.rfile = _PrependReader(first, self.rfile)
        try:
            super().handle_one_request()
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        _log(f"{self.address_string()} - {fmt % args}")


def main():
    args = parse_args()

    try:
        log_file = open(args.log_file, "a", encoding="utf-8")
        sys.stdout = _Tee(sys.__stdout__, log_file)
        sys.stderr = _Tee(sys.__stderr__, log_file)
    except OSError as e:
        print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] [proxy] WARNING: "
              f"could not open log file {args.log_file!r}: {e}",
              file=sys.__stderr__)

    def _excepthook(exc_type, exc_value, exc_tb):
        sys.stderr.write("".join(traceback.format_exception(
            exc_type, exc_value, exc_tb)))
        sys.stderr.flush()

    sys.excepthook = _excepthook

    RewriteProxyHandler.target_model = args.model
    RewriteProxyHandler.backend_url = args.backend_url.rstrip("/")
    RewriteProxyHandler.filter_windows_tools_enabled = args.filter_windows_tools
    RewriteProxyHandler.default_preset = args.default_preset
    RewriteProxyHandler.password = args.password or ""
    RewriteProxyHandler.auth_user = args.auth_user or DEFAULT_AUTH_USER
    RewriteProxyHandler.log_file_path = os.path.abspath(args.log_file)
    RewriteProxyHandler.listen_port = args.port

    server = ThreadingHTTPServer(("0.0.0.0", args.port), RewriteProxyHandler)
    server.daemon_threads = True

    _shutdown_started = {"flag": False}

    def _handle_shutdown(signum, frame):
        if _shutdown_started["flag"]:
            return
        _shutdown_started["flag"] = True
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] [proxy] signal "
              f"{signum} received — aborting upstreams and shutting down")
        abort_all_upstreams(f"signal {signum}")
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_shutdown)
    signal.signal(signal.SIGINT, _handle_shutdown)

    RewriteProxyHandler.shutdown_server = server.shutdown

    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] RustingStrata VS Code BYOM proxy "
          f"running on 0.0.0.0:{args.port}")
    print(f"  -> backend:      {RewriteProxyHandler.backend_url}")
    print(f"  -> target model: {args.model}")
    print(f"  -> default preset: {args.default_preset}")
    print(f"  -> presets:       {', '.join(PRESETS.keys())}")
    for name, params in PRESETS.items():
        detail = ", ".join(f"{k}={v}" for k, v in params.items())
        print(f"       [{name}] {detail}")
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
