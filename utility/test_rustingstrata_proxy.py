#!/usr/bin/env python3
"""Comprehensive unit + integration tests for rustingstrata_proxy.py.

Covers every scenario that was previously debugged by hand:
  - Model rewrite & preset directives (-think, -nothink, -think-<level>, --default-preset)
  - Full preset parameter injection (temperature, top_p, top_k, penalties, effort)
  - Effort-level suffix overrides reasoning_effort only (e.g. -think-high -> "high");
    levels: none/off/low/medium/high/xhigh/max, passed through verbatim (no mapping)
  - Windows tool filtering (strip powershell/cmd/win32; drop empty tools + dangling tool_choice)
  - Forced-streaming reassembly (stream=false → true upstream; SSE → single chat.completion JSON)
  - Streaming passthrough (line-by-line flush)
  - Keep-alive pings during upstream silence
  - Client-disconnect mid-stream aborts upstream
  - Patient retry on header-phase 503/429 (flaky → forwarded after wait)
  - Client leaves during patient retry → clean stop, no abort of others
  - MAX_QUEUE_WAIT deadline (fake accepts but never sends headers in time → 503)
  - Client gone during queue wait → slot abandoned
  - Kill-and-respawn (worker dies before any data → re-issue succeeds)
  - Auto-recovery fail-streak + /_health shape
  - /_abort returns aborted count
  - /_shutdown clean shutdown (SIGTERM backend, wait, proxy exits; auth + button)
  - Chunked TE → 411; invalid Content-Length → 400
  - GET passthrough (/v1/models); non-JSON body forwarded untouched
  - Permanent 4xx from upstream forwarded with real status (no retry)
  - CORS preflight (OPTIONS → 204, origin echoed, not auth-gated, not forwarded)
  - SSE streams sent with Connection: close + CORS headers (mobile WebView fix)

Run:  python3 test_rustingstrata_proxy.py [-v]
No third-party packages required — stdlib unittest only.
"""

import json
import os
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

# ---------------------------------------------------------------------------
# Import the proxy module directly (safe: main() is behind __main__ guard).
# ---------------------------------------------------------------------------
PROXY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rustingstrata_proxy.py")
sys.path.insert(0, os.path.dirname(PROXY_PATH))
import rustingstrata_proxy  # noqa: E402


# ===================================================================
# Helpers
# ===================================================================

def get_free_port() -> int:
    """Return a free TCP port on localhost."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def http_post(url: str, body: bytes | None = None, headers: dict | None = None,
              timeout: float = 30) -> tuple[int, dict, bytes]:
    """POST and return (status, headers_dict, body_bytes)."""
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def http_get(url: str, timeout: float = 10) -> tuple[int, dict, bytes]:
    """GET and return (status, headers_dict, body_bytes)."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def raw_http_request(host: str, port: int, request_bytes: bytes,
                     read_timeout: float = 10) -> tuple[int, bytes]:
    """Send raw HTTP bytes over a socket; return (status_code, response_body)."""
    sock = socket.create_connection((host, port), timeout=read_timeout)
    try:
        sock.sendall(request_bytes)
        chunks = []
        sock.settimeout(read_timeout)
        while True:
            try:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
            except socket.timeout:
                break
        raw = b"".join(chunks)
    finally:
        sock.close()
    header_end = raw.find(b"\r\n\r\n")
    if header_end == -1:
        return 0, raw
    status_line = raw.split(b"\r\n", 1)[0].decode("utf-8", "replace")
    parts = status_line.split(" ", 2)
    status = int(parts[1]) if len(parts) >= 2 else 0
    body = raw[header_end + 4:]
    return status, body


def sse_chunks(*pieces: str) -> bytes:
    """Build an SSE byte stream from data pieces (each becomes a 'data:' line)."""
    out = b""
    for p in pieces:
        out += f"data: {p}\n\n".encode("utf-8")
    out += b"data: [DONE]\n\n"
    return out


# ===================================================================
# Fake RustingStrata server
# ===================================================================

class _FakeRustingStrataHandler(BaseHTTPRequestHandler):
    """Delegates request handling to the test's `on_request` callable."""

    def log_message(self, *args):  # silence default logging
        pass

    def _read_body(self) -> bytes:
        cl = self.headers.get("Content-Length")
        if cl is None:
            return b""
        try:
            n = int(cl)
        except ValueError:
            return b""
        return self.rfile.read(n) if n > 0 else b""

    def _dispatch(self, method: str):
        body = self._read_body()
        srv = self.server.fake  # FakeRustingStrataServer wrapper
        with srv.lock:
            srv.requests.append({
                "method": method,
                "path": self.path,
                "headers": dict(self.headers),
                "body": body,
            })
            srv.count += 1
            n = srv.count

        if srv.on_request is not None:
            srv.on_request(self, method, self.path, body, n)
        else:
            # Default behavior — mirror real RustingStrata. When the proxy forces
            # stream=true on /v1/chat/completions, a real server returns SSE.
            if self.path.rstrip("/").endswith("/v1/chat/completions"):
                chunk = json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
                resp = sse_chunks(chunk)
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)
            else:
                resp = b'{"ok":true}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(resp)))
                self.end_headers()
                self.wfile.write(resp)

    def do_POST(self):
        self._dispatch("POST")

    def do_GET(self):
        self._dispatch("GET")


class FakeRustingStrataServer:
    """ThreadingHTTPServer wrapper with per-test behavior injection."""

    def __init__(self):
        self.port = get_free_port()
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), _FakeRustingStrataHandler)
        self.server.daemon_threads = True
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.count = 0
        self.on_request = None
        self.server.fake = self

    def start(self):
        t = threading.Thread(target=self.server.serve_forever, daemon=True)
        t.start()
        return self

    def stop(self):
        self.server.shutdown()
        self.server.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def last_request(self) -> dict | None:
        with self.lock:
            return self.requests[-1] if self.requests else None

    def rst_close(self, handler):
        """Close the handler's connection with RST (not FIN)."""
        try:
            handler.wfile.flush()
        except Exception:
            pass
        try:
            sock = handler.connection
            if sock is not None:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                               struct.pack("ii", 1, 0))
                sock.close()
        except Exception:
            pass


# ===================================================================
# Proxy subprocess management
# ===================================================================

class ProxyProcess:
    """Manages a proxy subprocess with log capture."""

    def __init__(self, port: int, backend_url: str, extra_env: dict | None = None,
                 extra_args: list[str] | None = None):
        self.port = port
        self.log_path = os.path.join(tempfile.mkdtemp(prefix="rs_proxy_test_"), "proxy.log")

        env = os.environ.copy()
        # Sensible test defaults (fast retries, small budgets)
        env.setdefault("PROXY_UPSTREAM_RETRIES", "1")
        env.setdefault("PROXY_BUSY_RETRY_BUDGET", "0")
        env.setdefault("PROXY_BUSY_RETRY_INTERVAL", "1")
        env.setdefault("PROXY_MAX_QUEUE_WAIT", "300")
        env.setdefault("PROXY_KEEPALIVE_INTERVAL", "15")
        if extra_env:
            env.update(extra_env)

        cmd = [
            sys.executable, PROXY_PATH,
            "--model", "test-model",
            "--port", str(port),
            "--backend-url", backend_url,
            "--log-file", self.log_path,
        ]
        if extra_args:
            cmd.extend(extra_args)

        with open(self.log_path, "w"):
            pass
        self.proc = subprocess.Popen(
            cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
        )

    def wait_ready(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(
                    f"proxy exited early (rc={self.proc.returncode}); "
                    f"log:\n{self.read_log()}"
                )
            try:
                with urllib.request.urlopen(
                    f"http://127.0.0.1:{self.port}/_health", timeout=1
                ) as r:
                    if r.status == 200:
                        return
            except Exception:
                pass
            time.sleep(0.1)
        raise TimeoutError(f"proxy did not become ready within {timeout}s")

    def read_log(self) -> str:
        try:
            with open(self.log_path, "r", encoding="utf-8", errors="replace") as f:
                return f.read()
        except FileNotFoundError:
            return ""

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)


# ===================================================================
# Base integration test class
# ===================================================================

class ProxyIntegrationBase(unittest.TestCase):
    """Starts a fake RustingStrata + proxy subprocess for each test."""

    def setUp(self):
        self.fake = FakeRustingStrataServer().start()
        self.proxy_port = get_free_port()
        self.extra_env: dict | None = None
        self.extra_args: list[str] | None = None
        self._proxy: ProxyProcess | None = None

    def _start_proxy(self):
        self._proxy = ProxyProcess(
            port=self.proxy_port,
            backend_url=self.fake.url,
            extra_env=self.extra_env,
            extra_args=self.extra_args,
        )
        self._proxy.wait_ready()
        return self._proxy

    def tearDown(self):
        if self._proxy is not None:
            self._proxy.stop()
        self.fake.stop()

    @property
    def proxy_url(self) -> str:
        return f"http://127.0.0.1:{self.proxy_port}"

    def read_proxy_log(self) -> str:
        return self._proxy.read_log() if self._proxy else ""


# ===================================================================
# 1. UNIT TESTS — preset_directive
# ===================================================================

class PresetDirectiveTests(unittest.TestCase):
    """Direct tests of rustingstrata_proxy.preset_directive()."""

    def test_think(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think"), ("think", None))

    def test_nothink(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-nothink"), ("nothink", None))

    def test_think_with_effort_levels(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-high"), ("think", "high"))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-low"), ("think", "low"))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-medium"), ("think", "medium"))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-none"), ("think", "none"))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-max"), ("think", "max"))
        # 1.8.5+ additions: off (alias of none) and xhigh (between high and max)
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-off"), ("think", "off"))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-xhigh"), ("think", "xhigh"))

    def test_nothink_with_effort_levels(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-nothink-high"), ("nothink", "high"))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-nothink-xhigh"), ("nothink", "xhigh"))

    def test_valid_efforts_tuple(self):
        """VALID_EFFORTS must cover everything the directive regex accepts."""
        for e in ("none", "off", "low", "medium", "high", "xhigh", "max"):
            self.assertIn(e, rustingstrata_proxy.VALID_EFFORTS)
            self.assertEqual(
                rustingstrata_proxy.preset_directive(f"qwen4-think-{e}"),
                ("think", e))

    def test_underscore_variant(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("model_think"), ("think", None))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("model_think_high"), ("think", "high"))

    def test_case_insensitive(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("MODEL-THINK"), ("think", None))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("Model-NoThink"), ("nothink", None))
        self.assertEqual(
            rustingstrata_proxy.preset_directive("QWEN4-THINK-HIGH"), ("think", "high"))

    def test_plain_model_no_directive(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-35b-a3b"), (None, None))

    def test_non_matching_suffix(self):
        # "thinking" does not match "think" (word boundary)
        self.assertEqual(
            rustingstrata_proxy.preset_directive("model-thinking"), (None, None))
        # Directive must be at the END of the string
        self.assertEqual(
            rustingstrata_proxy.preset_directive("think-model"), (None, None))
        # Unknown effort level after preset does not match
        self.assertEqual(
            rustingstrata_proxy.preset_directive("qwen4-think-xxl"), (None, None))

    def test_non_string_input(self):
        self.assertEqual(
            rustingstrata_proxy.preset_directive(12345), (None, None))

    def test_presets_dict_has_expected_keys(self):
        self.assertIn("think", rustingstrata_proxy.PRESETS)
        self.assertIn("nothink", rustingstrata_proxy.PRESETS)

    def test_think_preset_params(self):
        p = rustingstrata_proxy.PRESETS["think"]
        self.assertEqual(p["reasoning_effort"], "medium")
        self.assertEqual(p["temperature"], 1.0)
        self.assertEqual(p["top_p"], 0.95)
        self.assertEqual(p["top_k"], 20)
        self.assertEqual(p["presence_penalty"], 0.0)
        self.assertEqual(p["repetition_penalty"], 1.0)

    def test_nothink_preset_params(self):
        p = rustingstrata_proxy.PRESETS["nothink"]
        # 1.8.5+ canonical form for "no reasoning" is "off" ("none" also works)
        self.assertEqual(p["reasoning_effort"], "off")
        self.assertEqual(p["temperature"], 0.7)
        self.assertEqual(p["top_p"], 0.80)
        self.assertEqual(p["top_k"], 20)
        self.assertEqual(p["presence_penalty"], 1.5)
        self.assertEqual(p["repetition_penalty"], 1.0)


# ===================================================================
# 2. UNIT TESTS — tool_is_windows / filter_windows_tools
# ===================================================================

class ToolIsWindowsTests(unittest.TestCase):
    """Direct tests of rustingstrata_proxy.tool_is_windows()."""

    def test_powershell_name(self):
        self.assertTrue(rustingstrata_proxy.tool_is_windows({"name": "powershell"}))

    def test_cmd_name(self):
        self.assertTrue(rustingstrata_proxy.tool_is_windows({"name": "cmd"}))

    def test_win32_in_description(self):
        self.assertTrue(rustingstrata_proxy.tool_is_windows(
            {"name": "run", "description": "Execute a win32 command"}))

    def test_windows_in_name(self):
        self.assertTrue(rustingstrata_proxy.tool_is_windows({"name": "windows-helper"}))

    def test_nested_function(self):
        tool = {"type": "function", "function": {"name": "powershell"}}
        self.assertTrue(rustingstrata_proxy.tool_is_windows(tool))

    def test_non_windows_bash(self):
        self.assertFalse(rustingstrata_proxy.tool_is_windows({"name": "bash"}))

    def test_non_windows_python(self):
        self.assertFalse(rustingstrata_proxy.tool_is_windows({"name": "python_exec"}))

    def test_word_boundary_command_not_matched(self):
        self.assertFalse(rustingstrata_proxy.tool_is_windows({"name": "command_runner"}))

    def test_word_boundary_cmdline_not_matched(self):
        self.assertFalse(rustingstrata_proxy.tool_is_windows({"name": "cmdline_tool"}))

    def test_non_dict_input(self):
        self.assertFalse(rustingstrata_proxy.tool_is_windows("powershell"))  # type: ignore
        self.assertFalse(rustingstrata_proxy.tool_is_windows(None))          # type: ignore


class FilterWindowsToolsTests(unittest.TestCase):
    """Direct tests of rustingstrata_proxy.filter_windows_tools()."""

    def test_mixed_tools_strips_windows(self):
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "bash"}},
            ]
        }
        removed = rustingstrata_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 1)
        self.assertEqual(len(payload["tools"]), 1)
        self.assertEqual(payload["tools"][0]["function"]["name"], "bash")

    def test_all_windows_drops_tools_and_tool_choice(self):
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "cmd"}},
            ],
            "tool_choice": {"type": "function", "function": {"name": "powershell"}},
        }
        removed = rustingstrata_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 2)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)

    def test_all_windows_keeps_non_matching_tool_choice(self):
        payload = {
            "tools": [{"type": "function", "function": {"name": "powershell"}}],
            "tool_choice": {"type": "function", "function": {"name": "bash"}},
        }
        removed = rustingstrata_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 1)
        self.assertNotIn("tools", payload)
        self.assertIn("tool_choice", payload)

    def test_list_tool_choice_all_windows_dropped(self):
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "cmd"}},
            ],
            "tool_choice": ["powershell", "cmd"],
        }
        removed = rustingstrata_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 2)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)

    def test_list_tool_choice_mixed_keeps_non_windows(self):
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "cmd"}},
            ],
            "tool_choice": ["powershell", "bash"],
        }
        removed = rustingstrata_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 2)
        self.assertNotIn("tools", payload)
        self.assertEqual(payload["tool_choice"], ["bash"])

    def test_no_tools_returns_zero(self):
        payload = {"messages": []}
        self.assertEqual(rustingstrata_proxy.filter_windows_tools(payload), 0)

    def test_empty_tools_list(self):
        payload = {"tools": []}
        self.assertEqual(rustingstrata_proxy.filter_windows_tools(payload), 0)

    def test_non_list_tools(self):
        payload = {"tools": "not-a-list"}  # type: ignore
        self.assertEqual(rustingstrata_proxy.filter_windows_tools(payload), 0)

    def test_no_windows_tools_unchanged(self):
        tools = [
            {"type": "function", "function": {"name": "bash"}},
            {"type": "function", "function": {"name": "python"}},
        ]
        payload = {"tools": tools}
        removed = rustingstrata_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 0)
        self.assertEqual(payload["tools"], tools)


# ===================================================================
# 3. INTEGRATION — model rewrite & preset injection
# ===================================================================

class ModelRewriteTests(ProxyIntegrationBase):
    """Verify the proxy rewrites model + injects full preset parameters."""

    def test_model_rewritten_to_target(self):
        self._start_proxy()
        body = json.dumps({"model": "some-other-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd = self.fake.last_request()
        fwd_payload = json.loads(fwd["body"])
        self.assertEqual(fwd_payload["model"], "test-model")

    def test_think_directive_injects_full_preset(self):
        self._start_proxy()
        body = json.dumps({"model": "qwen4-think", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload["model"], "test-model")
        # Full preset parameters injected
        self.assertEqual(fwd_payload.get("reasoning_effort"), "medium")
        self.assertEqual(fwd_payload.get("temperature"), 1.0)
        self.assertEqual(fwd_payload.get("top_p"), 0.95)
        self.assertEqual(fwd_payload.get("top_k"), 20)
        self.assertEqual(fwd_payload.get("presence_penalty"), 0.0)
        self.assertEqual(fwd_payload.get("repetition_penalty"), 1.0)

    def test_nothink_directive_injects_full_preset(self):
        self._start_proxy()
        body = json.dumps({"model": "qwen4-nothink", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload["model"], "test-model")
        self.assertEqual(fwd_payload.get("reasoning_effort"), "off")
        self.assertEqual(fwd_payload.get("temperature"), 0.7)
        self.assertEqual(fwd_payload.get("top_p"), 0.80)
        self.assertEqual(fwd_payload.get("top_k"), 20)
        self.assertEqual(fwd_payload.get("presence_penalty"), 1.5)
        self.assertEqual(fwd_payload.get("repetition_penalty"), 1.0)

    def test_default_preset_fallback(self):
        """When model ID has no directive, --default-preset is used."""
        self.extra_args = ["--default-preset", "think"]
        self._start_proxy()
        body = json.dumps({"model": "plain-model-id", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        # Default preset is "think" → reasoning_effort=medium
        self.assertEqual(fwd_payload.get("reasoning_effort"), "medium")
        self.assertEqual(fwd_payload.get("temperature"), 1.0)

    def test_default_preset_nothink_is_default(self):
        """Without --default-preset flag, the built-in default (nothink) applies."""
        self._start_proxy()
        body = json.dumps({"model": "plain-model", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        # Default preset is "nothink" → reasoning_effort=off
        self.assertEqual(fwd_payload.get("reasoning_effort"), "off")
        self.assertEqual(fwd_payload.get("temperature"), 0.7)

    def test_preset_overrides_client_values(self):
        """Preset parameters override any client-supplied values for the same keys."""
        self._start_proxy()
        # Client sends its own temperature/top_p — preset should win
        body = json.dumps({
            "model": "qwen4-think",
            "messages": [],
            "temperature": 0.1,
            "top_p": 0.5,
        }).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        # Preset values (think: temp=1.0, top_p=0.95) override client values
        self.assertEqual(fwd_payload.get("temperature"), 1.0)
        self.assertEqual(fwd_payload.get("top_p"), 0.95)

    def test_think_high_overrides_effort_only(self):
        """-think-high applies the think preset but with reasoning_effort=high."""
        self._start_proxy()
        body = json.dumps({"model": "qwen4-think-high", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload["model"], "test-model")
        # Effort comes from the ID directive...
        self.assertEqual(fwd_payload.get("reasoning_effort"), "high")
        # ...while the rest of the think preset still applies
        self.assertEqual(fwd_payload.get("temperature"), 1.0)
        self.assertEqual(fwd_payload.get("top_p"), 0.95)
        self.assertEqual(fwd_payload.get("top_k"), 20)
        self.assertEqual(fwd_payload.get("presence_penalty"), 0.0)
        self.assertEqual(fwd_payload.get("repetition_penalty"), 1.0)

    def test_think_low_overrides_effort_only(self):
        """-think-low applies the think preset but with reasoning_effort=low."""
        self._start_proxy()
        body = json.dumps({"model": "qwen4-think-low", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload.get("reasoning_effort"), "low")
        self.assertEqual(fwd_payload.get("temperature"), 1.0)
        self.assertEqual(fwd_payload.get("top_p"), 0.95)

    def test_think_xhigh_overrides_effort_only(self):
        """-think-xhigh applies the think preset but with reasoning_effort=xhigh."""
        self._start_proxy()
        body = json.dumps({"model": "qwen4-think-xhigh", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload.get("reasoning_effort"), "xhigh")
        self.assertEqual(fwd_payload.get("temperature"), 1.0)
        self.assertEqual(fwd_payload.get("top_p"), 0.95)

    def test_effort_passed_through_unmapped(self):
        """Effort values reach the backend verbatim (no proxy-side remapping).

        RustingStrata 1.8.5+ honors off/none/low/medium/high/xhigh/max itself;
        the proxy must not translate them (an earlier none->off / medium->low
        mapping silently downgraded think-medium to low).
        """
        self._start_proxy()
        for level in ("medium", "xhigh", "max", "off"):
            body = json.dumps({"model": f"qwen4-think-{level}", "messages": []}).encode()
            status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
            self.assertEqual(status, 200)
            fwd_payload = json.loads(self.fake.last_request()["body"])
            self.assertEqual(fwd_payload.get("reasoning_effort"), level)

    def test_effort_override_beats_default_preset(self):
        """Explicit effort in ID wins over --default-preset's reasoning_effort."""
        self.extra_args = ["--default-preset", "think"]
        self._start_proxy()
        body = json.dumps({"model": "qwen4-nothink-high", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        # nothink preset sampling params, but effort overridden to high
        self.assertEqual(fwd_payload.get("reasoning_effort"), "high")
        self.assertEqual(fwd_payload.get("temperature"), 0.7)
        self.assertEqual(fwd_payload.get("presence_penalty"), 1.5)

    def test_unknown_effort_falls_back_to_default_preset(self):
        """Unrecognised effort suffix -> no directive -> --default-preset."""
        self.extra_args = ["--default-preset", "think"]
        self._start_proxy()
        body = json.dumps({"model": "qwen4-think-ultra", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        # No directive matched → default preset "think" with its own effort
        self.assertEqual(fwd_payload.get("reasoning_effort"), "medium")
        self.assertEqual(fwd_payload.get("temperature"), 1.0)


# ===================================================================
# 4. INTEGRATION — Windows tool filtering (end-to-end)
# ===================================================================

class WindowsToolFilteringIntegrationTests(ProxyIntegrationBase):
    """Verify --filter-windows-tools strips Windows tools in the forwarded payload."""

    def test_filters_windows_tools_in_chat_completions(self):
        self.extra_args = ["--filter-windows-tools"]
        self._start_proxy()

        body = json.dumps({
            "model": "m",
            "messages": [],
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "bash"}},
            ],
        }).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        names = [t["function"]["name"] for t in fwd_payload.get("tools", [])]
        self.assertNotIn("powershell", names)
        self.assertIn("bash", names)

    def test_non_chat_path_untouched(self):
        """Windows filtering only applies to /v1/chat/completions."""
        self.extra_args = ["--filter-windows-tools"]
        self._start_proxy()

        body = json.dumps({
            "model": "m",
            "tools": [{"type": "function", "function": {"name": "powershell"}}],
        }).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/embeddings", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload["model"], "test-model")
        self.assertIn("tools", fwd_payload)


# ===================================================================
# 5. INTEGRATION — forced-streaming reassembly
# ===================================================================

class ForcedStreamingReassemblyTests(ProxyIntegrationBase):
    """Client sends stream=false; proxy forces stream=true upstream and
    reassembles SSE into a single chat.completion JSON body."""

    def _setup_sse_fake(self, content: str = "Hello world",
                        tool_calls: list | None = None,
                        finish_reason: str = "stop",
                        usage: dict | None = None):
        chunks = []
        c1 = {"choices": [{"delta": {"role": "assistant", "content": content[:len(content)//2]}}]}
        chunks.append(json.dumps(c1))
        if len(content) > 1:
            c2 = {"choices": [{"delta": {"content": content[len(content)//2:]}}]}
            chunks.append(json.dumps(c2))
        for i, tc in enumerate(tool_calls or []):
            tc_chunk = {"choices": [{"delta": {"tool_calls": [
                {"index": i, "id": f"call_{i}", "type": "function",
                 "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args", {}))}}
            ]}}]}
            chunks.append(json.dumps(tc_chunk))
        final = {"choices": [{"delta": {}, "finish_reason": finish_reason}]}
        if usage:
            final["usage"] = usage
        chunks.append(json.dumps(final))

        def handler(h, method, path, body, n):
            resp = sse_chunks(*chunks)
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Content-Length", str(len(resp)))
            h.end_headers()
            h.wfile.write(resp)

        self.fake.on_request = handler

    def test_stream_false_reassembled_to_json(self):
        self._setup_sse_fake(content="Hello world")
        self._start_proxy()

        body = json.dumps({
            "model": "m", "stream": False,
            "messages": [{"role": "user", "content": "hi"}],
        }).encode()
        status, headers, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertTrue(fwd_payload["stream"], "proxy must force stream=true upstream")

        result = json.loads(resp_body)
        self.assertEqual(result["object"], "chat.completion")
        self.assertEqual(result["model"], "test-model")
        self.assertEqual(result["choices"][0]["message"]["content"], "Hello world")
        self.assertEqual(result["choices"][0]["finish_reason"], "stop")
        self.assertIn("id", result)
        self.assertTrue(result["id"].startswith("chatcmpl-"))

    def test_reassembly_with_tool_calls(self):
        self._setup_sse_fake(
            content="",
            tool_calls=[
                {"name": "bash", "args": {"command": "ls"}},
                {"name": "read_file", "args": {"path": "/tmp/x"}},
            ],
        )
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        result = json.loads(resp_body)
        tcs = result["choices"][0]["message"].get("tool_calls", [])
        self.assertEqual(len(tcs), 2)
        self.assertEqual(tcs[0]["function"]["name"], "bash")
        self.assertEqual(json.loads(tcs[0]["function"]["arguments"]), {"command": "ls"})
        self.assertEqual(tcs[1]["function"]["name"], "read_file")

    def test_reassembly_with_usage(self):
        usage = {"prompt_tokens": 10, "completion_tokens": 20, "total_tokens": 30}
        self._setup_sse_fake(content="ok", usage=usage)
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        result = json.loads(resp_body)
        self.assertEqual(result.get("usage"), usage)


# ===================================================================
# 6. INTEGRATION — streaming passthrough
# ===================================================================

class StreamingPassthroughTests(ProxyIntegrationBase):
    """Client sends stream=true; proxy passes SSE through line-by-line."""

    def test_streaming_passthrough(self):
        chunks = [
            json.dumps({"choices": [{"delta": {"content": "Hel"}}]}),
            json.dumps({"choices": [{"delta": {"content": "lo!"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ]

        def handler(h, method, path, body, n):
            resp = sse_chunks(*chunks)
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            for line in resp.split(b"\n\n"):
                if line:
                    h.wfile.write(line + b"\n\n")
                    h.wfile.flush()

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        text = resp_body.decode("utf-8")
        self.assertIn("data:", text)
        self.assertIn("[DONE]", text)
        self.assertIn("Hel", text)
        self.assertIn("lo!", text)


# ===================================================================
# 6b. UNIT — reasoning part ID helpers (pure functions)
# ===================================================================

class ReasoningPartIdUnitTests(unittest.TestCase):
    """Verify _merge_reasoning_chunks and _inject_reasoning_part_id produce correct output."""

    def _make_chunk(self, reasoning=" hello"):
        return {
            "id": "chatcmpl-test", "object": "chat.completion.chunk", "created": 0,
            "model": "test-model", "system_fingerprint": "fp_test",
            "choices": [{"index": 0, "delta": {"content": "", "reasoning": reasoning}, "finish_reason": None}],
        }

    def test_merge_without_part_id_has_no_injection(self):
        chunk = self._make_chunk()
        out = rustingstrata_proxy._merge_reasoning_chunks(chunk, [" world"], part_id=None)
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        delta = parsed["choices"][0]["delta"]
        self.assertEqual(delta["reasoning"], " world")
        self.assertNotIn("reasoning_part_id", delta)
        self.assertNotIn("reasoning_part_id", parsed)

    def test_merge_with_part_id_injects_both_locations(self):
        chunk = self._make_chunk()
        pid = "abc123def456"
        out = rustingstrata_proxy._merge_reasoning_chunks(chunk, [" world"], part_id=pid)
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        delta = parsed["choices"][0]["delta"]
        self.assertEqual(delta["reasoning"], " world")
        self.assertEqual(delta.get("reasoning_part_id"), pid)
        self.assertEqual(parsed.get("reasoning_part_id"), pid)

    def test_merge_preserves_original_fields(self):
        chunk = self._make_chunk()
        out = rustingstrata_proxy._merge_reasoning_chunks(chunk, ["x"], part_id="p1")
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        self.assertEqual(parsed["id"], "chatcmpl-test")
        self.assertEqual(parsed["model"], "test-model")

    def test_inject_reasoning_part_id_adds_to_delta_and_top_level(self):
        chunk = self._make_chunk(reasoning=" token")
        pid = "feedbeef"
        out = rustingstrata_proxy._inject_reasoning_part_id(chunk, pid)
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        delta = parsed["choices"][0]["delta"]
        self.assertEqual(delta["reasoning"], " token")
        self.assertEqual(delta.get("reasoning_part_id"), pid)
        self.assertEqual(parsed.get("reasoning_part_id"), pid)

    def test_inject_does_not_mutate_input(self):
        chunk = self._make_chunk()
        _ = rustingstrata_proxy._inject_reasoning_part_id(chunk, "xyz")
        self.assertNotIn("reasoning_part_id", chunk["choices"][0]["delta"])

    # --- _chunk_is_reasoning_only classification -------------------------

    def _rsn_chunk(self, delta: dict, finish_reason=None):
        return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "system_fingerprint": "fp",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

    def test_classify_pure_reasoning_qualifies(self):
        self.assertTrue(rustingstrata_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "", "reasoning": "The"})))

    def test_classify_role_bundled_first_token_qualifies(self):
        self.assertTrue(rustingstrata_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"role": "assistant", "content": "", "reasoning": "I"})))

    def test_classify_real_content_disqualifies(self):
        self.assertFalse(rustingstrata_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "Hello", "reasoning": ""})))

    def test_classify_empty_reasoning_disqualifies(self):
        self.assertFalse(rustingstrata_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "", "reasoning": ""})))

    def test_classify_finish_reason_disqualifies(self):
        self.assertFalse(rustingstrata_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "", "reasoning": "done"}, finish_reason="stop")))


# ===================================================================
# 6c. INTEGRATION — reasoning part ID end-to-end (streaming)
# ===================================================================

class ReasoningPartIdIntegrationTests(ProxyIntegrationBase):
    """Verify that consecutive reasoning tokens in a streaming response all carry the SAME stable part ID."""

    def test_all_reasoning_chunks_share_one_part_id(self):
        rsn_tokens = ["The ", "user is ", "testing."]
        chunks = []
        for t in rsn_tokens:
            chunks.append(json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 0,
                                      "model": "m", "system_fingerprint": "fp",
                                      "choices": [{"index": 0, "delta": {"content": "", "reasoning": t}, "finish_reason": None}]}))
        chunks.append(json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {"content": "Hello!"}, "finish_reason": None}]}))
        chunks.append(json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))

        def handler(h, method, path, body, n):
            resp = sse_chunks(*chunks)
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            for line in resp.split(b"\n\n"):
                if line:
                    h.wfile.write(line + b"\n\n")
                    h.wfile.flush()

        self.fake.on_request = handler
        self._start_proxy()

        req_body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", req_body)
        self.assertEqual(status, 200)

        text = resp_body.decode("utf-8")
        events = []
        for line in text.split("\n"):
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload_str = line[5:].strip()
            if payload_str == "[DONE]":
                continue
            try:
                events.append(json.loads(payload_str))
            except ValueError:
                pass

        rsn_events = [e for e in events if isinstance(e.get("choices"), list) and e["choices"]
                      and isinstance(e["choices"][0].get("delta"), dict)
                      and e["choices"][0]["delta"].get("reasoning")]
        self.assertGreaterEqual(len(rsn_events), 1)

        pids = set()
        for ev in rsn_events:
            pid_delta = ev["choices"][0]["delta"].get("reasoning_part_id")
            pid_top = ev.get("reasoning_part_id")
            if pid_delta:
                pids.add(pid_delta)
            if pid_top:
                pids.add(pid_top)

        self.assertEqual(len(pids), 1, f"All reasoning events must share one stable part ID, but found: {pids}")

        merged_text = "".join(ev["choices"][0]["delta"]["reasoning"] for ev in rsn_events)
        self.assertIn("The ", merged_text)
        self.assertIn("user is ", merged_text)
        self.assertIn("testing.", merged_text)


# ===================================================================
# 7. INTEGRATION — keep-alive pings during upstream silence
# ===================================================================

class KeepAlivePingTests(ProxyIntegrationBase):
    """When RustingStrata is silent (thinking), proxy emits ': keep-alive' SSE comments."""

    def test_keepalive_ping_during_silence(self):
        self.extra_env = {"PROXY_KEEPALIVE_INTERVAL": "1"}

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            time.sleep(6.5)
            chunk = json.dumps({"choices": [{"delta": {"content": "done"}, "finish_reason": "stop"}]})
            h.wfile.write(f"data: {chunk}\n\n".encode())
            h.wfile.write(b"data: [DONE]\n\n")
            h.wfile.flush()

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=30)
        self.assertEqual(status, 200)

        text = resp_body.decode("utf-8")
        self.assertIn(": keep-alive", text, f"expected keep-alive ping in: {text!r}")
        self.assertIn("done", text)


# ===================================================================
# 8. INTEGRATION — client disconnect mid-stream aborts upstream
# ===================================================================

class ClientDisconnectMidStreamTests(ProxyIntegrationBase):
    """When the client closes mid-stream, proxy aborts the upstream connection."""

    def test_client_disconnect_aborts_upstream(self):
        disconnected = threading.Event()

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            for i in range(5):
                try:
                    chunk = json.dumps({"choices": [{"delta": {"content": f"tok{i}"}}]})
                    h.wfile.write(f"data: {chunk}\n\n".encode())
                    h.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected.set()
                    return
                time.sleep(0.5)
            try:
                h.wfile.write(b"data: [DONE]\n\n")
                h.wfile.flush()
            except Exception:
                disconnected.set()

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        request = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.proxy_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n"
        ).encode() + body

        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=15)
        try:
            sock.sendall(request)
            buf = b""
            while b"data:" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            self.assertIn(b"data:", buf)
        finally:
            sock.close()

        time.sleep(1.5)
        log = self.read_proxy_log()
        # The disconnect can be caught at whichever streaming write happens to
        # be in flight when the socket closes (blank-line passthrough, a data
        # chunk, or a keep-alive ping), so accept any of the abort markers the
        # proxy emits on those paths.
        self.assertTrue(
            "client disconnected mid-stream" in log
            or "client gone during keep-alive" in log
            or "client gone on blank-line passthrough" in log
            or "aborting upstream to free the" in log,
            f"expected disconnect-abort marker in log:\n{log}"
        )


# ===================================================================
# 9. INTEGRATION — patient retry on 503/429 (header phase)
# ===================================================================

class PatientRetryTests(ProxyIntegrationBase):
    """RustingStrata returns 503 (slot busy); proxy retries patiently until success."""

    def test_flaky_503_then_success(self):
        self.extra_env = {
            "PROXY_BUSY_RETRY_BUDGET": "10",
            "PROXY_BUSY_RETRY_INTERVAL": "1",
        }

        def handler(h, method, path, body, n):
            if n <= 2:
                resp = b'{"error":"slot busy"}'
                h.send_response(503)
                h.send_header("Content-Type", "application/json")
                h.send_header("Content-Length", str(len(resp)))
                h.end_headers()
                h.wfile.write(resp)
            else:
                chunk = json.dumps({"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]})
                resp = sse_chunks(chunk)
                h.send_response(200)
                h.send_header("Content-Type", "text/event-stream")
                h.send_header("Content-Length", str(len(resp)))
                h.end_headers()
                h.wfile.write(resp)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        t0 = time.monotonic()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=30)
        elapsed = time.monotonic() - t0

        self.assertEqual(status, 200)
        self.assertIn("ok", resp_body.decode())
        self.assertGreaterEqual(elapsed, 0.8)
        log = self.read_proxy_log()
        self.assertIn("busy; patient retry", log)
        self.assertIn("patient retry succeeded", log)

    def test_client_leaves_during_patient_retry(self):
        self.extra_env = {
            "PROXY_BUSY_RETRY_BUDGET": "30",
            "PROXY_BUSY_RETRY_INTERVAL": "1",
        }

        def handler(h, method, path, body, n):
            resp = b'{"error":"busy"}'
            h.send_response(503)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(resp)))
            h.end_headers()
            h.wfile.write(resp)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        request = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.proxy_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n"
        ).encode() + body

        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=15)
        try:
            sock.sendall(request)
            time.sleep(2.0)
        finally:
            sock.close()

        time.sleep(2.0)
        log = self.read_proxy_log()
        self.assertIn("client left during patient retry", log)


# ===================================================================
# 10. INTEGRATION — MAX_QUEUE_WAIT deadline
# ===================================================================

class QueueWaitDeadlineTests(ProxyIntegrationBase):
    """Fake RustingStrata accepts the connection but never sends headers within budget."""

    def test_queue_wait_deadline_returns_503(self):
        self.extra_env = {"PROXY_MAX_QUEUE_WAIT": "2"}

        def handler(h, method, path, body, n):
            time.sleep(10)
            try:
                h.send_response(200)
                h.end_headers()
            except Exception:
                pass

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        t0 = time.monotonic()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=30)
        elapsed = time.monotonic() - t0

        self.assertEqual(status, 503)
        result = json.loads(resp_body)
        msg = result.get("error", {}).get("message", "")
        self.assertIn("upstream did not respond within", msg)
        self.assertLess(elapsed, 8.0)
        log = self.read_proxy_log()
        self.assertIn("upstream did not respond within", log)

    def test_client_gone_during_queue_wait(self):
        self.extra_env = {"PROXY_MAX_QUEUE_WAIT": "30"}

        def handler(h, method, path, body, n):
            time.sleep(15)
            try:
                h.send_response(200)
                h.end_headers()
            except Exception:
                pass

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        request = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.proxy_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n"
        ).encode() + body

        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=15)
        try:
            sock.sendall(request)
            time.sleep(1.0)
        finally:
            sock.close()

        time.sleep(2.0)
        log = self.read_proxy_log()
        self.assertIn("client disconnected during queue wait", log)


# ===================================================================
# 11. INTEGRATION — kill-and-respawn (worker dies before any data)
# ===================================================================

class KillAndRespawnTests(ProxyIntegrationBase):
    """First attempt: RustingStrata RSTs after headers (reader worker dies).
    Proxy must re-issue and succeed on the second attempt."""

    def test_respawn_after_worker_death(self):
        self.extra_env = {"PROXY_UPSTREAM_RETRIES": "2"}

        def handler(h, method, path, body, n):
            if n == 1:
                h.send_response(200)
                h.send_header("Content-Type", "text/event-stream")
                h.end_headers()
                self.fake.rst_close(h)
            else:
                chunk = json.dumps({"choices": [{"delta": {"content": "recovered"}, "finish_reason": "stop"}]})
                resp = sse_chunks(chunk)
                h.send_response(200)
                h.send_header("Content-Type", "text/event-stream")
                h.send_header("Content-Length", str(len(resp)))
                h.end_headers()
                h.wfile.write(resp)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=30)
        self.assertEqual(status, 200)

        result = json.loads(resp_body)
        self.assertEqual(result["choices"][0]["message"]["content"], "recovered")

        log = self.read_proxy_log()
        self.assertIn("worker died before any data", log)
        self.assertIn("respawning", log)


# ===================================================================
# 12. INTEGRATION — auto-recovery fail-streak + /_health
# ===================================================================

class AutoRecoveryTests(ProxyIntegrationBase):
    """Consecutive upstream failures trigger abort-all; success resets streak."""

    def test_fail_streak_triggers_recovery(self):
        self.extra_env = {
            "PROXY_UPSTREAM_RETRIES": "1",
            "PROXY_BUSY_RETRY_BUDGET": "0",
            "PROXY_RECOVERY_FAILS": "2",
        }

        def handler(h, method, path, body, n):
            resp = b'{"error":"busy"}'
            h.send_response(503)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(resp)))
            h.end_headers()
            h.wfile.write(resp)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        for _ in range(3):
            status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=10)
            self.assertEqual(status, 502)

        log = self.read_proxy_log()
        self.assertIn("consecutive upstream failures", log)
        self.assertIn("aborting in-flight upstreams", log)

    def test_health_endpoint_shape(self):
        self._start_proxy()
        status, _, resp_body = http_get(f"{self.proxy_url}/_health")
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertEqual(result["status"], "ok")
        self.assertIn("active_upstreams", result)
        self.assertIn("fail_streak", result)
        self.assertIn("recovery_threshold", result)
        self.assertIsInstance(result["uptime_s"], int)
        self.assertGreaterEqual(result["uptime_s"], 0)
        self.assertIsInstance(result["active_upstreams"], int)
        self.assertIsInstance(result["fail_streak"], int)

    def test_health_works_even_when_upstream_failing(self):
        self.extra_env = {"PROXY_UPSTREAM_RETRIES": "1", "PROXY_BUSY_RETRY_BUDGET": "0"}

        def handler(h, method, path, body, n):
            resp = b'{"error":"busy"}'
            h.send_response(503)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(resp)))
            h.end_headers()
            h.wfile.write(resp)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=10)

        status, _, resp_body = http_get(f"{self.proxy_url}/_health")
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertEqual(result["status"], "ok")


# ===================================================================
# 13. INTEGRATION — /_abort control endpoint
# ===================================================================

class AbortEndpointTests(ProxyIntegrationBase):
    """POST /_abort closes all in-flight upstream connections."""

    def test_abort_returns_count(self):
        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            for i in range(20):
                try:
                    chunk = json.dumps({"choices": [{"delta": {"content": f"t{i}"}}]})
                    h.wfile.write(f"data: {chunk}\n\n".encode())
                    h.wfile.flush()
                except Exception:
                    return
                time.sleep(0.3)

        self.fake.on_request = handler
        self._start_proxy()

        result_holder = {}

        def make_request():
            body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
            try:
                s, _, b = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=30)
                result_holder["status"] = s
            except Exception as e:
                result_holder["error"] = str(e)

        t = threading.Thread(target=make_request, daemon=True)
        t.start()
        time.sleep(1.0)

        status, _, resp_body = http_post(f"{self.proxy_url}/_abort", b"{}", timeout=5)
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertGreaterEqual(result.get("aborted", 0), 1)

        t.join(timeout=5)


# ===================================================================
# 13b. INTEGRATION — /_shutdown control endpoint (clean shutdown)
# ===================================================================

import base64 as _b64
import signal as _signal


def _basic(user: str, pw: str) -> str:
    return "Basic " + _b64.b64encode(f"{user}:{pw}".encode()).decode("ascii")


def _wait_port_closed(port: int, timeout: float = 15.0) -> bool:
    """True once nothing listens on port anymore (connect refused)."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return True
        time.sleep(0.25)
    return False


class ListenerPidTests(unittest.TestCase):
    """Unit tests for the /proc/net/tcp-based listener discovery."""

    def test_finds_listener_pid_on_port(self):
        # Bind a socket in-process and verify the discovery finds our PID.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            pids = rustingstrata_proxy._listener_pids_on_port(port)
        self.assertIn(os.getpid(), pids)

    def test_no_listener_returns_empty(self):
        port = get_free_port()
        pids = rustingstrata_proxy._listener_pids_on_port(port)
        self.assertEqual(pids, set())


class ShutdownUnitTests(unittest.TestCase):
    """_shutdown_setup must abort in-flight upstreams and call the hook."""

    def setUp(self):
        self._saved_hook = rustingstrata_proxy.RewriteProxyHandler.shutdown_server
        self._saved_url = rustingstrata_proxy.RewriteProxyHandler.backend_url

    def tearDown(self):
        rustingstrata_proxy.RewriteProxyHandler.shutdown_server = self._saved_hook
        rustingstrata_proxy.RewriteProxyHandler.backend_url = self._saved_url

    def test_shutdown_setup_calls_hook_and_aborts(self):
        called = threading.Event()

        def hook():
            called.set()

        rustingstrata_proxy.RewriteProxyHandler.shutdown_server = hook
        # Point at a dead port so _kill_backend finds no listener and
        # _backend_up fails fast; the wait loop times out quickly.
        rustingstrata_proxy.RewriteProxyHandler.backend_url = (
            f"http://127.0.0.1:{get_free_port()}")
        saved_timeout = rustingstrata_proxy.BACKEND_SHUTDOWN_TIMEOUT
        rustingstrata_proxy.BACKEND_SHUTDOWN_TIMEOUT = 0.3
        try:
            rustingstrata_proxy._shutdown_setup("unit test")
            self.assertTrue(called.wait(timeout=5),
                            "shutdown_server hook was never called")
        finally:
            rustingstrata_proxy.BACKEND_SHUTDOWN_TIMEOUT = saved_timeout


def _spawn_backend_subprocess(port: int) -> subprocess.Popen:
    """A tiny real backend process bound to `port` that exits on SIGTERM.

    Used by the shutdown tests so the proxy's SIGTERM + exit-wait sequence
    is exercised end-to-end (a real OS process, not a thread). NOTE: the
    shutdown tests must NOT use the in-process fake backend from setUp —
    the proxy kills the process that listens on the backend port, which
    would be the test runner itself.
    """
    code = (
        "import http.server,signal,sys\n"
        "signal.signal(signal.SIGTERM, lambda *a: sys.exit(0))\n"
        f"http.server.HTTPServer(('127.0.0.1',{port}),"
        "http.server.SimpleHTTPRequestHandler).serve_forever()\n"
    )
    return subprocess.Popen([sys.executable, "-c", code],
                            stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL)


class ShutdownEndpointTests(ProxyIntegrationBase):
    """POST /_shutdown cleanly stops the proxy and SIGTERMs the backend."""

    def _start_proxy_with_real_backend(self, extra_env=None, extra_args=None):
        """Stop the in-process fake, free its port, spawn a real backend
        subprocess on it, and point the proxy at that."""
        backend_port = self.fake.port
        self.fake.stop()
        self.backend = _spawn_backend_subprocess(backend_port)
        self.addCleanup(lambda: self.backend.poll() is None and self.backend.kill())
        # Wait for the subprocess to actually bind the port.
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.settimeout(0.5)
                if s.connect_ex(("127.0.0.1", backend_port)) == 0:
                    break
            time.sleep(0.2)
        self.extra_env = {"PROXY_SHUTDOWN_TIMEOUT": "3"}
        if extra_env:
            self.extra_env.update(extra_env)
        if extra_args:
            self.extra_args = extra_args
        return self._start_proxy()

    def test_shutdown_stops_proxy_and_signals_backend(self):
        self._start_proxy_with_real_backend()
        backend = self.backend

        status, _, resp_body = http_post(f"{self.proxy_url}/_shutdown", b"{}", timeout=10)
        self.assertEqual(status, 200)
        self.assertTrue(json.loads(resp_body).get("ok"))

        # Backend must be SIGTERMed and exit promptly.
        deadline = time.monotonic() + 15
        while backend.poll() is None and time.monotonic() < deadline:
            time.sleep(0.2)
        self.assertIsNotNone(backend.poll(), "backend process survived /_shutdown")

        # Proxy must exit on its own (no external terminate needed).
        try:
            self._proxy.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self._proxy.proc.kill()
            self.fail("proxy did not exit after /_shutdown")

        log = self._proxy.read_log()
        self.assertIn("clean shutdown requested", log)
        self.assertIn("SIGTERM sent to backend pid", log)
        self.assertIn("backend has exited", log)

    def test_proxy_port_released_after_shutdown(self):
        self._start_proxy_with_real_backend()
        port = self.proxy_port

        http_post(f"{self.proxy_url}/_shutdown", b"{}", timeout=10)
        self._proxy.proc.wait(timeout=20)
        self.assertTrue(_wait_port_closed(port, timeout=10),
                        "proxy port still accepting connections after shutdown")

    def test_shutdown_requires_post(self):
        """GET /_shutdown falls through to backend passthrough (no shutdown);
        POST is the only trigger. The proxy must stay up after a GET."""
        self._start_proxy_with_real_backend()
        http_get(f"{self.proxy_url}/_shutdown")
        alive, _, _ = http_get(f"{self.proxy_url}/_health")
        self.assertEqual(alive, 200)
        self.assertIsNone(self._proxy.proc.poll(),
                          "proxy must not exit on GET /_shutdown")

    def test_shutdown_requires_basic_auth(self):
        self._start_proxy_with_real_backend(
            extra_args=["--password", "s3cr3t"])
        status_noauth, _, _ = http_post(f"{self.proxy_url}/_shutdown")
        self.assertEqual(status_noauth, 401)

        status_bad, _, _ = http_post(
            f"{self.proxy_url}/_shutdown",
            headers={"Authorization": _basic("proxy", "wrong")})
        self.assertEqual(status_bad, 401)

        status_ok, _, body = http_post(
            f"{self.proxy_url}/_shutdown",
            headers={"Authorization": _basic("proxy", "s3cr3t")})
        self.assertEqual(status_ok, 200)
        self.assertTrue(json.loads(body).get("ok"))
        self._proxy.proc.wait(timeout=20)

    def test_status_page_contains_shutdown_button(self):
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_status")
        self.assertEqual(status, 200)
        self.assertIn(b"shutdownBtn", body)
        self.assertIn(b"/_shutdown", body)


# ===================================================================
# 14. INTEGRATION — error handling edge cases
# ===================================================================

class ErrorHandlingTests(ProxyIntegrationBase):

    def test_chunked_transfer_encoding_rejected(self):
        self._start_proxy()
        request = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.proxy_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"\r\n"
        ).encode()
        status, body = raw_http_request("127.0.0.1", self.proxy_port, request)
        self.assertEqual(status, 411)
        self.assertIn(b"chunked", body.lower())

    def test_invalid_content_length_rejected(self):
        self._start_proxy()
        request = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.proxy_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: not-a-number\r\n"
            f"\r\n"
        ).encode()
        status, body = raw_http_request("127.0.0.1", self.proxy_port, request)
        self.assertEqual(status, 400)
        self.assertIn(b"Content-Length", body)

    def test_permanent_4xx_forwarded_with_real_status(self):
        def handler(h, method, path, body, n):
            resp = b'{"error":"model not found"}'
            h.send_response(400)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(resp)))
            h.end_headers()
            h.wfile.write(resp)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 400)
        result = json.loads(resp_body)
        self.assertIn("model not found", result.get("error", ""))

    def test_non_json_body_forwarded_untouched(self):
        raw_body = b"\x00\x01\x02 binary-data-not-json\n"

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "application/octet-stream")
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body)

        self.fake.on_request = handler
        self._start_proxy()

        status, _, resp_body = http_post(
            f"{self.proxy_url}/v1/embeddings", raw_body,
            headers={"Content-Type": "application/octet-stream"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(resp_body, raw_body)

    def test_get_passthrough(self):
        """GET requests (e.g., /v1/models) pass through to RustingStrata."""
        models_response = b'{"data":[{"id":"qwen4-35b-a3b"}]}'

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(models_response)))
            h.end_headers()
            h.wfile.write(models_response)

        self.fake.on_request = handler
        self._start_proxy()

        status, _, resp_body = http_get(f"{self.proxy_url}/v1/models")
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertIn("data", result)


# ===================================================================
# 15. INTEGRATION — log timestamp format
# ===================================================================

class LogTimestampTests(ProxyIntegrationBase):
    """Verify all proxy log lines carry a YYYY-MM-DD HH:MM:SS prefix."""

    def test_log_lines_are_timestamped(self):
        self._start_proxy()
        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        http_post(f"{self.proxy_url}/v1/chat/completions", body)

        log = self.read_proxy_log()
        proxy_lines = [l for l in log.splitlines() if "[proxy]" in l]
        self.assertTrue(proxy_lines, "expected at least one [proxy] log line")
        import re
        ts_pattern = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] \[proxy\]")
        for line in proxy_lines:
            self.assertRegex(line, ts_pattern, f"log line missing timestamp prefix: {line!r}")


# ===================================================================
# 16. INTEGRATION — BrokenPipeError suppression on client disconnect
# ===================================================================

class BrokenPipeSuppressionTests(ProxyIntegrationBase):
    """When the client disconnects mid-stream, the proxy must NOT dump a
    BrokenPipeError traceback into the log."""

    def test_no_brokenpipe_traceback_on_disconnect(self):
        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            for i in range(10):
                try:
                    chunk = json.dumps({"choices": [{"delta": {"content": f"tok{i}"}}]})
                    h.wfile.write(f"data: {chunk}\n\n".encode())
                    h.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                time.sleep(0.4)

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        request = (
            f"POST /v1/chat/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1:{self.proxy_port}\r\n"
            f"Content-Type: application/json\r\n"
            f"Content-Length: {len(body)}\r\n"
            f"\r\n"
        ).encode() + body

        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=15)
        try:
            sock.sendall(request)
            buf = b""
            while b"data:" not in buf:
                data = sock.recv(4096)
                if not data:
                    break
                buf += data
        finally:
            sock.close()

        time.sleep(2.0)
        log = self.read_proxy_log()

        self.assertTrue(
            "client disconnected mid-stream" in log
            or "client gone" in log
            or "aborting upstream" in log,
            f"expected a clean disconnect log message:\n{log}"
        )
        self.assertNotIn("BrokenPipeError", log,
                         f"BrokenPipeError traceback leaked into log:\n{log}")
        self.assertNotIn("Traceback (most recent call last)", log,
                         f"unhandled exception traceback in log:\n{log}")


# ===================================================================
# 17. INTEGRATION — TLS bytes detection on plain-HTTP port
# ===================================================================

class TlsDetectionTests(ProxyIntegrationBase):
    """When a client sends TLS/HTTPS bytes to our plain-HTTP proxy, the proxy
    must detect it, return a clean 426 response, and NOT log binary garbage."""

    def test_tls_handshake_gets_426(self):
        self._start_proxy()

        tls_bytes = b"\x16\x03\x01\x00\x05\x01\x00\x00\x02\x01\x00"

        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=5)
        try:
            sock.sendall(tls_bytes)
            chunks = []
            sock.settimeout(5)
            while True:
                try:
                    data = sock.recv(65536)
                    if not data:
                        break
                    chunks.append(data)
                except socket.timeout:
                    break
            raw = b"".join(chunks)
        finally:
            sock.close()

        # Should get a 426 or at least not crash
        self.assertIn(b"426", raw[:100] if raw else b"")


# ===================================================================
# 18. INTEGRATION — authentication (--password)
# ===================================================================

class AuthTests(ProxyIntegrationBase):
    """Verify --password enables API key + Basic auth."""

    def test_no_auth_by_default(self):
        """Without --password, requests go through without any key."""
        self._start_proxy()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

    def test_auth_rejects_missing_key(self):
        """With --password set, missing API key → 401."""
        self.extra_args = ["--password", "s3cr3t"]
        self._start_proxy()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 401)

    def test_auth_accepts_bearer_key(self):
        """With --password set, correct Bearer key → 200."""
        self.extra_args = ["--password", "s3cr3t"]
        self._start_proxy()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, _ = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"Authorization": "Bearer s3cr3t"},
        )
        self.assertEqual(status, 200)

    def test_auth_accepts_x_api_key(self):
        """With --password set, correct x-api-key → 200."""
        self.extra_args = ["--password", "s3cr3t"]
        self._start_proxy()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, _ = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"x-api-key": "s3cr3t"},
        )
        self.assertEqual(status, 200)

    def test_auth_rejects_wrong_key(self):
        """With --password set, wrong key → 401."""
        self.extra_args = ["--password", "s3cr3t"]
        self._start_proxy()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, _ = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"Authorization": "Bearer wrong-key"},
        )
        self.assertEqual(status, 401)

    def test_health_open_regardless_of_auth(self):
        """/_health must work even when auth is enabled."""
        self.extra_args = ["--password", "s3cr3t"]
        self._start_proxy()
        status, _, resp_body = http_get(f"{self.proxy_url}/_health")
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertEqual(result["status"], "ok")


# ===================================================================
# 12. INTEGRATION — CORS preflight + SSE connection handling
#
#     Mobile WebView clients (e.g. Chatbox on Android) send a CORS
#     preflight (OPTIONS) before POST /v1/chat/completions, and some
#     choke on a keep-alive SSE connection with no Content-Length
#     framing. The proxy must (a) answer OPTIONS locally with proper
#     CORS headers and (b) close the connection after an SSE stream.
# ===================================================================

def http_options(url: str, headers: dict | None = None,
                 timeout: float = 10) -> tuple[int, dict, bytes]:
    """OPTIONS and return (status, headers_dict, body_bytes)."""
    req = urllib.request.Request(url, headers=headers or {}, method="OPTIONS")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


class CorsPreflightTests(ProxyIntegrationBase):
    """OPTIONS preflight must be answered locally, never forwarded or gated."""

    def test_options_preflight_returns_204_with_cors_headers(self):
        self._start_proxy()
        status, hdrs, body = http_options(
            f"{self.proxy_url}/v1/chat/completions",
            headers={
                "Origin": "capacitor://localhost",
                "Access-Control-Request-Method": "POST",
                "Access-Control-Request-Headers": "authorization,content-type",
            },
        )
        self.assertEqual(status, 204)
        # Origin echoed back (wildcard rejected when credentials are sent).
        self.assertEqual(hdrs.get("Access-Control-Allow-Origin"),
                         "capacitor://localhost")
        methods = hdrs.get("Access-Control-Allow-Methods", "")
        self.assertIn("POST", methods)
        self.assertIn("OPTIONS", methods)
        allow_headers = hdrs.get("Access-Control-Allow-Headers", "").lower()
        self.assertIn("authorization", allow_headers)
        self.assertIn("content-type", allow_headers)
        # Body must be empty for 204.
        self.assertEqual(body, b"")

    def test_options_not_forwarded_to_backend_and_not_auth_gated(self):
        """Preflight never carries credentials, so it must not 401 even with auth on."""
        self.extra_args = ["--password", "s3cr3t"]
        self._start_proxy()
        status, _, _ = http_options(
            f"{self.proxy_url}/v1/chat/completions",
            headers={"Origin": "http://example.com"},
        )
        self.assertEqual(status, 204)
        # The fake backend must NOT have seen an OPTIONS request.
        self.fake.on_request = None
        methods_seen = {r["method"] for r in self.fake.requests}
        self.assertNotIn("OPTIONS", methods_seen)

    def test_options_without_origin_still_204(self):
        self._start_proxy()
        status, hdrs, _ = http_options(f"{self.proxy_url}/v1/chat/completions")
        self.assertEqual(status, 204)
        # Without Origin header, fall back to the wildcard default.
        self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "*")

    def test_json_responses_carry_cors_headers(self):
        """Regular (non-stream) responses must also carry CORS headers."""
        self._start_proxy()
        status, hdrs, _ = http_get(f"{self.proxy_url}/_health", )
        self.assertEqual(status, 200)
        # No Origin sent → wildcard default expected.
        self.assertEqual(hdrs.get("Access-Control-Allow-Origin"), "*")

    def test_json_response_echoes_origin_when_sent(self):
        self._start_proxy()
        req = urllib.request.Request(
            f"{self.proxy_url}/_health",
            headers={"Origin": "http://192.168.10.19"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            self.assertEqual(r.status, 200)
            self.assertEqual(r.headers.get("Access-Control-Allow-Origin"),
                             "http://192.168.10.19")
            self.assertEqual(r.headers.get("Vary"), "Origin")


class SseConnectionHandlingTests(ProxyIntegrationBase):
    """SSE streams must be sent with Connection: close, not keep-alive."""

    def test_sse_response_has_connection_close(self):
        chunks = [
            json.dumps({"choices": [{"delta": {"content": "a"}}]}),
            json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]}),
        ]

        def handler(h, method, path, body, n):
            resp = sse_chunks(*chunks)
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            h.wfile.write(resp)
            h.wfile.flush()

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, hdrs, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)
        # The fix: SSE responses must declare Connection: close so WebView
        # clients don't hang up on an unframed keep-alive connection.
        self.assertEqual(hdrs.get("Connection", "").lower(), "close")
        self.assertIn("text/event-stream", hdrs.get("Content-Type", ""))
        # Stream content still delivered intact.
        text = resp_body.decode("utf-8")
        self.assertIn("[DONE]", text)
        self.assertIn("a", text)

    def test_sse_response_carries_cors_headers(self):
        def handler(h, method, path, body, n):
            resp = sse_chunks(json.dumps({"choices": [{"delta": {"content": "x"}}]}))
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            h.wfile.write(resp)
            h.wfile.flush()

        self.fake.on_request = handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, hdrs, _ = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"Origin": "capacitor://localhost"},
        )
        self.assertEqual(status, 200)
        self.assertEqual(hdrs.get("Access-Control-Allow-Origin"),
                         "capacitor://localhost")
        self.assertEqual(hdrs.get("Cache-Control"), "no-cache")

    def test_non_sse_response_keeps_keepalive(self):
        """Non-streaming JSON responses must NOT get Connection: close."""
        self._start_proxy()
        # Default fake backend returns application/json for non-chat paths.
        status, hdrs, _ = http_get(f"{self.proxy_url}/v1/models")
        self.assertEqual(status, 200)
        conn = hdrs.get("Connection", "").lower()
        self.assertNotEqual(conn, "close")


# ===================================================================
# Main
# ===================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
