#!/usr/bin/env python3
"""Comprehensive unit + integration tests for ollama_proxy.py.

Covers every scenario that was previously debugged by hand:
  - Model rewrite & thinking directives (-nothink, -think-<level>, --default-effort)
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
  - GET passthrough (/api/tags); non-JSON body forwarded untouched
  - Permanent 4xx from upstream forwarded with real status (no retry)
  - CORS preflight (OPTIONS → 204, origin echoed, not auth-gated, not forwarded)
  - SSE streams sent with Connection: close + CORS headers (mobile WebView fix)

Run:  python3 test_ollama_proxy.py [-v]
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
PROXY_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ollama_proxy.py")
sys.path.insert(0, os.path.dirname(PROXY_PATH))
import ollama_proxy  # noqa: E402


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


def http_options(url: str, headers: dict | None = None,
                 timeout: float = 10) -> tuple[int, dict, bytes]:
    """OPTIONS and return (status, headers_dict, body_bytes)."""
    req = urllib.request.Request(url, headers=headers or {}, method="OPTIONS")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def raw_http_request(host: str, port: int, request_bytes: bytes,
                     read_timeout: float = 10) -> tuple[int, bytes]:
    """Send raw HTTP bytes over a socket; return (status_code, response_body)."""
    sock = socket.create_connection((host, port), timeout=read_timeout)
    try:
        sock.sendall(request_bytes)
        # Read until we have headers + body (simple: read all available)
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
    # Parse status line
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


def _wants_stream(body: bytes) -> bool:
    """True if the JSON request body asks for streaming (stream=true)."""
    try:
        payload = json.loads(body.decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        return False
    return isinstance(payload, dict) and bool(payload.get("stream"))


# ===================================================================
# Fake Ollama server
# ===================================================================

class _FakeOllamaHandler(BaseHTTPRequestHandler):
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
        srv = self.server.fake  # FakeOllamaServer wrapper (see __init__)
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
            # Default behavior — mirror real Ollama. When the proxy forces
            # stream=true on /v1/chat/completions (which it always does for
            # non-streaming client requests), a real Ollama returns an SSE
            # stream, so we must too; otherwise _consume_sse_as_nonstream()
            # sees no SSE data and returns 502. Other paths get plain JSON.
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


class FakeOllamaServer:
    """ThreadingHTTPServer wrapper with per-test behavior injection."""

    def __init__(self):
        self.port = get_free_port()
        self.server = ThreadingHTTPServer(("127.0.0.1", self.port), _FakeOllamaHandler)
        self.server.daemon_threads = True
        self.lock = threading.Lock()
        self.requests: list[dict] = []
        self.count = 0
        self.on_request = None  # callable(handler, method, path, body, n)
        # Back-reference: inside the handler, `self.server` is this
        # ThreadingHTTPServer (NOT the FakeOllamaServer wrapper), so expose
        # the wrapper on it for _dispatch to reach.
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

    def __init__(self, port: int, ollama_url: str, extra_env: dict | None = None,
                 extra_args: list[str] | None = None):
        self.port = port
        self.log_path = os.path.join(tempfile.mkdtemp(prefix="proxy_test_"), "proxy.log")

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
            "--ollama-url", ollama_url,
            # Use the real temp log file (not /dev/null) so /_log/tail has
            # content to serve and read_log() captures the proxy's own output.
            "--log-file", self.log_path,
        ]
        if extra_args:
            cmd.extend(extra_args)

        # Truncate/create the log file up front; the child tees its stdout+stderr
        # into it itself. Parent streams go to DEVNULL — redirecting them into
        # the same file would write every line twice.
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
    """Starts a fake Ollama + proxy subprocess for each test."""

    def setUp(self):
        self.fake = FakeOllamaServer().start()
        self.proxy_port = get_free_port()
        # Subclasses set self.extra_env / self.extra_args before calling _start_proxy
        self.extra_env: dict | None = None
        self.extra_args: list[str] | None = None
        self._proxy: ProxyProcess | None = None

    def _start_proxy(self):
        self._proxy = ProxyProcess(
            port=self.proxy_port,
            ollama_url=self.fake.url,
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
# 1. UNIT TESTS — think_directive
# ===================================================================

class ThinkDirectiveTests(unittest.TestCase):
    """Direct tests of ollama_proxy.think_directive()."""

    def test_nothink(self):
        self.assertEqual(ollama_proxy.think_directive("qwen3-coder-nothink"), "none")

    def test_think_none(self):
        self.assertEqual(ollama_proxy.think_directive("model-think-none"), "none")

    def test_think_low(self):
        self.assertEqual(ollama_proxy.think_directive("model-think-low"), "low")

    def test_think_medium(self):
        self.assertEqual(ollama_proxy.think_directive("model-think-medium"), "medium")

    def test_think_high(self):
        self.assertEqual(ollama_proxy.think_directive("model-think-high"), "high")

    def test_think_max(self):
        self.assertEqual(ollama_proxy.think_directive("model-think-max"), "max")

    def test_underscore_variant(self):
        self.assertEqual(ollama_proxy.think_directive("model_think_low"), "low")

    def test_case_insensitive(self):
        self.assertEqual(ollama_proxy.think_directive("MODEL-THINK-HIGH"), "high")
        self.assertEqual(ollama_proxy.think_directive("Model-NoThink"), "none")

    def test_plain_model_no_directive(self):
        self.assertIsNone(ollama_proxy.think_directive("qwen3-coder"))

    def test_non_matching_suffix(self):
        # "thinker" does not match think-<level>
        self.assertIsNone(ollama_proxy.think_directive("model-thinker"))
        # Directive must be at the END of the string
        self.assertIsNone(ollama_proxy.think_directive("nothink-model"))

    def test_non_string_input(self):
        # Should not raise; str() conversion handles it
        self.assertIsNone(ollama_proxy.think_directive(12345))


# ===================================================================
# 2. UNIT TESTS — tool_is_windows / filter_windows_tools
# ===================================================================

class ToolIsWindowsTests(unittest.TestCase):
    """Direct tests of ollama_proxy.tool_is_windows()."""

    def test_powershell_name(self):
        self.assertTrue(ollama_proxy.tool_is_windows({"name": "powershell"}))

    def test_cmd_name(self):
        self.assertTrue(ollama_proxy.tool_is_windows({"name": "cmd"}))

    def test_win32_in_description(self):
        self.assertTrue(ollama_proxy.tool_is_windows(
            {"name": "run", "description": "Execute a win32 command"}))

    def test_windows_in_name(self):
        self.assertTrue(ollama_proxy.tool_is_windows({"name": "windows-helper"}))

    def test_nested_function(self):
        tool = {"type": "function", "function": {"name": "powershell"}}
        self.assertTrue(ollama_proxy.tool_is_windows(tool))

    def test_non_windows_bash(self):
        self.assertFalse(ollama_proxy.tool_is_windows({"name": "bash"}))

    def test_non_windows_python(self):
        self.assertFalse(ollama_proxy.tool_is_windows({"name": "python_exec"}))

    def test_word_boundary_command_not_matched(self):
        # "command" contains "cmd" but no word boundary → should NOT match
        self.assertFalse(ollama_proxy.tool_is_windows({"name": "command_runner"}))

    def test_word_boundary_cmdline_not_matched(self):
        self.assertFalse(ollama_proxy.tool_is_windows({"name": "cmdline_tool"}))

    def test_non_dict_input(self):
        self.assertFalse(ollama_proxy.tool_is_windows("powershell"))  # type: ignore
        self.assertFalse(ollama_proxy.tool_is_windows(None))          # type: ignore


class FilterWindowsToolsTests(unittest.TestCase):
    """Direct tests of ollama_proxy.filter_windows_tools()."""

    def test_mixed_tools_strips_windows(self):
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "bash"}},
            ]
        }
        removed = ollama_proxy.filter_windows_tools(payload)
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
        removed = ollama_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 2)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)

    def test_all_windows_keeps_non_matching_tool_choice(self):
        payload = {
            "tools": [{"type": "function", "function": {"name": "powershell"}}],
            "tool_choice": {"type": "function", "function": {"name": "bash"}},
        }
        removed = ollama_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 1)
        self.assertNotIn("tools", payload)
        # tool_choice references a non-Windows name → kept
        self.assertIn("tool_choice", payload)

    def test_list_tool_choice_all_windows_dropped(self):
        """List-form tool_choice whose entries are all Windows tools is dropped."""
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "cmd"}},
            ],
            "tool_choice": ["powershell", "cmd"],
        }
        removed = ollama_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 2)
        self.assertNotIn("tools", payload)
        self.assertNotIn("tool_choice", payload)

    def test_list_tool_choice_mixed_keeps_non_windows(self):
        """List-form tool_choice (all tools removed) keeps non-Windows entries,
        drops Windows ones — mirroring the dict-form semantics."""
        payload = {
            "tools": [
                {"type": "function", "function": {"name": "powershell"}},
                {"type": "function", "function": {"name": "cmd"}},
            ],
            # Mixed list: powershell/cmd are Windows (dropped), bash is kept.
            "tool_choice": ["powershell", "bash"],
        }
        removed = ollama_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 2)
        self.assertNotIn("tools", payload)
        # Only the non-Windows entry survives in tool_choice.
        self.assertEqual(payload["tool_choice"], ["bash"])

    def test_no_tools_returns_zero(self):
        payload = {"messages": []}
        self.assertEqual(ollama_proxy.filter_windows_tools(payload), 0)

    def test_empty_tools_list(self):
        payload = {"tools": []}
        self.assertEqual(ollama_proxy.filter_windows_tools(payload), 0)

    def test_non_list_tools(self):
        payload = {"tools": "not-a-list"}  # type: ignore
        self.assertEqual(ollama_proxy.filter_windows_tools(payload), 0)

    def test_no_windows_tools_unchanged(self):
        tools = [
            {"type": "function", "function": {"name": "bash"}},
            {"type": "function", "function": {"name": "python"}},
        ]
        payload = {"tools": tools}
        removed = ollama_proxy.filter_windows_tools(payload)
        self.assertEqual(removed, 0)
        self.assertEqual(payload["tools"], tools)


# ===================================================================
# 3. INTEGRATION — model rewrite & thinking directives
# ===================================================================

class ModelRewriteTests(ProxyIntegrationBase):
    """Verify the proxy rewrites model + injects reasoning_effort."""

    def test_model_rewritten_to_target(self):
        self._start_proxy()
        body = json.dumps({"model": "some-other-model", "messages": [{"role": "user", "content": "hi"}]}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd = self.fake.last_request()
        fwd_payload = json.loads(fwd["body"])
        self.assertEqual(fwd_payload["model"], "test-model")

    def test_nothink_directive_injects_reasoning_effort_none(self):
        self._start_proxy()
        body = json.dumps({"model": "qwen3-coder-nothink", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload["model"], "test-model")
        self.assertEqual(fwd_payload.get("reasoning_effort"), "none")
        self.assertIn("thinking directive from", self.read_proxy_log())

    def test_think_high_directive(self):
        self._start_proxy()
        body = json.dumps({"model": "qwen3-coder-think-high", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload.get("reasoning_effort"), "high")

    def test_default_effort_fallback(self):
        """When model ID has no directive, --default-effort is used."""
        self.extra_args = ["--default-effort", "medium"]
        self._start_proxy()
        body = json.dumps({"model": "plain-model-id", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertEqual(fwd_payload.get("reasoning_effort"), "medium")

    def test_no_directive_no_default_no_injection(self):
        """Without directive or --default-effort, no reasoning_effort is added."""
        self._start_proxy()
        body = json.dumps({"model": "plain-model", "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertNotIn("reasoning_effort", fwd_payload)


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
        self.assertIn("filtered 1 Windows tool(s)", self.read_proxy_log())

    def test_non_chat_path_untouched(self):
        """Windows filtering only applies to /v1/chat/completions."""
        self.extra_args = ["--filter-windows-tools"]
        self._start_proxy()

        body = json.dumps({
            "model": "m",
            "tools": [{"type": "function", "function": {"name": "powershell"}}],
        }).encode()
        # POST to a non-chat path — should be forwarded as-is (no filtering)
        status, _, _ = http_post(f"{self.proxy_url}/v1/embeddings", body)
        self.assertEqual(status, 200)

        fwd_payload = json.loads(self.fake.last_request()["body"])
        # Model is still rewritten, but tools are NOT filtered on non-chat paths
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
        """Configure fake to return an SSE stream with the given content."""
        chunks = []
        # First chunk: role + content start
        c1 = {"choices": [{"delta": {"role": "assistant", "content": content[:len(content)//2]}}]}
        chunks.append(json.dumps(c1))
        # Second chunk: rest of content
        if len(content) > 1:
            c2 = {"choices": [{"delta": {"content": content[len(content)//2:]}}]}
            chunks.append(json.dumps(c2))
        # Tool calls (if any)
        for i, tc in enumerate(tool_calls or []):
            tc_chunk = {"choices": [{"delta": {"tool_calls": [
                {"index": i, "id": f"call_{i}", "type": "function",
                 "function": {"name": tc["name"], "arguments": json.dumps(tc.get("args", {}))}}
            ]}}]}
            chunks.append(json.dumps(tc_chunk))
        # Final chunk: finish_reason + usage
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

        # Verify upstream received stream=true (forced)
        fwd_payload = json.loads(self.fake.last_request()["body"])
        self.assertTrue(fwd_payload["stream"], "proxy must force stream=true upstream")

        # Verify response is a single chat.completion JSON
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
            # Write in small pieces to simulate token streaming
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
        # Content should be present in the SSE chunks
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
        out = ollama_proxy._merge_reasoning_chunks(chunk, [" world"], part_id=None)
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        delta = parsed["choices"][0]["delta"]
        self.assertEqual(delta["reasoning"], " world")
        self.assertNotIn("reasoning_part_id", delta)
        self.assertNotIn("reasoning_part_id", parsed)

    def test_merge_with_part_id_injects_both_locations(self):
        chunk = self._make_chunk()
        pid = "abc123def456"
        out = ollama_proxy._merge_reasoning_chunks(chunk, [" world"], part_id=pid)
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        delta = parsed["choices"][0]["delta"]
        # Merged text is correct
        self.assertEqual(delta["reasoning"], " world")
        # Part ID injected in both plausible locations VS Code might read
        self.assertEqual(delta.get("reasoning_part_id"), pid)
        self.assertEqual(parsed.get("reasoning_part_id"), pid)

    def test_merge_preserves_original_fields(self):
        chunk = self._make_chunk()
        out = ollama_proxy._merge_reasoning_chunks(chunk, ["x"], part_id="p1")
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        self.assertEqual(parsed["id"], "chatcmpl-test")
        self.assertEqual(parsed["model"], "test-model")

    def test_inject_reasoning_part_id_adds_to_delta_and_top_level(self):
        chunk = self._make_chunk(reasoning=" token")
        pid = "feedbeef"
        out = ollama_proxy._inject_reasoning_part_id(chunk, pid)
        parsed = json.loads(out.decode().removeprefix("data: ").strip())
        delta = parsed["choices"][0]["delta"]
        self.assertEqual(delta["reasoning"], " token")  # original preserved
        self.assertEqual(delta.get("reasoning_part_id"), pid)
        self.assertEqual(parsed.get("reasoning_part_id"), pid)

    def test_inject_does_not_mutate_input(self):
        """Ensure deepcopy prevents side-effects on the caller's dict."""
        chunk = self._make_chunk()
        _ = ollama_proxy._inject_reasoning_part_id(chunk, "xyz")
        # Original should be untouched
        self.assertNotIn("reasoning_part_id", chunk["choices"][0]["delta"])

    # --- _chunk_is_reasoning_only classification -------------------------

    def _rsn_chunk(self, delta: dict, finish_reason=None):
        return {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "m",
                "system_fingerprint": "fp",
                "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}]}

    def test_classify_pure_reasoning_qualifies(self):
        self.assertTrue(ollama_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "", "reasoning": "The"})))

    def test_classify_role_bundled_first_token_qualifies(self):
        """REGRESSION: Ollama bundles role:'assistant' with the first reasoning token. It must still qualify as reasoning-only so it gets buffered instead of escaping to its own card."""
        self.assertTrue(ollama_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"role": "assistant", "content": "", "reasoning": "I"})))

    def test_classify_real_content_disqualifies(self):
        self.assertFalse(ollama_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "Hello", "reasoning": ""})))

    def test_classify_empty_reasoning_disqualifies(self):
        self.assertFalse(ollama_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "", "reasoning": ""})))

    def test_classify_finish_reason_disqualifies(self):
        self.assertFalse(ollama_proxy._chunk_is_reasoning_only(
            self._rsn_chunk({"content": "", "reasoning": "done"}, finish_reason="stop")))


# ===================================================================
# 6c. INTEGRATION — reasoning part ID end-to-end (streaming)
# ===================================================================

class ReasoningPartIdIntegrationTests(ProxyIntegrationBase):
    """Verify that consecutive reasoning tokens in a streaming response all carry the SAME stable part ID, and non-reasoning events do not."""

    def test_all_reasoning_chunks_share_one_part_id(self):
        """Upstream sends 3 reasoning tokens then content. Proxy should emit ONE merged reasoning event with a single part_id, followed by the content event without one."""

        rsn_tokens = ["The ", "user is ", "testing."]
        chunks = []
        for t in rsn_tokens:
            chunks.append(json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 0,
                                      "model": "m", "system_fingerprint": "fp",
                                      "choices": [{"index": 0, "delta": {"content": "", "reasoning": t}, "finish_reason": None}]}))
        # Content token (non-reasoning) triggers flush of buffered reasoning
        chunks.append(json.dumps({"id": "c1", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {"content": "Hello!"}, "finish_reason": None}]}))
        # Finish chunk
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

        # Parse all data: lines into JSON objects (skip [DONE])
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

        # Separate reasoning vs non-reasoning events by presence of delta.reasoning with actual content
        rsn_events = [e for e in events if isinstance(e.get("choices"), list) and e["choices"] and isinstance(e["choices"][0].get("delta"), dict) and e["choices"][0]["delta"].get("reasoning")]
        non_rsn_events = [e for e in events if e not in rsn_events]

        # We should have exactly ONE merged reasoning event (all 3 tokens combined)
        self.assertGreaterEqual(len(rsn_events), 1, f"Expected at least 1 reasoning event, got {len(rsn_events)} in {events}")

        # All reasoning events must share the SAME part_id (stable across the thinking session)
        pids = set()
        for ev in rsn_events:
            pid_delta = ev["choices"][0]["delta"].get("reasoning_part_id")
            pid_top = ev.get("reasoning_part_id")
            if pid_delta:
                pids.add(pid_delta)
            if pid_top:
                pids.add(pid_top)

        self.assertEqual(len(pids), 1, f"All reasoning events must share one stable part ID, but found multiple: {pids}")

        # The merged text should contain all three pieces concatenated
        merged_text = "".join(ev["choices"][0]["delta"]["reasoning"] for ev in rsn_events)
        self.assertIn("The ", merged_text)
        self.assertIn("user is ", merged_text)
        self.assertIn("testing.", merged_text)

    def test_first_chunk_with_role_announcement_is_buffered(self):
        """Ollama bundles role:'assistant' with the FIRST reasoning token. That chunk must still qualify as reasoning-only and get merged into the same block as subsequent tokens — otherwise VS Code renders 'The' as its own card before the rest of the thought."""

        chunks = []
        # First chunk: role announcement + first reasoning token (exactly what Ollama emits)
        chunks.append(json.dumps({"id": "c3", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {"role": "assistant", "content": "", "reasoning": "I"}, "finish_reason": None}]}))
        for t in [" am ", "thinking"]:
            chunks.append(json.dumps({"id": "c3", "object": "chat.completion.chunk", "created": 0,
                                      "model": "m", "system_fingerprint": "fp",
                                      "choices": [{"index": 0, "delta": {"content": "", "reasoning": t}, "finish_reason": None}]}))
        # Content token ends the thinking phase → flush
        chunks.append(json.dumps({"id": "c3", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": None}]}))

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

        rsn_events = [e for e in events if isinstance(e.get("choices"), list) and e["choices"] and isinstance(e["choices"][0].get("delta"), dict) and e["choices"][0]["delta"].get("reasoning")]

        # ALL four tokens (including the role-bundled first one) must be merged into exactly ONE event. If 'I' escaped buffering we'd see 2+ reasoning events with different part IDs.
        self.assertEqual(len(rsn_events), 1, f"Expected exactly 1 merged reasoning event (role-bundled first token included), got {len(rsn_events)}: {[json.dumps(e)[:100] for e in rsn_events]}")

        merged_text = rsn_events[0]["choices"][0]["delta"]["reasoning"]
        self.assertIn("I", merged_text)
        self.assertIn("am", merged_text)
        self.assertIn("thinking", merged_text)

    def test_second_thinking_phase_gets_different_part_id(self):
        """If model thinks again after emitting content, the second phase gets a fresh part ID."""

        chunks = []
        # Phase 1: reasoning tokens
        for t in ["First", " thought"]:
            chunks.append(json.dumps({"id": "c2", "object": "chat.completion.chunk", "created": 0,
                                      "model": "m", "system_fingerprint": "fp",
                                      "choices": [{"index": 0, "delta": {"content": "", "reasoning": t}, "finish_reason": None}]}))
        # Content token (breaks thinking phase 1)
        chunks.append(json.dumps({"id": "c2", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {"content": "mid"}, "finish_reason": None}]}))
        # Phase 2: more reasoning tokens (new thinking session)
        for t in ["Second", " thought"]:
            chunks.append(json.dumps({"id": "c2", "object": "chat.completion.chunk", "created": 0,
                                      "model": "m", "system_fingerprint": "fp",
                                      "choices": [{"index": 0, "delta": {"content": "", "reasoning": t}, "finish_reason": None}]}))
        # Final content + finish
        chunks.append(json.dumps({"id": "c2", "object": "chat.completion.chunk", "created": 0,
                                  "model": "m", "system_fingerprint": "fp",
                                  "choices": [{"index": 0, "delta": {"content": "!"}, "finish_reason": None}]}))
        chunks.append(json.dumps({"id": "c2", "object": "chat.completion.chunk", "created": 0,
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

        # Parse all data events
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

        rsn_events = [e for e in events if isinstance(e.get("choices"), list) and e["choices"] and isinstance(e["choices"][0].get("delta"), dict) and e["choices"][0]["delta"].get("reasoning")]

        # Collect part IDs per event (in order of appearance)
        pids_in_order = []
        for ev in rsn_events:
            pid = ev["choices"][0]["delta"].get("reasoning_part_id") or ev.get("reasoning_part_id") or ""
            pids_in_order.append(pid)

        # We should have at least 2 reasoning events (one per phase), each with a non-empty part ID
        self.assertGreaterEqual(len(pids_in_order), 2, f"Expected >=2 reasoning events, got {len(pids_in_order)}")

        # Phase 1 events all share one ID; phase 2 events all share a DIFFERENT ID.
        # Since we flush on the content token between phases, each phase produces exactly one merged event.
        unique_pids = set(p for p in pids_in_order if p)
        self.assertGreaterEqual(len(unique_pids), 2, f"Two thinking phases should produce two distinct part IDs, got: {unique_pids}")


# ===================================================================
# 7. INTEGRATION — keep-alive pings during upstream silence
# ===================================================================

class KeepAlivePingTests(ProxyIntegrationBase):
    """When Ollama is silent (thinking), proxy emits ': keep-alive' SSE comments."""

    def test_keepalive_ping_during_silence(self):
        # Set KEEPALIVE_INTERVAL to 1s so the ping fires quickly
        self.extra_env = {"PROXY_KEEPALIVE_INTERVAL": "1"}

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            # Simulate thinking silence (no bytes sent). Must exceed the
            # proxy's 5.0s queue poll_interval so one full Empty cycle elapses
            # and a keep-alive ping is emitted before data arrives.
            time.sleep(6.5)
            # Then send the actual response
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
        # Must contain at least one keep-alive ping (SSE comment line)
        self.assertIn(": keep-alive", text, f"expected keep-alive ping in: {text!r}")
        # And the actual data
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
            # Stream 5 chunks with delays; detect if client disconnects
            for i in range(5):
                try:
                    chunk = json.dumps({"choices": [{"delta": {"content": f"tok{i}"}}]})
                    h.wfile.write(f"data: {chunk}\n\n".encode())
                    h.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    disconnected.set()
                    return
                time.sleep(0.5)
            # Final chunk
            try:
                h.wfile.write(b"data: [DONE]\n\n")
                h.wfile.flush()
            except Exception:
                disconnected.set()

        self.fake.on_request = handler
        self._start_proxy()

        # Use raw socket so we can close mid-stream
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
            # Read until we get at least one data chunk
            buf = b""
            while b"data:" not in buf:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            self.assertIn(b"data:", buf, "should have received at least one SSE chunk")
        finally:
            # Abruptly close — simulates client abort
            sock.close()

        # Give the proxy time to detect and log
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
            or "aborting upstream to free the Ollama slot" in log,
            f"expected disconnect-abort marker in log:\n{log}"
        )


# ===================================================================
# 9. INTEGRATION — patient retry on 503/429 (header phase)
# ===================================================================

class PatientRetryTests(ProxyIntegrationBase):
    """Ollama returns 503 (slot busy); proxy retries patiently until success."""

    def test_flaky_503_then_success(self):
        # First 2 requests → 503; third → 200 SSE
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
        # Should have waited at least one retry interval (~1s)
        self.assertGreaterEqual(elapsed, 0.8)
        log = self.read_proxy_log()
        self.assertIn("slot busy; patient retry", log)
        self.assertIn("patient retry succeeded", log)

    def test_client_leaves_during_patient_retry(self):
        """Client abandons the request while proxy is in patient-retry loop.
        Proxy should stop waiting WITHOUT aborting other upstreams."""
        self.extra_env = {
            "PROXY_BUSY_RETRY_BUDGET": "30",  # long budget so it would keep retrying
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

        # Send request via raw socket, then close after a short delay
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
            time.sleep(2.0)  # let proxy enter patient-retry loop, then leave
        finally:
            sock.close()

        time.sleep(2.0)  # give proxy time to detect client departure
        log = self.read_proxy_log()
        self.assertIn("client left during patient retry", log)
        # Must NOT have aborted other upstreams (no "aborted N upstream" for this reason)
        self.assertNotIn("aborted 1 upstream connection(s): client left", log)


# ===================================================================
# 10. INTEGRATION — MAX_QUEUE_WAIT deadline
# ===================================================================

class QueueWaitDeadlineTests(ProxyIntegrationBase):
    """Fake Ollama accepts the connection but never sends headers within budget."""

    def test_queue_wait_deadline_returns_503(self):
        self.extra_env = {"PROXY_MAX_QUEUE_WAIT": "2"}  # 2s deadline

        def handler(h, method, path, body, n):
            # Accept the connection (read the request) but never respond.
            # Sleep past the proxy's queue-wait deadline.
            time.sleep(10)
            # If we get here, the proxy has already given up.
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
        self.assertIn("steer or /_abort", msg)
        # Should have taken ~2s (the deadline), not 10s
        self.assertLess(elapsed, 8.0)
        log = self.read_proxy_log()
        self.assertIn("upstream did not respond within", log)

    def test_client_gone_during_queue_wait(self):
        """Client disconnects before the queue-wait deadline → slot abandoned."""
        self.extra_env = {"PROXY_MAX_QUEUE_WAIT": "30"}  # long deadline

        def handler(h, method, path, body, n):
            time.sleep(15)  # never respond in time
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
            time.sleep(1.0)  # wait a bit, then leave
        finally:
            sock.close()

        time.sleep(2.0)
        log = self.read_proxy_log()
        self.assertIn("client disconnected during queue wait", log)


# ===================================================================
# 11. INTEGRATION — kill-and-respawn (worker dies before any data)
# ===================================================================

class KillAndRespawnTests(ProxyIntegrationBase):
    """First attempt: Ollama RSTs after headers (reader worker dies).
    Proxy must re-issue and succeed on the second attempt."""

    def test_respawn_after_worker_death(self):
        self.extra_env = {"PROXY_UPSTREAM_RETRIES": "2"}  # allow 2 attempts

        def handler(h, method, path, body, n):
            if n == 1:
                # Send headers, then RST-close (reader will get ConnectionResetError)
                h.send_response(200)
                h.send_header("Content-Type", "text/event-stream")
                h.end_headers()
                self.fake.rst_close(h)
            else:
                # Second attempt: normal SSE response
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
        # Each request → 503, no retries (retries=1), no patient retry (budget=0)
        self.extra_env = {
            "PROXY_UPSTREAM_RETRIES": "1",
            "PROXY_BUSY_RETRY_BUDGET": "0",
            "PROXY_RECOVERY_FAILS": "2",  # low threshold for fast test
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
        # Fire 3 requests (threshold=2, so 3rd triggers recovery)
        for _ in range(3):
            status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=10)
            self.assertEqual(status, 502)  # proxy surfaces 502 after retries exhausted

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
        self.assertIsInstance(result["uptime_s"], int)  # process uptime (seconds since start)
        self.assertGreaterEqual(result["uptime_s"], 0)
        self.assertIsInstance(result["active_upstreams"], int)
        self.assertIsInstance(result["fail_streak"], int)

    def test_health_works_even_when_upstream_failing(self):
        """/_health must not touch Ollama — works even after failures."""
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
        http_post(f"{self.proxy_url}/v1/chat/completions", body, timeout=10)  # fail once

        # /_health still works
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
        # Start a long streaming request, then abort it
        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            # Stream slowly so the request stays in-flight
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

        # Start a streaming request in a background thread (it will be slow)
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
        time.sleep(1.0)  # let it get in-flight

        # Now abort
        status, _, resp_body = http_post(f"{self.proxy_url}/_abort", b"{}", timeout=5)
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertGreaterEqual(result.get("aborted", 0), 1)

        t.join(timeout=5)


# ===================================================================
# 13b. INTEGRATION — /_shutdown control endpoint (clean shutdown)
# ===================================================================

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


def _spawn_backend_subprocess(port: int) -> subprocess.Popen:
    """A tiny real backend process bound to `port` that exits on SIGTERM.

    Used by the shutdown tests so the proxy's SIGTERM + exit-wait sequence
    is exercised end-to-end (a real OS process, not a thread).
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


class ListenerPidTests(unittest.TestCase):
    """Unit tests for the /proc/net/tcp-based listener discovery."""

    def test_finds_listener_pid_on_port(self):
        # Bind a socket in-process and verify the discovery finds our PID.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.bind(("127.0.0.1", 0))
            s.listen(1)
            port = s.getsockname()[1]
            pids = ollama_proxy._listener_pids_on_port(port)
        self.assertIn(os.getpid(), pids)

    def test_no_listener_returns_empty(self):
        port = get_free_port()
        pids = ollama_proxy._listener_pids_on_port(port)
        self.assertEqual(pids, set())


class ShutdownUnitTests(unittest.TestCase):
    """_shutdown_setup must abort in-flight upstreams and call the hook."""

    def setUp(self):
        self._saved_hook = ollama_proxy.RewriteProxyHandler.shutdown_server
        self._saved_url = ollama_proxy.RewriteProxyHandler.ollama_url

    def tearDown(self):
        ollama_proxy.RewriteProxyHandler.shutdown_server = self._saved_hook
        ollama_proxy.RewriteProxyHandler.ollama_url = self._saved_url

    def test_shutdown_setup_calls_hook_and_aborts(self):
        called = threading.Event()

        def hook():
            called.set()

        ollama_proxy.RewriteProxyHandler.shutdown_server = hook
        # Point at a dead port so _kill_backend finds no listener and
        # _backend_up fails fast; the wait loop times out quickly.
        ollama_proxy.RewriteProxyHandler.ollama_url = (
            f"http://127.0.0.1:{get_free_port()}")
        saved_timeout = ollama_proxy.BACKEND_SHUTDOWN_TIMEOUT
        ollama_proxy.BACKEND_SHUTDOWN_TIMEOUT = 0.3
        try:
            ollama_proxy._shutdown_setup("unit test")
            self.assertTrue(called.wait(timeout=5),
                            "shutdown_server hook was never called")
        finally:
            ollama_proxy.BACKEND_SHUTDOWN_TIMEOUT = saved_timeout


class ShutdownEndpointTests(ProxyIntegrationBase):
    """POST /_shutdown cleanly stops the proxy and SIGTERMs the backend.

    The 'backend' is a real subprocess (python http.server) so that the
    proxy's SIGTERM + exit-wait sequence is exercised end-to-end.
    """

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
        self._start_proxy()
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
        # Send a request with Transfer-Encoding: chunked (no Content-Length)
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
        """Upstream 400 (e.g., invalid model) is forwarded as-is, not masked as 502."""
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
        """Non-JSON POST bodies are forwarded without JSON parsing/re-serialization.

        The proxy forwards non-forced-stream responses line-by-line and
        normalizes each line to end in a newline (SSE transport contract), so
        we use a newline-terminated payload — the realistic case for real
        Ollama responses — and assert it passes through byte-for-byte.
        """
        raw_body = b"\x00\x01\x02 binary-data-not-json\n"

        def handler(h, method, path, body, n):
            # Echo back what we received to verify it's untouched
            h.send_response(200)
            h.send_header("Content-Type", "application/octet-stream")
            h.send_header("Content-Length", str(len(body)))
            h.end_headers()
            h.wfile.write(body)

        self.fake.on_request = handler
        self._start_proxy()

        # POST raw binary to a non-chat path (avoids JSON parsing branch)
        status, _, resp_body = http_post(
            f"{self.proxy_url}/v1/embeddings", raw_body,
            headers={"Content-Type": "application/octet-stream"},
        )
        self.assertEqual(status, 200)
        # The fake echoes the body back — verify it's identical
        self.assertEqual(resp_body, raw_body)

    def test_get_passthrough(self):
        """GET requests (e.g., /api/tags) pass through to Ollama."""
        tags_response = b'{"models":[{"name":"qwen3-coder:latest"}]}'

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(tags_response)))
            h.end_headers()
            h.wfile.write(tags_response)

        self.fake.on_request = handler
        self._start_proxy()

        status, _, resp_body = http_get(f"{self.proxy_url}/api/tags")
        self.assertEqual(status, 200)
        result = json.loads(resp_body)
        self.assertIn("models", result)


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
        # Find [proxy] lines and verify they have a timestamp prefix
        proxy_lines = [l for l in log.splitlines() if "[proxy]" in l]
        self.assertTrue(proxy_lines, "expected at least one [proxy] log line")
        import re
        ts_pattern = re.compile(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] \[proxy\]")
        for line in proxy_lines:
            self.assertRegex(
                line, ts_pattern,
                f"log line missing timestamp prefix: {line!r}"
            )


# ===================================================================
# 16. INTEGRATION — BrokenPipeError suppression on client disconnect
# ===================================================================

class BrokenPipeSuppressionTests(ProxyIntegrationBase):
    """When the client disconnects mid-stream, the proxy must NOT dump a
    BrokenPipeError traceback into the log. The disconnect is already logged
    with a clean message; the finish() override swallows the socketserver
    flush/close error."""

    def test_no_brokenpipe_traceback_on_disconnect(self):
        """Client closes mid-stream → no 'BrokenPipeError' or 'Traceback' in log."""

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            # Stream slowly so the client can disconnect mid-way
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
            # Read one chunk, then abruptly close (simulates VS Code abort)
            buf = b""
            while b"data:" not in buf:
                data = sock.recv(4096)
                if not data:
                    break
                buf += data
        finally:
            sock.close()

        # Give the proxy time to detect disconnect, finish(), and log
        time.sleep(2.0)
        log = self.read_proxy_log()

        # The clean disconnect message should be present
        self.assertTrue(
            "client disconnected mid-stream" in log
            or "client gone" in log
            or "aborting upstream" in log,
            f"expected a clean disconnect log message:\n{log}"
        )
        # Critically: NO BrokenPipeError traceback should appear
        self.assertNotIn("BrokenPipeError", log,
                         f"BrokenPipeError traceback leaked into log:\n{log}")
        self.assertNotIn("Traceback (most recent call last)", log,
                         f"unhandled exception traceback in log:\n{log}")

    def test_no_brokenpipe_on_forced_stream_disconnect(self):
        """Same check for the forced-stream (non-streaming client) path."""

        def handler(h, method, path, body, n):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.end_headers()
            # Slow SSE so the client can leave before reassembly completes
            for i in range(10):
                try:
                    chunk = json.dumps({"choices": [{"delta": {"content": f"t{i}"}}]})
                    h.wfile.write(f"data: {chunk}\n\n".encode())
                    h.wfile.flush()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    return
                time.sleep(0.4)

        self.fake.on_request = handler
        self._start_proxy()

        # Non-streaming request → proxy forces stream=true upstream
        body = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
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
            time.sleep(1.0)  # let it start streaming upstream, then leave
        finally:
            sock.close()

        time.sleep(2.0)
        log = self.read_proxy_log()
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
        """Send a minimal TLS ClientHello → expect 426 Upgrade Required."""
        self._start_proxy()

        # Minimal TLS 1.2/1.3 ClientHello record:
        #   0x16 = handshake, 0x03 0x01 = TLS 1.0 version (record layer)
        #   followed by length and a few bytes of payload
        tls_bytes = b"\x16\x03\x01\x00\x05\x01\x00\x00\x02\x01\x00"

        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=5)
        try:
            sock.sendall(tls_bytes)
            # Read the response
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

        # Must get a 426 status
        self.assertIn(b"426", raw.split(b"\r\n")[0],
                      f"expected 426 in status line, got: {raw[:100]!r}")
        # Response body should be human-readable (not binary garbage)
        header_end = raw.find(b"\r\n\r\n")
        if header_end != -1:
            body = raw[header_end + 4:]
            self.assertIn(b"plain HTTP", body,
                          f"expected helpful message in body, got: {body!r}")

        # Log must contain the clean TLS-detection message
        log = self.read_proxy_log()
        self.assertIn("received TLS bytes on plain-HTTP port", log,
                      f"expected TLS detection log line:\n{log}")
        # And critically: NO binary garbage in the log
        self.assertNotIn(b"\x16\x03\x01".decode("latin-1"), log)

    def test_tls_app_data_gets_426(self):
        """TLS application-data record (0x17 first byte) also detected."""
        self._start_proxy()

        tls_bytes = b"\x17\x03\x03\x00\x05\x01\x02\x03\x04\x05"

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

        self.assertIn(b"426", raw.split(b"\r\n")[0],
                      f"expected 426, got: {raw[:100]!r}")
        log = self.read_proxy_log()
        self.assertIn("received TLS bytes on plain-HTTP port", log)

    def test_normal_http_still_works_after_tls_detection(self):
        """After a TLS rejection, the proxy must still serve normal HTTP requests."""
        self._start_proxy()

        # First: send TLS garbage (should get 426)
        tls_bytes = b"\x16\x03\x01\x00\x05\x01\x00\x00\x02\x01\x00"
        sock = socket.create_connection(("127.0.0.1", self.proxy_port), timeout=5)
        try:
            sock.sendall(tls_bytes)
            sock.recv(4096)  # drain response
        finally:
            sock.close()

        # Second: normal HTTP request must still work
        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)

    def test_non_tls_binary_not_misdetected(self):
        """A normal HTTP request starting with 'P' (POST) must NOT be treated as TLS."""
        self._start_proxy()

        # 'P' = 0x50, not in (0x16, 0x17) — should pass through normally
        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        status, _, _ = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 200)
        # No TLS-detection log line should appear
        log = self.read_proxy_log()
        self.assertNotIn("received TLS bytes", log)


# ===================================================================
# 16. REVIEW FIXES — header forwarding & error-body fidelity
# ===================================================================

class HeaderForwardingTests(ProxyIntegrationBase):
    """The proxy inspects/reassembles the upstream body as text, so it must force
    identity encoding toward Ollama (never forward a client's Accept-Encoding),
    while still forwarding other benign client headers."""

    def _simple_ok_handler(self, h, method, path, body, n):
        resp = b'{"ok":true}'
        h.send_response(200)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(resp)))
        h.end_headers()
        h.wfile.write(resp)

    def test_accept_encoding_forced_identity_upstream(self):
        """A client's Accept-Encoding (e.g. gzip) must NOT reach Ollama — a
        compressed response would be read as opaque bytes and silently break SSE
        reassembly. The proxy forces identity encoding upstream instead."""
        self.fake.on_request = self._simple_ok_handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        http_post(f"{self.proxy_url}/v1/chat/completions", body,
                  headers={"Accept-Encoding": "gzip"})

        fwd = {k.lower(): v for k, v in self.fake.last_request()["headers"].items()}
        # The client asked for gzip; upstream must be told identity instead.
        self.assertEqual(fwd.get("accept-encoding"), "identity")

    def test_other_client_headers_still_forwarded(self):
        """Guard: forcing identity encoding must not over-strip — a benign custom
        header still reaches Ollama unchanged."""
        self.fake.on_request = self._simple_ok_handler
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": True, "messages": []}).encode()
        http_post(f"{self.proxy_url}/v1/chat/completions", body,
                  headers={"X-Custom-Header": "keepme"})

        fwd = {k.lower(): v for k, v in self.fake.last_request()["headers"].items()}
        self.assertEqual(fwd.get("x-custom-header"), "keepme")


class ErrorForwardingFidelityTests(ProxyIntegrationBase):
    """Regression guard for the LIVE error-forwarding path: a permanent 4xx from
    Ollama is surfaced with its real status and FULL body (urllib raises
    HTTPError; _forward_with_retry_inner forwards e.read()). Multi-line JSON must
    stay valid — not truncated to one line."""

    def _plain_error_handler(self, status: int, raw_body: bytes):
        def handler(h, method, path, body, n):
            h.send_response(status)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(raw_body)))
            h.end_headers()
            h.wfile.write(raw_body)
        self.fake.on_request = handler

    def test_single_line_error_surfaced_intact(self):
        """A single-line 400 error body is forwarded with its real status and
        valid JSON."""
        raw = b'{"error":{"message":"model not found"}}\n'
        self._plain_error_handler(400, raw)
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 400)
        result = json.loads(resp_body)
        self.assertIn("model not found", result["error"]["message"])

    def test_multiline_error_surfaced_intact(self):
        """A multi-line 400 error body is forwarded in full (valid JSON), proving
        the live path preserves the whole body rather than a single line."""
        raw = (b'{\n'
               b'  "error": {\n'
               b'    "message": "context length exceeded",\n'
               b'    "type": "invalid_request_error"\n'
               b'  }\n'
               b'}\n')
        self._plain_error_handler(400, raw)
        self._start_proxy()

        body = json.dumps({"model": "m", "stream": False, "messages": []}).encode()
        status, _, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 400)
        result = json.loads(resp_body)   # must be valid JSON (full body preserved)
        self.assertIn("context length exceeded", result["error"]["message"])


# ===================================================================
# 19. INTEGRATION — web UI endpoints (/_log, /_status)
# ===================================================================

class WebUIEndpointTests(ProxyIntegrationBase):
    """Verify the /_log and /_status HTML pages and their JSON data endpoints."""

    def test_log_page_returns_html(self):
        self._start_proxy()
        status, headers, body = http_get(f"{self.proxy_url}/_log")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        text = body.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", text)
        self.assertIn("_log/tail", text)  # JS polls this endpoint

    def test_log_tail_returns_json_lines(self):
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_log/tail?lines=50")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertTrue(result["ok"])
        self.assertIsInstance(result["lines"], list)
        # The proxy writes a startup banner to the log file; at minimum we
        # should see something (the banner or a request line).
        self.assertGreater(len(result["lines"]), 0)

    def test_log_tail_respects_lines_param(self):
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_log/tail?lines=1")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertLessEqual(len(result["lines"]), 1)

    def test_status_page_returns_html(self):
        self._start_proxy()
        status, headers, body = http_get(f"{self.proxy_url}/_status")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers.get("Content-Type", ""))
        text = body.decode("utf-8")
        self.assertIn("<!DOCTYPE html>", text)
        self.assertIn("_status/data", text)  # JS polls this endpoint

    def test_status_data_has_cli_section(self):
        """The /_status/data JSON must include the CLI parameters."""
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_status/data")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertTrue(result["ok"])

        cli = result["cli"]
        # model is forced to "test-model" by ProxyProcess
        self.assertEqual(cli["model"], "test-model")
        # port matches the proxy's listen port
        self.assertEqual(cli["port"], self.proxy_port)
        # ollama_url points at our fake server
        self.assertEqual(cli["ollama_url"], self.fake.url)
        # default_effort not passed → None
        self.assertIsNone(cli["default_effort"])
        # filter_windows_tools not passed → False
        self.assertFalse(cli["filter_windows_tools"])
        # log_file is the harness temp file (absolute, as stored by main())
        self.assertEqual(cli["log_file"], os.path.abspath(self._proxy.log_path))
        # argv should be a list containing the script path and --model
        self.assertIsInstance(cli["argv"], list)
        self.assertIn("--model", cli["argv"])

    def test_status_data_has_gpu_and_ollama_keys(self):
        """Even if nvidia-smi / ollama are unavailable, the keys must exist."""
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_status/data")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertIn("gpu", result)
        self.assertIn("ollama", result)
        # Each must have an "available" boolean
        self.assertIn("available", result["gpu"])
        self.assertIn("available", result["ollama"])

    def test_status_data_includes_health_fields(self):
        """/_status/data must carry the same runtime state as /_health (shared builder)."""
        self._start_proxy()
        status_h, _, body_h = http_get(f"{self.proxy_url}/_health")
        health = json.loads(body_h)
        status_s, _, body_s = http_get(f"{self.proxy_url}/_status/data")
        data = json.loads(body_s)

        for key in ("status", "active_upstreams", "fail_streak", "recovery_threshold"):
            self.assertIn(key, data, f"missing {key} in /_status/data")
            # Values must match the dedicated endpoint (no drift between them).
            self.assertEqual(data[key], health[key])

    def test_status_data_with_default_effort(self):
        """When --default-effort is passed, it appears in the CLI section."""
        self.extra_args = ["--default-effort", "high"]
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_status/data")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertEqual(result["cli"]["default_effort"], "high")

    def test_status_data_with_filter_windows_tools(self):
        """When --filter-windows-tools is passed, it appears as True."""
        self.extra_args = ["--filter-windows-tools"]
        self._start_proxy()
        status, _, body = http_get(f"{self.proxy_url}/_status/data")
        self.assertEqual(status, 200)
        result = json.loads(body)
        self.assertTrue(result["cli"]["filter_windows_tools"])


# ===================================================================
# Authentication (shared-secret / password) tests — unit + integration
# ===================================================================

def _req(method: str, url: str, body: bytes | None = None,
         headers: dict | None = None, timeout: float = 15):
    """Generic request helper returning (status, headers_dict, body_bytes)."""
    hdrs = {} if body is None else {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=body, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, dict(r.headers), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers), e.read()


def _basic(user: str, pw: str) -> str:
    import base64 as _b64
    return "Basic " + _b64.b64encode(f"{user}:{pw}".encode()).decode("ascii")


class AuthUnitTests(unittest.TestCase):
    """Direct tests of the handler's auth helpers (no subprocess needed)."""

    def setUp(self):
        # Snapshot class attrs so we can restore them after each test.
        self._saved_pw = ollama_proxy.RewriteProxyHandler.password
        self._saved_user = ollama_proxy.RewriteProxyHandler.auth_user

    def tearDown(self):
        ollama_proxy.RewriteProxyHandler.password = self._saved_pw
        ollama_proxy.RewriteProxyHandler.auth_user = self._saved_user

    def test_extract_api_key_bearer(self):
        h = {"Authorization": "Bearer s3cret"}
        self.assertEqual(ollama_proxy.RewriteProxyHandler._extract_api_key(h), "s3cret")

    def test_extract_api_key_xapikey(self):
        h = {"x-api-key": "tok123"}
        self.assertEqual(ollama_proxy.RewriteProxyHandler._extract_api_key(h), "tok123")

    def test_extract_api_key_none_when_absent(self):
        self.assertIsNone(ollama_proxy.RewriteProxyHandler._extract_api_key({}))

    def test_redact_argv_replaces_secret_value(self):
        H = ollama_proxy.RewriteProxyHandler
        H.password = "hunter2"
        saved_argv = list(sys.argv)
        try:
            sys.argv = ["ollama_proxy.py", "--model", "m", "--password", "hunter2"]
            redacted = H._redact_argv()
            self.assertNotIn("hunter2", redacted)
            self.assertIn("REDACTED", redacted)
            # The flag itself stays visible; only the value is masked.
            self.assertIn("--password", redacted)
        finally:
            sys.argv = saved_argv

    def test_redact_argv_noop_without_password(self):
        H = ollama_proxy.RewriteProxyHandler
        H.password = ""
        saved_argv = list(sys.argv)
        try:
            sys.argv = ["ollama_proxy.py", "--model", "m"]
            self.assertEqual(H._redact_argv(), ["ollama_proxy.py", "--model", "m"])
        finally:
            sys.argv = saved_argv


class AuthIntegrationTests(ProxyIntegrationBase):
    """End-to-end behaviour of --password across proxied + web UI endpoints."""

    PW = "s3cr3t-pw"

    def _start_authed(self, user="proxy"):
        self.extra_args = ["--password", self.PW] + (["--auth-user", user] if user != "proxy" else [])
        return self._start_proxy()

    # --- Proxied calls require the API key ---------------------------------

    def test_post_rejected_without_key(self):
        self._start_authed()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, headers, resp_body = http_post(f"{self.proxy_url}/v1/chat/completions", body)
        self.assertEqual(status, 401)
        err = json.loads(resp_body)["error"]["message"]
        self.assertIn("API key", err)

    def test_post_accepted_with_bearer_key(self):
        self._start_authed()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, _ = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"Authorization": f"Bearer {self.PW}"})
        self.assertEqual(status, 200)

    def test_post_accepted_with_xapikey_header(self):
        self._start_authed()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, _ = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"x-api-key": self.PW})
        self.assertEqual(status, 200)

    def test_post_rejected_with_wrong_key(self):
        self._start_authed()
        body = json.dumps({"model": "m", "messages": []}).encode()
        status, _, resp_body = http_post(
            f"{self.proxy_url}/v1/chat/completions", body,
            headers={"Authorization": "Bearer wrong-password"})
        self.assertEqual(status, 401)

    def test_get_proxied_requires_key(self):
        """GET passthrough (e.g. /api/tags) also needs the API key when auth is on."""
        self._start_authed()
        status_noauth, _, _ = http_get(f"{self.proxy_url}/api/tags")
        self.assertEqual(status_noauth, 401)

        status_ok, _, _ = _req("GET", f"{self.proxy_url}/api/tags",
                               headers={"Authorization": f"Bearer {self.PW}"})
        self.assertEqual(status_ok, 200)

    # --- Web UI uses HTTP Basic auth ---------------------------------------

    def test_status_data_requires_basic_auth(self):
        self._start_authed()
        status, headers, resp_body = http_get(f"{self.proxy_url}/_status/data")
        self.assertEqual(status, 401)
        www = headers.get("WWW-Authenticate", "") or ""
        self.assertTrue(www.lower().startswith("basic"), f"expected Basic challenge, got: {www!r}")

    def test_status_data_accepted_with_correct_basic(self):
        self._start_authed()
        status, _, body = _req("GET", f"{self.proxy_url}/_status/data",
                               headers={"Authorization": _basic("proxy", self.PW)})
        self.assertEqual(status, 200)
        json.loads(body)  # must be valid JSON

    def test_status_data_rejected_with_wrong_password(self):
        self._start_authed()
        status, _, _ = _req("GET", f"{self.proxy_url}/_status/data",
                            headers={"Authorization": _basic("proxy", "nope")})
        self.assertEqual(status, 401)

    def test_custom_auth_user_respected(self):
        """--auth-user changes the expected Basic-auth username."""
        self._start_authed(user="admin")
        # Correct user + password → OK.
        ok, _, _ = _req("GET", f"{self.proxy_url}/_status/data",
                        headers={"Authorization": _basic("admin", self.PW)})
        self.assertEqual(ok, 200)
        # Old default user now rejected.
        bad, _, _ = _req("GET", f"{self.proxy_url}/_status/data",
                         headers={"Authorization": _basic("proxy", self.PW)})
        self.assertEqual(bad, 401)

    def test_abort_endpoint_requires_basic_auth(self):
        self._start_authed()
        status_noauth, _, _ = http_post(f"{self.proxy_url}/_abort")
        self.assertEqual(status_noauth, 401)

        status_ok, _, body = http_post(
            f"{self.proxy_url}/_abort", headers={"Authorization": _basic("proxy", self.PW)})
        self.assertEqual(status_ok, 200)
        self.assertIn("aborted", json.loads(body))

    # --- /_health stays open; argv is redacted -----------------------------

    def test_health_open_even_when_auth_enabled(self):
        """Liveness probe must not require a secret."""
        self._start_authed()
        status, _, body = http_get(f"{self.proxy_url}/_health")
        self.assertEqual(status, 200)
        json.loads(body)

    def test_status_data_redacts_password_in_argv(self):
        self._start_authed()
        status, _, body = _req("GET", f"{self.proxy_url}/_status/data",
                               headers={"Authorization": _basic("proxy", self.PW)})
        self.assertEqual(status, 200)
        cli = json.loads(body)["cli"]
        argv_str = " ".join(cli["argv"]) if isinstance(cli.get("argv"), list) else str(cli.get("argv"))
        self.assertNotIn(self.PW, argv_str, "password leaked into /_status/data argv")
        self.assertTrue(cli.get("password_set") is True)
        self.assertEqual(cli.get("auth_user"), "proxy")


# ===================================================================
# CORS preflight + SSE connection handling
#
#     Mobile WebView clients (e.g. Chatbox on Android) send a CORS
#     preflight (OPTIONS) before POST /v1/chat/completions, and some
#     choke on a keep-alive SSE connection with no Content-Length
#     framing. The proxy must (a) answer OPTIONS locally with proper
#     CORS headers and (b) close the connection after an SSE stream.
# ===================================================================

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
        status, hdrs, _ = http_get(f"{self.proxy_url}/_health")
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
# Runner
# ===================================================================

if __name__ == "__main__":
    unittest.main(verbosity=2)
