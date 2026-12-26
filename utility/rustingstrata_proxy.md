[![Strata Proxy Test](https://github.com/Bureau-Of-Control/ContainmentProcedures/actions/workflows/test-strata.yml/badge.svg)](https://github.com/Bureau-Of-Control/ContainmentProcedures/actions/workflows/test-strata.yml)

# rustingstrata_proxy.py — VS Code BYOM payload proxy for local RustingStrata

A single-file Python 3 proxy (stdlib only, no dependencies) that sits between
VS Code's Bring-Your-Own-Model (BYOM) client and a local RustingStrata server.
It rewrites every request so it always targets **one fixed model**, decodes
preset directives out of the BYOM entry ID to inject full sampling parameter
sets (temperature, top_p, top_k, penalties, reasoning_effort), optionally strips
Windows-native tools from payloads, and — most importantly — makes long model
"thinking" phases robust against socket timeouts, client aborts, and
RustingStrata's single generation slot.

```
VS Code (BYOM)  ──►  rustingstrata_proxy.py :8085  ──►  RustingStrata :8080  ──►  qwen4-35b-a3b
```

## Why it exists

- **One model, many entries.** VS Code BYOM sends the entry *id* as the request
  `model`. The proxy forces every request to a single real RustingStrata model,
  so you can register several BYOM entries (different ids/params) that all hit
  the same local model.
- **Presets via the id.** Unlike Ollama (which only honours `reasoning_effort`),
  RustingStrata accepts a full set of sampling parameters. The proxy decodes a
  preset name from the entry id and injects the complete parameter set —
  temperature, top_p, top_k, presence_penalty, repetition_penalty, and
  reasoning_effort — in one shot. An optional trailing effort level
  (`-think-high`) overrides just the preset's `reasoning_effort`.
- **Long thinking used to kill requests.** With a single generation slot, a long
  generation holds the slot; non-streaming replies stay silent in the *header*
  phase while the model thinks, which tripped socket timeouts and starved queued
  requests. This proxy is built around fixing exactly that.

## Quick start

```bash
python3 rustingstrata_proxy.py \
    --model qwen4-35b-a3b \
    --backend-url http://127.0.0.1:8080 \
    --port 8085 \
    --filter-windows-tools \
    --log-file /tmp/rustingstrata_proxy.log
```

Point your VS Code BYOM entries at `http://127.0.0.1:8085/v1`.

## CLI options

| Flag | Default | Meaning |
|------|---------|---------|
| `--model` (required) | — | Real RustingStrata model name forced into every request. |
| `--port` | `8085` | Port the proxy listens on. |
| `--backend-url` | `http://127.0.0.1:8080` | Backend RustingStrata base URL. |
| `--default-preset` | `nothink` | Preset applied when the id has no recognised directive (`think\|nothink`). |
| `--filter-windows-tools` | off | Strip Windows-native tools from chat-completion payloads (Linux-only envs). |
| `--password` | *(empty)* | Shared secret enabling authentication. When set: proxied calls must present it as their API key (`Authorization: Bearer <pw>` or `x-api-key: <pw>`); web UI endpoints require HTTP Basic auth (username = `--auth-user`, password = this value). Empty/disabled by default. |
| `--auth-user` | `proxy` | Username for the web UI's HTTP Basic-auth prompt when `--password` is set. The password itself always comes from `--password`. |
| `--log-file` | `rustingstrata_proxy.log` | Duplicate stdout+stderr to this file (pass `/dev/null` to disable). |

## Optional authentication (`--password`)

By default the proxy has **no** protection — fine for a loopback-only dev
container, but it binds `0.0.0.0`, so if you expose it on a LAN or over a
tunnel you should turn on auth with a single flag:

```bash
python3 rustingstrata_proxy.py --model qwen4-35b-a3b --port 8085 \
    --filter-windows-tools \
    --password 's3cr3t-pw'          # enables auth; omit to run unprotected
    # --auth-user admin             # optional: change the Basic-auth username (default "proxy")
```

When `--password` is set, two mechanisms are active at once:

- **Proxied upstream calls** (VS Code BYOM / Cline / any OpenAI-compat client)
  must present the secret as their **API key**. The proxy accepts either header
  shape and compares in constant time (`hmac.compare_digest`):
  - `Authorization: Bearer <password>` — what VS Code sends from the model
    group's `apiKey` field, or
  - `x-api-key: <password>`.

  A missing/mismatched key → `401` with a JSON error body explaining both
  accepted schemes. This is exactly where VS Code's "enter an API key" box goes:
  put your `--password` value there.
- **Web UI endpoints** (`/_log`, `/_status`, `/_log/tail`, `/_status/data`) use
  standard **HTTP Basic auth**, so browsers show the usual username/password
  pop-up. Username = `--auth-user` (default `proxy`), password = the same
  `--password`. A failed attempt returns `401` + a `WWW-Authenticate: Basic
  realm="..."` challenge.

Endpoints that stay open regardless of auth state:

| Endpoint | Why it stays open |
|----------|-------------------|
| `GET /_health` | Liveness probe for monitors/auto-restart scripts; must work without a secret. |

Everything else (proxied GET/POST passthrough, `/_abort`, web UI) is gated when
a password is configured. The startup banner prints whether authentication is
enabled and which Basic-auth user to expect, e.g.:

```
-> authentication: ENABLED (API key + Basic auth user 'proxy')
```

Security notes:

- Comparison uses constant-time hashing on both sides — no timing oracle from
  the key check itself.
- The secret is **redacted** in `GET /_status/data`: the raw CLI `argv` shows
  `REDACTED` where your password value would appear, and only booleans
  (`password_set`, `auth_user`) are exposed there. It never appears in log lines
  either.
- Auth is all-or-nothing per request; there is no per-endpoint allow-list beyond
  the `/_health` exemption above.
- This protects against *unauthorised use* of an exposed proxy; it does not
  encrypt traffic. If you expose across an untrusted network, still prefer TLS
  termination or a tunnel in front of it.

## Presets (model-id encoding)

The BYOM entry id is parsed with a trailing-directive regex and mapped to a
full sampling parameter set from the `PRESETS` dict:

| Entry id suffix | Preset | Parameters injected |
|-----------------|--------|---------------------|
| `-think` | `think` | `reasoning_effort=medium`, `temperature=1.0`, `top_p=0.95`, `top_k=20`, `presence_penalty=0.0`, `repetition_penalty=1.0` |
| `-nothink` | `nothink` | `reasoning_effort=none`, `temperature=0.7`, `top_p=0.80`, `top_k=20`, `presence_penalty=1.5`, `repetition_penalty=1.0` |
| `-think-<level>` | `think` | Full `think` preset, but `reasoning_effort=<level>` instead of `medium` |
| `-nothink-<level>` | `nothink` | Full `nothink` preset, but `reasoning_effort=<level>` instead of `none` |

`<level>` is one of `none`, `low`, `medium`, `high`, `max` (case-insensitive).

Example: a BYOM entry with id `qwen4-think` → request rewritten to
`model=qwen4-35b-a3b` with the full `think` preset applied
(`reasoning_effort=medium`). An id like `qwen4-think-high` applies the same
`think` preset (temperature, top_p, top_k, penalties) but overrides only
`reasoning_effort` to `high`. No directive → `--default-preset` (defaults to
`nothink`).

### Adding new presets

Presets are defined in the `PRESETS` dict at the top of the file. To add a new
one, just add a key with its parameter set:

```python
PRESETS: dict[str, dict] = {
    "think": {
        "reasoning_effort": "medium",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.0,
    },
    "nothink": {
        "reasoning_effort": "none",
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 1.5,
        "repetition_penalty": 1.0,
    },
    # Add your own:
    "creative": {
        "reasoning_effort": "none",
        "temperature": 1.2,
        "top_p": 0.98,
        "top_k": 40,
        "presence_penalty": 0.0,
        "repetition_penalty": 1.1,
    },
}
```

The regex is built dynamically from the dict keys, so any new key is
automatically recognised as a valid directive suffix (e.g. `qwen4-creative`).
An optional trailing effort level (`none|low|medium|high|max`) can be appended
to any recognised directive (`qwen4-creative-high`) to override only that
preset's `reasoning_effort`; the rest of the preset's parameters still apply.

### Preset precedence

Preset parameters **override** any client-supplied values for the same keys.
This ensures the preset is authoritative — VS Code BYOM may send its own
`temperature` or `top_p`, but the preset wins. Keys not in the preset pass
through unchanged from the client.

## Windows tool filtering (`--filter-windows-tools`)

For `POST /v1/chat/completions` only, tools whose name or description matches a
word-bounded pattern (`powershell|pwsh|cmd(.exe)?|win32|windows`, case-insensitive)
are removed from the payload. If that empties the tool list, `tools` and any
`tool_choice` referencing a Windows tool are dropped too. Word boundaries mean
harmless words like `command` or `cmdline` are **not** matched.

Both `tool_choice` shapes are handled when all tools are removed: dict-form
(`{"type":"function","function":{"name":...}}`) is dropped if it names a Windows
tool, and list-form (`["powershell", "bash"]`) keeps only the non-Windows entries
(dropping the field entirely if none remain).

## How long thinking is made safe

This is the core of the proxy. Three cooperating mechanisms:

1. **Force streaming upstream for non-streaming clients.** When a client asks
   for a single JSON body (`stream=false`) on `/v1/chat/completions`, the proxy
   rewrites it to `stream=true` toward RustingStrata. RustingStrata then sends
   HTTP headers *immediately* on acceptance, so the header phase is always fast;
   the long thinking silence moves into the streaming body phase. The SSE chunks
   are reassembled (`_consume_sse_as_nonstream`) into the single JSON body the
   client expects (content, tool_calls, finish_reason, usage all preserved).

2. **Background reader with no socket read timeout.** `_iter_upstream_lines`
   reads the upstream body in a daemon worker thread after clearing the socket
   timeout (`sock.settimeout(None)`). A long thinking silence is just "no data
   yet" — it never raises. This fixes the old hard-stall bug where a buffered
   reader that timed out mid-read got *poisoned* (next read raised
   `OSError: cannot read from timed out object`) and crashed handler threads.

3. **Client-liveness polling.** The main loop polls `_client_alive()` (a
   non-blocking `MSG_PEEK` on the client socket) every ~5s while waiting for
   data. If the client is gone, it stops consuming; the caller's `finally`
   closes the upstream response, which aborts RustingStrata's generation and
   **frees its slot** instead of holding it for a dead client.

### Queue contention (single slot)

With a single generation slot, new requests queue behind a running generation.
The proxy handles this in `_forward_with_retry`:

- The upstream socket timeout is set to `MAX_QUEUE_WAIT + UPSTREAM_READ_TIMEOUT`
  so the **queue-wait budget governs**, not a premature 30s socket timeout.
- A worker thread opens the connection; the main loop joins with a
  `MAX_QUEUE_WAIT` deadline while polling client liveness (disconnected client →
  abort upstream, free slot).
- Transient upstream errors (`429`, `5xx`) are retried with backoff —
  RustingStrata returns these when the slot is busy or it aborts a queued
  request. Permanent `4xx` errors surface immediately.

**Two distinct busy-slot behaviors observed from RustingStrata:**

1. *Hard reject* — RustingStrata answers an overlapping request with a
   header-phase `503`/`429`. Handled by the patient-retry loop (see below).
2. *Silent queue* — RustingStrata **accepts** the request and queues it behind
   the running generation, sending no headers at all until the slot frees. This
   is what happens for VS Code context-compaction requests arriving
   mid-generation. The `MAX_QUEUE_WAIT` deadline bounds this wait; if it fires,
   the proxy logs `[proxy] upstream did not respond within Ns — surfacing 503
   to client` and surfaces a 503.

Because case 2 can legitimately last longer than a short generation, the
default `MAX_QUEUE_WAIT` is **300s** (kept at/under undici's default 300s
headers timeout so the client gives up first if it wants to). The wait loop
polls client liveness every 0.5s and bails early when the client leaves, so a
generous deadline costs nothing in that case.

### Kill-and-respawn (non-streaming)

If the reader worker dies *before any data arrived* (poisoned socket,
RustingStrata dropped us mid-queue), nothing has been sent to the client yet —
so the proxy re-issues the request fresh, bounded by `UPSTREAM_RETRY_ATTEMPTS`.

### Auto-recovery from a wedged slot

With a single generation slot, an abandoned generation can hold the only slot
so that every later request queues until `MAX_QUEUE_WAIT` and fails — even after
RustingStrata itself has recovered. The proxy tracks consecutive failed upstream
attempts (every failure path in `_forward_with_retry`: deadline exceeded,
permanent error, retries exhausted). Once the streak reaches
`RECOVERY_FAIL_THRESHOLD`, it proactively calls `abort_all_upstreams()` to free
any wedged slot — re-establishing a clean connection with RustingStrata. A
successful request resets the streak. Current streak is visible via
`GET /_health`.

### Keep-alive pings during deep thinking (client idle-timeout protection)

During deep thinking or context compaction, RustingStrata can emit **no bytes
for minutes**. A client with an idle timeout (VS Code ~150s) then closes its
side of the connection; the proxy sees EOF, aborts the in-flight generation to
free the slot — and the answer is lost. This is *not* a proxy-side socket
timeout (body reads are already unbounded); it's the **client** giving up on us.

The fix: while the client stays alive but RustingStrata is silent,
`_iter_upstream_lines` yields a `ping` sentinel every `KEEPALIVE_INTERVAL`
seconds and the streaming loop writes an SSE comment line (`: keep-alive`).
Comment lines are ignored by conforming SSE parsers (so the stream stays
well-formed) but they reset the client's idle timer, keeping VS Code connected
while RustingStrata works. The non-streaming reassembler skips `ping` sentinels
safely.

### Reasoning chunk coalescing (VS Code thinking-card fix)

RustingStrata emits one SSE event **per reasoning token**
(`{"delta":{"reasoning":"The"}}`, then `{"delta":{"reasoning":" user"}}`, …).
VS Code / Copilot renders each such event as a **separate discrete "Thought for
Xs" card**, not an incremental append — so a 20-second thought produces ~60 tiny
cards, each showing only 2–5 words. This looks broken regardless of streaming
speed.

The proxy buffers consecutive reasoning-only chunks and emits them as **one
merged SSE event**. The buffer flushes when any of these happens (whichever
comes first):

- A **non-reasoning chunk** arrives (content token, tool_call, finish_reason) →
  immediate flush, no waiting.
- `[DONE]` / stream end → final drain before closing the connection.
- **Time window** elapses since last flush (`PROXY_REASONING_FLUSH_INTERVAL`,
  default **5 s**) → periodic flush so long thoughts still produce visible
  progress cards in the UI.
- **Size threshold** reached (`PROXY_REASONING_FLUSH_CHARS`, default **1000
  chars**) → size-based safety valve so fast token cadence can't outrun the time
  window either.

During the buffering window the proxy sends periodic SSE comment lines
(`: keep-alive`) to reset the client's idle timer (see keep-alive section
above), so VS Code doesn't drop us while RustingStrata is actively streaming
tokens but we haven't forwarded anything yet.

Each thinking phase also gets a stable `reasoning_part_id` (UUID hex) injected
into both `delta.reasoning_part_id` and top-level `chunk.reasoning_part_id`.
This is included for protocol completeness; VS Code currently groups by event
count rather than this field, but it costs nothing and may be used by future
clients.

**Why these defaults?** The 5s/1000-char combination gives one readable card
every few seconds of continuous thinking — enough granularity to spot Qwen
n-gram recursion loops in real time (you see repeated text appearing across
successive cards within seconds) without drowning in fragments. Bump both higher
(e.g. `30` / `999999`) if you prefer fewer, larger cards and don't need loop
monitoring. Set **both** to `0` for pure passthrough (no merging at all; legacy
behaviour).

### Patient retry for header-phase "slot busy" 503s

Keep-alive pings only fire **after** response headers arrive (body phase). A
rarer failure is a hard `429`/`5xx` in the **header phase**: VS Code abandons a
stalled prior request, re-issues an overlapping one, and RustingStrata — still
busy on the single slot — rejects it with a 503. The fast-retry loop (bounded by
`UPSTREAM_RETRY_ATTEMPTS`) handles the quick cases; if those are exhausted but
the client is *still waiting*, `_forward_with_retry_inner` enters a **patient
retry**: it re-issues on a slow cadence (`BUSY_RETRY_INTERVAL`) until the slot
frees, bounded by a total budget (`BUSY_RETRY_BUDGET`).

Two safety properties:

- The budget stays well under the client's idle timeout (~150s for VS Code), so
  we never hold a live client past its patience.
- If the client leaves mid-wait, the proxy stops waiting **without** calling
  `abort_all_upstreams()` — the busy slot belongs to *another* connection's
  generation (possibly a live one) and must be left alone; it frees itself when
  that generation finishes.

## Control & observability

| Feature | Detail |
|---------|--------|
| `GET /_health` | Proxy liveness probe — does **not** touch RustingStrata, so it works even when the upstream is wedged. Returns JSON: `{"status":"ok","active_upstreams":N,"fail_streak":M,"recovery_threshold":K,"uptime_s":U}` (process uptime in whole seconds). Handy for monitoring or auto-restart scripts. The same dict is embedded verbatim into `/_status/data`, built by one shared function (`_health_payload`) so the two endpoints can never drift apart. |
| `POST /_abort` | Closes **all** in-flight upstream connections → RustingStrata aborts its generation(s) and frees the slot immediately. Returns how many were closed. |
| `POST /_shutdown` | Clean shutdown of the whole setup: SIGTERMs the RustingStrata backend (PID discovered via the listening socket on the backend port, `/proc/net/tcp`), waits up to `PROXY_SHUTDOWN_TIMEOUT` s (default 60) for it to exit, then aborts in-flight upstreams and stops the proxy — releasing all VRAM. Returns `{"ok":true}` immediately. Basic-auth protected when `--password` is set (like the rest of the web UI); the same action is available as a button on the `/_status` page. |
| Graceful shutdown | On SIGTERM/SIGINT, actively closes every in-flight upstream (frees the slot) then shuts down the server. Second Ctrl-C kills hard. |
| Per-request log | Each request gets an 8-hex `rid`; logs show the request identity (path, requested→target model, preset applied, stream flag, tool count), header/queue-wait time, and total time. Example: `[2026-12-11 10:15:02] [proxy] a3f1c9e2 /v1/chat/completions requested='qwen4-think' -> target='qwen4-35b-a3b' preset='think' stream=True tools=3` … `[2026-12-11 10:15:02] [proxy] a3f1c9e2 headers in 0.3s (status=200)` … `[2026-12-11 10:17:11] [proxy] a3f1c9e2 done in 128.5s`. Every log line is prefixed with a `YYYY-MM-DD HH:MM:SS` timestamp for easy correlation across interleaved requests. |
| Crash tracebacks | `sys.excepthook` + a tee'd stdout/stderr write full tracebacks to the log file, flushed immediately so they survive a crash. |
| GET passthrough | `GET` requests (e.g. `/v1/models`) pass through unchanged. |

## Web UI (`/_log`, `/_status`)

Two self-contained HTML pages (inline CSS/JS, no external assets) served by the
proxy itself — black console theme with colored output lines:

- **`http://localhost:<port>/_log`** — live log viewer in a full-window scroll
  area. Polls `GET /_log/tail?lines=2000` every 2 s; timestamps are dimmed,
  error/exception/fatal lines red, warnings amber. Auto-sticks to the bottom
  while new lines arrive; status dot turns amber if polling fails. The tail is
  read from the *end* of the log file (`--log-file`, default
  `rustingstrata_proxy.log`) so it stays fast regardless of file size and
  tolerates a missing/truncated file (returns an empty list).
- **`http://localhost:<port>/_status`** — dashboard with five tables:
  - **Runtime state** (linked to `/_health`) — live proxy health: status,
    active upstream connections, consecutive-failure streak (red when >0),
    recovery threshold, process uptime. Served from the same shared builder as
    `GET /_health`, so both endpoints always agree.
  - **Proxy configuration** — the CLI parameters the proxy was started with:
    raw `argv` (with any `--password` value shown as `REDACTED`) plus the parsed
    values in effect (`model`, `port`, `backend_url`, `default_preset`,
    `filter_windows_tools`, `log_file`, and — when auth is on — booleans for
    whether a password is set and which Basic-auth user).
  - **Presets** — all defined presets with their full parameter sets, so you can
    verify at a glance what each BYOM entry will inject.
  - **GPU** — per-GPU name, temperature, power draw, memory usage from
    `nvidia-smi --query-gpu=...` (memory shown as a bar; red above 85 %). If
    `nvidia-smi` is missing/fails, an error line is shown instead.
  - **Backend (RustingStrata)** — connectivity check to the RustingStrata
    server via `GET /v1/models`; shows "connected" + model list on success, or
    the error message on failure.

The `/_status` page also carries a **"⏻ Shut down setup"** button (after a
confirm dialog): it POSTs `/_shutdown`, which SIGTERMs the RustingStrata
backend, waits for it to exit, and then stops the proxy — a one-click way to
tear the whole setup down and release the VRAM without hunting for PIDs.

Both pages auto-refresh (`/_status` every 5 s) and cross-link to each other.
Data endpoints are plain JSON: `GET /_log/tail?lines=N`, `GET /_status/data`.
Everything is stdlib only — GPU/backend data comes from shelling out via
`subprocess` / `urllib`; a missing CLI or unreachable backend degrades
gracefully to an `"available": false` + error message in the JSON rather than
crashing the page.

## Environment variables (tunables)

All have sane defaults; set them in the environment before starting the proxy.

| Variable | Default | Meaning |
|----------|---------|---------|
| `PROXY_UPSTREAM_TIMEOUT` | `30` | Socket timeout (s) for connect + header phase. Body reads are unbounded (see above). |
| `PROXY_UPSTREAM_RETRIES` | `3` | Max upstream attempts (connection failures, transient 429/5xx, kill-and-respawn). |
| `PROXY_UPSTREAM_BACKOFF` | `1.0` | Base backoff (s) between retries; multiplied by attempt number. |
| `PROXY_MAX_QUEUE_WAIT` | `300` | Max seconds to wait for response headers while queued behind a running generation (RustingStrata silently queues overlapping requests instead of rejecting them). Keep at/under the client's headers timeout (undici default 300s); the loop bails early if the client leaves. `0` disables the limit. |
| `PROXY_UPSTREAM_RCVBUF` | `4194304` (4 MiB) | `SO_RCVBUF` on upstream sockets — absorbs RustingStrata's post-thinking burst without backpressure stalling reads. |
| `PROXY_RECOVERY_FAILS` | `3` | Consecutive failed upstream attempts before the proxy aborts all in-flight upstreams to free a wedged RustingStrata slot (auto-recovery). |
| `PROXY_KEEPALIVE_INTERVAL` | `15` | Seconds of upstream silence before emitting an SSE keep-alive ping (`: keep-alive`) to reset the client's idle timer during deep thinking. Must be well under the client's idle timeout (~150s for VS Code). `0` disables pings. |
| `PROXY_BUSY_RETRY_BUDGET` | `120` | Total seconds (header phase) the proxy keeps re-issuing a request after fast retries are exhausted, waiting for a busy single slot to free up. Keep under the client's idle timeout (~150s). `0` disables patient retry (surface the 429/5xx immediately). |
| `PROXY_BUSY_RETRY_INTERVAL` | `30` | Seconds between patient-retry attempts while waiting for the slot to free. |
| `PROXY_REASONING_FLUSH_INTERVAL` | `5` | Max seconds of continuous reasoning before forcing a flush → one "Thought for Xs" card per window in VS Code. Catches n-gram recursion loops early. Bump higher (e.g. 30) for fewer/larger cards; set with CHARS both to `0` for pure passthrough. See [Reasoning chunk coalescing](#reasoning-chunk-coalescing-vs-code-thinking-card-fix). |
| `PROXY_REASONING_FLUSH_CHARS` | `1000` | Max chars accumulated before forcing a mid-thinking flush (whichever of time/size comes first). Size-based safety valve so fast token cadence can't outrun the time window. Set with INTERVAL both to `0` for pure passthrough. |
| `PROXY_SHUTDOWN_TIMEOUT` | `60` | Seconds `POST /_shutdown` waits for the RustingStrata backend to exit after sending it SIGTERM before shutting the proxy down anyway. |

## Suggested RustingStrata environment

```bash
export STRATA_NO_PAGEOUT=1          # keep mmap'd model weights in page cache
# Start with:
rustingstrata serve --gpu --backend cuda \
    --model-path /path/to/model.gguf \
    --ctx 8192 \
    --port 8080
```

## VS Code BYOM configuration example

Register two entries pointing at the proxy:

| Field | Entry 1 (thinking) | Entry 2 (fast) |
|-------|--------------------|----|
| **ID** | `qwen4-think` | `qwen4-nothink` |
| **Base URL** | `http://127.0.0.1:8085/v1` | `http://127.0.0.1:8085/v1` |
| **API Key** | *(your `--password`, or empty)* | *(same)* |
| **Model** | *(ignored — proxy forces it)* | *(ignored)* |

The proxy decodes the preset from the ID suffix and injects the full parameter
set. The `model` field in the BYOM entry is irrelevant — it's always rewritten
to `--model`. To change only the thinking depth, append an effort level to the
ID (e.g. `qwen4-think-high`, `qwen4-think-low`, `qwen4-nothink-high`): the
preset's sampling parameters still apply, only `reasoning_effort` changes.

## Notes & limitations

- **Upstream encoding is forced to identity.** The proxy reads and reassembles
  the upstream body as text (SSE reassembly), so a compressed response would
  arrive as opaque bytes and silently break parsing. It therefore drops any
  client `Accept-Encoding` header and sends `Accept-Encoding: identity` toward
  RustingStrata, guaranteeing an uncompressed body regardless of what the
  client asked for.
- **Chunked request bodies are not supported** — the proxy returns `411` rather
  than forward an empty body. VS Code / Node always send `Content-Length` for
  JSON POSTs, so this is defensive only.
- Retries only happen **before any response byte is sent** to the client; once
  streaming starts a re-issue isn't possible (kill-and-respawn covers the
  non-streaming case where nothing was sent yet).
- The proxy binds `0.0.0.0` — fine for a local dev container, but if you expose
  it on a LAN or tunnel, enable shared-secret auth with `--password` (see
  [Optional authentication](#optional-authentication---password)) so
  unauthorised clients can't use your model slot or read the log/status pages.
  Note this authenticates but does not encrypt; prefer TLS termination or a
  tunnel over an untrusted network too.
- **Preset parameters override client values.** If VS Code sends its own
  `temperature` or `top_p`, the preset's value wins. This is intentional — the
  preset is the single source of truth for sampling parameters.
