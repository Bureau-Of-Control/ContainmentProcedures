# Local LLM Engine Backup Guide: Ollama & RustingStrata

**Applies to:** inference engines installed via their shell install scripts\
**Engines covered:** Ollama, RustingStrata\
**Purpose:** survive a project ban, domain seizure, or download restriction

---

## Overview

Both engines used in this repository are installed the same way — a shell script piped into the shell that downloads a binary from the vendor's servers and drops it into a local directory:

```bash
curl -fsSL https://ollama.com/install.sh | sh
curl -fsSL https://raw.githubusercontent.com/RustingStudio/RustingStrata/main/install.sh | sh
```

This is convenient, but it creates a dependency on the vendor's infrastructure staying reachable. Any of these can end that: the project gets banned or DMCA'd, the download domain is seized, the hosting provider (GitHub Releases, ollama.com CDN) blocks your region or your IP range, or simply the project disappears. An open-source inference engine's availability is not guaranteed even when its *model* is openly published.

The remedy is trivially cheap: **the installed binary is self-contained.** Both engines ship as single files with everything baked in — no package manager dependencies, no runtime libraries beyond the system's glibc and the NVIDIA driver (which comes from the host, not from the engine). Copy the binary to cold storage and you can restore the engine on any compatible machine, offline, years from now.

This guide covers: what exactly to back up, how to snapshot it, how to verify the snapshot, and how to restore.

> **Scope note:** this guide covers both the *engines* and the *model weights*. Engines are small and trivially re-archivable; weights are large but are the genuinely irreplaceable artifact — a specific quant you tuned against may not exist anywhere else in the future. See [Model weights](#model-weights-backup--restore) below.

## What each install script actually does

Knowing this tells you exactly what to preserve.

### RustingStrata

The installer (`install.sh`) is ~20 lines of POSIX sh. It:

1. Refuses to run on anything but Linux x86_64 (and Windows x86_64).
2. Picks a target dir: `$RUSTINGSTRATA_DIR` if set, else `$HOME/.local/bin`.
3. Downloads **one file**: `https://github.com/RustingStudio/RustingStrata/releases/latest/download/rustingstrata-linux-x86_64`.
4. `chmod 755` it and `mv` it into place as `rustingstrata`.
5. Nags you if the dir isn't on `PATH`.

So the entire installation is one ~31 MB executable. Nothing else. There is no service unit, no config file, no sidecar. `rustingstrata update` just re-runs the same download.

- **Binary:** `~/.local/bin/rustingstrata` (~31 MB)
- **Version probe:** `rustingstrata --version` → `rustingstrata 1.8.2`

### Ollama

The installer is heavier — it downloads a tarball, extracts the `bin/ollama` executable, and installs a systemd service. But the *engine binary* is still the part you care about:

- **Binary:** `/usr/local/bin/ollama` or `/usr/bin/ollama` (~1 GB+ — Ollama bundles CUDA/ROCm runtime libraries inside it)
- **Version probe:** `ollama --version` → `client version 0.40.15`
- **Service files (optional):** `/etc/systemd/system/ollama.service` if you want the daemon to start on boot
- **Models:** live under `OLLAMA_MODELS` (default `/usr/share/ollama/.ollama/models`) — content-addressed blobs, back these up separately if you want them

> **Size asymmetry:** RustingStrata is a lean 31 MB static-ish binary. Ollama is a ~1 GB+ bundle because it vendors its own GPU runtimes. Both are worth backing up, but budget your storage accordingly — and note that a 1 GB Ollama binary is mostly duplicated GPU libraries you may already have on the host.

## Backup procedure

See the example backup script in `utility/backup_llm.sh`

### 1. Record what you have

Before archiving anything, write down the exact versions and paths. This is the part people forget and regret during a restore at 2 AM.

```bash
{
  echo "=== Snapshot $(date -Iseconds) ==="
  echo "--- rustingstrata ---"
  command -v rustingstrata || ls -la "$HOME/.local/bin/rustingstrata"
  "$HOME/.local/bin/rustingstrata" --version 2>/dev/null || rustingstrata --version
  sha256sum "$HOME/.local/bin/rustingstrata"

  echo "--- ollama ---"
  command -v ollama
  ollama --version
  sha256sum "$(command -v ollama)"

  echo "--- systemd (ollama, if present) ---"
  systemctl cat ollama 2>/dev/null || echo "(no ollama.service)"
} > ~/llm-engines-snapshot.txt
cat ~/llm-engines-snapshot.txt
```

### 2. Archive the binaries

```bash
mkdir -p ~/backups/llm-engines
cd ~/backups/llm-engines

# RustingStrata — single binary, trivial.
cp "$HOME/.local/bin/rustingstrata" ./rustingstrata
tar czf rustingstrata-$(rustingstrata --version | awk '{print $2}').tar.gz rustingstrata
sha256sum rustingstrata*.tar.gz > rustingstrata.sha256

# Ollama — single (large) binary.
OLLAMA_BIN="$(command -v ollama)"
cp "$OLLAMA_BIN" ./ollama
tar czf ollama-$(ollama --version | grep -oP 'version \K[0-9.]+').tar.gz ollama
sha256sum ollama*.tar.gz > ollama.sha256

# Include the snapshot notes and any service files.
cp ~/llm-engines-snapshot.txt ./
systemctl cat ollama > ollama.service 2>/dev/null || true

ls -lh
```

### 3. Compress the big one harder (optional)

Ollama's bundled GPU libraries compress well. If you're archiving to cold storage:

```bash
# zstd with long-range matching beats gzip substantially on this payload
zstd -19 -T0 ollama-*.tar.gz -o ollama-*.tar.gz.zst
```

### 4. Store it somewhere that isn't the machine

The whole point is surviving loss of the host *and* the vendor. At least one copy should be:

- **Offline** — a USB SSD in a drawer, or optical media if you're feeling archaic.
- **Geographically separate** — a second disk at another site, or a private cloud bucket you control (encrypted before upload).
- **Versioned** — keep more than one release. Engines regress; the version you have now may be the one that works with your model files.

Suggested layout:

```text
llm-engines/
├── 2026-12/
│   ├── rustingstrata-1.8.2.tar.gz
│   ├── rustingstrata.sha256
│   ├── ollama-0.40.15.tar.gz.zst
│   ├── ollama.sha256
│   ├── ollama.service
│   └── snapshot.txt
└── README.md   ← what's in here, what hardware it was for, any patches applied
```

## Verifying a backup

An unverified backup is a rumor. Test the restore path *now*, not during an incident.

```bash
cd /tmp && mkdir verify && cd verify

# Extract and check integrity.
tar xzf ~/backups/llm-engines/rustingstrata-*.tar.gz
sha256sum -c ~/backups/llm-engines/rustingstrata.sha256

# Does it actually run?
./rustingstrata --version
```

For Ollama, the binary needs its runtime libraries — on the same machine class it should just work:

```bash
tar xf ~/backups/llm-engines/ollama-*.tar.gz.zst   # or zstd -d first
./ollama --version
```

If `--version` prints the expected version, the backup is good. If it fails with a missing-library error, you've discovered the binary wasn't as self-contained as advertised on *this* machine — note it in the snapshot and back up the needed libs alongside.

## Restore procedure

### RustingStrata

```bash
mkdir -p "$HOME/.local/bin"
tar xzf rustingstrata-1.8.2.tar.gz
install -m 755 rustingstrata "$HOME/.local/bin/rustingstrata"
export PATH="$HOME/.local/bin:$PATH"
rustingstrata --version
```

That's the whole install. Then continue with `rustingstrata calibrate` / `serve` as per the setup guide.

> **Important:** the *model files* are not in this backup. After restoring the engine you still need the GGUF shards (from your own model backup, or re-download from Hugging Face if that's still reachable). The engine without weights is a very fast nothing.

### Ollama

```bash
# Binary
install -m 755 ollama /usr/local/bin/ollama    # needs sudo

# Service (optional — run in foreground instead with `ollama serve`)
sudo cp ollama.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ollama

ollama --version
```

Models go wherever `OLLAMA_MODELS` points; if you backed them up, restore the blobs into that directory and `ollama list` should show them without re-pulling.

## Model weights: backup & restore

Engines are re-downloadable *in principle*; a specific quantization you benchmarked and tuned against is not. If the upstream repo is removed, the quant is taken down, or the host blocks your region, the weights are gone unless you kept them. This is the part of the backup that actually matters.

### Where weights live

| Engine | Location | Format |
| --- | --- | --- |
| RustingStrata | wherever you put the GGUF (e.g. `~/Code/LocalLLM/models/UD-Q4_K_XL/`) | plain `.gguf` shards |
| Ollama | `$OLLAMA_MODELS` (default `/usr/share/ollama/.ollama/models`) | content-addressed `blobs/` + `manifests/` |

RustingStrata weights are plain files — trivial to copy. Ollama weights are a blob store: `blobs/sha256-*` files plus `manifests/` that map model tags to blob hashes. **You must back up both** or the restore is useless (manifests reference blobs by hash).

### Recording provenance

For each quant, write down the exact source so you can re-fetch or re-verify later:

```bash
{
  echo "=== Weights snapshot $(date -Iseconds) ==="
  # RustingStrata / GGUF
  for f in ~/Code/LocalLLM/models/*/*.gguf; do
    echo "$f"
    sha256sum "$f"
  done
  # Ollama
  ollama list
} > ~/llm-weights-snapshot.txt
cat ~/llm-weights-snapshot.txt
```

Also note, in the snapshot file:
- The **Hugging Face repo + revision** (e.g. `unsloth/Qwen4-35B-A3B-GGUF`, and the commit if you know it) — this is the true provenance.
- The **quant name** (e.g. `UD-Q4_K_XL`) and **which shards** you kept.
- Any **local modifications** (e.g. btrfs `chattr +C` no-compress rewrite — that changes file bytes but not model content).

### Backing up GGUF (RustingStrata)

```bash
mkdir -p ~/backups/llm-weights
cd ~/backups/llm-weights

# Copy the whole quant directory (all shards together — a partial set is useless).
cp -a ~/Code/LocalLLM/models/UD-Q4_K_XL ./UD-Q4_K_XL

# Checksum every shard.
( cd UD-Q4_K_XL && sha256sum *.gguf > ../UD-Q4_K_XL.sha256 )

# GGUF is already compressed; tar without further compression is fine.
tar cf UD-Q4_K_XL.tar UD-Q4_K_XL
sha256sum UD-Q4_K_XL.tar > UD-Q4_K_XL.tar.sha256
```

> **Do not gzip/zstd the GGUF shards** expecting size wins — they're already quantized/compressed and will barely shrink, while costing a lot of CPU. Store them as-is.

### Backing up Ollama blobs

```bash
OLLAMA_DIR="${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}"

# Copy the ENTIRE model dir (blobs + manifests together).
tar cf ~/backups/llm-weights/ollama-models.tar -C "$(dirname "$OLLAMA_DIR")" "$(basename "$OLLAMA_DIR")"
sha256sum ~/backups/llm-weights/ollama-models.tar > ~/backups/llm-weights/ollama-models.tar.sha256
```

### Verifying weights

```bash
cd /tmp && mkdir wverify && cd wverify
tar xf ~/backups/llm-weights/UD-Q4_K_XL.tar
( cd UD-Q4_K_XL && sha256sum -c ../UD-Q4_K_XL.sha256 )
```

All shards should report `OK`. For Ollama, extract the tar into a temp `OLLAMA_MODELS` dir and run `OLLAMA_MODELS=/tmp/wverify/models ollama list` — the model should appear without a pull.

### Restoring weights

**RustingStrata / GGUF:**

```bash
mkdir -p ~/Code/LocalLLM/models
tar xf UD-Q4_K_XL.tar -C ~/Code/LocalLLM/models
# Re-apply the btrfs no-compress flag if your volume compresses (see setup guide Phase 5).
```

Point the launcher's `MODEL_PATH` at the restored shard 1 (`-00001-of-00002`) and you're back in business — no network needed.

**Ollama:**

```bash
# The tar was created relative to the parent of the models dir, so extract
# back into the parent — structure (blobs/ + manifests/) is preserved.
OLLAMA_DIR="${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}"
tar xf ollama-models.tar -C "$(dirname "$OLLAMA_DIR")"
ollama list                              # should show the model, no pull
```

### Storage math

Rough sizes for the setup in this repo:

| Artifact | Size |
| --- | --- |
| RustingStrata binary | ~31 MB |
| Ollama binary | ~1 GB+ |
| Qwen4 UD-Q4_K_XL (2 shards) | ~35 GB |
| Qwen4 UD-Q8_K_XL (2 shards, if kept) | ~59 GB |

The engine backups are noise; the weights are the budget. If storage is tight, keep **one** quant (the one you actually use — Q4_K_XL here) plus the engine binaries, and let the rest go.

### What weights backup does NOT protect you from

- **License changes.** Owning a copy doesn't grant new rights. If a model's license changes, your backup doesn't change what you're allowed to do. Keep a copy of the license text alongside the weights.
- **Corruption you don't catch.** Always verify checksums after restore, not just after backup.
- **Single-copy risk.** Same rule as engines: at least one copy offline, ideally geographically separate.

## Keeping backups current

Engines update; so should the archive. A quarterly routine:

```bash
# Re-run the snapshot + archive steps above, then:
# 1. Verify the new binary runs on a scratch machine/container.
# 2. Keep the previous release's archive alongside the new one.
# 3. Prune anything older than ~2 years.
```

Also snapshot **once before any engine update** — that's your rollback point if a new release breaks your model or your GPU setup.

## Why this matters more than it looks

The failure modes are not hypothetical:

- **Repository removal.** A project can be taken down by its host (DMCA, policy, platform deprecating an org) without the code itself being illegal to possess.
- **Domain/CDN blocking.** Regional restrictions or IP-range bans can cut off `ollama.com` or a Releases URL overnight.
- **Supply-chain drift.** Even when the project survives, "latest" moves. The version that worked with your 24 GB card and your model files may be quietly replaced by one that doesn't.
- **Trust decay.** Once you've piped a remote script into your shell, you've delegated trust to whatever that URL resolves to *at run time*. A local, verified copy removes that dependency entirely — you install once, verify the hash, and never touch the network again.

The cost of the backup is minutes and a few hundred MB. The cost of not having it, when you need it, is your whole local-LLM workflow.

---

## References

- [`local_llm_setup_linux.md`](local_llm_setup_linux.md) — Ollama setup (Phase 1 for host prep)
- [`local_llm_setup_linux_rustingstrata.md`](local_llm_setup_linux_rustingstrata.md) — RustingStrata setup (Phase 5 for engine install)
- RustingStrata releases: https://github.com/RustingStudio/RustingStrata/releases
- Ollama releases: https://github.com/ollama/ollama/releases