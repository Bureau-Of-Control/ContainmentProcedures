#!/usr/bin/env bash
#
# backup_llm.sh — backup local LLM inference engines and model weights
# into separate, checksummed archives ready to move to cold storage.
#
# Based on: ContainmentProcedures/llm_engine_backup.md
#
# Produces (under $DEST_DIR, default ~/backups/llm-YYYYMMDD):
#   rustingstrata-<ver>.tar.gz        engine binary only        (~31 MB)
#   ollama-<ver>.tar.gz               engine binary only        (~44 MB here)
#   ollama-models.tar                 Ollama blob store + manifests (content-addressed; no extra compression)
#   gguf-<quant>-<sha256>.tar         HF/GGUF shards, one archive per quant (no extra compression)
#   *.sha256                          checksum for every archive
#   snapshot.txt                      versions, paths, hashes, provenance notes
#
# Usage:
#   ./backup_llm.sh [options]
#     --dest DIR       where to write archives        (default: ~/backups/llm-<date>)
#     --engines        back up engine binaries only
#     --models         back up model weights only
#     --quant NAME     back up only this GGUF quant dir under --gguf-dir
#                      (e.g. UD-Q4_K_XL; default: all quants found)
#     --gguf-dir DIR   GGUF model root               (default: /workspaces/Code/Qwen4Local/models)
#     --ollama-dir DIR Ollama models dir             (default: $OLLAMA_MODELS or /usr/share/ollama/.ollama/models)
#     --skip-verify    skip the extract-and-run verification step
#     -h | --help      show help
#
# Notes:
#   - Ollama engine and Ollama models are archived SEPARATELY.
#   - GGUF (Hugging Face) weights are archived separately per-quant.
#   - The Ollama daemon is NOT stopped or touched; a tar of the blob store
#     is safe for reading, and blobs are content-addressed/immutable.

set -euo pipefail

# ----------------------------- defaults / args ------------------------------
DEST_DIR=""
DO_ENGINES=0
DO_MODELS=0
QUANT_FILTER=""
GGUF_DIR="/workspaces/Code/Qwen4Local/models"
OLLAMA_DIR="${OLLAMA_MODELS:-/usr/share/ollama/.ollama/models}"
SKIP_VERIFY=0

die() { echo "ERROR: $*" >&2; exit 1; }
info() { echo ">>> $*"; }

usage() { sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dest)         DEST_DIR="$2"; shift 2 ;;
    --engines)      DO_ENGINES=1; shift ;;
    --models)       DO_MODELS=1; shift ;;
    --quant)        QUANT_FILTER="$2"; shift 2 ;;
    --gguf-dir)     GGUF_DIR="$2"; shift 2 ;;
    --ollama-dir)   OLLAMA_DIR="$2"; shift 2 ;;
    --skip-verify)  SKIP_VERIFY=1; shift ;;
    -h|--help)      usage ;;
    *) die "unknown option: $1 (see --help)" ;;
  esac
done

# No selectors -> do everything.
if [[ $DO_ENGINES -eq 0 && $DO_MODELS -eq 0 ]]; then
  DO_ENGINES=1
  DO_MODELS=1
fi

STAMP="$(date -Iseconds | tr ':' '-')"
TAG="$(date +%Y%m%d)"
[[ -z "$DEST_DIR" ]] && DEST_DIR="$HOME/backups/llm-$TAG"
mkdir -p "$DEST_DIR"

info "destination: $DEST_DIR"

# ----------------------------- helpers --------------------------------------
sha_file() { sha256sum "$1" > "$1.sha256"; }

require_cmd() { command -v "$1" >/dev/null 2>&1 || die "required command not found: $1"; }

# ----------------------------- engines --------------------------------------
backup_rustingstrata() {
  local bin ver
  bin="$(command -v rustingstrata || true)"
  [[ -z "$bin" && -x "$HOME/.local/bin/rustingstrata" ]] && bin="$HOME/.local/bin/rustingstrata"
  [[ -z "$bin" ]] && { info "rustingstrata not found — skipping"; return 0; }

  ver="$("$bin" --version 2>/dev/null | awk '{print $2}' || echo unknown)"
  info "rustingstrata: $bin ($ver)"
  ( cd "$DEST_DIR"
    cp "$bin" ./rustingstrata
    tar czf "rustingstrata-${ver}.tar.gz" rustingstrata
    rm -f rustingstrata
    sha_file "rustingstrata-${ver}.tar.gz" )

  printf 'rustingstrata\t%s\t%s\t%s\n' "$bin" "$ver" "$(sha256sum "$bin" | cut -d' ' -f1)" >> "$DEST_DIR/snapshot.txt"
}

backup_ollama_engine() {
  local bin ver
  bin="$(command -v ollama || true)"
  [[ -z "$bin" ]] && { info "ollama not found — skipping"; return 0; }

  # With no daemon running, ollama prints "Warning: client version is 0.40.15" to stderr.
  ver="$(ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || true)"
  [[ -z "$ver" ]] && ver="unknown"
  info "ollama engine: $bin ($ver)"
  ( cd "$DEST_DIR"
    cp "$bin" ./ollama
    tar czf "ollama-${ver}.tar.gz" ollama
    rm -f ollama
    sha_file "ollama-${ver}.tar.gz" )

  printf 'ollama-engine\t%s\t%s\t%s\n' "$bin" "$ver" "$(sha256sum "$bin" | cut -d' ' -f1)" >> "$DEST_DIR/snapshot.txt"
}

# ----------------------------- weights --------------------------------------
backup_ollama_models() {
  require_cmd tar
  [[ -d "$OLLAMA_DIR" ]] || { info "Ollama model dir not found: $OLLAMA_DIR — skipping"; return 0; }
  [[ -d "$OLLAMA_DIR/blobs" ]] || die "$OLLAMA_DIR has no blobs/ — refusing to archive a useless manifest-only dir"

  info "ollama models: $OLLAMA_DIR -> ollama-models.tar (uncompressed: blobs are already opaque)"
  # blobs/ + manifests*/ together or the restore is useless (manifests reference blobs by hash).
  tar cf "$DEST_DIR/ollama-models.tar" -C "$(dirname "$OLLAMA_DIR")" "$(basename "$OLLAMA_DIR")"
  sha_file "$DEST_DIR/ollama-models.tar"

  {
    echo "ollama-models"
    echo "  source dir : $OLLAMA_DIR"
    echo "  taken      : $STAMP"
    if command -v ollama >/dev/null 2>&1; then
      echo "  ollama list:"
      ollama list 2>/dev/null | sed 's/^/    /' || true
    fi
  } >> "$DEST_DIR/snapshot.txt"
}

backup_gguf_quants() {
  require_cmd tar
  [[ -d "$GGUF_DIR" ]] || { info "GGUF dir not found: $GGUF_DIR — skipping"; return 0; }

  local q
  for qdir in "$GGUF_DIR"/*/; do
    [[ -d "$qdir" ]] || continue
    q="$(basename "$qdir")"
    [[ -z "$QUANT_FILTER" || "$q" == "$QUANT_FILTER" ]] || continue

    if ! compgen -G "$qdir*.gguf" >/dev/null; then
      info "  $q: no .gguf shards — skipping"
      continue
    fi

    info "GGUF quant: $q -> gguf-${q}.tar"
    # GGUF shards are already compressed — plain tar, no gzip/zstd.
    tar cf "$DEST_DIR/gguf-${q}.tar" -C "$GGUF_DIR" "$q"
    sha_file "$DEST_DIR/gguf-${q}.tar"

    {
      echo "gguf-${q}"
      echo "  source dir : $qdir"
      echo "  taken      : $STAMP"
      echo "  shards:"
      ( cd "$qdir" && sha256sum *.gguf ) 2>/dev/null | sed 's/^/    /'
      echo "  provenance : (fill in HF repo + revision manually, e.g. unsloth/<repo>, commit <sha>)"
    } >> "$DEST_DIR/snapshot.txt"
  done

  if [[ -n "$QUANT_FILTER" ]] && ! compgen -G "$GGUF_DIR/$QUANT_FILTER" >/dev/null; then
    die "quant not found: $QUANT_FILTER under $GGUF_DIR"
  fi
}

# ----------------------------- verification ---------------------------------
verify_backups() {
  [[ $SKIP_VERIFY -eq 1 ]] && { info "skipping verification (--skip-verify)"; return 0; }
  info "verifying checksums..."
  ( cd "$DEST_DIR" && for f in *.tar.gz.sha256 *.tar.sha256; do
      [[ -f "$f" ]] && sha256sum -c "$f" || true
    done )

  # Actually run the engine binaries out of the extracted archives.
  local vdir; vdir="$(mktemp -d)"
  trap 'rm -rf "$vdir"' RETURN
  if compgen -G "$DEST_DIR/rustingstrata-*.tar.gz" >/dev/null; then
    tar xzf "$DEST_DIR"/rustingstrata-*.tar.gz -C "$vdir"
    info "rustingstrata verify: $("$vdir/rustingstrata" --version 2>/dev/null || echo FAILED)"
  fi
  if compgen -G "$DEST_DIR/ollama-*.tar.gz" >/dev/null; then
    tar xzf "$DEST_DIR"/ollama-*.tar.gz -C "$vdir"
    info "ollama verify: $($vdir/ollama --version 2>&1 | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | head -1 || echo FAILED)"
  fi
}

# ----------------------------- snapshot header ------------------------------
write_snapshot_header() {
  {
    echo "=== LLM backup snapshot $STAMP ==="
    echo "host      : $(hostname)"
    echo "user      : $(id -un)"
    echo "kernel    : $(uname -a)"
    echo
  } > "$DEST_DIR/snapshot.txt"
}

# -------------------------------- main --------------------------------------
write_snapshot_header
[[ $DO_ENGINES -eq 1 ]] && { backup_rustingstrata; backup_ollama_engine; }
[[ $DO_MODELS  -eq 1 ]] && { backup_ollama_models; backup_gguf_quants; }
verify_backups

info "done. contents of $DEST_DIR:"
ls -lh "$DEST_DIR"
echo
info "Remember: at least one copy must end up OFFLINE / off-host. The snapshot.txt provenance lines are worth completing (HF repo + revision) before archiving."