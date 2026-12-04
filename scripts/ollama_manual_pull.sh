#!/usr/bin/env bash
# Fallback "ollama pull" using curl, for networks where Ollama's own downloader
# rejects the blob-storage redirect (e.g. "redirect target not allowed ... non-public").
# Usage: scripts/ollama_manual_pull.sh qwen2.5 0.5b
set -euo pipefail
name="$1"; tag="${2:-latest}"
models="${OLLAMA_MODELS:-$HOME/.ollama/models}"
reg="https://registry.ollama.ai/v2/library/$name"
mdir="$models/manifests/registry.ollama.ai/library/$name"
mkdir -p "$models/blobs" "$mdir"
manifest=$(curl -fsSL -H "Accept: application/vnd.docker.distribution.manifest.v2+json" "$reg/manifests/$tag")
for d in $(echo "$manifest" | jq -r '.config.digest, .layers[].digest'); do
  f="$models/blobs/${d/:/-}"
  if [ -s "$f" ] && [ "sha256:$(sha256sum "$f" | cut -d' ' -f1)" = "$d" ]; then echo "have $d"; continue; fi
  echo "downloading $d"; curl -fL --retry 3 -o "$f.part" "$reg/blobs/$d"; mv "$f.part" "$f"
  [ "sha256:$(sha256sum "$f" | cut -d' ' -f1)" = "$d" ] || { echo "checksum mismatch $d"; exit 1; }
done
echo "$manifest" > "$mdir/$tag"
echo "installed $name:$tag"
