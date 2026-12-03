#!/usr/bin/env bash
# Download npdnguyen/bts-nyuv2-full-training with the USER'S OWN ~/.kaggle/kaggle.json (never put it in this package).
# Usage: bash tools/fetch_nyu.sh /path/to/DATA   -> DATA/sync/sync/... ; skip if already there.
set -euo pipefail
D="${1:?data dir}"; mkdir -p "$D"
if [ -d "$D/sync/sync" ]; then echo "NYU present: $D/sync/sync"; exit 0; fi
test -f ~/.kaggle/kaggle.json || { echo "missing ~/.kaggle/kaggle.json"; exit 2; }
chmod 600 ~/.kaggle/kaggle.json
kaggle datasets download -d npdnguyen/bts-nyuv2-full-training -p "$D" --unzip
test -d "$D/sync/sync" || { S=$(find "$D" -maxdepth 4 -type d -path '*sync/sync' | head -1); echo "layout: sync/sync at $S -> pass its grandparent as --data"; }
