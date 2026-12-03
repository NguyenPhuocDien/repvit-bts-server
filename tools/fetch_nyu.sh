#!/usr/bin/env bash
# NYU training frames: the public sync.zip published by the BTS authors (Google Drive, 6.35 GB).
# No account or API key is needed.
# Usage: bash tools/fetch_nyu.sh /path/to/DATA   -> DATA/sync/sync/<scene>/...
set -euo pipefail
D="${1:?data dir}"; T="$D/sync"; Z="$D/sync.zip"; mkdir -p "$T"
URL="https://drive.usercontent.google.com/download?id=1AysroWpfISmm-yRFGBgFTrLy6FjQwvwP&export=download&confirm=t"
SIZE=6353519817
if [ -f "$D/.nyu_ok" ] || { [ -d "$T/sync" ] && [ ! -f "$Z" ]; }; then echo "NYU present: $T/sync"; exit 0; fi
have=$(stat -c %s "$Z" 2>/dev/null || echo 0)
if [ "$have" -ne "$SIZE" ]; then curl -L --fail --retry 5 -C - -o "$Z" "$URL"; fi
have=$(stat -c %s "$Z")
[ "$have" -eq "$SIZE" ] || { echo "sync.zip size $have, expected $SIZE (delete it and retry)"; exit 3; }
echo "extracting sync.zip ..."
if command -v unzip >/dev/null; then unzip -q -o "$Z" -d "$T"; else python3 -m zipfile -e "$Z" "$T"; fi
test -d "$T/sync" || { echo "unexpected layout under $T"; exit 4; }
touch "$D/.nyu_ok"
echo "NYU ready: $T/sync (sync.zip can be deleted to free space)"
