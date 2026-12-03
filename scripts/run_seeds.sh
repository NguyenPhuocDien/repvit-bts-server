#!/usr/bin/env bash
# Train the extra full-50 RepViT-BTS seeds on one GPU (smoke test first), then FINAL dev eval + acceptance.
# Re-running the same command resumes from <OUT>/<run_id>/<run_id>/model-latest.
#   nohup bash scripts/run_seeds.sh > run_seeds.log 2>&1 &
# Env: DATA (default ~/nyu_data), OUT (default ~/runs), JOBS, PY (default python3), SKIP_SMOKE=1, SKIP_SETUP=1
#      NYU_TRAIN=/path/to/folder/with/scene/folders  -> use an existing dataset, no download
set -euo pipefail
cd "$(dirname "$0")/.."
DATA="${DATA:-$HOME/nyu_data}"; OUT="${OUT:-$HOME/runs}"; PY="${PY:-python3}"
JOBS="${JOBS:-C0_s20261124 C0_s20261125 C0_s20261123}"
if [ -n "${NYU_TRAIN:-}" ]; then
  [ -d "$NYU_TRAIN" ] || { echo "NYU_TRAIN is not a directory: $NYU_TRAIN"; exit 2; }
  python3 tools/check_data.py --train "$NYU_TRAIN"
  mkdir -p "$DATA/sync"
  [ -e "$DATA/sync/sync" ] && [ ! -L "$DATA/sync/sync" ] && { echo "$DATA/sync/sync already exists; set DATA to another folder"; exit 2; }
  ln -sfn "$(cd "$NYU_TRAIN" && pwd)" "$DATA/sync/sync"
fi
if [ -z "${SKIP_SETUP:-}" ]; then
  if [ ! -d .venv ]; then $PY -m venv .venv; fi
  . .venv/bin/activate
  python -c "import torch" 2>/dev/null || pip install -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu130 \
    || pip install -q torch==2.11.0 torchvision --index-url https://download.pytorch.org/whl/cu128
  pip install -q -r requirements.txt
  python tools/fetch_weights.py
  bash tools/fetch_nyu.sh "$DATA"
fi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
for J in $JOBS; do
  if [ -z "${SKIP_SMOKE:-}" ] && [ ! -f "$OUT/SMOKE_$J.done" ]; then
    python src/run_local.py --job "$J" --data "$DATA" --out "$OUT" --smoke && touch "$OUT/SMOKE_$J.done"
  fi
  python src/run_local.py --job "$J" --data "$DATA" --out "$OUT"
done
echo ALL_DONE
