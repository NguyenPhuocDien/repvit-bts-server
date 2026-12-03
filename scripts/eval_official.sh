#!/usr/bin/env bash
# Official NYU test (654) for every finished C0 seed run, then aggregate all completed seeds.
# Each run is evaluated ONCE (the evaluator refuses to overwrite an existing result).
# Env: OUT (default ~/runs), TEST (default ~/nyu_test/official_splits/test), SEEDS
set -euo pipefail
cd "$(dirname "$0")/.."
OUT="${OUT:-$HOME/runs}"; TEST="${TEST:-$HOME/nyu_test/official_splits/test}"
SEEDS="${SEEDS:-20261123 20261124 20261125}"
[ -d .venv ] && . .venv/bin/activate
for S in $SEEDS; do
  RES="results/official/OFFICIAL_C0_s$S.json"
  [ -f "$RES" ] && { echo "exists: $RES"; continue; }
  RUN=$(ls -d "$OUT"/RVREF_C27_C0_S${S}_* 2>/dev/null | grep -v _SMOKE | head -1 || true)
  [ -n "$RUN" ] && ls "$RUN"/ACCEPTANCE_*_1GPU.json >/dev/null 2>&1 || { echo "seed $S: no accepted run in $OUT, skipped"; continue; }
  python eval/formal_eval_nyu.py --run-root "$RUN" --seed "$S" --test-root "$TEST" --out "$RES"
done
python tools/aggregate_seeds.py
