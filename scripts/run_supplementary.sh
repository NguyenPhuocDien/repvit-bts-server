#!/usr/bin/env bash
# SUPPLEMENTARY experiments (not part of the seed table): d15 MobileNetV3-BTS control and d15 no-LPG ablation.
#   JOBS="MBV3_s20261121 MBV3_s20261122" bash scripts/run_supplementary.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export JOBS="${JOBS:-ABL2L85_s20261121 ABL2L85_s20261122 MBV3_s20261121 MBV3_s20261122}"
exec bash scripts/run_seeds.sh
