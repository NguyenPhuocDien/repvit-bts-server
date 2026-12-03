#!/usr/bin/env bash
# Official NYU Depth V2 test split (654 images) as in upstream BTS:
# labeled .mat (~2.8 GB) + splits.mat -> official_splits/test/<scene>/rgb_XXXXX.jpg, sync_depth_XXXXX.png
# Usage: bash tools/fetch_nyu_test.sh /path/to/nyu_test   (needs h5py, scipy, numpy, opencv-python-headless)
set -euo pipefail
D="${1:?target dir}"; mkdir -p "$D"; HERE="$(cd "$(dirname "$0")/.." && pwd)"
if [ -d "$D/official_splits/test" ]; then echo "present: $D/official_splits/test"; exit 0; fi
cd "$D"
[ -f nyu_depth_v2_labeled.mat ] || wget -c http://horatio.cs.nyu.edu/mit/silberman/nyu_depth_v2/nyu_depth_v2_labeled.mat
python "$HERE/eval/nyu_official/extract_official_train_test_set_from_mat.py" nyu_depth_v2_labeled.mat \
  "$HERE/eval/nyu_official/splits.mat" "$D/official_splits/"
n=$(find "$D/official_splits/test" -name 'rgb_*.jpg' | wc -l); echo "test images: $n (expected 654)"; [ "$n" -eq 654 ]
