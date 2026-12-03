#!/usr/bin/env python3
"""Check that an existing NYU copy has every file the train list (and optionally the official test list) needs.
usage: python tools/check_data.py --train /path/with/scene/folders [--test /path/official_splits/test]
"""
import argparse, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(label, root, listing):
    rows = [l.split() for l in listing.read_text().splitlines() if l.strip()]
    files = [f for r in rows for f in r[:2] if f != 'None']
    missing = [f for f in files if not (root / f.lstrip('/')).is_file()]
    print('{}: {} rows, {} files, {} missing{}'.format(label, len(rows), len(files), len(missing),
                                                      ' e.g. ' + missing[0] if missing else ''))
    return not missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--train', type=Path, required=True)
    ap.add_argument('--test', type=Path)
    a = ap.parse_args()
    ok = check('train', a.train, ROOT / 'payloads/C0_s20261124/lists/nyudepthv2_train_files_with_gt.txt')
    ok = check('dev', a.train, ROOT / 'payloads/C0_s20261124/lists/nyu_repvit_opt_dev_files.txt') and ok
    if a.test:
        lst = sorted((ROOT / 'eval/nyu_official').glob('*test_files*.txt'))[0]
        ok = check('test', a.test, lst) and ok
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
