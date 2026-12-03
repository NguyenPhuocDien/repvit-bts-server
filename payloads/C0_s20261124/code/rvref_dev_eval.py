"""Final-model DEV diagnostic eval (single GPU) with the RV-REF trainer's own `online_eval` code path.

Card 22: the dev list (3,820 rows) is a SUBSET of the RV-REF training list (24,231 rows), so this is an
in-train fit diagnostic, not a held-out metric. The primary endpoint (official NYU test, once per final
model) is NOT computed here; the official test split is never referenced by this script.

    python rvref_dev_eval.py --args-file A --out OUT.json --expected-step 302900 --expected-sha S
Run with cwd = code stage, CUDA_VISIBLE_DEVICES=0, PYTHONDONTWRITEBYTECODE=1. Never writes into the run dir.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import io
import json
import os
import re
import sys
from pathlib import Path

METRICS = ['silog', 'abs_rel', 'log10', 'rms', 'sq_rel', 'log_rms', 'd1', 'd2', 'd3']
DEV_LIST_NAME = 'nyu_repvit_opt_dev_files.txt'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--args-file', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--expected-step', type=int, required=True)
    ap.add_argument('--expected-sha', required=True)
    a = ap.parse_args()
    sys.dont_write_bytecode = True
    stage = Path(__file__).resolve().parent
    sys.path.insert(0, str(stage))
    sys.argv = [str(stage / 'bts_main_rvref.py'), a.args_file]
    spec = importlib.util.spec_from_file_location('bts_main_rvref', stage / 'bts_main_rvref.py')
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)  # parses the args file, validate_args, imports the run module of the ckpt dir
    import torch
    args = m.args
    assert not args.multiprocessing_distributed, 'dev eval is single-process'
    assert args.checkpoint_path and args.filenames_file_eval.endswith(DEV_LIST_NAME), 'dev list only'
    assert 'official_splits' not in args.data_path_eval and 'test' not in Path(args.filenames_file_eval).name
    assert sha(args.checkpoint_path) == a.expected_sha, 'checkpoint changed before dev eval'
    args.distributed = False
    args.gpu = 0
    ck = torch.load(args.checkpoint_path, map_location='cuda:0', weights_only=False)
    m.require_resume_checkpoint_payload(ck, args.checkpoint_path)
    m.require_resume_seed(ck, args.seed, args.checkpoint_path)
    assert int(ck['global_step']) == a.expected_step, (ck['global_step'], a.expected_step)
    model = torch.nn.DataParallel(m.BtsModel(args))  # same wrapper/key prefix as the trainer ('module.')
    model.cuda()
    model.load_state_dict(ck['model'])
    model.eval()
    dl = m.BtsDataLoader(args, 'online_eval')
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        measures = m.online_eval(model, dl, 0, 1)
    text = buf.getvalue()
    print(text, flush=True)
    counts = re.findall(r'Computing errors for (\d+) eval samples', text)
    assert len(counts) == 1 and measures is not None
    result = {'schema': 1, 'label': 'RVREF FULL50 FINAL DEV DIAGNOSTIC (dev subset of the training list; '
                                    'in-train fit, not held-out; official test never referenced)',
              'run_id': args.model_name, 'optimizer_updates_completed': int(ck['global_step']),
              'checkpoint': Path(args.checkpoint_path).name, 'checkpoint_sha256': a.expected_sha,
              'eval_samples': int(counts[0]), 'dev_list': args.filenames_file_eval,
              'eval_code': 'bts_main_rvref.online_eval (single GPU, DataParallel)',
              'metrics': {name: float(measures[i]) for i, name in enumerate(METRICS)}}
    out = Path(a.out)
    tmp = out.with_name(out.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, out)
    print('[RVREF-DEV] {}'.format(json.dumps(result['metrics'])), flush=True)


if __name__ == '__main__':
    main()
