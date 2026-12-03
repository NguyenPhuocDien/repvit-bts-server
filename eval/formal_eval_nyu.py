"""Official NYU Depth V2 test evaluation (654 images, Eigen crop, 1e-3..10 m) of a RepViT-BTS (C0) FINAL checkpoint.

PORT NOTICE
  Portable port of the locked evaluator formal_eval_c27_31.py
  (sha256 3323be0f26aa7fd080b872500afeb2f587a370f3841694bc5907784f516f6e37) that produced the paper numbers.
  Unchanged in logic: compute_errors(), preprocessing / prediction / PNG round trip / masking inside run_rows(),
  per-image mean aggregation, row names (final, final_tta, ema, ema_tta), checkpoint gates (step 75,750, seed,
  finite weights, EMA flag, strict state_dict load) and the "official test used once per run" refusal.
  Changed: (1) hard-coded paths -> arguments; the model module is the release payload's code/bts.py (same sha256
  5bdcd585... as the original pin); (2) only arm C0 is kept; (3) the run receipt may be the single-GPU
  ACCEPTANCE_<job>_1GPU.json written by src/run_local.py or the original session_receipt.json; (4) run_rows() can
  also return per-image values (two added lines, metric arithmetic untouched), saved as <out>.perimage.npz.

Protocol: input 480x640 RGB /255, ImageNet normalisation, focal from the list; prediction = last BTS output;
flip-TTA = 0.5 * (f(x) + flip(f(flip(x)))); pred -> uint16(pred*1000)/1000 (PNG round trip, truncation);
clip to [1e-3, 10], inf -> 10; GT /1000, valid 1e-3 < gt < 10, Eigen crop [45:471, 41:601]; per-image metrics, mean.

Usage:
  python eval/formal_eval_nyu.py --run-root <OUT>/<run_id> --seed 20261123 \
      --test-root <NYU>/official_splits/test --out results/official/OFFICIAL_C0_s20261123.json
"""
import argparse, hashlib, importlib.util, json, math, os, sys, time
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ARM = {  # arm -> (module sha, encoder); module file = payloads/C0_s<seed>/code/bts.py
    'C0': ('5bdcd585e91e2a535852d5fca19f0c73144e99f3ce73ef3527f4cef65140d6ec', 'repvit_m1_5_bts'),
}
OFFICIAL_LIST = (HERE / 'nyu_official' / 'nyudepthv2_test_files_with_gt.txt',
                 '6d3a58d233a56e18431f2c14333b3ad27233bf99bcb96815378dda34ff457939', 654)
FINAL_STEP = 75750
MEAN = np.array([0.485, 0.456, 0.406], np.float32); STD = np.array([0.229, 0.224, 0.225], np.float32)
METRICS = ('d1', 'd2', 'd3', 'abs_rel', 'sq_rel', 'rms', 'log_rms', 'silog', 'log10')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(8 << 20), b''):
            h.update(b)
    return h.hexdigest()


def compute_errors(gt, pred):  # identical to eval_with_pngs.compute_errors
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = (thresh < 1.25).mean(); d2 = (thresh < 1.25 ** 2).mean(); d3 = (thresh < 1.25 ** 3).mean()
    rmse = np.sqrt(((gt - pred) ** 2).mean()); rmse_log = np.sqrt(((np.log(gt) - np.log(pred)) ** 2).mean())
    abs_rel = np.mean(np.abs(gt - pred) / gt); sq_rel = np.mean(((gt - pred) ** 2) / gt)
    err = np.log(pred) - np.log(gt); silog = np.sqrt(np.mean(err ** 2) - np.mean(err) ** 2) * 100
    log10 = np.mean(np.abs(np.log10(pred) - np.log10(gt)))
    return dict(d1=d1, d2=d2, d3=d3, abs_rel=abs_rel, sq_rel=sq_rel, rms=rmse, log_rms=rmse_log, silog=silog, log10=log10)


def load_model(arm, module_path, ckpt_path, seed, torch):
    want, enc = ARM[arm]
    assert sha(module_path) == want, ('model module drift', arm)
    sys.path.insert(0, str(Path(module_path).parent))
    spec = importlib.util.spec_from_file_location('btsm_' + arm, module_path); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)

    class P:
        encoder = enc; bts_size = 512; max_depth = 10; dataset = 'nyu'
    model = M.BtsModel(P())
    c = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    info = {'global_step': int(c['global_step']), 'seed_ok': c.get('seed') == seed,
            'finite': all(bool(torch.isfinite(v).all()) for v in c['model'].values() if torch.is_tensor(v) and v.is_floating_point()),
            'ema': 'ema_decay' in c and 'optimizer' not in c}
    sd = {k[7:] if k.startswith('module.') else k: v for k, v in c['model'].items()}
    model.load_state_dict(sd)  # strict
    return model.cuda().eval(), info


def run_rows(model, rows, root, tta, torch, scale=1.0, limit=0, per_image=None):
    from PIL import Image
    acc = {k: [] for k in METRICS}
    with torch.no_grad():
        for i, (rgb, dep, f) in enumerate(rows[:limit] if limit else rows):
            img = np.asarray(Image.open(os.path.join(root, './' + rgb.lstrip('/'))), dtype=np.float32) / 255.0
            x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1)).float()[None].cuda()
            focal = torch.tensor([float(f)]).cuda()
            d = model(x, focal)[-1]
            if tta:
                d = 0.5 * (d + torch.flip(model(torch.flip(x, [3]), focal)[-1], [3]))
            pred = d[0, 0].cpu().numpy() * scale
            pred = (pred * 1000.0).astype(np.uint16).astype(np.float32) / 1000.0  # PNG round trip as bts_test + eval_with_pngs
            pred[pred < 1e-3] = 1e-3; pred[pred > 10] = 10; pred[np.isinf(pred)] = 10
            gt = np.asarray(Image.open(os.path.join(root, './' + dep.lstrip('/'))), dtype=np.float32) / 1000.0
            gt[np.isinf(gt)] = 0; gt[np.isnan(gt)] = 0
            m = (gt > 1e-3) & (gt < 10); e = np.zeros_like(m); e[45:471, 41:601] = True; m &= e
            for k, v in compute_errors(gt[m], pred[m]).items():
                acc[k].append(float(v))
            if i % 200 == 0:
                print('  ', i, flush=True)
    if per_image is not None:  # [port] expose per-image values for paired statistics
        per_image.update({k: np.array(v, np.float32) for k, v in acc.items()})
    return {k: float(np.mean(np.array(v, np.float32))) for k, v in acc.items()}, len(acc['d1'])


def find_final(run_root):
    """FINAL checkpoint record from the single-GPU acceptance file or the original session receipt."""
    acc = sorted(run_root.glob('ACCEPTANCE_*_1GPU.json'))
    if acc:
        a = json.loads(acc[0].read_text())
        assert a['status'] == 'ACCEPTED_1GPU', ('run not accepted', acc[0].name, a['status'])
        return a['run_id'], a['final_checkpoint'], acc[0].name
    rec = json.loads((run_root / 'session_receipt.json').read_text())
    assert sha(run_root / rec['session_receipt']) == rec['session_receipt_sha256'], 'session receipt drift'
    srec = json.loads((run_root / rec['session_receipt']).read_text())
    return rec['run_id'], srec['final'], 'session_receipt.json'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-root', required=True, type=Path, help='<OUT>/<run_id> of src/run_local.py (or a harvested Kaggle run dir)')
    ap.add_argument('--seed', required=True, type=int)
    ap.add_argument('--test-root', required=True, type=Path, help='official_splits/test (<scene>/rgb_*.jpg, sync_depth_*.png)')
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--arm', default='C0', choices=sorted(ARM))
    ap.add_argument('--module', type=Path, default=None, help='model module (default payloads/C0_s<seed>/code/bts.py)')
    ap.add_argument('--ckpt-dir', type=Path, default=None, help='dir holding the checkpoints if moved; sha still checked')
    ap.add_argument('--rows', default='ema_tta,ema,final_tta,final')
    a = ap.parse_args()
    lst, lsha, n_rows = OFFICIAL_LIST
    assert sha(lst) == lsha, 'list drift'
    rows = [l.split() for l in open(lst) if l.strip()]
    assert len(rows) == n_rows, len(rows)
    assert not a.out.exists(), 'result already exists: the official test is used ONCE per run'
    module = a.module or (REPO / 'payloads' / 'C0_s{}'.format(a.seed) / 'code' / 'bts.py')
    run_id, final, receipt = find_final(a.run_root)
    assert final and final['name'].startswith('model-final-step'), 'no FINAL in the receipt'
    assert final['step'] == FINAL_STEP, ('FINAL step', final['step'])
    ck_dir = a.ckpt_dir or (a.run_root / run_id)
    fpath = ck_dir / final['name']
    assert sha(fpath) == final['sha256'], 'FINAL checkpoint sha != run receipt'
    mod = a.run_root / run_id / (run_id + '.py')
    assert mod.is_file() and sha(mod) == ARM[a.arm][0], 'run module is not the arm model'
    want = [r for r in a.rows.split(',') if r]
    epath = ck_dir / (final['name'] + '-ema')
    os.environ.setdefault('HF_HUB_CACHE', str(REPO / 'weights' / 'hf_hub')); os.environ.setdefault('HF_HUB_OFFLINE', '1')
    import torch
    out = {'schema': 1, 'split': 'official', 'label': 'NYU OFFICIAL TEST (654, Eigen crop, max 10 m) - FINAL only, used once',
           'arm': a.arm, 'class': 'ImageNet-init RepViT-M1.5', 'run_id': run_id, 'seed': a.seed,
           'receipt': receipt, 'list': lst.name, 'list_sha256': lsha, 'script_sha256': sha(__file__),
           'ported_from_sha256': '3323be0f26aa7fd080b872500afeb2f587a370f3841694bc5907784f516f6e37',
           'protocol': 'formal_eval_20261118 equivalent (uint16 PNG round trip, eigen crop, 1e-3..10, per-image mean)',
           'env': {'torch': torch.__version__, 'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None},
           'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'rows': {}}
    ckpts = {'final': (fpath, final['sha256'])}
    if any(r.startswith('ema') for r in want):
        assert epath.is_file(), 'EMA FINAL file missing: ' + str(epath)
        ckpts['ema'] = (epath, sha(epath))
    per = {}
    for which in ('ema', 'final'):
        if not any(r.split('_')[0] == which for r in want):
            continue
        path, s = ckpts[which]
        model, info = load_model(a.arm, module, path, a.seed, torch)
        assert info['seed_ok'] and info['finite'], info
        assert info['global_step'] == final['step'], ('step mismatch', info['global_step'], final['step'])
        assert info['ema'] == (which == 'ema'), ('EMA flag mismatch', which, info)
        for r in want:
            if r.split('_')[0] != which:
                continue
            tta = r.endswith('_tta')
            print(r, flush=True)
            pi = {}
            met, n = run_rows(model, rows, str(a.test_root), tta, torch, per_image=pi)
            per.update({'{}__{}'.format(r, k): v for k, v in pi.items()})
            out['rows'][r] = {'checkpoint': path.name, 'checkpoint_sha256': s, 'global_step': info['global_step'],
                              'ema': which == 'ema', 'flip_tta': tta, 'eval_samples': n, 'metrics': met}
        del model; torch.cuda.empty_cache()
    out['finished_utc'] = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_name(a.out.name + '.tmp'); tmp.write_text(json.dumps(out, indent=1)); os.replace(tmp, a.out)
    np.savez(str(a.out)[:-len('.json')] + '.perimage.npz', names=np.array([r[0] for r in rows]), **per)
    for r, v in out['rows'].items():
        print(r, {k: round(v['metrics'][k], 5) for k in ('abs_rel', 'rms', 'log10', 'd1')})


if __name__ == '__main__':
    main()
