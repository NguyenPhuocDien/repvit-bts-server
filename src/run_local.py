"""Single-GPU (Linux server / Colab) runner for the frozen release payloads in payloads/.

  python src/run_local.py --job MBV3_s20261121 --data /data/nyu --out /runs [--smoke] [--resume-freq 1000]

* verifies every payload file against MANIFEST.json, AUTHORIZATION/config/MANIFEST against RELEASE_CARD.json;
* stages the release code exactly as rvref_full50_runner.py does and REUSES its functions (inspect_lists,
  trainer_args, scan_train_log, inspect_checkpoint, lr_at, stage_run_module) by importing the payload's own runner;
* trains with ddp1gpu_launch.py (2 gloo DDP ranks on one GPU = the 2xT4 batch/BN semantics);
* auto-resumes from <out>/<run_id>/<run_id>/model-latest (re-run the same command after any interruption);
* at the endpoint runs the release FINAL evaluator rvref_dev_eval.py (single GPU, same args file as Kaggle)
  and writes ACCEPTANCE_<job>_1GPU.json.
"""
import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
JOBS = json.loads((PKG / 'configs' / 'jobs.json').read_text(encoding='utf-8'))
LAUNCH = Path(__file__).resolve().parent / 'ddp1gpu_launch.py'
TRAIN_LINE = re.compile(r'\[epoch\]\[s/s_per_e/gs\]: \[(\d+)\]\[(\d+)/(\d+)/(\d+)\]')


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(8 << 20), b''):
            h.update(c)
    return h.hexdigest()


def save(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, default=str) + '\n', encoding='utf-8')
    os.replace(tmp, path)


def payload_file(payload, rel, weights_root):
    if rel.startswith('weights/'):
        return Path(weights_root) / rel[len('weights/'):]
    return payload / rel


def verify_payload(job, weights_root):
    spec = JOBS[job]
    payload = PKG / 'payloads' / job
    card = json.loads((payload / 'RELEASE_CARD.json').read_text(encoding='utf-8'))
    man = json.loads((payload / 'MANIFEST.json').read_text(encoding='utf-8'))
    bad = [rel for rel, exp in man['files'].items()
           if not payload_file(payload, rel, weights_root).is_file() or sha(payload_file(payload, rel, weights_root)) != exp]
    assert not bad, 'MANIFEST mismatch (run tools/fetch_weights.py?): {}'.format(bad)
    assert sha(payload / 'MANIFEST.json') == card['payload_manifest_sha256'] == spec['manifest_sha256'], 'manifest pin'
    assert sha(payload / 'AUTHORIZATION.json') == card['authorization_sha256'], 'authorization pin'
    assert sha(payload / 'config/variant_config.json') == card['config_sha256'], 'config pin'
    for rel, exp in card['code_sha256'].items():
        assert man['files'][rel] == exp, 'card/manifest code pin ' + rel
    return payload, card, man


def load_runner(payload):
    spec = importlib.util.spec_from_file_location('release_runner', payload / 'code/rvref_full50_runner.py')
    r = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(r)
    return r


def stage_code(runner, payload, man, cfg, stage):
    stage.mkdir(parents=True, exist_ok=True)
    for f in list(runner.CODE_FILES) + list(cfg.get('extra_code', [])):
        shutil.copyfile(payload / 'code' / f, stage / f)
        assert sha(stage / f) == man['files']['code/' + f], 'stage drift ' + f
    for alias, src in runner.STAGE_ALIASES.items():
        shutil.copyfile(stage / src, stage / alias)
    shutil.copyfile(LAUNCH, stage / LAUNCH.name)


def one_gpu_args(args_file, cfg, resume_freq):
    """Release args -> 1-GPU/2-rank args. Returns the list of changed lines (recorded in the receipt)."""
    t = cfg['trainer']
    assert t['global_batch'] == 16 and t['per_rank_batch'] == 8 and t['gpus'] == 2
    lines = Path(args_file).read_text(encoding='utf-8').splitlines()
    out, changes = [], []
    for ln in lines:
        if ln.strip() == '--multiprocessing_distributed':
            changes.append({'removed': ln})
            continue
        if ln.startswith('--batch_size '):
            new = '--batch_size {}'.format(t['per_rank_batch'])
            changes.append({'from': ln, 'to': new})
            ln = new
        if ln.startswith('--resume_freq ') and resume_freq and int(ln.split()[1]) != resume_freq:
            new = '--resume_freq {}'.format(resume_freq)
            changes.append({'from': ln, 'to': new})
            ln = new
        out.append(ln)
    out.append('--dist_backend gloo')
    changes.append({'added': '--dist_backend gloo'})
    p = Path(str(args_file).replace('.txt', '_1gpu.txt'))
    p.write_text('\n'.join(out) + '\n', encoding='utf-8')
    return p, changes


class VramPoll(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, threading.Event()

    def run(self):
        while not self.stop.is_set():
            try:
                r = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=10)
                used, total = [int(x) for x in r.stdout.strip().splitlines()[0].split(',')]
                self.peak, self.total = max(self.peak, used), total
            except Exception:
                pass
            self.stop.wait(2)


def run_proc(cmd, log, cwd, env, wall=None):
    """Run, tee to log with monotonic stamps of training lines. Returns rc, [(t, gs)]."""
    stamps = []
    t0 = time.monotonic()
    with open(log, 'a', encoding='utf-8') as f:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        last = 0
        for line in p.stdout:
            f.write(line)
            m = TRAIN_LINE.search(line)
            if m:
                stamps.append((time.monotonic() - t0, int(m.group(4))))
            if not m or time.monotonic() - last > 60:
                print(line, end='', flush=True)
                last = time.monotonic() if m else last
            if wall and time.monotonic() - t0 > wall + 600:
                p.kill()
        rc = p.wait()
    return rc, stamps


def rate(stamps, skip=20):
    s = stamps[skip:] if len(stamps) > skip + 5 else stamps
    if len(s) < 2 or s[-1][0] <= s[0][0]:
        return None
    return (s[-1][1] - s[0][1]) / (s[-1][0] - s[0][0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--job', required=True, choices=sorted(j for j in JOBS if not j.startswith('_')))
    ap.add_argument('--data', required=True, help='dataset root that contains sync/sync/ (npdnguyen/bts-nyuv2-full-training)')
    ap.add_argument('--out', required=True, help='output root (persistent disk / Google Drive on Colab)')
    ap.add_argument('--weights', default=str(PKG / 'weights'), help='dir holding hf_hub/ (tools/fetch_weights.py)')
    ap.add_argument('--smoke', action='store_true', help='~3 min: peak VRAM, steps/s, ETA; separate output dir')
    ap.add_argument('--smoke-seconds', type=int, default=150)
    ap.add_argument('--resume-freq', type=int, default=0, help='model-latest every N steps (0 = release value 1000)')
    ap.add_argument('--num-threads', type=int, default=0, help='DataLoader workers PER RANK (0 = release value 4)')
    ap.add_argument('--skip-asset-check', action='store_true')
    o = ap.parse_args()

    payload, card, man = verify_payload(o.job, o.weights)
    cfg = json.loads((payload / 'config/variant_config.json').read_text(encoding='utf-8'))
    if o.num_threads:
        cfg['trainer']['num_threads'] = o.num_threads
    runner = load_runner(payload)
    endpoint = cfg['session']['endpoint_updates']
    root = Path(o.out) / (cfg['run_id'] + ('_SMOKE' if o.smoke else ''))
    if o.smoke and root.exists():
        shutil.rmtree(root)
    root.mkdir(parents=True, exist_ok=True)
    stage = root / 'code_stage'
    stage_code(runner, payload, man, cfg, stage)
    sys.path.insert(0, str(stage))
    import torch
    import timm
    env_rec = {'torch': torch.__version__, 'timm': timm.__version__, 'cuda': torch.cuda.is_available(),
               'device': torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               'release_env': {'torch': '2.11.0+cu130', 'timm': '1.0.30', 'devices': ['Tesla T4', 'Tesla T4']}}
    env_rec['env_matches_release'] = env_rec['torch'] == '2.11.0+cu130' and env_rec['timm'] == '1.0.30'
    if not env_rec['env_matches_release']:
        print('[WARN] env differs from release pins:', env_rec, flush=True)
    assert env_rec['cuda'], 'CUDA GPU required'
    info = runner.inspect_lists(cfg, payload, Path(o.data), check_assets=not o.skip_asset_check)
    save(root / 'DATA_INTEGRITY.json', info)
    env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF=os.environ.get('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True'), HF_HUB_CACHE=str((Path(o.weights) / 'hf_hub').resolve()), HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1',
               TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1', PYTHONDONTWRITEBYTECODE='1')
    run = root / cfg['run_id']
    final_name = 'model-final-step{}'.format(endpoint)
    ledger = root / 'LOCAL_SESSIONS.jsonl'

    # ---- training sessions (auto-resume) ----
    k = sum(1 for _ in ledger.open()) + 1 if ledger.is_file() else 1
    while not (run / final_name).is_file():
        latest = run / 'model-latest'
        start = 0
        if latest.is_file():
            ins = runner.inspect_checkpoint(latest, cfg['seed'])
            assert all(ins['checks'].values()), ('model-latest invalid', ins['checks'])
            start = ins['step']
            runner.stage_run_module(run, cfg['run_id'], stage / 'bts.py', man['files']['code/bts.py'])
            if (run / 'STOP_REASON.json').is_file():
                (run / 'STOP_REASON.json').rename(run / 'STOP_REASON.session{}.json'.format(k - 1))
        wall = o.smoke_seconds if o.smoke else 10 ** 7
        cmd, af = runner.trainer_args(cfg, stage, root, info, 29671 + 2 * (k % 50), endpoint - start, wall,
                                      resume=latest if start else None, session=k)
        af1, changes = one_gpu_args(af, cfg, o.resume_freq)
        log = root / 'train_session{}.log'.format(k)
        r1 = root / 'train_session{}_rank1.log'.format(k)
        vp = VramPoll()
        vp.start()
        t0 = time.time()
        rc, stamps = run_proc([sys.executable, '-u', str(stage / LAUNCH.name), str(af1), '--rank1-log', str(r1)],
                              log, stage, env, wall if o.smoke else None)
        vp.stop.set()
        scan = runner.scan_train_log(log)
        spe = int(scan['first'][2]) if scan['first'] else None
        rec = {'session': k, 'start_step': start, 'rc': rc, 'elapsed_s': time.time() - t0, 'args_file': af1.name,
               'args_sha256': sha(af1), 'args_changes_vs_release': changes, 'scan': scan,
               'steps_per_epoch': spe, 'steps_per_epoch_expected': cfg['trainer']['expected_steps_per_epoch'],
               'peak_vram_mib_nvidia_smi': vp.peak, 'steps_per_s': rate(stamps), 'env': env_rec}
        if scan['first']:
            rec['lr_first_ok'] = abs(float(scan['first'][4]) - runner.lr_at(cfg, start, spe)) < 1e-11
        if start:
            txt = log.read_text(encoding='utf-8', errors='replace') + (r1.read_text(encoding='utf-8', errors='replace') if r1.is_file() else '')
            rec['resume_loaded_both_ranks'] = re.findall(r"Loaded checkpoint '.*' \(global_step (\d+)\)", txt) == [str(start)] * 2
        with ledger.open('a', encoding='utf-8') as f:
            f.write(json.dumps(rec, default=str) + '\n')
        if o.smoke:
            sps = rec['steps_per_s']
            res = {'job': o.job, 'rc': rc, 'peak_vram_mib': vp.peak, 'gpu_total_mib': getattr(vp, 'total', None),
                   'steps_per_s': sps, 'steps_done': scan['count'], 'steps_per_epoch': spe,
                   'endpoint_updates': endpoint,
                   'eta_hours_full_run': (endpoint / sps / 3600) if sps else None,
                   'model_latest_written': (run / 'model-latest').is_file(),
                   'losses_finite': scan['nonfinite_loss_lines'] == 0, 'env': env_rec}
            save(root / 'SMOKE_RESULT.json', res)
            print('[SMOKE] ' + json.dumps(res), flush=True)
            return 0 if rc == 0 and scan['count'] > 0 else 3
        if rc != 0 or scan['nonfinite_loss_lines'] or not scan['contiguous']:
            print('[HOLD] session {} failed: rc={} scan={}'.format(k, rc, scan), flush=True)
            return 3
        k += 1
        if k > 50:
            return 3

    # ---- FINAL evaluator (release rvref_dev_eval.py, single GPU, same args as Kaggle) ----
    final = runner.inspect_checkpoint(run / final_name, cfg['seed'])
    ev_out = root / 'FINAL_DEV_EVAL.json'
    if not ev_out.is_file():
        cmd, af = runner.trainer_args(cfg, stage, root, info, 0, 0, 0, resume=run / final_name, session=k, eval_only=True)
        cmd = cmd[:3] + ['--args-file', cmd[3], '--out', str(ev_out), '--expected-step', str(endpoint),
                         '--expected-sha', final['sha256']]
        rc, _ = run_proc(cmd, root / 'dev_eval.log', stage, dict(env, CUDA_VISIBLE_DEVICES=env.get('CUDA_VISIBLE_DEVICES', '0')))
    dev = json.loads(ev_out.read_text()) if ev_out.is_file() else None
    sessions = [json.loads(s) for s in ledger.read_text(encoding='utf-8').splitlines() if s.strip()] if ledger.is_file() else []
    checks = {
        'payload_manifest_verified': True,
        'final_checkpoint_valid': final['step'] == endpoint and all(final['checks'].values()),
        'steps_per_epoch_all_sessions': all(s['steps_per_epoch'] == s['steps_per_epoch_expected'] for s in sessions),
        'train_logs_contiguous_finite': all(s['scan']['contiguous'] and s['scan']['nonfinite_loss_lines'] == 0 for s in sessions),
        'resume_loaded_both_ranks': all(s.get('resume_loaded_both_ranks', True) for s in sessions),
        'lr_continuity': all(s.get('lr_first_ok', True) for s in sessions),
        'total_logged_updates_eq_endpoint': sum(s['scan']['count'] for s in sessions) >= endpoint,
        'final_dev_eval_valid': bool(dev) and dev['optimizer_updates_completed'] == endpoint
            and dev['checkpoint_sha256'] == final['sha256'] and dev['eval_samples'] == info['dev_rows']
            and all(math.isfinite(x) for x in dev['metrics'].values()),
    }
    acc = {'schema': 1, 'job': o.job, 'run_id': cfg['run_id'], 'experiment_id': cfg['experiment_id'],
           'status': 'ACCEPTED_1GPU' if all(checks.values()) else 'HOLD',
           'platform': 'single-GPU 2-rank gloo DDP (repvit-bts-server)', 'checks': checks,
           'final_checkpoint': {'name': final_name, 'sha256': final['sha256'], 'step': final['step']},
           'final_dev_eval': dev, 'release_card_pins': {k2: card[k2] for k2 in ('payload_manifest_sha256', 'config_sha256', 'authorization_sha256')},
           'deviations_vs_release': JOBS['_deviations'], 'release_deviations': cfg['deviations'],
           'sessions': len(sessions), 'env': env_rec,
           'primary_endpoint_note': cfg.get('primary_endpoint', 'dev FINAL (d15 screen)')}
    save(root / 'ACCEPTANCE_{}_1GPU.json'.format(o.job), acc)
    print('[ACCEPTANCE] {} {}'.format(acc['status'], json.dumps(checks)), flush=True)
    return 0 if acc['status'] == 'ACCEPTED_1GPU' else 3


if __name__ == '__main__':
    sys.exit(main())
