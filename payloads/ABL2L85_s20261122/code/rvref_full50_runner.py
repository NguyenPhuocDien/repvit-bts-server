"""RV-REF Full50 confirmation session runner (card 22; arms C0 / V / GV; one job = one arm x seed).

Adapted from analysis_outputs/repvit_first_screen_20261114/tools/screen_runner_rf.py (768d45b1..., the proven
multi-session screen runner incl. cross-session resumes) for the RV-REF trainer copy `bts_main_rvref.py`
(E1_repvit bts_main.py 6f8b60eb + 4 [RVREF-RF] lines). Differences from the screen runner:
  * endpoint = the full RV-REF horizon: 50 epochs x 6058 updates = 302,900 (RV-REF NYU train list, 24,231 rows);
  * NO online eval during training (RV-REF-DEV-02 is not repeated; the official test split is never mounted
    or referenced); periodic `model-<N>` saving disabled with --save_freq 10**9 (RV-REF had none either);
  * at the endpoint the trainer itself writes `model-final-step302900` (E1/D6). The runner runs ONE dev
    diagnostic eval of that final file (rvref_dev_eval.py; dev rows are inside the training list);
  * E1 checkpoints carry no restart_evidence metadata: checks use global_step / seed / Adam step;
  * the payload is account-agnostic (cross-account resume): the authorization lists allowed accounts and
    the payload slug; the handoff dataset may live on another account than session 1.

One invocation = one Kaggle 2xT4 session:
  session 1  : ImageNet init, train until 302,900 or the trainer's coordinated wallclock stop;
  session k>1: verify the mounted handoff (HANDOFF_SHA256.json pinned by the kernel), copy it physically,
               stage <run_id>.py next to model-latest, resume with --max_steps_this_session = endpoint - step.
Status: ENDPOINT_REACHED | STOPPED_RESUMABLE | ENDPOINT_EVAL_PENDING (exit 0) | HOLD_FAIL (exit 3).
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

CODE_FILES = ['bts.py', 'bts_main_rvref.py', 'bts_dataloader_rf.py', 'rvref_loss_hooks.py', 'losses.py',
              'aug_geometry.py', 'distributed_sampler_no_evenly_divisible.py', 'rvref_dev_eval.py']
# bts_main_rvref.main() snapshots 'bts.py', 'bts_main.py', 'bts_dataloader.py' from its cwd on a fresh start;
# byte-identical aliases make the snapshot the code that actually ran.
STAGE_ALIASES = {'bts_main.py': 'bts_main_rvref.py', 'bts_dataloader.py': 'bts_dataloader_rf.py'}
RESUMABLE = ('STOPPED_RESUMABLE', 'ENDPOINT_EVAL_PENDING')
OK_STATUSES = ('ENDPOINT_REACHED',) + RESUMABLE
ARMS = {'C0': (0, 0), 'V': (0, 1), 'GV': (1, 1)}
SAVE_FREQ_OFF = 10 ** 9


class SessionPlanError(RuntimeError):
    pass


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def save(path, obj):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        f.write(json.dumps(obj, indent=2, allow_nan=False, default=str) + '\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def mount(ref, input_root):
    owner, slug = ref.split('/')
    for path in [Path(input_root) / 'datasets' / owner / slug, Path(input_root) / slug]:
        if path.is_dir():
            return path
    raise FileNotFoundError('Dataset mount missing: ' + ref)


def asset(root, filename):
    return Path(root) / ('./' + filename)


def inspect_lists(cfg, payload, data, check_assets=True, h5_root=None):
    out = {}
    for name in ('train', 'dev'):
        spec = cfg['lists'][name]
        path = payload / spec['path']
        assert sha(path) == spec['sha256'], name + ' list SHA drift'
        rows = [s.split() for s in path.read_text().splitlines() if s.strip()]
        assert len(rows) == spec['rows'], (name, len(rows))
        assert all(len(r) == 3 for r in rows), name + ' list format'
        out[name] = rows
    # Card 22: the RV-REF train list CONTAINS every dev row -> dev is an in-train diagnostic.
    train0 = {r[0] for r in out['train']}
    if cfg['lists'].get('dev_relation', 'subset_of_train') == 'subset_of_train':
        assert all(r[0] in train0 for r in out['dev']), 'dev rows expected to be a subset of the RV-REF train list'
    else:  # [D] card 19 screen: scene-held-out dev (factorial split) must be disjoint from train
        assert not any(r[0] in train0 for r in out['dev']), 'held-out dev overlaps train'
    rgb = data / cfg['data']['train_subdir']
    missing = []
    if check_assets:
        for r in out['train']:
            for f in r[:2]:
                if f.startswith('H5::'):  # [C32a] h5 frame under the mounted h5 dataset
                    if h5_root is None or not (Path(h5_root) / f[4:]).is_file():
                        missing.append(f)
                elif not asset(rgb, f).is_file():
                    missing.append(f)
    assert not missing, 'missing assets: {} (first {})'.format(len(missing), missing[:5])
    return {'train_rows': len(out['train']), 'dev_rows': len(out['dev']),
            'train_list': str(payload / cfg['lists']['train']['path']),
            'dev_list': str(payload / cfg['lists']['dev']['path']),
            'train_list_sha256': cfg['lists']['train']['sha256'], 'dev_list_sha256': cfg['lists']['dev']['sha256'],
            'rgb_train': str(rgb), 'dev_relation': cfg['lists'].get('dev_relation', 'subset_of_train (in-train diagnostic)'),
            'official_test_accessed': False}


def plan_session(endpoint, start_step, time_left_s, sc):
    if not (isinstance(start_step, int) and 0 <= start_step <= endpoint):
        raise SessionPlanError('start step {} outside [0, {}]'.format(start_step, endpoint))
    max_steps = endpoint - start_step
    if max_steps == 0:
        if time_left_s < sc['finalize_reserve_seconds'] + sc['endpoint_eval_min_seconds']:
            raise SessionPlanError('insufficient time for the pending dev eval')
        return {'max_steps': 0, 'trainer_wallclock_s': 0, 'eval_only': True}
    wall = min(sc['trainer_wallclock_max_seconds'],
               int(time_left_s - sc['endpoint_eval_reserve_seconds'] - sc['finalize_reserve_seconds']))
    if wall < sc['min_trainer_seconds']:
        raise SessionPlanError('insufficient time for a useful training session ({} s)'.format(wall))
    return {'max_steps': max_steps, 'trainer_wallclock_s': int(wall), 'eval_only': False}


def trainer_args(cfg, stage, out, info, port, max_steps, wallclock, resume=None, session=1, eval_only=False):
    """Write the trainer args file. Training args never carry max_steps_this_session 0 (= unlimited)."""
    t, sc = cfg['trainer'], cfg['session']
    if not eval_only and not (isinstance(max_steps, int) and max_steps > 0):
        raise ValueError('max_steps_this_session must be > 0 (0 disables the stop in bts_main_rvref.py)')
    if not eval_only and not (wallclock and wallclock > 0):
        raise ValueError('max_wallclock_seconds must be > 0')
    values = {'mode': 'train', 'model_name': cfg['run_id'], 'encoder': t['encoder'], 'dataset': 'nyu',
              'data_path': info['rgb_train'] + '/', 'gt_path': info['rgb_train'] + '/',
              'filenames_file': info['train_list'], 'log_directory': str(out),
              'batch_size': t['global_batch'], 'num_epochs': t['num_epochs'], 'learning_rate': t['learning_rate'],
              'weight_decay': t['weight_decay'], 'adam_eps': t['adam_eps'], 'num_threads': t['num_threads'],
              'input_height': t['input_height'], 'input_width': t['input_width'], 'max_depth': t['max_depth'],
              'degree': t['degree'], 'dist_url': 'tcp://127.0.0.1:' + str(port),
              'log_freq': sc['log_freq'], 'resume_freq': sc['resume_freq'], 'save_freq': SAVE_FREQ_OFF,
              'seed': cfg['seed'],
              'data_path_eval': info['rgb_train'] + '/', 'gt_path_eval': info['rgb_train'] + '/',
              'filenames_file_eval': info['dev_list'],
              'min_depth_eval': t['min_depth_eval'], 'max_depth_eval': t['max_depth_eval'],
              'loss_mode': cfg['loss_mode'], 'lambda_grad': cfg['lambda_grad'], 'lambda_vnl': cfg['lambda_vnl'],
              'vnl_triplets': cfg['vnl_triplets'], 'experiment_id': cfg['experiment_id']}
    if cfg.get('accum_steps', 1) > 1:  # [ACC] CBX@batch16 gradient accumulation
        values['accum_steps'] = cfg['accum_steps']
    if t.get('variance_focus', 0.85) != 0.85:  # [VF] card 29: SILog lambda (Eigen et al. NIPS 2014 used 0.5); 0.85 arms keep the trainer default
        values['variance_focus'] = t['variance_focus']
    if cfg.get('encoder_lr_scale', 1.0) != 1.0:  # [C31] discriminative LR for the dav2s ViT
        values['encoder_lr_scale'] = cfg['encoder_lr_scale']
    if cfg.get('h5'):  # [C32a] h5 root for 'H5::' list entries (same args file for train and dev eval)
        values['h5_root'] = info['h5_root']
    if cfg.get('h5_pseudo'):  # [C47]
        values['h5_pseudo_root'] = info['h5_pseudo_root']
    if t.get('total_updates'):  # [C48] schedule/endpoint in updates
        values['total_updates'] = int(t['total_updates'])
    if cfg.get('ema_decay'):  # [C27] EMA weights (trainer --ema_decay); saved as model-final-step*-ema
        values['ema_decay'] = cfg['ema_decay']
    if cfg.get('lds'):  # [LDS] card 30: write the pinned bucket weights next to the args file
        lw = Path(out) / 'lds_bucket_weights.json'
        lw.write_text(json.dumps({'bucket_weights': cfg['lds']['bucket_weights']}), encoding='utf-8')
        values['lds_weights_file'] = str(lw)
    if cfg.get('bts_size'):  # [A1S] card 28 slim decoder; same args file drives train and dev eval
        values['bts_size'] = cfg['bts_size']
    if cfg.get('lambda_bins'):  # [IEB] card 25
        values['lambda_bins'] = cfg['lambda_bins']
    if info.get('init_weights') and not eval_only:  # [C32] ignored by the trainer when resuming (--checkpoint_path)
        values['init_weights'] = info['init_weights']
    if cfg.get('img_scale'):  # [S36] card 36
        values['lambda_img_scale'] = cfg['img_scale']['lambda']
    if cfg.get('distill'):  # [D] card 19
        values.update({'teacher_path': info['teacher_root'] + '/', 'lambda_distill': cfg['distill']['lambda_distill']})
        if cfg['distill'].get('kd_mode'):  # [K35] card 35; absent = card-19 silog term
            values['kd_mode'] = cfg['distill']['kd_mode']
    flags = list(t['flags'])
    assert 'do_online_eval' not in flags, 'card 22: no online eval during training'
    if eval_only:
        flags = [f for f in flags if f != 'multiprocessing_distributed']
    else:
        values.update({'max_wallclock_seconds': int(wallclock), 'max_steps_this_session': int(max_steps)})
    if resume:
        values['checkpoint_path'] = str(resume)
    lines = ['--{} {}'.format(k, v) for k, v in values.items()] + ['--' + f for f in flags]
    name = 'args_dev_eval_session{}.txt'.format(session) if eval_only else 'args_session{}.txt'.format(session)
    args_file = Path(out) / name
    args_file.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    script = 'rvref_dev_eval.py' if eval_only else 'bts_main_rvref.py'
    return [sys.executable, '-u', str(Path(stage) / script), str(args_file)], args_file


def run_logged(cmd, log, cwd, env, deadline):
    import signal
    import threading
    start = time.monotonic()
    timed_out = False
    with Path(log).open('w', encoding='utf-8') as f:
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                             bufsize=1, start_new_session=True)

        def watchdog():
            nonlocal timed_out
            while p.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    return
                time.sleep(2)
        threading.Thread(target=watchdog, daemon=True).start()
        last_echo = 0
        for line in p.stdout:
            f.write(line)
            f.flush()
            echo = any(tok in line for tok in ['Computing errors', '[E1] clean stop', '[E1-SEED]', 'Traceback',
                                               'Error', 'NaN', 'Loaded checkpoint', 'Saved resume', '[RVREF-DEV]'])
            if not echo and '[epoch][s/s_per_e/gs]' in line and time.monotonic() - last_echo > 600:
                echo, last_echo = True, time.monotonic()  # progress heartbeat for `kaggle kernels logs -f`
            if echo:
                print(line, end='', flush=True)
        rc = p.wait()
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    return rc, timed_out, time.monotonic() - start


def inspect_checkpoint(path, seed):
    import torch
    c = torch.load(path, map_location='cpu', weights_only=False)
    res = {'path': str(path), 'name': Path(path).name, 'sha256': sha(path), 'bytes': Path(path).stat().st_size,
           'step': int(c['global_step']), 'checks': {}}
    ck = res['checks']
    ck['seed'] = c.get('seed') == seed
    ck['model_finite'] = all(bool(torch.isfinite(v).all()) for v in c['model'].values()
                             if torch.is_tensor(v) and v.is_floating_point())
    states = c['optimizer']['state']
    ck['optimizer_state_nonempty'] = len(states) > 0
    ck['optimizer_state_finite'] = all(bool(torch.isfinite(v).all()) for s in states.values()
                                       for v in s.values() if torch.is_tensor(v) and v.is_floating_point())
    steps = sorted({int(float(s['step'])) for s in states.values() if 'step' in s})
    res['adam_step_max'] = steps[-1] if steps else None
    ck['adam_step_max_eq_global_step'] = bool(steps) and steps[-1] == int(c['global_step'])
    return res


class KaggleAdapter:
    """Real side effects. Tests replace this with a fake (no GPU, no subprocess trainer)."""

    def gpu_env(self):
        import torch
        import timm
        assert torch.cuda.device_count() == 2, 'need exactly 2 GPUs'
        devices = [torch.cuda.get_device_name(i) for i in range(2)]
        assert all('T4' in d for d in devices), devices
        return {'torch': torch.__version__, 'timm': timm.__version__, 'devices': devices}

    def run_trainer(self, cmd, log, cwd, env, deadline):
        return run_logged(cmd, log, cwd, env, deadline)

    def run_dev_eval(self, cmd, log, cwd, env, deadline):
        return run_logged(cmd, log, cwd, dict(env, CUDA_VISIBLE_DEVICES='0'), deadline)

    def inspect(self, path, seed):
        return inspect_checkpoint(path, seed)


TRAIN_LINE = re.compile(r'\[epoch\]\[s/s_per_e/gs\]: \[(\d+)\]\[(\d+)/(\d+)/(\d+)\], lr: ([0-9.]+), loss: ([-+]?(?:nan|inf|[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))', re.I)  # 2026-11-17: rank-interleaved lines (no newline) were miscounted as non-finite


def scan_train_log(log):
    first = last = None
    count, contiguous, prev, nonfinite = 0, True, None, 0
    with Path(log).open(encoding='utf-8', errors='replace') as f:
        for line in f:
            m = TRAIN_LINE.search(line)
            if not m:
                continue
            g = m.groups()
            gs = int(g[3])
            if first is None:
                first = g
            if prev is not None and gs != prev + 1:
                contiguous = False
            try:
                if not math.isfinite(float(g[5])):
                    nonfinite += 1
            except ValueError:
                nonfinite += 1
            prev, last = gs, g
            count += 1
    return {'first': first, 'last': last, 'count': count, 'contiguous': contiguous, 'nonfinite_loss_lines': nonfinite}


def lr_at(cfg, gs, steps_per_epoch):
    t = cfg['trainer']
    lr = float(t['learning_rate'])
    end = 0.1 * lr  # E1 default --end_learning_rate -1
    total = int(t.get('total_updates') or int(t['num_epochs']) * steps_per_epoch)  # [C48] fixed update budget when set
    return (lr - end) * (1 - gs / total) ** 0.9 + end


def summarize_parts(path):
    if not Path(path).is_file():
        return None
    rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
    keys = sorted({k for r in rows for k in r if k != 'global_step'})
    return {'rows': len(rows), 'all_finite': all(math.isfinite(r[k]) for r in rows for k in keys if k in r),
            'keys': keys, 'first': rows[0] if rows else None, 'last': rows[-1] if rows else None}


def stage_run_module(run_dir, run_id, bts_src, bts_sha):
    """S006/S007 lesson: the trainer imports <ckpt dir>/<run_id>.py on resume; it must be the F1 bts.py."""
    mod = Path(run_dir) / (run_id + '.py')
    if mod.is_file():
        if sha(mod) != bts_sha:
            raise RuntimeError('run module {} differs from code/bts.py'.format(mod))
        return 'present_verified'
    shutil.copyfile(bts_src, mod)
    if sha(mod) != bts_sha:
        raise RuntimeError('run module staging hash mismatch')
    return 'staged_from_code_bts'


def stage_handoff_in(handoff, out_run_dir, run_id, expected_handoff_sha, session_index, endpoint):
    handoff = Path(handoff)
    pins_path = handoff / 'HANDOFF_SHA256.json'
    if sha(pins_path) != expected_handoff_sha:
        raise RuntimeError('handoff manifest SHA mismatch')
    pins = json.loads(pins_path.read_text(encoding='utf-8'))
    for name, expected in pins.items():
        if sha(handoff / name) != expected:
            raise RuntimeError('handoff drift: ' + name)
    prior = json.loads((handoff / 'session_receipt.json').read_text(encoding='utf-8'))
    if prior['run_id'] != run_id:
        raise RuntimeError('handoff belongs to another run')
    if prior['status'] == 'HOLD_FAIL' and 'RECLASSIFY_HOLD_FAIL.json' in pins:
        # 2026-11-17 (card 22 DEV-06): audited log-scan false positive; the pinned reclassification must name
        # train_log_losses_finite as the only failed check and a clean rescan.
        rc_ = json.loads((handoff / 'RECLASSIFY_HOLD_FAIL.json').read_text(encoding='utf-8'))
        if not (rc_.get('to') == 'STOPPED_RESUMABLE' and rc_.get('failed_checks') == ['train_log_losses_finite']
                and rc_.get('rescan', {}).get('nonfinite_loss_lines') == 0 and rc_.get('rescan', {}).get('contiguous') is True):
            raise RuntimeError('handoff HOLD_FAIL reclassification invalid')
    elif prior['status'] not in RESUMABLE:
        raise RuntimeError('handoff status {} is not resumable'.format(prior['status']))
    if prior['session_index'] + 1 != session_index:
        raise RuntimeError('session index {} does not follow handoff session {}'.format(session_index, prior['session_index']))
    if not 0 < prior['latest']['step'] <= endpoint:
        raise RuntimeError('handoff step outside the training window')
    ckpt_name = '{}/{}'.format(run_id, prior['latest']['name'])
    if pins.get(ckpt_name) != prior['latest']['sha256']:
        raise RuntimeError('handoff checkpoint is not the one recorded in its receipt')
    out_run_dir = Path(out_run_dir)
    out_run_dir.mkdir(parents=True, exist_ok=False)
    for name in pins:
        if not name.startswith(run_id + '/'):
            continue
        dst = out_run_dir.parent / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(handoff / name, dst)  # physical copy, never a link
        if sha(dst) != pins[name]:
            raise RuntimeError('handoff copy mismatch: ' + name)
    stop = out_run_dir / 'STOP_REASON.json'
    if stop.is_file():
        stop.rename(out_run_dir / 'STOP_REASON.session{}.json'.format(prior['session_index']))
    return prior, pins


def classify(fails, reached, eval_ok, eval_attempted):
    if fails:
        return 'HOLD_FAIL'
    if reached and eval_ok:
        return 'ENDPOINT_REACHED'
    if reached and not eval_attempted:
        return 'ENDPOINT_EVAL_PENDING'
    if reached:
        return 'HOLD_FAIL'
    return 'STOPPED_RESUMABLE'


def main(argv=None, adapter=None, working_root='/kaggle/working', input_root='/kaggle/input', check_assets=True):
    entry = time.monotonic()
    adapter = adapter or KaggleAdapter()
    ap = argparse.ArgumentParser()
    ap.add_argument('--payload-ref', required=True)
    ap.add_argument('--authorization-sha', required=True)
    ap.add_argument('--config-sha', required=True)
    ap.add_argument('--deadline-seconds', type=int, required=True, help='hard cap from runner entry')
    ap.add_argument('--session-index', type=int, required=True)
    ap.add_argument('--account', required=True)
    ap.add_argument('--resume-ref', default='')
    ap.add_argument('--handoff-sha', default='')
    args = ap.parse_args(argv)
    deadline = entry + args.deadline_seconds
    payload = mount(args.payload_ref, input_root)
    manifest = json.loads((payload / 'MANIFEST.json').read_text())
    for name, expected in manifest['files'].items():
        assert sha(payload / name) == expected, 'payload drift: ' + name
    assert sha(payload / 'AUTHORIZATION.json') == args.authorization_sha, 'authorization mismatch'
    cfg_path = payload / 'config/variant_config.json'
    assert sha(cfg_path) == args.config_sha == manifest['files']['config/variant_config.json'], 'config mismatch'
    auth = json.loads((payload / 'AUTHORIZATION.json').read_text())
    cfg = json.loads(cfg_path.read_text())
    sc = cfg['session']
    assert auth['mode'] == 'rvref_full50_confirm' and auth['run_id'] == cfg['run_id'] and auth['job'] == cfg['job']
    assert auth['full50_training_authorized'] is True and auth['official_test_during_training'] is False
    owner, slug = args.payload_ref.split('/')
    assert slug == auth['code_slug'] and owner == args.account and owner in auth['allowed_accounts'], 'payload/account'
    assert auth['payload_manifest_sha256'] == sha(payload / 'MANIFEST.json')
    assert auth['endpoint_updates'] == sc['endpoint_updates']
    assert args.deadline_seconds <= auth['wallclock_cap_seconds']
    assert 1 <= args.session_index <= sc['max_sessions'], 'session index outside the authorised range'
    assert bool(args.resume_ref) == (args.session_index > 1) == bool(args.handoff_sha), 'resume arguments inconsistent'
    g, v = ARMS[cfg['loss_mode']]
    for on, key in ((g, 'lambda_grad'), (v, 'lambda_vnl')):
        val = cfg[key]
        assert isinstance(val, (int, float)) and math.isfinite(val) and ((val > 0) if on else (val == 0)), key
    assert manifest['files']['code/bts.py'] == cfg['model_source']['sha256'], 'model source is not the pinned bts.py (F1 or card-25 IEB)'

    k = args.session_index
    out = Path(working_root) / cfg['run_id']
    out.mkdir(parents=True, exist_ok=False)
    stage = out / 'code_stage'
    stage.mkdir()
    for f in CODE_FILES:
        shutil.copyfile(payload / 'code' / f, stage / f)
        assert sha(stage / f) == manifest['files']['code/' + f], 'stage drift ' + f
    for f in cfg.get('extra_code', []):  # [CBX] model helper modules (e.g. convex_upsample.py), pinned in MANIFEST
        shutil.copyfile(payload / 'code' / f, stage / f)
        assert sha(stage / f) == manifest['files']['code/' + f], 'stage drift ' + f
    for alias, src in STAGE_ALIASES.items():
        shutil.copyfile(stage / src, stage / alias)
        assert sha(stage / alias) == sha(stage / src)
    env = dict(os.environ, HF_HUB_CACHE=str(payload / 'weights/hf_hub'), HF_HUB_OFFLINE='1',
               HF_DATASETS_OFFLINE='1', TOKENIZERS_PARALLELISM='false', OMP_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    os.environ.update({key: env[key] for key in ('HF_HUB_CACHE', 'HF_HUB_OFFLINE', 'OMP_NUM_THREADS')})

    sys.path.insert(0, str(stage))
    import rvref_loss_hooks
    rvref_loss_hooks.validate_args(argparse.Namespace(
        loss_mode=cfg['loss_mode'], lambda_grad=cfg['lambda_grad'], lambda_vnl=cfg['lambda_vnl'],
        vnl_triplets=cfg['vnl_triplets'], dataset='nyu'))

    env_rec = dict(adapter.gpu_env(), payload_manifest_sha256=sha(payload / 'MANIFEST.json'))
    save(out / 'env.json', env_rec)
    data = mount(cfg['data']['ref'], input_root)
    h5_root = None
    if cfg.get('h5'):  # [C32a] NYU h5 frames dataset (rel paths 'train/<scene>/<frame>.h5' under its root)
        h5_root = mount(cfg['h5']['ref'], input_root)
    info = inspect_lists(cfg, payload, data, check_assets=check_assets, h5_root=h5_root)
    if h5_root is not None:
        info['h5_root'] = str(h5_root)
    if cfg.get('h5_pseudo'):  # [C47] teacher pseudo-labels for H5:: rows (replace the in-painted h5 depth); every used label sha-checked
        proot = mount(cfg['h5_pseudo']['ref'], input_root)
        lj = [c for c in [proot, proot / 'labels'] if (c / 'LABELS_SHA256.json').is_file()]
        assert lj and sha(lj[0] / 'LABELS_SHA256.json') == cfg['h5_pseudo']['labels_sha256_json'], 'pseudo-label manifest drift'
        lab = json.loads((lj[0] / 'LABELS_SHA256.json').read_text())
        hits = [c for c in [proot / 'labels', proot / 'labels' / 'labels', proot] if (c / 'train').is_dir()]
        assert hits, 'pseudo-label root not found under ' + str(proot)
        rows_h5 = [l.split()[0][4:] for l in Path(info['train_list']).read_text().splitlines() if l.startswith('H5::')]
        bad = [r for r in rows_h5 if lab.get(r) is None or sha(hits[0] / (r[:-3] + '.png')) != lab[r]]
        assert rows_h5 and not bad, 'pseudo-labels missing/drift: {} {}'.format(len(bad), bad[:3])
        info['h5_pseudo_root'] = str(hits[0]); info['h5_pseudo_rows'] = len(rows_h5)
    if cfg.get('distill'):  # [D] mount + pin the aligned teacher dataset
        troot = mount(cfg['distill']['teacher_ref'], input_root)
        tman = json.loads((troot / 'TEACHER_MANIFEST.json').read_text())
        assert sha(troot / 'TEACHER_MANIFEST.json') == cfg['distill']['teacher_manifest_sha256'], 'teacher manifest drift'
        sub_ = tman.get('subdir', '')
        probe_rel = [l.split() for l in Path(info['train_list']).read_text().splitlines() if l.strip()][0][1]
        cands = [troot / sub_, troot / sub_ / sub_, troot] + [p.parent for p in troot.rglob(Path(probe_rel).name)][:3]
        hit = [c for c in cands if (c / ('./' + probe_rel)).is_file()]
        assert hit, 'teacher root not found under ' + str(troot)
        info['teacher_root'] = str(hit[0])  # zip extraction layout varies on Kaggle; pick the root holding the files
        if cfg['distill'].get('teacher_rows') is None:
            miss = [r[1] for r in [l.split() for l in Path(info['train_list']).read_text().splitlines() if l.strip()][:200] if not (Path(info['teacher_root']) / ('./' + r[1])).is_file()]
            assert not miss, 'teacher files missing: {}'.format(miss[:3])
        else:  # [C48] partial teacher coverage (trainer --teacher_missing_ok): the covered row count is pinned in the config
            assert 'teacher_missing_ok' in cfg['trainer']['flags']
            cov = sum(1 for r in [l.split() for l in Path(info['train_list']).read_text().splitlines() if l.strip()] if (Path(info['teacher_root']) / ('./' + r[1])).is_file())
            assert cov == cfg['distill']['teacher_rows'], 'teacher coverage {} != pinned {}'.format(cov, cfg['distill']['teacher_rows'])
            info['teacher_rows_covered'] = cov
    if cfg.get('init_weights'):  # [C32] B2: weights-only init from the pinned B1 checkpoint in the payload
        iw = payload / cfg['init_weights']['path']
        assert sha(iw) == manifest['files'][cfg['init_weights']['path']] == cfg['init_weights']['sha256'], 'B1 init weights drift'
        info['init_weights'] = str(iw)
    save(out / 'DATA_INTEGRITY.json', info)

    run = out / cfg['run_id']
    endpoint = sc['endpoint_updates']
    final_name = 'model-final-step{}'.format(endpoint)
    receipt = {'schema': 1, 'gate': 'RVREF_FULL50', 'status': 'RUNNING', 'session_index': k,
               'experiment_id': cfg['experiment_id'], 'run_id': cfg['run_id'], 'job': cfg['job'], 'arm': cfg['arm'],
               'seed': cfg['seed'], 'loss_mode': cfg['loss_mode'],
               'lambdas': {x: cfg[x] for x in ('lambda_grad', 'lambda_vnl')},
               'deviations': cfg['deviations'], 'endpoint_updates': endpoint, 'account': args.account,
               'payload_ref': args.payload_ref, 'resume_ref': args.resume_ref or None, 'env': env_rec, 'data': info,
               'checks': {}, 'failures': [],
               'sha256': {'manifest': sha(payload / 'MANIFEST.json'), 'authorization': args.authorization_sha,
                          'config': args.config_sha, 'code': {f: manifest['files']['code/' + f] for f in CODE_FILES},
                          'lists': {'train': info['train_list_sha256'], 'dev': info['dev_list_sha256']},
                          'weights': {x: v for x, v in manifest['files'].items() if x.startswith('weights/')}},
               'official_test_accessed': False, 'endpoint_reached': False}
    checks, fails = receipt['checks'], receipt['failures']

    def check(name, ok, detail=None):
        checks[name] = {'pass': bool(ok), 'detail': detail}
        if not ok:
            fails.append(name)

    reached, eval_ok, eval_attempted = False, False, False
    latest = final = None
    try:
        if k == 1:
            start_step, prior = 0, None
            receipt['handoff_in'] = None
        else:
            handoff = mount(args.resume_ref, input_root)
            prior, pins = stage_handoff_in(handoff, run, cfg['run_id'], args.handoff_sha, k, endpoint)
            receipt['handoff_in'] = {'ref': args.resume_ref, 'manifest_sha256': args.handoff_sha,
                                     'prior_status': prior['status'], 'prior_step': prior['latest']['step'],
                                     'prior_account': prior.get('account'),
                                     'checkpoint_sha256': prior['latest']['sha256']}
            start_step = prior['latest']['step']
            mod_state = stage_run_module(run, cfg['run_id'], stage / 'bts.py', manifest['files']['code/bts.py'])
            check('resume_module_staged', True, mod_state)
            if prior['status'] == 'STOPPED_RESUMABLE':
                lat0 = adapter.inspect(run / 'model-latest', cfg['seed'])
                check('handoff_checkpoint_valid', lat0['step'] == start_step and all(lat0['checks'].values()),
                      lat0['checks'])
        receipt['global_step_start'] = start_step
        plan = plan_session(endpoint, start_step, deadline - time.monotonic(), sc)
        receipt['plan'] = plan
        stop = None
        if not plan['eval_only']:
            cmd, af = trainer_args(cfg, stage, out, info, 29671 + 2 * k, plan['max_steps'], plan['trainer_wallclock_s'],
                                   resume=(run / 'model-latest') if start_step else None, session=k)
            log = out / 'train_session{}.log'.format(k)
            rc, to, el = adapter.run_trainer(cmd, log, stage, env, deadline - sc['finalize_reserve_seconds'])
            receipt['trainer'] = {'rc': rc, 'hard_timeout': to, 'elapsed_s': el, 'args_file': af.name,
                                  'args_sha256': sha(af), 'max_steps_this_session': plan['max_steps'],
                                  'max_wallclock_seconds': plan['trainer_wallclock_s']}
            check('trainer_exit_0', rc == 0 and not to, {'rc': rc, 'hard_timeout': to})
            text = log.read_text(encoding='utf-8', errors='replace') if log.is_file() else ''
            check('no_nonfinite_abort', 'NaN in loss or Inf in loss occurred' not in text)
            stop_file = run / 'STOP_REASON.json'
            stop = json.loads(stop_file.read_text()) if stop_file.is_file() else None
            receipt['stop_reason'] = stop
            scan = scan_train_log(log) if log.is_file() else {'first': None, 'last': None, 'count': 0,
                                                               'contiguous': False, 'nonfinite_loss_lines': 0}
            receipt['train_log_scan'] = scan
            spe_exp = cfg['trainer']['expected_steps_per_epoch']
            spe = int(scan['first'][2]) if scan['first'] else None
            check('steps_per_epoch', spe == spe_exp, spe)
            check('first_update_gs', scan['first'] is not None and int(scan['first'][3]) == start_step
                  and int(scan['first'][0]) == start_step // spe_exp and int(scan['first'][1]) == start_step % spe_exp,
                  scan['first'])
            if scan['first'] is not None and spe:
                exp_lr = lr_at(cfg, start_step, spe)
                check('lr_continuity_first_update', abs(float(scan['first'][4]) - exp_lr) < 1e-11,
                      {'log': scan['first'][4], 'expected': exp_lr})
            check('train_log_contiguous', scan['contiguous'])
            check('train_log_losses_finite', scan['nonfinite_loss_lines'] == 0, scan['nonfinite_loss_lines'])
            if start_step:
                loaded = re.findall(r"Loaded checkpoint '.*' \(global_step (\d+)\)", text)
                world = int(cfg['trainer']['gpus'])
                check('resume_loaded_step_all_ranks', loaded == [str(start_step)] * world,
                      {'loaded': loaded, 'expected_lines': world})
        latest = adapter.inspect(run / 'model-latest', cfg['seed']) if (run / 'model-latest').is_file() else None
        receipt['latest'] = latest
        check('latest_valid', latest is not None and all(latest['checks'].values()), latest and latest['checks'])
        end_step = latest['step'] if latest else None
        receipt['global_step_end'] = end_step
        receipt['updates_this_session'] = (end_step - start_step) if end_step is not None else None
        reached = end_step == endpoint
        if reached:
            final = adapter.inspect(run / final_name, cfg['seed']) if (run / final_name).is_file() else None
            receipt['final'] = final
            check('final_checkpoint_valid', final is not None and final['step'] == endpoint
                  and all(final['checks'].values()), final and final['checks'])
        if not plan['eval_only'] and latest is not None:
            if reached:
                check('natural_end_no_stop_reason', stop is None, stop)
            else:
                check('stopped_by_wallclock_before_endpoint', stop is not None and stop['reason'] == 'max_wallclock_seconds'
                      and stop['global_step'] == end_step and start_step < end_step < endpoint, stop)
            check('train_log_count', receipt['train_log_scan']['count'] == end_step - start_step,
                  receipt['train_log_scan']['count'])
        if plan['eval_only']:
            check('eval_only_state_at_endpoint', reached, end_step)
        check('no_periodic_or_best_checkpoints',
              not [p.name for p in run.glob('model-*') if p.name not in ('model-latest', final_name)],
              [p.name for p in run.glob('model-*')])
        check('no_online_eval_artifacts', not (out / 'eval').exists())
        parts = summarize_parts(run / 'rvref_loss_parts.jsonl')
        receipt['loss_parts'] = parts
        if cfg['loss_mode'] == 'C0':
            check('c0_no_extra_terms', parts is None)
        elif not plan['eval_only']:
            want = {'silog', 'total'} | ({'grad'} if g else set()) | ({'vnl'} if v else set())
            check('aux_terms_logged_finite', parts is not None and parts['all_finite'] and set(parts['keys']) == want,
                  parts and parts['keys'])

        dev_eval = None
        if reached and not fails:
            left = deadline - time.monotonic() - sc['finalize_reserve_seconds']
            if left >= sc['endpoint_eval_min_seconds']:
                eval_attempted = True
                ev_out = out / 'FINAL_DEV_EVAL.json'
                cmd, af = trainer_args(cfg, stage, out, info, 0, 0, 0, resume=run / final_name, session=k,
                                       eval_only=True)
                cmd = cmd[:3] + ['--args-file', cmd[3], '--out', str(ev_out), '--expected-step', str(endpoint),
                                 '--expected-sha', final['sha256']]
                before = sha(run / final_name)
                rc, to, el = adapter.run_dev_eval(cmd, out / 'dev_eval_session{}.log'.format(k), stage, env,
                                                  deadline - sc['finalize_reserve_seconds'])
                receipt['dev_eval_process'] = {'rc': rc, 'hard_timeout': to, 'elapsed_s': el, 'args_sha256': sha(af)}
                dev_eval = json.loads(ev_out.read_text()) if ev_out.is_file() else None
                eval_ok = (rc == 0 and not to and dev_eval is not None
                           and dev_eval['optimizer_updates_completed'] == endpoint
                           and dev_eval['checkpoint_sha256'] == final['sha256']
                           and dev_eval['eval_samples'] == info['dev_rows']
                           and all(math.isfinite(x) for x in dev_eval['metrics'].values()))
                check('final_dev_eval_valid', eval_ok, dev_eval and {x: dev_eval[x] for x in
                                                                     ('eval_samples', 'optimizer_updates_completed')})
                check('dev_eval_left_checkpoint_unchanged', sha(run / final_name) == before)
        receipt['final_dev_eval'] = dev_eval
        mod = run / (cfg['run_id'] + '.py')
        check('run_module_next_to_checkpoint', mod.is_file() and sha(mod) == manifest['files']['code/bts.py'])
        if not plan['eval_only'] and receipt.get('trainer', {}).get('elapsed_s') and receipt['updates_this_session']:
            receipt['throughput_wall_updates_per_h'] = 3600.0 * receipt['updates_this_session'] / receipt['trainer']['elapsed_s']
    except Exception as exc:
        fails.append('exception: {!r}'.format(exc))
    status = classify(fails, reached, eval_ok, eval_attempted)
    receipt['status'] = status
    receipt['endpoint_reached'] = bool(reached and status == 'ENDPOINT_REACHED')
    receipt['training_endpoint_reached'] = bool(reached)
    receipt['next_action'] = {'ENDPOINT_REACHED': 'HARVEST; then the single official-test formal eval of {} '
                                                  '(separate locked package, after all arms)'.format(final_name),
                              'STOPPED_RESUMABLE': 'BUILD_RESUME_SESSION_{}'.format(k + 1) if k < sc['max_sessions']
                              else 'OWNER_DECISION_SESSION_LIMIT',
                              'ENDPOINT_EVAL_PENDING': 'BUILD_EVAL_ONLY_SESSION_{}'.format(k + 1),
                              'HOLD_FAIL': 'HOLD (fail-closed; no automatic retry)'}[status]
    receipt['elapsed_runner_s'] = time.monotonic() - entry
    name = 'RVREF50_{}_session{}.json'.format(cfg['job'], k)
    save(out / name, receipt)
    handoff_ckpt = None
    if status == 'ENDPOINT_EVAL_PENDING' and final:
        handoff_ckpt = {'name': final['name'], 'step': final['step'], 'sha256': final['sha256']}
    elif latest:
        handoff_ckpt = {'name': 'model-latest', 'step': latest['step'], 'sha256': latest['sha256']}
    save(out / 'session_receipt.json', {
        'status': status, 'run_id': cfg['run_id'], 'job': cfg['job'], 'session_index': k, 'account': args.account,
        'endpoint_updates': endpoint, 'endpoint_reached': receipt['endpoint_reached'], 'latest': handoff_ckpt,
        'session_receipt': name, 'session_receipt_sha256': sha(out / name)})
    print(json.dumps({'status': status, 'failures': fails, 'global_step_end': receipt.get('global_step_end')}), flush=True)
    return 0 if status in OK_STATUSES else 3


if __name__ == '__main__':
    sys.exit(main())
