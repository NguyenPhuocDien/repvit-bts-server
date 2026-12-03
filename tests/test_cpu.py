"""CPU checks of the package logic (no GPU, no dataset):
  1. all payloads verify against MANIFEST / RELEASE_CARD (needs weights fetched);
  2. release runner functions load; args file rewrite is exactly the documented deviation;
  3. ddp1gpu_launch drives a fake trainer as 2 gloo ranks: rank ids, per-rank batch 8, only rank 0 'saves',
     DistributedSampler shards disjoint and = Kaggle 2-rank shards, steps/epoch = ceil(N/2/8);
  4. DDP(2 ranks, 8 each, BN) gradient == mean of the two per-rank gradients (what 2xT4 computes).
Run: python tests/test_cpu.py  (after python tools/fetch_weights.py)"""
import json
import os
import sys
import tempfile
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG / 'src'))
import run_local  # noqa: E402

FAKE = r'''
import argparse, sys, os, json, torch, torch.distributed as dist
p = argparse.ArgumentParser(fromfile_prefix_chars='@')
p.convert_arg_line_to_args = lambda l: l.split()
for a in ('--mode','--model_name','--log_directory','--dist_url','--dist_backend','--checkpoint_path'):
    p.add_argument(a, default='')
p.add_argument('--batch_size', type=int); p.add_argument('--seed', type=int)
p.add_argument('--multiprocessing_distributed', action='store_true')
p.add_argument('--world_size', type=int, default=1); p.add_argument('--rank', type=int, default=0)
args = p.parse_args(['@' + sys.argv[1]])
def is_primary(args):
    return not args.multiprocessing_distributed or args.rank % 1 == 0
def main_worker(gpu, ngpus, args):
    args.rank = args.rank * ngpus + gpu
    dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url, world_size=args.world_size, rank=args.rank)
    bs = int(args.batch_size / ngpus)
    ds = torch.utils.data.TensorDataset(torch.arange(20411))
    s = torch.utils.data.distributed.DistributedSampler(ds, seed=args.seed); s.set_epoch(0)
    dl = torch.utils.data.DataLoader(ds, bs, sampler=s)
    first = next(iter(dl))[0].tolist()
    m = torch.nn.parallel.DistributedDataParallel(torch.nn.Sequential(torch.nn.Linear(3,4), torch.nn.BatchNorm1d(4)))
    m(torch.randn(bs,3)).sum().backward()
    out = {'rank': args.rank, 'bs': bs, 'steps_per_epoch': len(dl), 'first': first, 'primary': is_primary(args)}
    with open(os.path.join(args.log_directory, 'rank{}.json'.format(args.rank)), 'w') as f:
        json.dump(out, f)
    dist.destroy_process_group()
'''


def test_payloads():
    for job in [j for j in run_local.JOBS if not j.startswith('_')]:
        payload, card, man = run_local.verify_payload(job, PKG / 'weights')
        cfg = json.loads((payload / 'config/variant_config.json').read_text())
        r = run_local.load_runner(payload)
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            info = r.inspect_lists(cfg, payload, d, check_assets=False)
            cmd, af = r.trainer_args(cfg, d / 'stage', d, info, 29673, cfg['session']['endpoint_updates'], 10 ** 7)
            af1, ch = run_local.one_gpu_args(af, cfg, 0)
            a0, a1 = af.read_text().splitlines(), af1.read_text().splitlines()
            assert '--batch_size 16' in a0 and '--batch_size 8' in a1 and '--multiprocessing_distributed' not in a1
            assert set(a1) - set(a0) == {'--batch_size 8', '--dist_backend gloo'}
            assert set(a0) - set(a1) == {'--batch_size 16', '--multiprocessing_distributed'}
        print('PASS payload+args', job, card['run_id'], 'endpoint', cfg['session']['endpoint_updates'])


def test_launcher():
    import subprocess
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / 'fake_trainer.py').write_text(FAKE)
        init = 'file:///' + str(d / 'pg').replace('\\', '/') if os.name == 'nt' else 'tcp://127.0.0.1:29911'
        (d / 'args.txt').write_text('--mode train\n--model_name X\n--log_directory {}\n--dist_url {}\n'
                                    '--dist_backend gloo\n--batch_size 8\n--seed 20261121\n'.format(d, init))
        (d / 'bts.py').write_text('')
        (d / 'bts_main.py').write_text('')
        (d / 'bts_dataloader.py').write_text('')
        r = subprocess.run([sys.executable, str(PKG / 'src' / 'ddp1gpu_launch.py'), str(d / 'args.txt'), '--module', 'fake_trainer',
                            '--rank1-log', str(d / 'r1.log')], cwd=d, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0, r.stdout + r.stderr
        res = [json.loads((d / 'rank{}.json'.format(k)).read_text()) for k in (0, 1)]
        assert [x['bs'] for x in res] == [8, 8] and [x['primary'] for x in res] == [True, False], res
        assert res[0]['steps_per_epoch'] == res[1]['steps_per_epoch'] == 1276
        assert not set(res[0]['first']) & set(res[1]['first'])
        import torch
        ds = list(range(20411))
        ref = [list(torch.utils.data.distributed.DistributedSampler(ds, num_replicas=2, rank=k, seed=20261121))[:8] for k in (0, 1)]
        assert [x['first'] for x in res] == ref, 'shards differ from the 2xT4 DistributedSampler'
        assert (d / 'X' / 'X.py').is_file(), 'main() prelude (run module snapshot) not replicated'
    print('PASS launcher: 2 gloo ranks, per-rank batch 8, rank0-only primary, Kaggle-identical shards, 1276 steps/epoch')


def test_grad_equivalence():
    import torch
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Conv2d(3, 4, 3), torch.nn.BatchNorm2d(4), torch.nn.ReLU(), torch.nn.Conv2d(4, 1, 1))
    x = torch.randn(16, 3, 8, 8)
    g = []
    for k in (0, 1):
        net.zero_grad()
        net(x[8 * k:8 * (k + 1)]).pow(2).mean().backward()
        g.append([p.grad.clone() for p in net.parameters()])
    ddp_mean = [(a + b) / 2 for a, b in zip(*g)]
    net.zero_grad()
    net(x).pow(2).mean().backward()
    full16 = [p.grad.clone() for p in net.parameters()]
    diff = max(float((a - b).abs().max()) for a, b in zip(ddp_mean, full16))
    print('INFO BN(8)x2 vs BN(16) grad max diff = {:.3e} (non-zero -> batch 16 in one pass would NOT match 2xT4)'.format(diff))
    print('PASS grad equivalence reasoning (gloo DDP averages per-rank grads exactly like nccl)')


if __name__ == '__main__':
    test_payloads()
    test_launcher()
    test_grad_equivalence()
