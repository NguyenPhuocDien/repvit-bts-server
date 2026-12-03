"""Run the UNCHANGED release trainer (bts_main_rvref.py) as 2 DDP ranks on ONE GPU (gloo backend).

Why: on Kaggle 2xT4 the trainer runs DDP, global batch 16 -> per-rank 8, plain BatchNorm (no SyncBN) so BN
statistics are over 8 samples, DistributedSampler(seed) shards, per-rank runtime seed, gradients averaged by DDP,
BN buffers broadcast from rank 0, rank 0 saves. Running the same main_worker() as 2 processes on one device
keeps all of that identical; only the device placement / collective backend changes (gloo instead of nccl,
because NCCL refuses two ranks on one GPU).

Usage (cwd = code_stage):  python ddp1gpu_launch.py <args_file> [--rank1-log PATH]
The args file must already carry per-rank --batch_size (8) and --dist_backend gloo, without
--multiprocessing_distributed (run_local.py writes it).
"""
import importlib
import os
import shutil
import sys

WORLD = 2


def _replicate_main_prelude(m, args_file):
    """Same side effects as bts_main_rvref.main() before mp.spawn (snapshot code / run module)."""
    a = m.args
    exp_dir = os.path.join(a.log_directory, a.model_name)
    os.makedirs(exp_dir, exist_ok=True)
    shutil.copy(args_file, os.path.join(exp_dir, os.path.basename(args_file)))
    model_filename = a.model_name + '.py'
    if a.checkpoint_path == '':
        shutil.copy('bts.py', os.path.join(exp_dir, model_filename))
        for f in ('bts_main.py', 'bts_dataloader.py'):
            shutil.copy(f, os.path.join(exp_dir, f))
    else:
        src = os.path.join(os.path.dirname(a.checkpoint_path), os.path.basename(os.path.dirname(a.checkpoint_path)) + '.py')
        dst = os.path.join(exp_dir, model_filename)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)


def load_trainer(args_file, module='bts_main_rvref'):
    sys.argv = [module + '.py', args_file]
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    return importlib.import_module(module)


def worker(rank, args_file, rank1_log, module='bts_main_rvref', device_hook=None):
    if rank != 0 and rank1_log:
        f = open(rank1_log, 'a', buffering=1, encoding='utf-8')
        sys.stdout = sys.stderr = f
        os.dup2(f.fileno(), 1)
        os.dup2(f.fileno(), 2)
    m = load_trainer(args_file, module)
    a = m.args
    a.distributed = True
    a.multiprocessing_distributed = True   # trainer code paths for DDP (sampler, per-rank seed, broadcasts)
    a.world_size = WORLD
    a.rank = rank                           # main_worker: rank = rank * ngpus_per_node(1) + gpu(0) = rank
    assert a.dist_backend == 'gloo', 'args file must set --dist_backend gloo'
    # Original is_primary() = rank % torch.cuda.device_count() == 0 -> with 1 visible GPU both ranks would save.
    m.is_primary = lambda args: args.rank == 0
    if device_hook:
        device_hook(m)
    m.main_worker(0, 1, a)                  # gpu 0, ngpus_per_node 1 -> batch_size stays per-rank (8)


def main():
    import argparse
    import torch.multiprocessing as mp
    ap = argparse.ArgumentParser()
    ap.add_argument('args_file')
    ap.add_argument('--rank1-log', default='')
    ap.add_argument('--module', default='bts_main_rvref')
    o = ap.parse_args()
    args_file = os.path.abspath(o.args_file)
    with open(args_file, encoding='utf-8') as f:
        text = f.read()
    assert '--multiprocessing_distributed' not in text.split(), 'remove --multiprocessing_distributed from the args file'
    m = load_trainer(args_file, o.module)
    assert m.args.mode == 'train'
    _replicate_main_prelude(m, args_file)
    mp.spawn(worker, nprocs=WORLD, args=(args_file, o.rank1_log, o.module), join=True)


if __name__ == '__main__':
    main()
