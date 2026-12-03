"""[RVREF-RF] Loss hooks for the RV-REF Full50 confirmation lanes (card 22, 2026-11-16).

The RV-REF trainer (E1_repvit bts_main.py 6f8b60eb, copied as bts_main_rvref.py) keeps its own SILog
call. This module only ADDS the screened auxiliary terms on top of it:

    loss = silog_criterion(depth_est, depth_gt, mask)                # RV-REF line, unchanged
    loss = add_terms(args, loss, ...)                                 # C0: returns the same tensor object

    C0 : loss                                    (bit-identical to RV-REF by construction)
    V  : loss + lambda_vnl  * VNL(pred, gt, rays)
    GV : loss + lambda_grad * G(pred, gt) + lambda_vnl * VNL(pred, gt, rays)

G and VNL are the screened implementations in research_code/repvit_first/losses.py (c8f85cfa...).
Exact per-sample camera rays come from the augmentation parameters recorded by bts_dataloader_rf.py
(rotation angle, crop x/y, flip) through aug_geometry.rays_batch (946d31cd...), as in the screen.
Every `log_freq` updates the primary rank appends the term values to <run>/rvref_loss_parts.jsonl
(observational only; nothing is read back).
"""
from __future__ import annotations

import json
import math
import os

import torch

import losses as L
import aug_geometry as A

ARMS = {"C0": (0, 0), "V": (0, 1), "GV": (1, 1)}


def add_args(parser):
    parser.add_argument('--loss_mode', type=str, default='C0', choices=sorted(ARMS))
    parser.add_argument('--lambda_grad', type=float, default=0.0)
    parser.add_argument('--lambda_vnl', type=float, default=0.0)
    parser.add_argument('--vnl_triplets', type=int, default=20000)
    parser.add_argument('--experiment_id', type=str, default='')
    parser.add_argument('--lds_weights_file', type=str, default='', help='[LDS] card 30: 100 depth-bucket weights (0.1 m bins); empty = plain SILog')


def validate_args(args):
    g, v = ARMS[args.loss_mode]
    for on, key in ((g, 'lambda_grad'), (v, 'lambda_vnl')):
        val = getattr(args, key)
        if not (isinstance(val, float) or isinstance(val, int)) or not math.isfinite(val):
            raise ValueError(key + ' must be finite')
        if on and val <= 0:
            raise ValueError('{} requires {} > 0'.format(args.loss_mode, key))
        if not on and val != 0:
            raise ValueError('{} forbids {} != 0'.format(args.loss_mode, key))
    if v and args.dataset != 'nyu':
        raise ValueError('VNL rays are implemented for the NYU pipeline only')
    if v and int(args.vnl_triplets) < 1:
        raise ValueError('vnl_triplets must be >= 1')


def _primary():
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() == 0
    return True


def add_terms(args, loss, depth_est, depth_gt, mask, aug, global_step, generator=None):
    if args.loss_mode == 'C0':
        return loss
    parts = {'silog': loss}
    total = loss
    if args.lambda_grad:
        parts['grad'] = L.masked_multiscale_log_gradient(depth_est, depth_gt, mask)
        total = total + args.lambda_grad * parts['grad']
    if args.lambda_vnl:
        if aug is None:
            raise ValueError('VNL needs per-sample augmentation parameters (bts_dataloader_rf)')
        rays = A.rays_batch(aug, depth_gt.shape[-2], depth_gt.shape[-1], device=depth_gt.device)
        parts['vnl'] = L.virtual_normal_loss(depth_est, depth_gt, mask, None, generator=generator, rays=rays,
                                             num_triplets=args.vnl_triplets)
        total = total + args.lambda_vnl * parts['vnl']
    freq = int(getattr(args, 'log_freq', 100) or 100)
    if global_step % freq == 0 and _primary() and getattr(args, 'log_directory', ''):
        d = os.path.join(args.log_directory, args.model_name)
        os.makedirs(d, exist_ok=True)
        rec = {'global_step': int(global_step), 'total': float(total.detach())}
        rec.update({k: float(v.detach()) for k, v in parts.items()})
        with open(os.path.join(d, 'rvref_loss_parts.jsonl'), 'a', encoding='utf-8') as f:
            f.write(json.dumps(rec) + '\n')
    return total


_LDS_CACHE = {}


def primary_silog(args, silog_criterion, depth_est, depth_gt, mask):
    """[LDS] card 30. Without --lds_weights_file this is exactly silog_criterion.forward (C0 unchanged).
    With it: SILog with per-pixel weights w(bin(gt)), bins of 0.1 m, weights from LDS (Yang et al. ICML 2021,
    sqrt_inv + Gaussian ks 5 sigma 2), i.e. 10*sqrt(E_w[d^2] - lambda*E_w[d]^2) with weighted means."""
    path = getattr(args, 'lds_weights_file', '')
    if not path:
        return silog_criterion.forward(depth_est, depth_gt, mask)
    if path not in _LDS_CACHE:
        with open(path, encoding='utf-8') as f:
            w = json.load(f)['bucket_weights']
        if len(w) != 100 or not all(math.isfinite(x) and x > 0 for x in w):
            raise ValueError('lds weights must be 100 finite positive values')
        _LDS_CACHE[path] = torch.tensor(w, dtype=torch.float32)
    table = _LDS_CACHE[path].to(depth_gt.device)
    g = depth_gt[mask]
    d = torch.log(depth_est[mask]) - torch.log(g)
    wt = table[torch.clamp((g * 10.0).long(), 0, 99)]
    sw = wt.sum()
    m1 = (wt * d).sum() / sw
    m2 = (wt * d * d).sum() / sw
    return torch.sqrt(m2 - silog_criterion.variance_focus * (m1 ** 2)) * 10.0
