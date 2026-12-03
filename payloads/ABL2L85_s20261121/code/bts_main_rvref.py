# Copyright (C) 2019 Jin Han Lee
#
# This file is a part of BTS.
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program. If not, see <http://www.gnu.org/licenses/>

import time
import argparse
import datetime
import sys
import os
import shutil
import json
import numbers
import random
import hashlib
import math  # [K35]

import torch
import torch.nn as nn
import torch.nn.utils as utils

import torch.backends.cudnn as cudnn
import torch.distributed as dist
import torch.multiprocessing as mp

try:
    from tensorboardX import SummaryWriter
except ImportError:
    from torch.utils.tensorboard import SummaryWriter

import matplotlib
import matplotlib.cm
import threading
from tqdm import tqdm

from bts import BtsModel
from bts_dataloader_rf import *  # [D] RF loader + teacher channel (same RNG stream)


def convert_arg_line_to_args(arg_line):
    for arg in arg_line.split():
        if not arg.strip():
            continue
        yield arg


parser = argparse.ArgumentParser(description='BTS PyTorch implementation.', fromfile_prefix_chars='@')
parser.convert_arg_line_to_args = convert_arg_line_to_args

parser.add_argument('--mode',                      type=str,   help='train or test', default='train')
parser.add_argument('--model_name',                type=str,   help='model name', default='bts_eigen_v2')
parser.add_argument('--encoder',                   type=str,   help='type of encoder, desenet121_bts, densenet161_bts, '
                                                                    'resnet101_bts, resnet50_bts, resnext50_bts, resnext101_bts, repvit_m1_1_bts or repvit_m1_5_bts',
                                                               default='densenet161_bts')
# Dataset
parser.add_argument('--dataset',                   type=str,   help='dataset to train on, kitti or nyu', default='nyu')
parser.add_argument('--data_path',                 type=str,   help='path to the data', required=True)
parser.add_argument('--gt_path',                   type=str,   help='path to the groundtruth data', required=True)
parser.add_argument('--filenames_file',            type=str,   help='path to the filenames text file', required=True)
parser.add_argument('--input_height',              type=int,   help='input height', default=480)
parser.add_argument('--input_width',               type=int,   help='input width',  default=640)
parser.add_argument('--max_depth',                 type=float, help='maximum depth in estimation', default=10)

# Log and save
parser.add_argument('--log_directory',             type=str,   help='directory to save checkpoints and summaries', default='')
parser.add_argument('--checkpoint_path',           type=str,   help='path to a checkpoint to load', default='')
parser.add_argument('--log_freq',                  type=int,   help='Logging frequency in global steps', default=100)
parser.add_argument('--save_freq',                 type=int,   help='Checkpoint saving frequency in global steps', default=500)
parser.add_argument('--max_wallclock_seconds',      type=float, help='[kops/R1] stop cleanly (all ranks same step) after this many seconds from main_worker start; 0 disables', default=0)
parser.add_argument('--max_steps_this_session',    type=int,   help='[kops/R2] stop cleanly after this many optimizer steps in this process; 0 disables', default=0)
parser.add_argument('--resume_freq',               type=int,   help='[E1/D6] every N global steps (and at every epoch end) atomically write model-latest (model+optimizer+global_step) for resume; 0 disables', default=1000)

# Training
parser.add_argument('--fix_first_conv_blocks',                 help='if set, will fix the first two conv blocks', action='store_true')
parser.add_argument('--fix_first_conv_block',                  help='if set, will fix the first conv block', action='store_true')
parser.add_argument('--bn_no_track_stats',                     help='if set, will not track running stats in batch norm layers', action='store_true')
parser.add_argument('--weight_decay',              type=float, help='weight decay factor for optimization', default=1e-2)
parser.add_argument('--bts_size',                  type=int,   help='initial num_filters in bts', default=512)
parser.add_argument('--retrain',                               help='if used with checkpoint_path, will restart training from step zero', action='store_true')
parser.add_argument('--adam_eps',                  type=float, help='epsilon in Adam optimizer', default=1e-6)
parser.add_argument('--batch_size',                type=int,   help='batch size', default=4)
parser.add_argument('--num_epochs',                type=int,   help='number of epochs', default=50)
parser.add_argument('--learning_rate',             type=float, help='initial learning rate', default=1e-4)
parser.add_argument('--end_learning_rate',         type=float, help='end learning rate', default=-1)
import rvref_loss_hooks as rvh  # [RVREF-RF]
rvh.add_args(parser)  # [RVREF-RF]
parser.add_argument('--h5_root',                   type=str, help='[C32a] root of the NYU h5 frames for list entries H5::<rel path>', default='')
parser.add_argument('--init_weights',              type=str, help='[C32] model weights only (fresh optimizer, step 0); ignored when resuming via --checkpoint_path', default='')
parser.add_argument('--encoder_lr_scale',          type=float, help='[C31] lr multiplier for the pretrained ViT of dav2s_bts (1 = single lr as before)', default=1.0)
parser.add_argument('--variance_focus',            type=float, help='lambda in paper: [0, 1], higher value more focus on minimizing variance of error', default=0.85)
parser.add_argument('--seed',                      type=int,   help='base RNG seed; required by the seeded KITTI DDP campaign', default=None)

# Preprocessing
parser.add_argument('--h5_pseudo_root', type=str, default='', help='[C47] root of teacher pseudo-label PNGs (uint16 mm) for H5:: rows; replaces the h5 depth')
parser.add_argument('--train_full_frame', help='[C45] NYU: no border/random crop, train on the full 480x640 frame (eval resolution); GT outside the default border crop masked', action='store_true')
parser.add_argument('--do_random_rotate',                      help='if set, will perform random rotation for augmentation', action='store_true')
parser.add_argument('--degree',                    type=float, help='random rotation maximum degree', default=2.5)
parser.add_argument('--ema_decay', type=float, default=0.0, help='[EMA 2026-11-18] 0 = off; e.g. 0.9998. EMA weights saved as model_ema + model-final-step*-ema')
parser.add_argument('--teacher_path', type=str, default='', help='[D] card 19: aligned teacher depth root (mirrors gt paths)')
parser.add_argument('--accum_steps', type=int, default=1, help='[ACC] micro-batches per optimizer update (per-rank batch split; 1 = off)')
parser.add_argument('--lambda_bins', type=float, default=0.0, help='[IEB] card 25: weight of the model aux loss bts.bins_local_chamfer_loss (0 = off)')
parser.add_argument('--lambda_distill', type=float, default=0.0, help='[D] card 19: weight of SILog(pred, teacher)')
parser.add_argument('--kd_mode', type=str, default='silog', choices=['silog', 'metric_gated', 'scale', 'struct'],
                    help='[K35] card 35: silog = card 19 term (unchanged); metric_gated = 35A; scale = 35B; struct = 35C')
parser.add_argument('--total_updates', type=int, default=0, help='[C48] poly-LR horizon and training endpoint in updates (0 = num_epochs x steps_per_epoch, unchanged)')
parser.add_argument('--teacher_missing_ok', help='[C48] a row without a teacher file gets an all-zero teacher map (= no KD on that row); default: missing file is an error', action='store_true')
parser.add_argument('--lambda_img_scale', type=float, default=0.0, help='[S36] card 36: weight of per-image Huber(mean log error); 0 = C0')
parser.add_argument('--do_kb_crop',                            help='if set, crop input images as kitti benchmark images', action='store_true')
parser.add_argument('--use_right',                             help='if set, will randomly use right images when train on KITTI', action='store_true')

# Multi-gpu training
parser.add_argument('--num_threads',               type=int,   help='number of threads to use for data loading', default=1)
parser.add_argument('--world_size',                type=int,   help='number of nodes for distributed training', default=1)
parser.add_argument('--rank',                      type=int,   help='node rank for distributed training', default=0)
parser.add_argument('--dist_url',                  type=str,   help='url used to set up distributed training', default='tcp://127.0.0.1:1234')
parser.add_argument('--dist_backend',              type=str,   help='distributed backend', default='nccl')
parser.add_argument('--gpu',                       type=int,   help='GPU id to use.', default=None)
parser.add_argument('--multiprocessing_distributed',           help='Use multi-processing distributed training to launch '
                                                                    'N processes per node, which has N GPUs. This is the '
                                                                    'fastest way to use PyTorch for either single node or '
                                                                    'multi node data parallel training', action='store_true',)
# Online eval
parser.add_argument('--do_online_eval',                        help='if set, perform online eval in every eval_freq steps', action='store_true')
parser.add_argument('--data_path_eval',            type=str,   help='path to the data for online evaluation', required=False)
parser.add_argument('--gt_path_eval',              type=str,   help='path to the groundtruth data for online evaluation', required=False)
parser.add_argument('--filenames_file_eval',       type=str,   help='path to the filenames text file for online evaluation', required=False)
parser.add_argument('--min_depth_eval',            type=float, help='minimum depth for evaluation', default=1e-3)
parser.add_argument('--max_depth_eval',            type=float, help='maximum depth for evaluation', default=80)
parser.add_argument('--eigen_crop',                            help='if set, crops according to Eigen NIPS14', action='store_true')
parser.add_argument('--garg_crop',                             help='if set, crops according to Garg  ECCV16', action='store_true')
parser.add_argument('--eval_freq',                 type=int,   help='Online evaluation frequency in global steps', default=500)
parser.add_argument('--eval_summary_directory',    type=str,   help='output directory for eval summary,'
                                                                    'if empty outputs to checkpoint folder', default='')

if sys.argv.__len__() == 2:
    arg_filename_with_prefix = '@' + sys.argv[1]
    args = parser.parse_args([arg_filename_with_prefix])
else:
    args = parser.parse_args()
rvh.validate_args(args)  # [RVREF-RF] fail before any GPU work

if args.mode == 'train' and not args.checkpoint_path:
    from bts import *

elif args.mode == 'train' and args.checkpoint_path:
    model_dir = os.path.dirname(args.checkpoint_path)
    model_name = os.path.basename(model_dir)
    import sys
    sys.path.append(model_dir)
    for key, val in vars(__import__(model_name)).items():
        if key.startswith('__') and key.endswith('__'):
            continue
        vars()[key] = val


inv_normalize = transforms.Normalize(
    mean=[-0.485/0.229, -0.456/0.224, -0.406/0.225],
    std=[1/0.229, 1/0.224, 1/0.225]
)

eval_metrics = ['silog', 'abs_rel', 'log10', 'rms', 'sq_rel', 'log_rms', 'd1', 'd2', 'd3']


def compute_errors(gt, pred):
    thresh = np.maximum((gt / pred), (pred / gt))
    d1 = (thresh < 1.25).mean()
    d2 = (thresh < 1.25 ** 2).mean()
    d3 = (thresh < 1.25 ** 3).mean()

    rms = (gt - pred) ** 2
    rms = np.sqrt(rms.mean())

    log_rms = (np.log(gt) - np.log(pred)) ** 2
    log_rms = np.sqrt(log_rms.mean())

    abs_rel = np.mean(np.abs(gt - pred) / gt)
    sq_rel = np.mean(((gt - pred) ** 2) / gt)

    err = np.log(pred) - np.log(gt)
    silog = np.sqrt(np.mean(err ** 2) - np.mean(err) ** 2) * 100

    err = np.abs(np.log10(pred) - np.log10(gt))
    log10 = np.mean(err)

    return [silog, abs_rel, log10, rms, sq_rel, log_rms, d1, d2, d3]


def block_print():
    sys.stdout = open(os.devnull, 'w')


def enable_print():
    sys.stdout = sys.__stdout__


def get_num_lines(file_path):
    f = open(file_path, 'r')
    lines = f.readlines()
    f.close()
    return len(lines)


def colorize(value, vmin=None, vmax=None, cmap='Greys'):
    value = value.cpu().numpy()[:, :, :]
    value = np.log10(value)

    vmin = value.min() if vmin is None else vmin
    vmax = value.max() if vmax is None else vmax

    if vmin != vmax:
        value = (value - vmin) / (vmax - vmin)
    else:
        value = value*0.

    cmapper = matplotlib.cm.get_cmap(cmap)
    value = cmapper(value, bytes=True)

    img = value[:, :, :3]

    return img.transpose((2, 0, 1))


def normalize_result(value, vmin=None, vmax=None):
    value = value.cpu().numpy()[0, :, :]

    vmin = value.min() if vmin is None else vmin
    vmax = value.max() if vmax is None else vmax

    if vmin != vmax:
        value = (value - vmin) / (vmax - vmin)
    else:
        value = value * 0.

    return np.expand_dims(value, 0)


def set_misc(model):
    if args.bn_no_track_stats:
        print("Disabling tracking running stats in batch norm layers")
        model.apply(bn_init_as_tf)

    if args.encoder in ('dav2s_bts', 'dav2b_bts'):  # [C39] DAv2-Base: same policy as DAv2-S
        # [C31] fine-tune the whole depth-pretrained encoder (as the DAv2 metric fine-tune); the default branch would freeze every ViT LayerNorm ('norm')
        fixing_layers = []
        print("DAv2-S encoder: nothing frozen")
    elif args.encoder.startswith('repvit'):
        # [E1/D5] RepViT equivalent of upstream default ('conv0' + every 'norm'): freeze the first stem conv weight and the affine
        # params of every BN inside the encoder (module name 'bn'). BN running stats keep updating in train mode, as for DenseNet.
        fixing_layers = ['stem.conv1.c.', '.bn.']
        print("Fixing RepViT first stem conv + encoder BN affine")
    elif args.fix_first_conv_blocks:
        if 'resne' in args.encoder:
            fixing_layers = ['base_model.conv1', 'base_model.layer1.0', 'base_model.layer1.1', '.bn']
        else:
            fixing_layers = ['conv0', 'denseblock1.denselayer1', 'denseblock1.denselayer2', 'norm']
        print("Fixing first two conv blocks")
    elif args.fix_first_conv_block:
        if 'resne' in args.encoder:
            fixing_layers = ['base_model.conv1', 'base_model.layer1.0', '.bn']
        else:
            fixing_layers = ['conv0', 'denseblock1.denselayer1', 'norm']
        print("Fixing first conv block")
    else:
        if 'resne' in args.encoder:
            fixing_layers = ['base_model.conv1', '.bn']
        else:
            fixing_layers = ['conv0', 'norm']
        print("Fixing first conv layer")

    for name, child in model.named_children():
        if not 'encoder' in name:
            continue
        for name2, parameters in child.named_parameters():
            # print(name, name2)
            if any(x in name2 for x in fixing_layers):
                parameters.requires_grad = False



def _apply_seed(seed):
    """Seed Python, NumPy and Torch from one non-negative integer."""
    if seed is None:
        return None
    seed = int(seed)
    if seed < 0:
        raise ValueError('seed must be non-negative, got {}'.format(seed))
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def seed_model_initialization(base_seed):
    """All DDP ranks use the same RNG state before constructing the model."""
    return _apply_seed(base_seed)


def seed_rank_runtime(base_seed, rank):
    """Give each rank a deterministic, disjoint runtime/augmentation RNG."""
    if base_seed is None:
        return None
    return _apply_seed(int(base_seed) + 1000003 * int(rank))


def model_initialization_digest(model):
    """Hash the complete pre-DDP state for cross-rank smoke validation."""
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(name.encode('utf-8'))
        digest.update(str(tensor.dtype).encode('ascii'))
        digest.update(str(tuple(tensor.shape)).encode('ascii'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def require_resume_seed(checkpoint, requested_seed, path):
    """A seeded campaign must never resume a checkpoint from another seed."""
    if requested_seed is None:
        return
    stored = checkpoint.get('seed')
    if stored is None:
        raise RuntimeError('Seeded resume checkpoint has no seed metadata: {}'.format(path))
    if int(stored) != int(requested_seed):
        raise RuntimeError('Resume seed mismatch: checkpoint={} requested={} path={}'.format(stored, requested_seed, path))


def is_primary(args):
    return not args.multiprocessing_distributed or args.rank % torch.cuda.device_count() == 0


def require_checkpoint_file(path):
    if path and not os.path.isfile(path):
        raise FileNotFoundError('Requested resume checkpoint does not exist: {}'.format(path))


def require_resume_checkpoint_payload(checkpoint, path):
    """Fail before model/optimizer mutation when a requested resume is malformed."""
    if not isinstance(checkpoint, dict):
        raise RuntimeError('Requested resume checkpoint is not a mapping: {}'.format(path))
    missing = [key for key in ('global_step', 'model', 'optimizer') if key not in checkpoint]
    if missing:
        raise RuntimeError('Requested resume checkpoint missing {}: {}'.format(', '.join(missing), path))
    if not isinstance(checkpoint['global_step'], numbers.Integral) or checkpoint['global_step'] < 0:
        raise RuntimeError('Requested resume checkpoint has invalid global_step: {}'.format(path))
    if not isinstance(checkpoint['model'], dict) or not isinstance(checkpoint['optimizer'], dict):
        raise RuntimeError('Requested resume checkpoint has invalid model or optimizer state: {}'.format(path))


KD_HUBER_BETA = 0.1  # [K35] Huber transition in log-depth units (cards 35/36, registered)
KD_GATE = math.log(1.25)  # [K35] 35A: teacher ignored where |log T - log GT| >= log 1.25 on GT-valid pixels


def kd_term(mode, depth_est, teacher_d, depth_gt, silog_criterion):
    """[K35] Card 35 KD terms on teacher-valid pixels (teacher 0 = invalid). 'silog' is the card-19 term, unchanged."""
    t_mask = teacher_d > 0.1
    if mode == 'silog':
        return silog_criterion.forward(depth_est, teacher_d, t_mask.to(torch.bool))
    s = torch.log(depth_est.clamp_min(1e-3)); t = torch.log(teacher_d.clamp_min(1e-3))
    tm = t_mask.float()
    if mode == 'metric_gated':  # 35A
        g = torch.log(depth_gt.clamp_min(1e-3)); gt_ok = depth_gt > 0.1
        keep = (t_mask & (~gt_ok | ((t - g).abs() < KD_GATE))).float()
        h = torch.nn.functional.smooth_l1_loss(s, t, reduction='none', beta=KD_HUBER_BETA)
        return (h * keep).sum() / keep.sum().clamp_min(1.0)
    n = tm.sum(dim=(1, 2, 3)).clamp_min(1.0)
    mu_s = (s * tm).sum(dim=(1, 2, 3)) / n; mu_t = (t * tm).sum(dim=(1, 2, 3)) / n
    if mode == 'scale':  # 35B
        return torch.nn.functional.smooth_l1_loss(mu_s, mu_t, reduction='mean', beta=KD_HUBER_BETA)
    if mode == 'struct':  # 35C
        r = (s - mu_s.view(-1, 1, 1, 1)) - (t - mu_t.view(-1, 1, 1, 1))
        h = torch.nn.functional.smooth_l1_loss(r, torch.zeros_like(r), reduction='none', beta=KD_HUBER_BETA)
        return (h * tm).sum() / tm.sum().clamp_min(1.0)
    raise ValueError(mode)


def img_scale_term(depth_est, depth_gt, mask):
    """[S36] Card 36: mean over images (with >= 1 valid pixel) of Huber_beta(mu_j), mu_j = mean_valid(log pred - log gt)."""
    m = mask.float()
    n = m.sum(dim=(1, 2, 3))
    lr = (torch.log(depth_est.clamp_min(1e-3)) - torch.log(depth_gt.clamp_min(1e-3))) * m
    mu = lr.sum(dim=(1, 2, 3)) / n.clamp_min(1.0)
    ok = (n > 0).float()
    h = torch.nn.functional.smooth_l1_loss(mu, torch.zeros_like(mu), reduction='none', beta=KD_HUBER_BETA)
    return (h * ok).sum() / ok.sum().clamp_min(1.0)


def require_finite_loss(loss, global_step, distributed=False):
    """All ranks reject NaN/Inf before any backward or optimizer mutation."""
    invalid = (~torch.isfinite(loss.detach()).all()).to(dtype=torch.int32)
    if distributed:
        dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
    if invalid.item():
        # Retain the historical marker consumed by the output validator.
        print('NaN in loss or Inf in loss occurred. Aborting training.', flush=True)
        raise RuntimeError('Non-finite loss on at least one rank at global_step {}'.format(global_step))


EMA_STATE = None  # [EMA] dict name -> fp32 tensor (identical on every rank: DDP keeps params in sync)


def ema_update(model, decay):
    global EMA_STATE
    sd = model.state_dict()
    with torch.no_grad():
        if EMA_STATE is None:
            EMA_STATE = {k: v.detach().float().clone() for k, v in sd.items()}
            return
        for k, v in sd.items():
            if v.dtype.is_floating_point:
                EMA_STATE[k].mul_(decay).add_(v.detach().float(), alpha=1.0 - decay)
            else:
                EMA_STATE[k].copy_(v)


def save_resume_checkpoint(args, model, optimizer, global_step, best_higher, best_lower, best_steps, name, extra=None):
    """[E1/D6] Atomic (tmp + os.replace) checkpoint. 'global_step' = number of optimizer updates already done = NEXT step to run on resume."""
    d = os.path.join(args.log_directory, args.model_name)
    os.makedirs(d, exist_ok=True)
    ckpt = {'global_step': global_step, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
            'best_eval_measures_higher_better': best_higher, 'best_eval_measures_lower_better': best_lower,
            'best_eval_steps': best_steps, 'seed': args.seed,
            'seed_contract': 'model=base_seed;runtime=base_seed+1000003*rank;sampler=base_seed;workers=torch_initial_seed'}
    if extra:
        ckpt.update(extra)
    if EMA_STATE is not None:
        ckpt['model_ema'] = EMA_STATE
        ckpt['ema_decay'] = args.ema_decay
    path = os.path.join(d, name)
    torch.save(ckpt, path + '.tmp')
    os.replace(path + '.tmp', path)
    print('Saved resume checkpoint {} (global_step {})'.format(path, global_step))


def online_eval(model, dataloader_eval, gpu, ngpus):
    eval_measures = torch.zeros(10).cuda(device=gpu)
    for _, eval_sample_batched in enumerate(tqdm(dataloader_eval.data)):
        with torch.no_grad():
            image = torch.autograd.Variable(eval_sample_batched['image'].cuda(gpu, non_blocking=True))
            focal = torch.autograd.Variable(eval_sample_batched['focal'].cuda(gpu, non_blocking=True))
            gt_depth = eval_sample_batched['depth']
            has_valid_depth = eval_sample_batched['has_valid_depth']
            if not has_valid_depth:
                # print('Invalid depth. continue.')
                continue

            _, _, _, _, pred_depth = model(image, focal)

            pred_depth = pred_depth.cpu().numpy().squeeze()
            gt_depth = gt_depth.cpu().numpy().squeeze()

        if args.do_kb_crop:
            height, width = gt_depth.shape
            top_margin = int(height - 352)
            left_margin = int((width - 1216) / 2)
            pred_depth_uncropped = np.zeros((height, width), dtype=np.float32)
            pred_depth_uncropped[top_margin:top_margin + 352, left_margin:left_margin + 1216] = pred_depth
            pred_depth = pred_depth_uncropped

        pred_depth[pred_depth < args.min_depth_eval] = args.min_depth_eval
        pred_depth[pred_depth > args.max_depth_eval] = args.max_depth_eval
        pred_depth[np.isinf(pred_depth)] = args.max_depth_eval
        pred_depth[np.isnan(pred_depth)] = args.min_depth_eval

        valid_mask = np.logical_and(gt_depth > args.min_depth_eval, gt_depth < args.max_depth_eval)

        if args.garg_crop or args.eigen_crop:
            gt_height, gt_width = gt_depth.shape
            eval_mask = np.zeros(valid_mask.shape)

            if args.garg_crop:
                eval_mask[int(0.40810811 * gt_height):int(0.99189189 * gt_height), int(0.03594771 * gt_width):int(0.96405229 * gt_width)] = 1

            elif args.eigen_crop:
                if args.dataset == 'kitti':
                    eval_mask[int(0.3324324 * gt_height):int(0.91351351 * gt_height), int(0.0359477 * gt_width):int(0.96405229 * gt_width)] = 1
                else:
                    eval_mask[45:471, 41:601] = 1

            valid_mask = np.logical_and(valid_mask, eval_mask)

        measures = compute_errors(gt_depth[valid_mask], pred_depth[valid_mask])

        eval_measures[:9] += torch.tensor(measures).cuda(device=gpu)
        eval_measures[9] += 1

    if args.multiprocessing_distributed:
        group = dist.new_group([i for i in range(ngpus)])
        dist.all_reduce(tensor=eval_measures, op=dist.ReduceOp.SUM, group=group)

    if not args.multiprocessing_distributed or gpu == 0:
        eval_measures_cpu = eval_measures.cpu()
        cnt = eval_measures_cpu[9].item()
        eval_measures_cpu /= cnt
        print('Computing errors for {} eval samples'.format(int(cnt)))
        print("{:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}, {:>7}".format('silog', 'abs_rel', 'log10', 'rms',
                                                                                     'sq_rel', 'log_rms', 'd1', 'd2',
                                                                                     'd3'))
        for i in range(8):
            print('{:7.3f}, '.format(eval_measures_cpu[i]), end='')
        print('{:7.3f}'.format(eval_measures_cpu[8]))
        return eval_measures_cpu

    return None


def main_worker(gpu, ngpus_per_node, args):
    args.gpu = gpu
    require_checkpoint_file(args.checkpoint_path)

    if args.gpu is not None:
        print("Use GPU: {} for training".format(args.gpu))

    if args.distributed:
        if args.dist_url == "env://" and args.rank == -1:
            args.rank = int(os.environ["RANK"])
        if args.multiprocessing_distributed:
            args.rank = args.rank * ngpus_per_node + gpu
        dist.init_process_group(backend=args.dist_backend, init_method=args.dist_url, world_size=args.world_size, rank=args.rank)

    if args.gpu is not None:
        try:
            _p = torch.cuda.get_device_properties(args.gpu)
            print('[E1-GPU] rank={} gpu={} uuid={} name={} pid={}'.format(
                args.rank if args.distributed else 0, args.gpu, getattr(_p, 'uuid', 'n/a'), _p.name, os.getpid()), flush=True)
        except Exception as e:
            print('[E1-GPU] rank={} gpu={} uuid=unavailable ({}) pid={}'.format(
                args.rank if args.distributed else 0, args.gpu, e, os.getpid()), flush=True)

    model_seed = seed_model_initialization(args.seed)
    if model_seed is not None:
        print('[E1-SEED] phase=model base_seed={} rank={} world_size={}'.format(model_seed, args.rank if args.distributed else 0, args.world_size), flush=True)

    # Create model
    model = BtsModel(args)
    model.train()
    model.decoder.apply(weights_init_xavier)
    set_misc(model)
    if model_seed is not None:
        initialization_digest = model_initialization_digest(model)
        print('[E1-SEED] phase=model_digest rank={} sha256={}'.format(
            args.rank if args.distributed else 0, initialization_digest), flush=True)

    num_params = sum([np.prod(p.size()) for p in model.parameters()])
    print("Total number of parameters: {}".format(num_params))

    num_params_update = sum([np.prod(p.shape) for p in model.parameters() if p.requires_grad])
    print("Total number of learning parameters: {}".format(num_params_update))

    if args.distributed:
        if args.gpu is not None:
            torch.cuda.set_device(args.gpu)
            model.cuda(args.gpu)
            args.batch_size = int(args.batch_size / ngpus_per_node)
            model = torch.nn.parallel.DistributedDataParallel(model, device_ids=[args.gpu], find_unused_parameters=True)
        else:
            model.cuda()
            model = torch.nn.parallel.DistributedDataParallel(model, find_unused_parameters=True)
    else:
        model = torch.nn.DataParallel(model)
        model.cuda()

    if args.distributed:
        print("Model Initialized on GPU: {}".format(args.gpu))
    else:
        print("Model Initialized")

    runtime_rank = args.rank if args.distributed else 0
    runtime_seed = seed_rank_runtime(args.seed, runtime_rank)
    if runtime_seed is not None:
        print('[E1-SEED] phase=runtime base_seed={} rank={} runtime_seed={} sampler_seed={} worker_rule=torch_initial_seed'.format(args.seed, runtime_rank, runtime_seed, args.seed), flush=True)

    global_step = 0
    best_eval_measures_lower_better = torch.zeros(6).cpu() + 1e3
    best_eval_measures_higher_better = torch.zeros(3).cpu()
    best_eval_steps = np.zeros(9, dtype=np.int32)

    # Training parameters
    if args.encoder_lr_scale != 1.0:  # [C31] discriminative LR: pretrained ViT at lr*scale, new encoder parts and decoder at lr
        _vit = [p for n, p in model.module.encoder.named_parameters() if n.startswith('dav2s.vit.')]
        _rest = [p for n, p in model.module.encoder.named_parameters() if not n.startswith('dav2s.vit.')]
        assert _vit, 'encoder_lr_scale needs the dav2s_bts encoder'
        optimizer = torch.optim.AdamW([{'params': _vit, 'weight_decay': args.weight_decay, 'lr_scale': args.encoder_lr_scale},
                                       {'params': _rest, 'weight_decay': args.weight_decay},
                                       {'params': model.module.decoder.parameters(), 'weight_decay': 0}],
                                      lr=args.learning_rate, eps=args.adam_eps)
    else:
        optimizer = torch.optim.AdamW([{'params': model.module.encoder.parameters(), 'weight_decay': args.weight_decay},
                                       {'params': model.module.decoder.parameters(), 'weight_decay': 0}],
                                      lr=args.learning_rate, eps=args.adam_eps)

    model_just_loaded = False
    if args.init_weights and args.checkpoint_path == '':  # [C32] B2 init from B1 pretraining: weights only
        _iw = torch.load(args.init_weights, map_location='cpu', weights_only=False)
        _sd = _iw['model'] if isinstance(_iw, dict) and 'model' in _iw else _iw
        _sd = {(k if k.startswith('module.') else 'module.' + k): v for k, v in _sd.items()}
        model.load_state_dict(_sd, strict=True)
        print("[C32] initialised model weights from '{}' ({} tensors; optimizer fresh, global_step 0)".format(args.init_weights, len(_sd)), flush=True)
    if args.checkpoint_path != '':
        if os.path.isfile(args.checkpoint_path):
            print("Loading checkpoint '{}'".format(args.checkpoint_path))
            if args.gpu is None:
                checkpoint = torch.load(args.checkpoint_path, weights_only=False)
            else:
                loc = 'cuda:{}'.format(args.gpu)
                checkpoint = torch.load(args.checkpoint_path, map_location=loc, weights_only=False)
            require_resume_checkpoint_payload(checkpoint, args.checkpoint_path)
            require_resume_seed(checkpoint, args.seed, args.checkpoint_path)
            global_step = checkpoint['global_step']
            model.load_state_dict(checkpoint['model'])
            optimizer.load_state_dict(checkpoint['optimizer'])
            if args.ema_decay > 0 and 'model_ema' in checkpoint:  # [EMA] resume continuity
                global EMA_STATE
                EMA_STATE = {k: v.float().to(next(model.parameters()).device) for k, v in checkpoint['model_ema'].items()}
            try:
                best_eval_measures_higher_better = checkpoint['best_eval_measures_higher_better'].cpu()
                best_eval_measures_lower_better = checkpoint['best_eval_measures_lower_better'].cpu()
                best_eval_steps = checkpoint['best_eval_steps']
            except KeyError:
                print("Could not load values for online evaluation")

            print("Loaded checkpoint '{}' (global_step {})".format(args.checkpoint_path, checkpoint['global_step']))
        else:
            raise FileNotFoundError("Requested resume checkpoint disappeared: '{}'".format(args.checkpoint_path))
        model_just_loaded = True

    if args.retrain:
        global_step = 0

    cudnn.benchmark = True

    dataloader = BtsDataLoader(args, 'train')
    dataloader_eval = BtsDataLoader(args, 'online_eval') if args.do_online_eval else None

    # Logging
    if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % ngpus_per_node == 0):
        writer = SummaryWriter(args.log_directory + '/' + args.model_name + '/summaries', flush_secs=30)
        if args.do_online_eval:
            if args.eval_summary_directory != '':
                eval_summary_path = os.path.join(args.eval_summary_directory, args.model_name)
            else:
                eval_summary_path = os.path.join(args.log_directory, 'eval')
            eval_summary_writer = SummaryWriter(eval_summary_path, flush_secs=30)

    silog_criterion = silog_loss(variance_focus=args.variance_focus)

    start_time = time.time()
    session_steps = 0
    stop_info = None
    duration = 0

    num_log_images = args.batch_size
    end_learning_rate = args.end_learning_rate if args.end_learning_rate != -1 else 0.1 * args.learning_rate

    var_sum = [var.sum() for var in model.parameters() if var.requires_grad]
    var_cnt = len(var_sum)
    var_sum = torch.stack(var_sum).sum().detach()

    print("Initial variables' sum: {:.3f}, avg: {:.3f}".format(var_sum.item(), var_sum.item()/var_cnt))

    steps_per_epoch = len(dataloader.data)
    num_total_steps = args.num_epochs * steps_per_epoch
    if args.total_updates > 0:  # [C48] fixed update budget (list size need not divide it); schedule ends at total_updates
        assert args.total_updates <= num_total_steps, 'total_updates {} > num_epochs x steps_per_epoch {}'.format(args.total_updates, num_total_steps)
        num_total_steps = args.total_updates
    epoch = global_step // steps_per_epoch
    if global_step >= num_total_steps:
        print('[E1] resume global_step {} >= num_total_steps {}: nothing to train, exiting cleanly'.format(global_step, num_total_steps))
        return
    resume_skip = global_step % steps_per_epoch if model_just_loaded else 0   # [kops/R3] batches of the current epoch already consumed
    if resume_skip:
        print('[E1] mid-epoch resume: epoch {} skipping first {} batches'.format(epoch, resume_skip))

    while epoch < args.num_epochs:
        if args.distributed:
            dataloader.train_sampler.set_epoch(epoch)

        for step, sample_batched in enumerate(dataloader.data):
            if step < resume_skip:
                continue   # no forward/backward, global_step unchanged
            optimizer.zero_grad()
            before_op_time = time.time()

            # [ACC] card 16 CBX@batch16: split the per-rank batch into accum_steps micro-batches, one optimizer update
            loss_sum = 0.0
            _n = sample_batched['image'].shape[0]
            assert _n % args.accum_steps == 0, 'per-rank batch {} not divisible by accum_steps {}'.format(_n, args.accum_steps)
            _c = _n // args.accum_steps
            for _k in range(args.accum_steps):
                _mb = {kk: (vv[_k * _c:(_k + 1) * _c] if torch.is_tensor(vv) and vv.dim() > 0 and vv.shape[0] == _n else vv) for kk, vv in sample_batched.items()}
                image = torch.autograd.Variable(_mb['image'].cuda(args.gpu, non_blocking=True))
                focal = torch.autograd.Variable(_mb['focal'].cuda(args.gpu, non_blocking=True))
                depth_gt = torch.autograd.Variable(_mb['depth'].cuda(args.gpu, non_blocking=True))

                teacher_d = None  # [D] channel 1 of the loader's depth = aligned teacher depth (0 = unused)
                if depth_gt.shape[1] == 2:
                    teacher_d = depth_gt[:, 1:2]
                    depth_gt = depth_gt[:, 0:1]
                lpg8x8, lpg4x4, lpg2x2, reduc1x1, depth_est = model(image, focal)

                if args.dataset == 'nyu':
                    mask = depth_gt > 0.1
                else:
                    mask = depth_gt > 1.0

                loss = rvh.primary_silog(args, silog_criterion, depth_est, depth_gt, mask.to(torch.bool))  # [LDS] card 30; no --lds_weights_file = same call as before
                loss = rvh.add_terms(args, loss, depth_est, depth_gt, mask.to(torch.bool), _mb.get('aug'), global_step)  # [RVREF-RF] C0: returns loss unchanged
                if teacher_d is not None and args.lambda_distill > 0:  # [D] card 19: L = SILog(gt) + lambda_D * SILog(pred, D_T) on teacher mask
                    loss = loss + args.lambda_distill * kd_term(args.kd_mode, depth_est, teacher_d, depth_gt, silog_criterion)  # [K35] silog = unchanged
                if args.lambda_bins > 0:  # [IEB] card 25: deep-supervised iterative-bin SILog; reduc1x1 slot carries the per-iteration depths
                    import bts as _bts_mod
                    loss = loss + args.lambda_bins * _bts_mod.bins_local_chamfer_loss(reduc1x1, depth_gt, mask.to(torch.bool))
                if args.lambda_img_scale > 0:  # [S36] card 36
                    loss = loss + args.lambda_img_scale * img_scale_term(depth_est, depth_gt, mask.to(torch.bool))
                require_finite_loss(loss, global_step, args.distributed)
                (loss / args.accum_steps).backward()
                loss_sum += float(loss.detach())
            loss = torch.tensor(loss_sum / args.accum_steps)
            for param_group in optimizer.param_groups:
                current_lr = (args.learning_rate - end_learning_rate) * (1 - global_step / num_total_steps) ** 0.9 + end_learning_rate
                param_group['lr'] = current_lr * param_group.get('lr_scale', 1.0)  # [C31] lr_scale only set on the dav2s ViT group

            optimizer.step()
            if args.ema_decay > 0:
                ema_update(model, args.ema_decay)

            if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % ngpus_per_node == 0):
                print('[epoch][s/s_per_e/gs]: [{}][{}/{}/{}], lr: {:.12f}, loss: {:.12f}'.format(epoch, step, steps_per_epoch, global_step, current_lr, loss))

            duration += time.time() - before_op_time
            if global_step and global_step % args.log_freq == 0 and not model_just_loaded:
                var_sum = [var.sum() for var in model.parameters() if var.requires_grad]
                var_cnt = len(var_sum)
                var_sum = torch.stack(var_sum).sum().detach()
                examples_per_sec = args.batch_size / duration * args.log_freq
                duration = 0
                time_sofar = (time.time() - start_time) / 3600
                training_time_left = (num_total_steps / global_step - 1.0) * time_sofar
                if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % ngpus_per_node == 0):
                    print("{}".format(args.model_name))
                print_string = 'GPU: {} | examples/s: {:4.2f} | loss: {:.5f} | var sum: {:.3f} avg: {:.3f} | time elapsed: {:.2f}h | time left: {:.2f}h'
                print(print_string.format(args.gpu, examples_per_sec, loss, var_sum.item(), var_sum.item()/var_cnt, time_sofar, training_time_left))

                if not args.multiprocessing_distributed or (args.multiprocessing_distributed
                                                            and args.rank % ngpus_per_node == 0):
                    writer.add_scalar('silog_loss', loss, global_step)
                    writer.add_scalar('learning_rate', current_lr, global_step)
                    writer.add_scalar('var average', var_sum.item()/var_cnt, global_step)
                    depth_gt = torch.where(depth_gt < 1e-3, depth_gt * 0 + 1e3, depth_gt)
                    for i in range(min(num_log_images, depth_est.shape[0])):
                        writer.add_image('depth_gt/image/{}'.format(i), normalize_result(1/depth_gt[i, :, :, :].data), global_step)
                        writer.add_image('depth_est/image/{}'.format(i), normalize_result(1/depth_est[i, :, :, :].data), global_step)
                        if torch.is_tensor(reduc1x1) and reduc1x1.dim() == 4 and reduc1x1.shape[1] == 1:  # [IEB] head returns None / iteration lists here
                            writer.add_image('reduc1x1/image/{}'.format(i), normalize_result(1/reduc1x1[i, :, :, :].data), global_step)
                        if torch.is_tensor(lpg2x2) and lpg2x2.dim() == 4 and lpg2x2.shape[1] == 1:  # [IEB] head returns None / iteration lists here
                            writer.add_image('lpg2x2/image/{}'.format(i), normalize_result(1/lpg2x2[i, :, :, :].data), global_step)
                        if torch.is_tensor(lpg4x4) and lpg4x4.dim() == 4 and lpg4x4.shape[1] == 1:  # [IEB] head returns None / iteration lists here
                            writer.add_image('lpg4x4/image/{}'.format(i), normalize_result(1/lpg4x4[i, :, :, :].data), global_step)
                        if torch.is_tensor(lpg8x8) and lpg8x8.dim() == 4 and lpg8x8.shape[1] == 1:  # [IEB] head returns None / iteration lists here
                            writer.add_image('lpg8x8/image/{}'.format(i), normalize_result(1/lpg8x8[i, :, :, :].data), global_step)
                        writer.add_image('image/image/{}'.format(i), inv_normalize(image[i, :, :, :]).data, global_step)
                    writer.flush()

            if not args.do_online_eval and global_step and global_step % args.save_freq == 0:
                if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % ngpus_per_node == 0):
                    checkpoint = {'global_step': global_step,
                                  'model': model.state_dict(),
                                  'optimizer': optimizer.state_dict()}
                    torch.save(checkpoint, args.log_directory + '/' + args.model_name + '/model-{}'.format(global_step))

            if args.do_online_eval and global_step and global_step % args.eval_freq == 0 and not model_just_loaded:
                time.sleep(0.1)
                model.eval()
                eval_measures = online_eval(model, dataloader_eval, gpu, ngpus_per_node)
                if eval_measures is not None:
                    for i in range(9):
                        eval_summary_writer.add_scalar(eval_metrics[i], eval_measures[i].cpu(), int(global_step))
                        measure = eval_measures[i]
                        is_best = False
                        if i < 6 and measure < best_eval_measures_lower_better[i]:
                            old_best = best_eval_measures_lower_better[i].item()
                            best_eval_measures_lower_better[i] = measure.item()
                            is_best = True
                        elif i >= 6 and measure > best_eval_measures_higher_better[i-6]:
                            old_best = best_eval_measures_higher_better[i-6].item()
                            best_eval_measures_higher_better[i-6] = measure.item()
                            is_best = True
                        if is_best:
                            old_best_step = best_eval_steps[i]
                            old_best_name = '/model-{}-best_{}_{:.5f}'.format(old_best_step, eval_metrics[i], old_best)
                            model_path = args.log_directory + '/' + args.model_name + old_best_name
                            if os.path.exists(model_path):
                                os.remove(model_path)   # [E1/D8] was os.system('rm ...')
                            best_eval_steps[i] = global_step
                            model_save_name = '/model-{}-best_{}_{:.5f}'.format(global_step, eval_metrics[i], measure)
                            print('New best for {}. Saving model: {}'.format(eval_metrics[i], model_save_name))
                            checkpoint = {'global_step': global_step,
                                          'model': model.state_dict(),
                                          'optimizer': optimizer.state_dict(),
                                          'best_eval_measures_higher_better': best_eval_measures_higher_better,
                                          'best_eval_measures_lower_better': best_eval_measures_lower_better,
                                          'best_eval_steps': best_eval_steps
                                          }
                            torch.save(checkpoint, args.log_directory + '/' + args.model_name + model_save_name)
                    eval_summary_writer.flush()
                model.train()
                block_print()
                set_misc(model)
                enable_print()

            model_just_loaded = False
            global_step += 1

            session_steps += 1
            if args.resume_freq > 0 and global_step % args.resume_freq == 0 and is_primary(args):
                save_resume_checkpoint(args, model, optimizer, global_step, best_eval_measures_higher_better,
                                       best_eval_measures_lower_better, best_eval_steps, 'model-latest')

            # [kops/R1,R2] coordinated clean stop: every rank sees the same decision at the same step
            stop_reason = None
            if args.max_steps_this_session > 0 and session_steps >= args.max_steps_this_session:
                stop_reason = 'max_steps_this_session'
            if args.max_wallclock_seconds > 0 and (global_step % 10 == 0 or stop_reason):
                flag = torch.tensor([1.0 if (time.time() - start_time) > args.max_wallclock_seconds else 0.0], device='cuda')
                if args.distributed:
                    dist.broadcast(flag, src=0)
                if flag.item() > 0 and stop_reason is None:
                    stop_reason = 'max_wallclock_seconds'
            if stop_reason is not None and global_step < num_total_steps:
                stop_info = {'reason': stop_reason, 'global_step': int(global_step), 'epoch': int(global_step // steps_per_epoch)}
                break
            if args.total_updates > 0 and global_step >= num_total_steps:  # [C48] endpoint inside an epoch
                break

        if stop_info is not None:
            break
        if args.total_updates > 0 and global_step >= num_total_steps:  # [C48]
            break
        resume_skip = 0
        epoch += 1
        if args.resume_freq > 0 and is_primary(args):   # epoch boundary: exact resume point (data order restarts at epoch start)
            save_resume_checkpoint(args, model, optimizer, global_step, best_eval_measures_higher_better,
                                   best_eval_measures_lower_better, best_eval_steps, 'model-latest')
       
    if stop_info is not None:
        if is_primary(args):
            save_resume_checkpoint(args, model, optimizer, global_step, best_eval_measures_higher_better,
                                   best_eval_measures_lower_better, best_eval_steps, 'model-latest',
                                   extra={'epoch': stop_info['epoch'], 'steps_per_epoch': steps_per_epoch, 'num_total_steps': num_total_steps})
            with open(os.path.join(args.log_directory, args.model_name, 'STOP_REASON.json'), 'w') as f:
                json.dump(stop_info, f)
        if args.distributed:
            dist.barrier()
        print('[E1] clean stop: {}'.format(stop_info), flush=True)
        return

    # [E1/D6] final endpoint checkpoint (the endpoint used for reporting; best-per-metric files are monitoring only)
    if is_primary(args):
        save_resume_checkpoint(args, model, optimizer, global_step, best_eval_measures_higher_better,
                               best_eval_measures_lower_better, best_eval_steps, 'model-final-step{}'.format(global_step))
        if EMA_STATE is not None:  # [EMA] eval-ready copy: 'model' = EMA weights
            torch.save({'global_step': global_step, 'model': EMA_STATE, 'ema_decay': args.ema_decay, 'seed': args.seed},
                       os.path.join(args.log_directory, args.model_name, 'model-final-step{}-ema'.format(global_step)))

    if not args.multiprocessing_distributed or (args.multiprocessing_distributed and args.rank % ngpus_per_node == 0):
        writer.close()
        if args.do_online_eval:
            eval_summary_writer.close()

def main():
    if args.mode != 'train':
        print('bts_main.py is only for training. Use bts_test.py instead.')
        return -1

    model_filename = args.model_name + '.py'
    exp_dir = os.path.join(args.log_directory, args.model_name)
    os.makedirs(exp_dir, exist_ok=True)   # [E1/D8] was os.system('mkdir'/'cp'/'rm')

    shutil.copy(sys.argv[1], os.path.join(exp_dir, os.path.basename(sys.argv[1])))

    if args.checkpoint_path == '':
        shutil.copy('bts.py', os.path.join(exp_dir, model_filename))
        for f in ('bts_main.py', 'bts_dataloader.py'):
            shutil.copy(f, os.path.join(exp_dir, f))
    else:
        loaded_model_dir = os.path.dirname(args.checkpoint_path)
        loaded_model_name = os.path.basename(loaded_model_dir)
        src = os.path.join(loaded_model_dir, loaded_model_name + '.py')
        dst = os.path.join(exp_dir, model_filename)
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)

    torch.cuda.empty_cache()
    args.distributed = args.world_size > 1 or args.multiprocessing_distributed

    ngpus_per_node = torch.cuda.device_count()
    if ngpus_per_node > 1 and not args.multiprocessing_distributed:
        print("This machine has more than 1 gpu. Please specify --multiprocessing_distributed, or set \'CUDA_VISIBLE_DEVICES=0\'")
        return -1

    if args.do_online_eval:
        print("You have specified --do_online_eval.")
        print("This will evaluate the model every eval_freq {} steps and save best models for individual eval metrics."
              .format(args.eval_freq))

    if args.multiprocessing_distributed:
        args.world_size = ngpus_per_node * args.world_size
        mp.spawn(main_worker, nprocs=ngpus_per_node, args=(ngpus_per_node, args))
    else:
        main_worker(args.gpu, ngpus_per_node, args)


if __name__ == '__main__':
    main()
