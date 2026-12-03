"""RepViT-first loss library (Lane L): SILog-fp32, masked multi-scale log-gradient (G),
masked BerHu (B), Virtual Normal (V). Pure functions; no trainer side effects.

Conventions: depth tensors are (B,1,H,W) or (B,H,W) metric depth; `mask` is bool, True = valid GT.
All reductions are over valid elements only. Every loss returns a 0-dim tensor and never NaN for
an all-invalid batch (returns 0 with requires_grad preserved through pred).
References: SILog (Eigen 2014, BTS 2019), gradient matching (Li & Snavely, MegaDepth CVPR 2018),
BerHu (Laina et al., 3DV 2016), Virtual Normal (Yin et al., ICCV 2019).
"""
from __future__ import annotations

import torch


def _as4d(x):
    return x if x.dim() == 4 else x.unsqueeze(1)


def _zero_like_graph(pred):
    return pred.sum() * 0.0


def silog_fp32(pred, gt, mask, variance_focus=0.85, eps=1e-3, scale=10.0):
    """BTS SILog computed in float32 with log(clamp(.,eps)). Identical to BTS when pred>=eps."""
    pred, gt, mask = _as4d(pred), _as4d(gt), _as4d(mask)
    if not bool(mask.any()):
        return _zero_like_graph(pred)
    d = torch.log(pred.float().clamp_min(eps)[mask]) - torch.log(gt.float()[mask])
    var = (d ** 2).mean() - variance_focus * d.mean() ** 2
    return torch.sqrt(var.clamp_min(0.0) + 1e-12) * scale


def masked_multiscale_log_gradient(pred, gt, mask, scales=4, eps=1e-3):
    """MegaDepth-style gradient matching on R = log(pred) - log(gt).

    For each scale s (stride 2^s subsampling), penalise |dR/dx| and |dR/dy| only where BOTH
    neighbouring pixels are valid. Scale-invariant: pred = c*gt gives exactly 0.
    """
    pred, gt, mask = _as4d(pred), _as4d(gt), _as4d(mask)
    r = torch.log(pred.float().clamp_min(eps)) - torch.log(gt.float().clamp_min(eps))
    r = torch.where(mask, r, torch.zeros_like(r))
    total, count = _zero_like_graph(pred), 0
    for s in range(scales):
        step = 2 ** s
        rs, ms = r[..., ::step, ::step], mask[..., ::step, ::step]
        if rs.shape[-1] > 1:
            mx = ms[..., :, 1:] & ms[..., :, :-1]
            if bool(mx.any()):
                total = total + (rs[..., :, 1:] - rs[..., :, :-1]).abs()[mx].mean()
                count += 1
        if rs.shape[-2] > 1:
            my = ms[..., 1:, :] & ms[..., :-1, :]
            if bool(my.any()):
                total = total + (rs[..., 1:, :] - rs[..., :-1, :]).abs()[my].mean()
                count += 1
    return total / max(count, 1)


def masked_berhu(pred, gt, mask, c_ratio=0.2):
    """Reverse Huber on absolute residual |pred-gt| over valid pixels.

    Locked reduction rule: c = c_ratio * max(|r|) over ALL valid pixels of the batch, detached.
    |r| <= c -> |r| ; |r| > c -> (r^2 + c^2) / (2c). Continuous at c.
    """
    pred, gt, mask = _as4d(pred), _as4d(gt), _as4d(mask)
    if not bool(mask.any()):
        return _zero_like_graph(pred)
    r = (pred.float() - gt.float())[mask].abs()
    c = (c_ratio * r.max()).detach().clamp_min(1e-6)
    loss = torch.where(r <= c, r, (r ** 2 + c ** 2) / (2 * c))
    return loss.mean()


def backproject(depth, K):
    """depth (B,1,H,W), K (B,3,3) -> points (B,3,H,W) in camera frame using pixel centres."""
    depth = _as4d(depth).float()
    b, _, h, w = depth.shape
    ys, xs = torch.meshgrid(torch.arange(h, device=depth.device, dtype=torch.float32),
                            torch.arange(w, device=depth.device, dtype=torch.float32), indexing="ij")
    pix = torch.stack([xs, ys, torch.ones_like(xs)], 0).reshape(3, -1)  # (3,HW)
    rays = torch.linalg.inv(K.float()) @ pix.unsqueeze(0)  # (B,3,HW)
    return (rays * depth.reshape(b, 1, -1)).reshape(b, 3, h, w)


def virtual_normal_loss(pred, gt, mask, K=None, num_triplets=20000, min_gt_area=1e-3,
                        min_side=0.02, generator=None, rays=None):
    """Yin et al. ICCV 2019 virtual normal loss, masked.

    Samples `num_triplets` pixel triplets per image among valid pixels, back-projects GT and pred
    with the SAME camera rays (either from an un-augmented K, or exact per-pixel `rays` (B,3,H,W)
    from aug_geometry for augmented samples), rejects degenerate GT triangles (any side < min_side m
    or area < min_gt_area m^2), and returns mean L1 between unit normals. Scale-invariant in pred.
    """
    pred, gt, mask = _as4d(pred), _as4d(gt), _as4d(mask)
    if rays is not None:
        pp, pg = rays.float() * pred.float(), rays.float() * gt.float()
    else:
        pp, pg = backproject(pred, K), backproject(gt, K)
    b = pred.shape[0]
    losses = []
    for i in range(b):
        idx = mask[i, 0].reshape(-1).nonzero(as_tuple=False).squeeze(1)
        if idx.numel() < 3:
            continue
        sel = idx[torch.randint(idx.numel(), (num_triplets, 3), generator=generator, device=idx.device)]
        P = pp[i].reshape(3, -1)[:, sel]  # (3,T,3)
        G = pg[i].reshape(3, -1)[:, sel]
        ga, gb_, gc = G[:, :, 0], G[:, :, 1], G[:, :, 2]
        e1, e2, e3 = gb_ - ga, gc - ga, gc - gb_
        ng = torch.cross(e1, e2, dim=0)
        area = 0.5 * ng.norm(dim=0)
        sides_ok = (e1.norm(dim=0) > min_side) & (e2.norm(dim=0) > min_side) & (e3.norm(dim=0) > min_side)
        ok = sides_ok & (area > min_gt_area)
        if not bool(ok.any()):
            continue
        pa, pb, pc = P[:, :, 0], P[:, :, 1], P[:, :, 2]
        npred = torch.cross(pb - pa, pc - pa, dim=0)
        ng_u = ng[:, ok] / ng[:, ok].norm(dim=0, keepdim=True).clamp_min(1e-12)
        np_u = npred[:, ok] / npred[:, ok].norm(dim=0, keepdim=True).clamp_min(1e-12)
        losses.append((np_u - ng_u).abs().sum(0).mean())
    if not losses:
        return _zero_like_graph(pred)
    return torch.stack(losses).mean()


def combined_loss(pred, gt, mask, K=None, lam_g=0.0, lam_v=0.0, lam_b=0.0, variance_focus=0.85,
                  generator=None, return_parts=False, rays=None, num_triplets=20000):
    """SILog + lam_g*G + lam_v*V + lam_b*B. Factorial cell = which lambdas are non-zero."""
    parts = {"silog": silog_fp32(pred, gt, mask, variance_focus)}
    if lam_g:
        parts["grad"] = masked_multiscale_log_gradient(pred, gt, mask)
    if lam_v:
        if K is None and rays is None:
            raise ValueError("VNL requires augmentation-corrected intrinsics K or per-pixel rays")
        parts["vnl"] = virtual_normal_loss(pred, gt, mask, K, generator=generator, rays=rays,
                                           num_triplets=num_triplets)
    if lam_b:
        parts["berhu"] = masked_berhu(pred, gt, mask)
    total = parts["silog"] + lam_g * parts.get("grad", 0.0) + lam_v * parts.get("vnl", 0.0) \
        + lam_b * parts.get("berhu", 0.0)
    return (total, parts) if return_parts else total
