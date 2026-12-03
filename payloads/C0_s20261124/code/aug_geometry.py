"""Exact camera rays for BTS NYU training augmentation (Lane L/G, VNL and CAM arms).

BTS NYU train pipeline (verified in bts_dataloader.py eaf8d153, lines 139-158 + train_preprocess):
  1. fixed crop (43, 45, 608, 472)            -> 565 x 427 image, principal point shifts by (-43, -45)
  2. PIL rotate(angle) about the IMAGE CENTRE  (expand=False, same size), angle ~ U(-degree, degree)
  3. random crop (x, y) to input_h x input_w
  4. horizontal flip with p = 0.5
For every output pixel we map back to the ORIGINAL 640x480 pixel it came from and use the true ray
K^-1 [x0, y0, 1]. GT depth is transformed identically (nearest), so this is exact, not approximate.
Rotating about the image centre instead of the principal point is therefore handled exactly.
NYU intrinsics: NYU Depth V2 toolbox constants (fx, fy, cx, cy) = (518.8579, 519.4696, 325.5824, 253.7362);
fx also appears as the 'focal' column of the BTS file list.
"""
from __future__ import annotations

import math

import torch

NYU_K = (518.8579, 519.4696, 325.5824, 253.7362)
NYU_FIXED_CROP = (43, 45)          # left, top
NYU_FIXED_SIZE = (565, 427)        # width, height after fixed crop


def source_pixels(angle_deg, crop_x, crop_y, flip, out_h, out_w, size=NYU_FIXED_SIZE, device=None, dtype=torch.float64):
    """Map output pixel indices to pixel indices of the fixed-cropped (pre-rotation) image.

    PIL Image.rotate(angle) rotates content counter-clockwise by `angle` degrees about (w/2, h/2) in
    PIL's continuous coordinates, i.e. about ((w-1)/2, (h-1)/2) in pixel-index coordinates. The output
    pixel at index p samples the input at c + R(+angle) (p - c) with y pointing down (PIL inverse map).
    """
    w, h = size
    ys, xs = torch.meshgrid(torch.arange(out_h, device=device, dtype=dtype),
                            torch.arange(out_w, device=device, dtype=dtype), indexing="ij")
    if flip:
        xs = (out_w - 1) - xs
    xr, yr = xs + crop_x, ys + crop_y            # pixel in the rotated fixed-crop image
    cx, cy = (w - 1) / 2.0, (h - 1) / 2.0
    a = math.radians(angle_deg)
    dx, dy = xr - cx, yr - cy
    # inverse of PIL's forward rotation (counter-clockwise on screen, y down)
    xs0 = cx + math.cos(a) * dx - math.sin(a) * dy
    ys0 = cy + math.sin(a) * dx + math.cos(a) * dy
    return xs0, ys0


def augmented_rays(angle_deg, crop_x, crop_y, flip, out_h, out_w, K=NYU_K, fixed_crop=NYU_FIXED_CROP,
                   device=None, dtype=torch.float64):
    """True camera rays (3, out_h, out_w) for one augmented NYU training sample.

    A horizontal flip mirrors the world; we keep rays in the mirrored camera (x -> -x) so that GT and
    prediction live in the same, still-pinhole, mirrored frame.
    """
    fx, fy, cx, cy = K
    xs0, ys0 = source_pixels(angle_deg, crop_x, crop_y, False, out_h, out_w, device=device, dtype=dtype)
    X = (xs0 + fixed_crop[0] - cx) / fx
    Y = (ys0 + fixed_crop[1] - cy) / fy
    if flip:
        X = torch.flip(-X, dims=[1])
        Y = torch.flip(Y, dims=[1])
    return torch.stack([X, Y, torch.ones_like(X)], 0)


def rays_batch(aug, out_h, out_w, device=None, dtype=torch.float32):
    """aug: (B,4) tensor [angle_deg, crop_x, crop_y, flip] -> rays (B,3,H,W)."""
    rays = [augmented_rays(float(a[0]), float(a[1]), float(a[2]), bool(a[3] > 0.5), out_h, out_w,
                           device=device, dtype=torch.float64) for a in aug]
    return torch.stack(rays, 0).to(dtype)
