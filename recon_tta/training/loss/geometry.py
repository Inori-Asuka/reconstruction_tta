"""Differentiable camera geometry for self-supervised objectives.

Provides the core projective warping primitive used by photometric, track-based,
and matcher-based reprojection losses.  The formulation follows the standard
multi-view geometry pipeline:

    X_ref = D_ref(p) * K_ref^{-1} * p̃           (backprojection)
    X_src = T_src^{-1} * T_ref * X_ref          (coordinate transform)
    p̂_src = π(K_src * X_src)                    (projection)

Reference: Monodepth2 (Godard et al., ICCV 2019), VGGT (Wang et al., 2025).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

EPS = 1.0e-7


def pixel_grid(height: int, width: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Homogeneous pixel coordinate grid [1, H*W, 3] with (x, y, 1)."""
    ys, xs = torch.meshgrid(
        torch.arange(height, device=device, dtype=dtype),
        torch.arange(width, device=device, dtype=dtype),
        indexing="ij",
    )
    return torch.stack([xs, ys, torch.ones_like(xs)], dim=-1).view(1, height * width, 3)


def warp_source_to_reference(
    src_rgb_e3hw: torch.Tensor,
    ref_depth_e1hw: torch.Tensor,
    ref_intrinsics_e33: torch.Tensor,
    ref_c2w_e44: torch.Tensor,
    src_intrinsics_e33: torch.Tensor,
    src_w2c_e44: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Differentiable projective warping: backproject + transform + project + sample.

    For each pixel in the reference frame:
      1. Backproject to camera space: X_cam = D_ref * K_ref^{-1} * [x, y, 1]^T
      2. Transform to source camera:  X_src = W_src * C_ref * [X_cam; 1]
      3. Project to source pixel:      p̂ = K_src * X_src[:3]  →  (p̂_x/p̂_z, p̂_y/p̂_z)
      4. Bilinear sample the source RGB at p̂

    Args:
        src_rgb_e3hw: Source images [E, 3, H, W] in [0, 1] or [0, 255]
        ref_depth_e1hw: Reference depth maps [E, 1, H, W]
        ref_intrinsics_e33: Reference intrinsics [E, 3, 3]
        ref_c2w_e44: Reference camera-to-world poses [E, 4, 4]
        src_intrinsics_e33: Source intrinsics [E, 3, 3]
        src_w2c_e44: Source world-to-camera poses [E, 4, 4]

    Returns:
        warped_rgb: Source RGB sampled at projected pixel locations [E, 3, H, W]
        valid_mask: Boolean mask of valid projections [E, 1, H, W].
                    A pixel is valid when: reference depth > 0, projected point
                    is in front of the source camera, and the projected pixel
                    lies within the source image bounds.
    """
    num_edges, _, height, width = src_rgb_e3hw.shape
    grid = pixel_grid(height, width, device=src_rgb_e3hw.device, dtype=src_rgb_e3hw.dtype).expand(num_edges, -1, -1)

    # Backproject: X_cam = D * K^{-1} * p̃
    cam = torch.bmm(torch.linalg.inv(ref_intrinsics_e33), grid.transpose(1, 2))
    cam = cam * ref_depth_e1hw.view(num_edges, 1, -1)

    # Transform to source camera frame
    cam_h = torch.cat([cam, torch.ones_like(cam[:, :1])], dim=1)
    src_cam = torch.bmm(src_w2c_e44, torch.bmm(ref_c2w_e44, cam_h))[:, :3]

    # Project to source pixel coordinates: p̂ = K * X_src
    proj = torch.bmm(src_intrinsics_e33, src_cam)
    x = proj[:, 0:1] / (proj[:, 2:3] + EPS)  # u = fx * X/Z + cx
    y = proj[:, 1:2] / (proj[:, 2:3] + EPS)  # v = fy * Y/Z + cy

    # Normalize to [-1, 1] for grid_sample
    x_norm = 2.0 * (x / max(width - 1, 1)) - 1.0
    y_norm = 2.0 * (y / max(height - 1, 1)) - 1.0
    sample_grid = torch.stack([x_norm, y_norm], dim=-1).view(num_edges, height, width, 2)

    # Validity: depth > 0, point in front of camera, within image bounds
    valid = (
        (ref_depth_e1hw > EPS)
        & (src_cam[:, 2:3].view(num_edges, 1, height, width) > EPS)
        & (sample_grid[..., 0].abs().unsqueeze(1) <= 1.0)
        & (sample_grid[..., 1].abs().unsqueeze(1) <= 1.0)
    )

    warped = F.grid_sample(src_rgb_e3hw, sample_grid, mode="bilinear", padding_mode="border", align_corners=True)
    return warped, valid

