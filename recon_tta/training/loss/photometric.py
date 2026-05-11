"""Multi-frame photometric reprojection objective.

Implements the self-supervised monocular depth estimation loss from Monodepth2
(Godard et al., ICCV 2019), adapted for multi-view VGGT test-time adaptation.

Formulation:
    L_photo = α * (1 - SSIM(I_ref, Î_ref)) / 2 + (1-α) * |I_ref - Î_ref|₁

where Î_ref is the reference image reconstructed by warping a source image
through the predicted depth and camera poses.  Edge-aware smoothness and
optional auto-masking (to handle static-camera frames) follow the original.

Reference:
    Godard et al., "Digging into Self-Supervised Monocular Depth Estimation", ICCV 2019.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .geometry import EPS, warp_source_to_reference


class SSIM(nn.Module):
    """Structural dissimilarity (1 - SSIM) / 2, following Monodepth2 formulation.

    Uses a 3x3 average pooling for the mean/variance statistics, matching the
    original implementation for photometric reprojection loss.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pool = nn.AvgPool2d(3, 1)
        self.pad = nn.ReflectionPad2d(1)
        self.c1 = 0.01**2
        self.c2 = 0.03**2

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x = self.pad(x)
        y = self.pad(y)
        mu_x = self.pool(x)
        mu_y = self.pool(y)
        sig_x = self.pool(x**2) - mu_x**2
        sig_y = self.pool(y**2) - mu_y**2
        sig_xy = self.pool(x * y) - mu_x * mu_y
        num = (2 * mu_x * mu_y + self.c1) * (2 * sig_xy + self.c2)
        den = (mu_x**2 + mu_y**2 + self.c1) * (sig_x + sig_y + self.c2)
        return torch.clamp((1 - num / den) / 2, 0, 1)


def _edge_pairs(
    n: int, offsets: tuple[int, ...], bidirectional: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build (src, ref) frame-index pairs for a window of n frames.

    For each offset o, pairs (j-o, j) are formed for all j >= o.
    When bidirectional=True, the reversed pair (j, j-o) is also added.
    """
    src, ref = [], []
    for offset in offsets:
        for j in range(offset, n):
            i = j - offset
            src.append(i)
            ref.append(j)
            if bidirectional:
                src.append(j)
                ref.append(i)
    return torch.tensor(src, device=device), torch.tensor(ref, device=device)


def _smoothness(depth_nhw: torch.Tensor, rgb_n3hw: torch.Tensor) -> torch.Tensor:
    """Edge-aware inverse-depth smoothness regularizer (Monodepth2 Eq. 5).

    Penalizes depth gradients weighted by image gradients: large RGB edges
    suppress the smoothness penalty, preserving object boundaries.
    """
    inv = torch.zeros_like(depth_nhw)
    valid = depth_nhw > EPS
    inv[valid] = 1.0 / depth_nhw[valid]
    inv = inv / inv.mean(dim=(1, 2), keepdim=True).clamp_min(EPS)
    inv = inv.unsqueeze(1)
    dx = (inv[:, :, :, :-1] - inv[:, :, :, 1:]).abs() * torch.exp(
        -(rgb_n3hw[:, :, :, :-1] - rgb_n3hw[:, :, :, 1:]).abs().mean(1, keepdim=True)
    )
    dy = (inv[:, :, :-1, :] - inv[:, :, 1:, :]).abs() * torch.exp(
        -(rgb_n3hw[:, :, :-1, :] - rgb_n3hw[:, :, 1:, :]).abs().mean(1, keepdim=True)
    )
    return dx.mean() + dy.mean()


def compute_photometric_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    edge_offsets: tuple[int, ...] = (1,),
    lambda_photo: float = 1.0,
    lambda_smooth: float = 1.0e-3,
    use_confidence_weight: bool = False,
    use_auto_mask: bool = False,
    bidirectional: bool = False,
) -> dict[str, torch.Tensor | int]:
    """Self-supervised multi-frame photometric reprojection loss.

    For each (src, ref) frame pair, warps the source frame into the reference
    view using predicted depth and poses, then compares with the actual
    reference frame via SSIM + L1.

    Args:
        rgb_n3hw: Input RGB frames [N, 3, H, W] in [0, 1] or [0, 255].
        prediction: Dict with keys ``depth_nhw`` [N,H,W], ``intrinsics_n33`` [N,3,3],
                    ``c2w_n44`` [N,4,4], ``w2c_n44`` [N,4,4],
                    and optionally ``depth_conf_nhw`` [N,H,W].
        edge_offsets: Frame-gap sizes for constructing (src, ref) pairs.
        lambda_photo: Weight for the photometric term.
        lambda_smooth: Weight for the edge-aware smoothness term.
        use_confidence_weight: If True, weight reprojection error by VGGT depth confidence.
        use_auto_mask: If True, apply Monodepth2 auto-masking to filter static-camera frames.
        bidirectional: If True, evaluate both forward and backward reprojection for each pair.

    Returns:
        Dict with ``loss`` (scalar total), ``photo``, ``smooth``, ``valid_ratio``,
        and ``num_edges`` (int).
    """
    depth = prediction["depth_nhw"]
    src_idx, ref_idx = _edge_pairs(rgb_n3hw.shape[0], edge_offsets, bidirectional, rgb_n3hw.device)
    if src_idx.numel() == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "photo": zero, "smooth": zero, "valid_ratio": zero, "num_edges": 0}
    warped, valid = warp_source_to_reference(
        rgb_n3hw[src_idx],
        depth[ref_idx].unsqueeze(1),
        prediction["intrinsics_n33"][ref_idx],
        prediction["c2w_n44"][ref_idx],
        prediction["intrinsics_n33"][src_idx],
        prediction["w2c_n44"][src_idx],
    )
    ref_rgb = rgb_n3hw[ref_idx]
    ssim = SSIM().to(rgb_n3hw.device)
    error = 0.85 * ssim(warped, ref_rgb).mean(1, keepdim=True) + 0.15 * (warped - ref_rgb).abs().mean(1, keepdim=True)
    if use_auto_mask:
        identity = 0.85 * ssim(rgb_n3hw[src_idx], ref_rgb).mean(1, keepdim=True) + 0.15 * (rgb_n3hw[src_idx] - ref_rgb).abs().mean(1, keepdim=True)
        error = torch.minimum(error, identity + torch.randn_like(identity) * 1.0e-5)
    weight = valid.float()
    if use_confidence_weight:
        weight = weight * prediction["depth_conf_nhw"][ref_idx].unsqueeze(1).clamp_min(0)
    photo = (error * weight).sum() / weight.sum().clamp_min(1.0)
    smooth = _smoothness(depth, rgb_n3hw)
    return {"loss": lambda_photo * photo + lambda_smooth * smooth, "photo": photo, "smooth": smooth, "valid_ratio": valid.float().mean(), "num_edges": int(src_idx.numel())}

