"""Ordinal depth ranking loss.

Uses the frozen (pre-adaptation) VGGT depth prediction to define ordinal
relationships between pixel pairs, then enforces that the adapted model
preserves these relative depth orderings. This provides a stable, scale-invariant
training signal that doesn't depend on absolute depth accuracy.

Formulation:
    For pixel pairs (p, q) where frozen_D(p) < frozen_D(q) - τ_margin:
        L = Σ max(0, adapted_D(p) - adapted_D(q) + τ_loss)

This is a margin-based ranking loss that only penalizes reversed depth ordering.

Reference:
    Chen et al., "Single-Image Depth Perception in the Wild", NeurIPS 2016.
    Ranftl et al., "Towards Robust Monocular Depth Estimation", ICCV 2019.
    (Ordinal depth relations as a semi-supervised signal)
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def _sample_pixel_pairs(
    height: int, width: int, num_pairs: int, device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample random pixel coordinates for pairwise comparison."""
    total_pixels = height * width
    idx_a = torch.randint(0, total_pixels, (num_pairs,), device=device)
    idx_b = torch.randint(0, total_pixels, (num_pairs,), device=device)
    # Ensure p != q
    idx_b = torch.where(idx_a == idx_b, (idx_a + 1) % total_pixels, idx_b)
    y_a, x_a = idx_a // width, idx_a % width
    y_b, x_b = idx_b // width, idx_b % width
    return (y_a, x_a), (y_b, x_b)


def compute_ordinal_depth_loss(
    rgb_n3hw: torch.Tensor,
    teacher_prediction: dict[str, torch.Tensor],
    student_prediction: dict[str, torch.Tensor],
    *,
    margin: float = 0.05,
    num_pairs_per_frame: int = 500,
    min_depth: float = 1.0e-4,
) -> dict[str, torch.Tensor | int]:
    """Ordinal depth ranking loss: preserve depth ordering from frozen model.

    The frozen VGGT provides a reference depth ordering. The adapted model
    must not reverse confident ordinal relationships (where the log-depth
    gap exceeds ``margin`` in the frozen prediction).

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (used for device/dtype, shape).
        teacher_prediction: Frozen VGGT output with ``depth_nhw``.
        student_prediction: Adapted VGGT output with ``depth_nhw``.
        margin: Minimum log-depth gap to consider an ordinal relation confident.
        num_pairs_per_frame: Random pixel pairs sampled per frame.
        min_depth: Minimum valid depth.

    Returns:
        Dict with ``loss``, ``ordinal_error``, ``num_valid_pairs``.
    """
    n_frames = rgb_n3hw.shape[0]
    _, _, height, width = rgb_n3hw.shape

    teacher_depth = teacher_prediction["depth_nhw"].detach()
    student_depth = student_prediction["depth_nhw"]

    total_loss = rgb_n3hw.new_zeros(())
    total_pairs = 0

    for f in range(n_frames):
        td = teacher_depth[f]
        sd = student_depth[f]

        valid = (td > min_depth) & (sd > min_depth)
        if valid.sum() < 10:
            continue

        (y_a, x_a), (y_b, x_b) = _sample_pixel_pairs(
            height, width, num_pairs_per_frame, rgb_n3hw.device
        )

        td_a = td[y_a, x_a]
        td_b = td[y_b, x_b]
        sd_a = sd[y_a, x_a]
        sd_b = sd[y_b, x_b]

        # Both pixels must be valid
        pair_valid = (td_a > min_depth) & (td_b > min_depth) & (sd_a > min_depth) & (sd_b > min_depth)
        if not pair_valid.any():
            continue

        td_a, td_b = td_a[pair_valid], td_b[pair_valid]
        sd_a, sd_b = sd_a[pair_valid], sd_b[pair_valid]

        # Log depth for scale invariance
        log_td_a = torch.log(td_a)
        log_td_b = torch.log(td_b)
        log_sd_a = torch.log(sd_a)
        log_sd_b = torch.log(sd_b)

        # Ordinal relations from frozen teacher
        t_diff = log_td_a - log_td_b
        s_diff = log_sd_a - log_sd_b

        # Only enforce pairs with confident teacher ordering
        confident = t_diff.abs() > float(margin)
        if not confident.any():
            continue

        # Loss: max(0, -sign * s_diff + margin)
        # If t_diff < 0 (a closer than b), sign = -1, loss = max(0, -(-1)*s_diff + margin) = max(0, s_diff + margin)
        # i.e., penalize when s_diff > -margin (a not closer than b)
        # If t_diff > 0 (a farther than b), sign = +1, loss = max(0, -(1)*s_diff + margin) = max(0, -s_diff + margin)
        # i.e., penalize when s_diff < margin (a not farther than b)
        t_sign = torch.sign(t_diff[confident])
        s_diff_c = s_diff[confident]
        ranking_loss = F.relu(float(margin) - t_sign * s_diff_c)

        total_loss = total_loss + ranking_loss.sum()
        total_pairs += confident.sum().item()

    ordinal_error = total_loss / max(total_pairs, 1)
    return {
        "loss": ordinal_error,
        "ordinal_error": ordinal_error,
        "num_valid_pairs": total_pairs,
    }
