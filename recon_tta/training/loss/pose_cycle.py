"""Pose cycle consistency loss.

Enforces that composing relative camera transforms around a cycle of frames
yields the identity transform. This is a fundamental geometric constraint that
penalizes pose drift without any external supervision.

Formulation:
    T_cycle = T_A→B · T_B→C · T_C→A
    L = Σ_{triplets} ρ_rot(R_cycle - I) + λ_trans * ||t_cycle||

where ρ_rot uses the Frobenius norm on the rotation residual.

Reference:
    This is a standard multi-view geometry constraint used in SLAM/SfM
    loop closure and pose-graph optimization.
"""

from __future__ import annotations

import torch

from .geometry import EPS


def _compose_se3(T_ab: torch.Tensor, T_bc: torch.Tensor) -> torch.Tensor:
    """Compose two SE(3) transforms: T_ac = T_ab · T_bc."""
    R_ab = T_ab[..., :3, :3]   # [..., 3, 3]
    t_ab = T_ab[..., :3, 3]    # [..., 3]
    R_bc = T_bc[..., :3, :3]
    t_bc = T_bc[..., :3, 3]
    R_ac = R_ab @ R_bc
    t_ac = (R_ab @ t_bc.unsqueeze(-1)).squeeze(-1) + t_ab
    leading = T_ab.shape[:-2]
    T_ac = torch.eye(4, device=T_ab.device, dtype=T_ab.dtype).expand(*leading, 4, 4).clone()
    T_ac[..., :3, :3] = R_ac
    T_ac[..., :3, 3] = t_ac
    return T_ac


def _cycle_error(
    T_ab: torch.Tensor, T_bc: torch.Tensor, T_ca: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute rotation and translation error for a 3-frame cycle."""
    T_cycle = _compose_se3(_compose_se3(T_ab, T_bc), T_ca)
    R_err = T_cycle[..., :3, :3] - torch.eye(3, device=T_cycle.device, dtype=T_cycle.dtype)
    t_err = T_cycle[..., :3, 3]
    # Frobenius norm over the last two dims for rotation, L2 for translation
    rot_err = R_err.reshape(-1, 3, 3).norm(dim=(1, 2)).mean()
    trans_err = t_err.reshape(-1, 3).norm(dim=1).mean()
    return rot_err, trans_err


def compute_pose_cycle_loss(
    rgb_n3hw: torch.Tensor,
    prediction: dict[str, torch.Tensor],
    *,
    max_triplets: int = 20,
    lambda_trans: float = 1.0,
    sample_stride: int = 1,
) -> dict[str, torch.Tensor | int]:
    """Pose cycle consistency over randomly sampled three-frame triplets.

    For each triplet (i, j, k):
        T_i→j = c2w[j] · w2c[i] gives the relative transform from i to j.
        The cycle T_i→j · T_j→k · T_k→i should equal identity.

    Args:
        rgb_n3hw: Input frames [N, 3, H, W] (used for device/dtype and N).
        prediction: Dict with ``c2w_n44`` and ``w2c_n44``.
        max_triplets: Maximum number of random triplets to sample per step.
        lambda_trans: Weight for the translation error (rotation is weight 1.0).
        sample_stride: Minimum frame distance between triplet members.

    Returns:
        Dict with ``loss``, ``rotation_error``, ``translation_error``, ``num_triplets``.
    """
    n_frames = rgb_n3hw.shape[0]
    if n_frames < 3:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "rotation_error": zero, "translation_error": zero, "num_triplets": 0}

    c2w = prediction["c2w_n44"]
    w2c = prediction["w2c_n44"]

    # Build all valid triplets or sample randomly
    candidates = []
    for i in range(n_frames - 2):
        for j in range(i + sample_stride, n_frames - 1):
            for k in range(j + sample_stride, n_frames):
                candidates.append((i, j, k))

    num_triplets = min(max_triplets, len(candidates))
    if num_triplets == 0:
        zero = rgb_n3hw.new_zeros(())
        return {"loss": zero, "rotation_error": zero, "translation_error": zero, "num_triplets": 0}

    if len(candidates) > max_triplets:
        perm = torch.randperm(len(candidates), device=rgb_n3hw.device)[:num_triplets]
        selected = [candidates[int(p)] for p in perm]
    else:
        selected = candidates

    rot_errors = []
    trans_errors = []
    for i, j, k in selected:
        # Relative transform: T_a→b = c2w[b] · w2c[a]
        T_ij = c2w[j] @ w2c[i]
        T_jk = c2w[k] @ w2c[j]
        T_ki = c2w[i] @ w2c[k]
        r_err, t_err = _cycle_error(T_ij.unsqueeze(0), T_jk.unsqueeze(0), T_ki.unsqueeze(0))
        rot_errors.append(r_err)
        trans_errors.append(t_err)

    rot_error = torch.stack(rot_errors).mean() if rot_errors else rgb_n3hw.new_zeros(())
    trans_error = torch.stack(trans_errors).mean() if trans_errors else rgb_n3hw.new_zeros(())

    return {
        "loss": rot_error + float(lambda_trans) * trans_error,
        "rotation_error": rot_error,
        "translation_error": trans_error,
        "num_triplets": num_triplets,
    }
