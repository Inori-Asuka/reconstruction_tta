"""Subset / triplet consistency loss (Test3R-style).

Runs VGGT on two different overlapping subsets of frames and enforces
consistency on the shared frames.  The core idea (Test3R, Free Geometry):
a model seeing more views or different view combinations should produce
consistent geometry for the same frame.

Formulation (see vggt_tta_self_supervised_losses.md §6, §9):
    A = {I_1, I_2, I_3, I_4, I_5}
    B = {I_1, I_6, I_7, I_8, I_9}
    L = Σ_{v∈A∩B} ||D_v^A - D_v^B|| + λ_T d(T_v^A, T_v^B)

This loss requires no external model, tracker, or matcher — it is purely
self-distillation within VGGT.

Reference:
    Test3R: "Learning to Reconstruct 3D at Test Time"
    Free Geometry: "Refining 3D Reconstruction from Longer Versions of Itself"
"""

from __future__ import annotations

import torch

from .full_partial import relative_pose_loss, scale_invariant_depth_loss


def _random_split_indices(
    n_frames: int,
    overlap_ratio: float,
    subset_ratio: float,
    seed: int,
    step: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split n_frames into subsets A and B with controlled overlap.

    Args:
        n_frames: Total number of frames.
        overlap_ratio: Fraction of subset A that also appears in subset B.
        subset_ratio: Fraction of n_frames used in each subset.
        seed: Base random seed.
        step: Current optimization step (incorporated into seed).

    Returns:
        indices_a, indices_b, overlap_idx: frame indices for subsets A, B,
        and positions in A that overlap with B.
    """
    gen = torch.Generator(device="cpu").manual_seed(int(seed) + 777 + int(step))
    subset_size = max(3, int(round(n_frames * float(subset_ratio))))
    n_overlap = max(1, int(round(subset_size * float(overlap_ratio))))
    n_unique = subset_size - n_overlap

    all_indices = torch.randperm(n_frames, generator=gen)

    # Subset A: first subset_size frames from the permutation
    indices_a = torch.sort(all_indices[:subset_size]).values

    # Subset B: overlap frames from A + unique frames from the rest
    overlap_a_positions = torch.randperm(subset_size, generator=gen)[:n_overlap]
    overlap_frames = indices_a[overlap_a_positions]

    remaining = all_indices[subset_size:]
    if remaining.numel() < n_unique:
        # If not enough remaining frames, sample with replacement from all
        unique_b = all_indices[torch.randperm(n_frames, generator=gen)[:n_unique]]
    else:
        unique_b = torch.sort(remaining[torch.randperm(remaining.numel(), generator=gen)[:n_unique]]).values

    indices_b = torch.sort(torch.cat([overlap_frames, unique_b])).values

    # Map overlap frames to positions in subset B
    overlap_in_b = torch.where(
        (indices_b.unsqueeze(1) == overlap_frames.unsqueeze(0)).any(dim=1)
    )[0]

    return indices_a, indices_b, overlap_in_b


def compute_subset_consistency_loss(
    wrapper,  # VGGTPeftWrapper, passed by the training loop
    rgb_all: torch.Tensor,
    *,
    overlap_ratio: float = 0.5,
    subset_ratio: float = 0.7,
    lambda_pose: float = 0.1,
    seed: int = 47,
    step: int = 0,
) -> dict[str, torch.Tensor]:
    """Test3R-style subset consistency: two overlapping subsets must agree.

    Runs inference twice on different overlapping subsets.  The overlap
    frames are seen in two different contexts, and the predictions must
    be consistent.  The PEFT-adapted model is used for both subsets (student),
    but gradients only flow through subset A's prediction.

    Args:
        wrapper: VGGTPeftWrapper with adapters injected.
        rgb_all: Full frame window [N, 3, H, W].
        overlap_ratio: Fraction of a subset that overlaps with the other.
        subset_ratio: Fraction of total frames used per subset.
        lambda_pose: Weight for the relative pose consistency term.
        seed: Base random seed for reproducibility.
        step: Current optimization step.

    Returns:
        Dict with ``loss``, ``depth``, ``pose`` scalar tensors.
    """
    n_frames = rgb_all.shape[0]

    if n_frames < 4:
        # Not enough frames to form two meaningful subsets
        zero = rgb_all.new_zeros(())
        return {"loss": zero, "depth": zero, "pose": zero}

    idx_a, idx_b, overlap_in_b = _random_split_indices(
        n_frames, overlap_ratio, subset_ratio, seed, step
    )

    # Forward subset A with adapters enabled (gradient flows)
    rgb_a = rgb_all.index_select(0, idx_a.to(rgb_all.device))
    pred_a = wrapper.forward_depth_pose(rgb_a, use_adapters=True)

    # Forward subset B with adapters enabled, then detach the overlap
    with torch.no_grad():
        rgb_b = rgb_all.index_select(0, idx_b.to(rgb_all.device))
        pred_b = wrapper.forward_depth_pose(rgb_b, use_adapters=True)

    # Overlap frames in subset A
    # The overlap_frames (by value) are the same frames seen in both subsets.
    # We need to find their positions in subset A.
    overlap_frames_values = idx_b[overlap_in_b]
    overlap_in_a = torch.where(
        (idx_a.unsqueeze(1) == overlap_frames_values.unsqueeze(0)).any(dim=1)
    )[0]

    depth_a = pred_a["depth_nhw"].index_select(0, overlap_in_a)
    depth_b = pred_b["depth_nhw"].index_select(0, overlap_in_b.to(rgb_all.device)).detach()
    pose_a = pred_a["c2w_n44"].index_select(0, overlap_in_a)
    pose_b = pred_b["c2w_n44"].index_select(0, overlap_in_b.to(rgb_all.device)).detach()

    depth_loss = scale_invariant_depth_loss(depth_a, depth_b)
    pose_loss = relative_pose_loss(pose_a, pose_b)

    return {"loss": depth_loss + float(lambda_pose) * pose_loss, "depth": depth_loss, "pose": pose_loss}
