"""Adapter drift regularization.

Penalizes deviation of PEFT parameters from their initial (pre-adaptation) values
to prevent catastrophic forgetting and overfitting on short sequences.
"""

from __future__ import annotations

import torch


def compute_adapter_delta_l2(
    current: dict[str, torch.nn.Parameter],
    initial: dict[str, torch.Tensor],
) -> torch.Tensor:
    """Mean L2 penalty on PEFT parameter drift from initial values.

    Args:
        current: Current trainable parameters (named).
        initial: Reference parameter snapshots from before adaptation.

    Returns:
        Scalar loss = mean over parameters of mean((θ_current - θ_initial)²).
    """
    if not current:
        raise ValueError("No trainable adapter parameters found")
    total = None
    count = 0
    for name, param in current.items():
        ref = initial[name].to(device=param.device, dtype=param.dtype)
        value = (param - ref).pow(2).mean()
        total = value if total is None else total + value
        count += 1
    return total / max(count, 1)

