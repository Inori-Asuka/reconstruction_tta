"""Array/tensor conversion helpers."""

from __future__ import annotations

import numpy as np
import torch


def rgb_nhwc_to_n3hw(rgb_nhwc: np.ndarray | torch.Tensor) -> torch.Tensor:
    tensor = torch.as_tensor(rgb_nhwc).permute(0, 3, 1, 2).contiguous().float()
    return tensor / 255.0 if torch.max(tensor) > 1.5 else tensor

