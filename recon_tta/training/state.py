"""PEFT state serialization."""

from __future__ import annotations

from pathlib import Path

import torch


STATE_FORMAT = "recon_tta_vggt_peft_v1"


def save_peft_state(
    path: str | Path,
    *,
    sequence_id: str,
    adapter_type: str,
    checkpoint: str,
    peft_state: dict[str, torch.Tensor],
) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format": STATE_FORMAT,
            "sequence_id": sequence_id,
            "adapter_type": adapter_type,
            "checkpoint": checkpoint,
            "peft_state": {key: value.detach().cpu().float() for key, value in peft_state.items()},
        },
        path,
    )


def load_peft_state(path: str | Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("format") != STATE_FORMAT:
        raise ValueError(f"Unsupported PEFT state format: {payload.get('format')}")
    return payload

