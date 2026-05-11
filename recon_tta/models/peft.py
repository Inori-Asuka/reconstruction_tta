"""LoRA and VPT injection utilities for official VGGT."""

from __future__ import annotations

import types
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Sequence

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

REPO_ROOT = Path(__file__).resolve().parents[2]


def unwrap_peft_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _coerce_int_layers(layers: Sequence[int] | int | None) -> list[int] | None:
    if layers is None:
        return None
    if isinstance(layers, int):
        return [int(layers)]
    resolved = [int(layer) for layer in layers]
    if not resolved:
        raise ValueError("LoRA layer selection cannot be empty")
    return resolved


def _coerce_layer_patterns(patterns: Sequence[str] | str | None) -> list[str] | str | None:
    if patterns is None:
        return None
    if isinstance(patterns, str):
        return patterns
    resolved = [str(pattern) for pattern in patterns]
    if not resolved:
        raise ValueError("LoRA layer pattern selection cannot be empty")
    return resolved if len(resolved) > 1 else resolved[0]


def _build_lora_config_kwargs(
    *,
    rank: int,
    alpha: float,
    target_modules: Sequence[str],
    layers: Sequence[int] | int | None = None,
    layers_pattern: Sequence[str] | str | None = None,
) -> dict[str, object]:
    cfg: dict[str, object] = {
        "r": int(rank),
        "lora_alpha": float(alpha),
        "target_modules": list(target_modules),
    }
    layer_indices = _coerce_int_layers(layers)
    if layer_indices is not None:
        cfg["layers_to_transform"] = layer_indices
        cfg["layers_pattern"] = _coerce_layer_patterns(layers_pattern) or "blocks"
    elif layers_pattern is not None:
        raise ValueError("lora_layers_pattern requires lora_layers")
    return cfg


def inject_lora(
    model: nn.Module,
    *,
    rank: int,
    alpha: float,
    target_modules: list[str],
    layers: Sequence[int] | int | None = None,
    layers_pattern: Sequence[str] | str | None = None,
) -> nn.Module:
    from peft import LoraConfig, TaskType, get_peft_model

    cfg_kwargs = _build_lora_config_kwargs(
        rank=rank,
        alpha=alpha,
        target_modules=target_modules,
        layers=layers,
        layers_pattern=layers_pattern,
    )
    cfg_kwargs["task_type"] = TaskType.FEATURE_EXTRACTION
    cfg = LoraConfig(**cfg_kwargs)
    return get_peft_model(model, cfg)


def _resolve_vpt_path(path: str) -> Path:
    """Resolve VPT init path: absolute, home-relative, or repo-relative."""
    candidate = Path(path).expanduser()
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _resolve_vpt_layers(layers: Sequence[int] | None, total_layers: int) -> tuple[int, ...]:
    if layers is None:
        return tuple(range(total_layers))
    resolved: list[int] = []
    seen: set[int] = set()
    for layer in layers:
        idx = int(layer)
        if idx < 0:
            idx += total_layers
        if idx < 0 or idx >= total_layers:
            raise ValueError(f"VPT layer index {layer} is out of range for {total_layers} blocks")
        if idx in seen:
            raise ValueError(f"Duplicate VPT layer index: {idx}")
        seen.add(idx)
        resolved.append(idx)
    if not resolved:
        raise ValueError("VPT layer selection cannot be empty")
    return tuple(resolved)


def _init_prompt_tokens(
    patch_embed: nn.Module,
    token_len: int,
    init_path: str | None,
    prompt_layers: Sequence[int],
) -> nn.Parameter:
    blocks = getattr(patch_embed, "blocks", None)
    if blocks is None:
        raise AttributeError("VPT injection requires patch_embed.blocks")
    embed_dim = int(getattr(patch_embed, "embed_dim"))
    shape = (len(prompt_layers), 1, int(token_len), embed_dim)
    tokens = torch.empty(shape, device=patch_embed.cls_token.device, dtype=patch_embed.cls_token.dtype)
    if init_path:
        loaded = torch.load(_resolve_vpt_path(init_path), map_location=patch_embed.cls_token.device, weights_only=False)
        loaded_tokens = loaded["prompt_tokens"] if isinstance(loaded, dict) and "prompt_tokens" in loaded else loaded
        if not isinstance(loaded_tokens, torch.Tensor):
            raise TypeError(f"Expected prompt_tokens tensor in {init_path}, got {type(loaded_tokens)!r}")
        if tuple(loaded_tokens.shape) == shape:
            tokens = loaded_tokens.to(device=tokens.device, dtype=tokens.dtype)
        elif loaded_tokens.shape[0] == len(blocks):
            selected = torch.as_tensor(tuple(prompt_layers), device=loaded_tokens.device, dtype=torch.long)
            tokens = loaded_tokens.index_select(0, selected).to(device=tokens.device, dtype=tokens.dtype)
        elif loaded_tokens.shape[0] == 1:
            tokens = loaded_tokens.expand(shape[0], -1, -1, -1).clone().to(device=tokens.device, dtype=tokens.dtype)
        else:
            raise ValueError(
                f"VPT token shape {tuple(loaded_tokens.shape)} does not match expected {shape} "
                f"or the full block count {len(blocks)}"
            )
    else:
        torch.nn.init.xavier_normal_(tokens)
    return nn.Parameter(tokens)


def _patch_forward_features(patch_embed: nn.Module, prompt_layers: Sequence[int]) -> None:
    if hasattr(patch_embed, "_recon_tta_original_forward_features"):
        return
    patch_embed._recon_tta_original_forward_features = patch_embed.forward_features
    patch_embed._recon_tta_prompt_layers = tuple(int(layer) for layer in prompt_layers)
    patch_embed._recon_tta_prompt_layer_to_index = {
        int(layer): idx for idx, layer in enumerate(patch_embed._recon_tta_prompt_layers)
    }

    def forward_features_vpt(self, x, masks=None):
        if not getattr(self, "_recon_tta_use_prompt", False):
            return self._recon_tta_original_forward_features(x, masks)
        if isinstance(x, list):
            raise NotImplementedError("VPT is only implemented for tensor inputs")
        if getattr(self, "chunked_blocks", False):
            raise NotImplementedError("VPT injection expects non-chunked DINO blocks")

        tokens = self.prepare_tokens_with_masks(x, masks)
        prompt_layers = getattr(self, "_recon_tta_prompt_layer_to_index", {})
        for block_idx, block in enumerate(self.blocks):
            prompt_idx = prompt_layers.get(block_idx)
            if prompt_idx is not None:
                prompt = self.prompt_tokens[prompt_idx].expand(tokens.shape[0], -1, -1)
                tokens = torch.cat([tokens[:, :1], prompt, tokens[:, 1:]], dim=1)
            tokens = checkpoint(block, tokens, use_reentrant=self.use_reentrant) if self.training else block(tokens)
            if prompt_idx is not None:
                tokens = torch.cat([tokens[:, :1], tokens[:, self.token_len + 1 :]], dim=1)

        normed = self.norm(tokens)
        return {
            "x_norm_clstoken": normed[:, 0],
            "x_norm_regtokens": normed[:, 1 : self.num_register_tokens + 1],
            "x_norm_patchtokens": normed[:, self.num_register_tokens + 1 :],
            "x_prenorm": tokens,
            "masks": masks,
        }

    patch_embed.forward_features = types.MethodType(forward_features_vpt, patch_embed)


def inject_vpt(
    model: nn.Module,
    *,
    token_len: int,
    init_path: str | None,
    layers: Sequence[int] | None = None,
) -> None:
    base = unwrap_peft_model(model)
    patch_embed = base.aggregator.patch_embed
    prompt_layers = _resolve_vpt_layers(layers, len(getattr(patch_embed, "blocks")))
    if layers is None and hasattr(patch_embed, "init_prompt_tokens"):
        patch_embed.init_prompt_tokens(token_len=int(token_len), init_method=f"load_{init_path}" if init_path else "xavier")
    else:
        patch_embed.prompt_tokens = _init_prompt_tokens(patch_embed, token_len, init_path, prompt_layers)
        patch_embed.token_len = int(token_len)
        patch_embed._recon_tta_prompt_layers = tuple(prompt_layers)
        patch_embed._recon_tta_prompt_layer_to_index = {
            int(layer): idx for idx, layer in enumerate(prompt_layers)
        }
        patch_embed._recon_tta_use_prompt = True
        _patch_forward_features(patch_embed, prompt_layers)


def set_vpt_enabled(model: nn.Module, enabled: bool) -> None:
    patch_embed = unwrap_peft_model(model).aggregator.patch_embed
    if hasattr(patch_embed, "_recon_tta_use_prompt"):
        patch_embed._recon_tta_use_prompt = bool(enabled)


@contextmanager
def adapters_disabled(model: nn.Module, adapter_type: str | None):
    if adapter_type == "vpt":
        set_vpt_enabled(model, False)
        try:
            yield
        finally:
            set_vpt_enabled(model, True)
    elif adapter_type == "lora" and hasattr(model, "disable_adapter"):
        with model.disable_adapter():
            yield
    else:
        with nullcontext():
            yield
