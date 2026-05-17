"""VGGT wrapper with PEFT state management and task-friendly outputs."""

from __future__ import annotations

import copy
import os
import sys
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn

from .peft import adapters_disabled, inject_lora, inject_vpt, unwrap_peft_model
from .preprocess import prepare_images, resize_scalar_map

REPO_ROOT = Path(__file__).resolve().parents[2]
THIRD_PARTY_VGGT = REPO_ROOT / "third_party" / "vggt"

VGGT = None
pose_encoding_to_extri_intri = None
closed_form_inverse_se3 = None


def _lazy_imports():
    global VGGT, pose_encoding_to_extri_intri, closed_form_inverse_se3
    if str(THIRD_PARTY_VGGT) not in sys.path:
        sys.path.insert(0, str(THIRD_PARTY_VGGT))
    if VGGT is None:
        from vggt.models.vggt import VGGT as _VGGT

        VGGT = _VGGT
    if pose_encoding_to_extri_intri is None:
        from vggt.utils.pose_enc import pose_encoding_to_extri_intri as _pose

        pose_encoding_to_extri_intri = _pose
    if closed_form_inverse_se3 is None:
        from vggt.utils.geometry import closed_form_inverse_se3 as _inv

        closed_form_inverse_se3 = _inv


class VGGTPeftWrapper:
    """Load official VGGT once, reset per sequence, and expose PEFT tensors."""

    def __init__(self, checkpoint: str, device: str | torch.device = "cuda") -> None:
        self.checkpoint = str(checkpoint)
        self.requested_device = device
        self.device: torch.device | None = None
        self.model: nn.Module | None = None
        self._model_cpu: nn.Module | None = None
        self.adapter_type: str | None = None
        self._autocast_dtype: torch.dtype = torch.float32

    def load(self) -> "VGGTPeftWrapper":
        if self.model is not None:
            return self
        _lazy_imports()
        requested = torch.device(self.requested_device)
        self.device = torch.device("cpu") if requested.type == "cuda" and not torch.cuda.is_available() else requested
        checkpoint_path = Path(os.path.expanduser(self.checkpoint))
        if checkpoint_path.is_file():
            model = VGGT()
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if isinstance(state, dict) and isinstance(state.get("state_dict"), dict):
                state = state["state_dict"]
            if isinstance(state, dict) and isinstance(state.get("model"), dict):
                state = state["model"]
            model.load_state_dict({str(k).replace("module.", ""): v for k, v in state.items()}, strict=False)
        else:
            model = VGGT.from_pretrained(self.checkpoint)
        self.model = model.eval().to(self.device)
        self._cache_original_model()
        if self.device.type == "cuda":
            major, _ = torch.cuda.get_device_capability(self.device)
            self._autocast_dtype = torch.bfloat16 if major >= 8 else torch.float16
        return self

    def _cache_original_model(self) -> None:
        assert self.model is not None and self.device is not None
        self.model.cpu()
        self._model_cpu = copy.deepcopy(self.model)
        self.model.to(self.device)

    def reset(self) -> None:
        if self._model_cpu is None or self.device is None:
            raise RuntimeError("load() must be called before reset()")
        self.model = copy.deepcopy(self._model_cpu).to(self.device).eval()
        self.adapter_type = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def inject_vpt(self, *, token_len: int, init_path: str | None, layers: Sequence[int] | None = None) -> None:
        self.load()
        assert self.model is not None
        inject_vpt(self.model, token_len=token_len, init_path=init_path, layers=layers)
        self.adapter_type = "vpt"
        self._mark_trainable()

    def inject_lora(
        self,
        *,
        rank: int,
        alpha: float,
        target_modules: list[str],
        layers: Sequence[int] | int | None = None,
        layers_pattern: Sequence[str] | str | None = None,
    ) -> None:
        self.load()
        assert self.model is not None
        self.model = inject_lora(
            self.model,
            rank=rank,
            alpha=alpha,
            target_modules=target_modules,
            layers=layers,
            layers_pattern=layers_pattern,
        ).eval()
        self.adapter_type = "lora"
        self._mark_trainable()

    def _mark_trainable(self) -> None:
        assert self.model is not None
        for param in self.model.parameters():
            param.requires_grad = False
        for name, param in self.model.named_parameters():
            if self.adapter_type == "vpt" and "prompt_tokens" in name:
                param.requires_grad = True
            if self.adapter_type == "lora" and "lora_" in name:
                param.requires_grad = True

    def get_trainable_parameters(self) -> list[nn.Parameter]:
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        return [param for param in self.model.parameters() if param.requires_grad]

    def export_peft_state(self) -> dict[str, torch.Tensor]:
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        state = {name: p.detach().cpu().clone().float() for name, p in self.model.named_parameters() if p.requires_grad}
        if not state:
            raise ValueError("No trainable PEFT parameters found")
        return state

    def load_peft_state(self, state: dict[str, torch.Tensor]) -> None:
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        used = set()
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name not in state:
                raise KeyError(f"Missing PEFT tensor: {name}")
            param.data.copy_(state[name].to(device=param.device, dtype=param.dtype))
            used.add(name)
        unused = sorted(set(state) - used)
        if unused:
            raise KeyError(f"Unused PEFT tensors: {unused[:5]}")

    def _autocast(self):
        if self.device is not None and self.device.type == "cuda":
            return torch.autocast(device_type="cuda", dtype=self._autocast_dtype)
        return nullcontext()

    def _forward_heads(
        self,
        images: torch.Tensor,
        *,
        use_adapters: bool,
        return_features: bool = False,
        query_points: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Run aggregator + heads.  When return_features=True, includes per-frame
        patch-token feature maps from the final aggregator layer (after all
        alternating-attention blocks).  These features can be used for
        feature-metric reprojection losses (§9 in the TTA losses doc).

        Feature shape: ``[S, 2*embed_dim, H/14, W/14]`` i.e. [S, 2048, 37, 37].
        """
        assert self.model is not None
        base = unwrap_peft_model(self.model)
        with adapters_disabled(self.model, self.adapter_type if not use_adapters else None):
            captured: dict[str, Any] = {}
            hook_handle = None
            if return_features:
                def _capture_patch_embed(_module, _inputs, output):
                    patch_tokens = output["x_norm_patchtokens"] if isinstance(output, dict) else output
                    captured["dino_patch_tokens"] = patch_tokens

                hook_handle = base.aggregator.patch_embed.register_forward_hook(_capture_patch_embed)
            with self._autocast():
                try:
                    tokens_list, patch_start_idx = base.aggregator(images)
                finally:
                    if hook_handle is not None:
                        hook_handle.remove()

            preds: dict[str, Any] = {}

            if return_features:
                B_img, S_img = images.shape[:2]
                H_patches = int(images.shape[-2] // 14)
                W_patches = int(images.shape[-1] // 14)
                dino_tokens = captured.get("dino_patch_tokens")
                if dino_tokens is not None:
                    if H_patches * W_patches != dino_tokens.shape[1]:
                        N_patches = dino_tokens.shape[1]
                        H_patches = W_patches = int(N_patches ** 0.5)
                    preds["dino_features_schw"] = (
                        dino_tokens
                        .reshape(B_img * S_img, H_patches, W_patches, dino_tokens.shape[-1])
                        .permute(0, 3, 1, 2)
                        .contiguous()
                    )
                # Extract patch tokens from the final aggregator layer.
                # tokens_list[-1]: [B, S, P, 2C] where P = 1(camera) + 4(register) + N_patches
                final_tokens = tokens_list[-1]  # [B, S, P, 2C]
                B, S = final_tokens.shape[:2]
                C2 = final_tokens.shape[-1]
                patch_tokens = final_tokens[:, :, patch_start_idx:, :]  # [B, S, N_patches, 2C]
                H_patches = int(images.shape[-2] // 14)
                W_patches = int(images.shape[-1] // 14)
                if H_patches * W_patches != patch_tokens.shape[2]:
                    # Fall back to square layouts for any future VGGT variant whose
                    # token layout does not match the processed image size.
                    N_patches = patch_tokens.shape[2]
                    H_patches = W_patches = int(N_patches ** 0.5)
                # Reshape to spatial feature map: [B*S, 2C, H_patches, W_patches]
                features = (
                    patch_tokens
                    .reshape(B * S, H_patches, W_patches, C2)
                    .permute(0, 3, 1, 2)
                    .contiguous()
                )
                preds["features_s2chw"] = features  # [B*S, 2C, H_patches, W_patches]

            head_ctx = (
                torch.autocast(device_type="cuda", enabled=False)
                if images.device.type == "cuda"
                else nullcontext()
            )
            with head_ctx:
                if base.camera_head is not None:
                    pose_list = base.camera_head(tokens_list)
                    preds["pose_enc"] = pose_list[-1]
                if base.depth_head is not None:
                    preds["depth"], preds["depth_conf"] = base.depth_head(
                        tokens_list, images=images, patch_start_idx=patch_start_idx
                    )
                if getattr(base, "point_head", None) is not None:
                    preds["world_points"], preds["world_points_conf"] = base.point_head(
                        tokens_list, images=images, patch_start_idx=patch_start_idx
                    )
                if getattr(base, "track_head", None) is not None and query_points is not None:
                    track_list, vis, conf = base.track_head(
                        tokens_list,
                        images=images,
                        patch_start_idx=patch_start_idx,
                        query_points=query_points,
                    )
                    preds["track"] = track_list[-1]
                    preds["track_vis"] = vis
                    preds["track_conf"] = conf
            return preds

    def forward_depth_pose(
        self,
        rgb_n3hw: torch.Tensor,
        *,
        use_adapters: bool = True,
        return_features: bool = False,
    ) -> dict[str, torch.Tensor]:
        self.load()
        assert self.device is not None
        rgb = rgb_n3hw.to(device=self.device, dtype=torch.float32)
        rgb = rgb / 255.0 if torch.max(rgb) > 1.5 else rgb
        processed, meta = prepare_images(rgb)
        preds = self._forward_heads(
            processed.unsqueeze(0), use_adapters=use_adapters, return_features=return_features
        )
        if "depth" not in preds or "pose_enc" not in preds:
            raise RuntimeError("VGGT must return depth and pose_enc")

        depth = preds["depth"].squeeze(0).squeeze(-1).float()
        conf = preds["depth_conf"].squeeze(0).float()
        if tuple(depth.shape[-2:]) != meta.input_hw:
            depth = resize_scalar_map(depth, meta.input_hw)
            conf = resize_scalar_map(conf, meta.input_hw)

        w2c_34, intr = pose_encoding_to_extri_intri(preds["pose_enc"].float(), image_size_hw=meta.input_hw)
        w2c_34 = w2c_34[0].float()
        intr = intr[0].float()
        w2c = torch.eye(4, device=w2c_34.device, dtype=w2c_34.dtype).repeat(w2c_34.shape[0], 1, 1)
        w2c[:, :3, :] = w2c_34
        c2w = closed_form_inverse_se3(w2c)

        output: dict[str, torch.Tensor] = {
            "depth_nhw": depth,
            "depth_conf_nhw": conf,
            "w2c_n44": w2c.float(),
            "c2w_n44": c2w.float(),
            "intrinsics_n33": intr.float(),
        }
        if return_features and "features_s2chw" in preds:
            # Features live in VGGT's processed resolution (e.g. 37x37).
            # Return them as-is; the loss function handles resizing as needed.
            output["features_s2chw"] = preds["features_s2chw"]
        if return_features and "dino_features_schw" in preds:
            output["dino_features_schw"] = preds["dino_features_schw"]
        return output

    def forward_tracks(
        self,
        rgb_n3hw: torch.Tensor,
        query_points_n2: torch.Tensor,
        *,
        query_frame_index: int = 0,
        use_adapters: bool = False,
        visibility_threshold: float = 0.5,
        confidence_threshold: float = 0.2,
    ) -> dict[str, torch.Tensor]:
        """Track query points with VGGT's built-in track head.

        ``query_points_n2`` are in the original input image coordinate system
        for ``query_frame_index``.  Returned tracks are also mapped back to the
        original input image coordinate system with shape [T, S, 2].
        """
        self.load()
        assert self.device is not None
        rgb = rgb_n3hw.to(device=self.device, dtype=torch.float32)
        rgb = rgb / 255.0 if torch.max(rgb) > 1.5 else rgb
        processed, meta = prepare_images(rgb)
        n_frames = processed.shape[0]
        if not (0 <= int(query_frame_index) < n_frames):
            raise IndexError(f"query_frame_index={query_frame_index} outside 0..{n_frames - 1}")

        query = query_points_n2.to(device=self.device, dtype=torch.float32).clone()
        sx, sy = meta.scale_xy
        query[:, 0] = query[:, 0] * float(sx) - float(meta.crop_left)
        query[:, 1] = query[:, 1] * float(sy) - float(meta.crop_top)
        valid = (
            torch.isfinite(query).all(dim=-1)
            & (query[:, 0] >= 0)
            & (query[:, 0] <= processed.shape[-1] - 1)
            & (query[:, 1] >= 0)
            & (query[:, 1] <= processed.shape[-2] - 1)
        )
        query = query[valid]
        if query.numel() == 0:
            empty = torch.empty(0, n_frames, 2, device=self.device, dtype=torch.float32)
            return {
                "tracks_uv": empty,
                "visibility": torch.empty(0, n_frames, device=self.device, dtype=torch.bool),
                "confidence": torch.empty(0, n_frames, device=self.device, dtype=torch.float32),
            }

        order = torch.arange(n_frames, device=self.device)
        if int(query_frame_index) != 0:
            q = int(query_frame_index)
            order = torch.cat(
                [
                    torch.tensor([q], device=self.device, dtype=torch.long),
                    torch.tensor([i for i in range(n_frames) if i != q], device=self.device, dtype=torch.long),
                ]
            )
        processed = processed.index_select(0, order)
        preds = self._forward_heads(
            processed.unsqueeze(0),
            use_adapters=use_adapters,
            return_features=False,
            query_points=query.unsqueeze(0),
        )
        if "track" not in preds:
            raise RuntimeError("VGGT track head did not return tracks")

        inv_order = torch.argsort(order)
        tracks = preds["track"].squeeze(0).float().index_select(0, inv_order)
        vis = preds["track_vis"].squeeze(0).float().index_select(0, inv_order)
        conf = preds["track_conf"].squeeze(0).float().index_select(0, inv_order)

        tracks[..., 0] = (tracks[..., 0] + float(meta.crop_left)) / float(sx)
        tracks[..., 1] = (tracks[..., 1] + float(meta.crop_top)) / float(sy)

        h, w = meta.input_hw
        in_bounds = (
            torch.isfinite(tracks).all(dim=-1)
            & (tracks[..., 0] >= 0)
            & (tracks[..., 0] <= w - 1)
            & (tracks[..., 1] >= 0)
            & (tracks[..., 1] <= h - 1)
        )
        visible = (vis > float(visibility_threshold)) & (conf > float(confidence_threshold)) & in_bounds
        tracks = tracks.permute(1, 0, 2).contiguous()
        visible = visible.permute(1, 0).contiguous()
        conf = conf.permute(1, 0).contiguous().clamp(0.0, 1.0)
        tracks = torch.where(visible.unsqueeze(-1), tracks, torch.full_like(tracks, float("nan")))
        return {"tracks_uv": tracks, "visibility": visible, "confidence": conf}
