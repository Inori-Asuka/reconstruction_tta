"""Typed YAML configuration for VGGT TTA experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from numbers import Integral
from pathlib import Path
from typing import Any

import yaml

from .training.loss import SUPPORTED_OBJECTIVES


def _tuple(value: Any) -> tuple:
    if value is None:
        return ()
    if isinstance(value, str):
        return (value,)
    return tuple(value)


def _int_tuple(value: Any) -> tuple[int, ...]:
    if value is None:
        return ()
    if isinstance(value, Integral) and not isinstance(value, bool):
        return (int(value),)
    if isinstance(value, str):
        return (int(value),)
    return tuple(int(item) for item in value)


def _objective_name(name: str) -> str:
    return str(name).strip().lower().replace("-", "_")


@dataclass
class DataConfig:
    name: str
    root: str | None = None
    split: str | None = None
    scenes: tuple[str, ...] = ()
    sequence_ids: tuple[str, ...] = ()
    max_sequences: int | None = None
    num_frames: int | None = 100
    frame_stride: int = 1
    sampling_strategy: str = "uniform"
    max_candidate_frames: int | None = 300
    image_width: int | None = None
    num_workers: int = 0
    pin_memory: bool = False
    prefetch_factor: int | None = None
    persistent_workers: bool = False

    def __post_init__(self) -> None:
        self.name = str(self.name).strip().lower()
        self.split = None if self.split is None else str(self.split).strip()
        self.scenes = tuple(str(item) for item in _tuple(self.scenes))
        self.sequence_ids = tuple(str(item) for item in _tuple(self.sequence_ids))
        self.num_workers = int(self.num_workers)
        self.pin_memory = bool(self.pin_memory)
        if self.prefetch_factor is not None:
            self.prefetch_factor = int(self.prefetch_factor)
        self.persistent_workers = bool(self.persistent_workers)
        if self.sampling_strategy not in {"head", "uniform"}:
            raise ValueError(f"Unsupported sampling_strategy: {self.sampling_strategy}")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        if self.prefetch_factor is not None and self.prefetch_factor <= 0:
            raise ValueError("prefetch_factor must be positive when set")
        if self.persistent_workers and self.num_workers == 0:
            raise ValueError("persistent_workers requires num_workers > 0")


@dataclass
class AdapterConfig:
    type: str = "vpt"
    lr: float = 2.0e-4
    weight_decay: float = 0.0
    gradient_clip_norm: float = 1.0
    lora_rank: int = 4
    lora_alpha: float = 8.0
    lora_target_modules: tuple[str, ...] = ("qkv",)
    lora_layers: tuple[int, ...] | None = None
    lora_layers_pattern: tuple[str, ...] | None = None
    vpt_layers: tuple[int, ...] | None = None
    vpt_token_len: int = 16
    vpt_init_path: str = "assets/vpt_init_tokens/vggt_vpt-16.pt"

    def __post_init__(self) -> None:
        self.type = str(self.type).lower()
        self.lora_target_modules = tuple(str(item) for item in _tuple(self.lora_target_modules))
        if self.lora_layers is not None:
            self.lora_layers = _int_tuple(self.lora_layers)
            if not self.lora_layers:
                raise ValueError("lora_layers cannot be empty; use null to target all layers")
        if self.lora_layers_pattern is not None:
            self.lora_layers_pattern = tuple(str(item) for item in _tuple(self.lora_layers_pattern))
            if not self.lora_layers_pattern:
                raise ValueError("lora_layers_pattern cannot be empty; use null to use the default block pattern")
        if self.vpt_layers is not None:
            self.vpt_layers = _int_tuple(self.vpt_layers)
            if not self.vpt_layers:
                raise ValueError("vpt_layers cannot be empty; use null to target all layers")
        if self.type not in {"vpt", "lora"}:
            raise ValueError(f"Unsupported adapter type: {self.type}")


@dataclass
class ObjectiveConfig:
    names: tuple[str, ...] = ("photometric",)
    weights: dict[str, float] = field(default_factory=dict)
    # Existing objectives
    photometric: dict[str, Any] = field(default_factory=dict)
    full_partial: dict[str, Any] = field(default_factory=dict)
    regularization: dict[str, Any] = field(default_factory=dict)
    # New objectives (see vggt_tta_self_supervised_losses.md)
    track_reprojection: dict[str, Any] = field(default_factory=dict)
    match_reprojection: dict[str, Any] = field(default_factory=dict)
    subset_consistency: dict[str, Any] = field(default_factory=dict)
    pointmap_consistency: dict[str, Any] = field(default_factory=dict)
    feature_metric: dict[str, Any] = field(default_factory=dict)
    teacher_feature_metric: dict[str, Any] = field(default_factory=dict)
    pose_cycle: dict[str, Any] = field(default_factory=dict)
    depth_consistency: dict[str, Any] = field(default_factory=dict)
    ordinal_depth: dict[str, Any] = field(default_factory=dict)
    temporal_smoothness: dict[str, Any] = field(default_factory=dict)
    flow_supervision: dict[str, Any] = field(default_factory=dict)
    conf_self_training: dict[str, Any] = field(default_factory=dict)
    consensus_consistency: dict[str, Any] = field(default_factory=dict)
    sparse_geometric: dict[str, Any] = field(default_factory=dict)
    ba_distill: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.names = tuple(_objective_name(name) for name in _tuple(self.names))
        unknown = sorted(set(self.names) - SUPPORTED_OBJECTIVES)
        if unknown:
            raise ValueError(f"Unsupported objectives: {unknown}")
        self.weights = {_objective_name(k): float(v) for k, v in self.weights.items()}


@dataclass
class SafeUpdateConfig:
    enabled: bool = False
    metric: str = "heldout_total"
    min_improvement: float = 0.0
    max_track_residual_increase: float = 0.02
    max_match_residual_increase: float = 0.02
    rollback_on_nan: bool = True
    rollback_on_inf: bool = True
    keep_best_state: bool = True

    def __post_init__(self) -> None:
        self.metric = str(self.metric).strip().lower()
        if self.metric not in {"heldout_total"}:
            raise ValueError(f"Unsupported safe_update metric: {self.metric}")
        self.min_improvement = float(self.min_improvement)
        self.max_track_residual_increase = float(self.max_track_residual_increase)
        self.max_match_residual_increase = float(self.max_match_residual_increase)


@dataclass
class TTAConfig:
    checkpoint: str
    data: DataConfig
    adapter: AdapterConfig = field(default_factory=AdapterConfig)
    objectives: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    run_name: str = "default"
    output_root: str = "outputs"
    device: str = "cuda"
    overwrite: bool = False
    seed: int = 47
    n_steps: int = 30
    opt_window_size: int = 10
    early_stop_patience: int = 0
    save_pred_cache: bool = False
    step_metric: str = "none"
    step_metric_interval: int = 1
    selection_metric: str = "none"
    selection_interval: int = 10
    selection_window_size: int | None = None
    selection_min_step: int = -1
    selection_window_offset: int = 100000
    selection_include_regularization: bool = False
    safe_update: SafeUpdateConfig = field(default_factory=SafeUpdateConfig)

    def __post_init__(self) -> None:
        self.step_metric = str(self.step_metric).lower()
        if self.step_metric not in {"none", "pose_ate", "depth_absrel", "pose_ate_absrel"}:
            raise ValueError(f"Unsupported step_metric: {self.step_metric}")
        self.selection_metric = str(self.selection_metric).lower()
        if self.selection_metric not in {"none", "heldout_selfsup", "loss_total"}:
            raise ValueError(f"Unsupported selection_metric: {self.selection_metric}")
        if self.n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if self.opt_window_size <= 0:
            raise ValueError("opt_window_size must be positive")
        if self.selection_interval <= 0 and self.selection_metric != "none":
            raise ValueError("selection_interval must be positive")
        if self.selection_window_size is not None and self.selection_window_size <= 0:
            raise ValueError("selection_window_size must be positive when set")
        if not isinstance(self.safe_update, SafeUpdateConfig):
            self.safe_update = SafeUpdateConfig(**dict(self.safe_update or {}))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "TTAConfig":
        raw = dict(payload)
        raw["data"] = DataConfig(**dict(raw["data"]))
        raw["adapter"] = AdapterConfig(**dict(raw.get("adapter") or {}))
        raw["objectives"] = ObjectiveConfig(**dict(raw.get("objectives") or {}))
        raw["safe_update"] = SafeUpdateConfig(**dict(raw.get("safe_update") or {}))
        return cls(**raw)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_config(path: str | Path, overrides: dict[str, Any] | None = None) -> TTAConfig:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(raw, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    if overrides:
        for key, value in overrides.items():
            if value is not None:
                raw[key] = value
    return TTAConfig.from_dict(raw)
