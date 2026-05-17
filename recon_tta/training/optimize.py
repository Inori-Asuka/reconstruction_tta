"""Per-sequence VGGT TTA inner loop.

All objectives are dispatched through ``LOSS_REGISTRY``, making it possible to
add a new self-supervised loss by:
  1. Implementing the loss function.
  2. Registering it in ``recon_tta.training.loss.LOSS_REGISTRY``.
  3. Adding the corresponding config block in ``ObjectiveConfig``.
The training loop itself does not need to change.
"""

from __future__ import annotations

from typing import Any

import torch

from recon_tta.config import TTAConfig
from recon_tta.training.loss import LOSS_REGISTRY, resolve_loss_params
from recon_tta.training.safe_update import SafeUpdateController


def _named_trainable(wrapper) -> dict[str, torch.nn.Parameter]:
    return {name: p for name, p in wrapper.model.named_parameters() if p.requires_grad}


def _forward_depth_pose(
    wrapper,
    rgb: torch.Tensor,
    *,
    use_adapters: bool,
    return_features: bool = False,
) -> dict[str, torch.Tensor]:
    """Call wrapper.forward_depth_pose while supporting lightweight test doubles."""
    try:
        return wrapper.forward_depth_pose(
            rgb,
            use_adapters=use_adapters,
            return_features=return_features,
        )
    except TypeError as exc:
        if "return_features" not in str(exc) or return_features:
            raise
        return wrapper.forward_depth_pose(rgb, use_adapters=use_adapters)


def _configure_adapter(wrapper, config: TTAConfig) -> list[torch.nn.Parameter]:
    """Reset model, inject PEFT, and return trainable parameters."""
    wrapper.reset()
    if config.adapter.type == "vpt":
        wrapper.inject_vpt(
            token_len=config.adapter.vpt_token_len,
            init_path=config.adapter.vpt_init_path,
            layers=config.adapter.vpt_layers,
        )
    else:
        wrapper.inject_lora(
            rank=config.adapter.lora_rank,
            alpha=config.adapter.lora_alpha,
            target_modules=list(config.adapter.lora_target_modules),
            layers=config.adapter.lora_layers,
            layers_pattern=config.adapter.lora_layers_pattern,
        )
    trainable = wrapper.get_trainable_parameters()
    if not trainable:
        raise ValueError("No trainable adapter parameters were enabled")
    return trainable


def _sample_window(num_frames: int, window_size: int, step: int, seed: int) -> torch.Tensor:
    """Sample a random contiguous window of frames for the current step."""
    if num_frames <= window_size:
        return torch.arange(num_frames, dtype=torch.long)
    max_start = num_frames - window_size
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + int(step))
    start = int(torch.randint(0, max_start + 1, (1,), generator=generator))
    return torch.arange(start, start + window_size, dtype=torch.long)


def _sample_heldout_window(
    num_frames: int,
    window_size: int,
    step: int,
    seed: int,
    train_idx: torch.Tensor | None,
) -> torch.Tensor:
    """Sample a deterministic validation window, preferring low train overlap."""
    window_size = max(1, min(int(window_size), int(num_frames)))
    if num_frames <= window_size:
        return torch.arange(num_frames, dtype=torch.long)
    if train_idx is None or train_idx.numel() == 0:
        return _sample_window(num_frames, window_size, step, seed)

    max_start = num_frames - window_size
    train_set = {int(v) for v in train_idx.detach().cpu().tolist()}
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 104729 + int(step))
    best_idx = None
    best_overlap = window_size + 1
    tries = min(16, max_start + 1)
    for _ in range(tries):
        start = int(torch.randint(0, max_start + 1, (1,), generator=generator))
        idx = torch.arange(start, start + window_size, dtype=torch.long)
        overlap = sum(int(v) in train_set for v in idx.tolist())
        if overlap < best_overlap:
            best_idx = idx
            best_overlap = overlap
            if overlap == 0:
                break
    assert best_idx is not None
    return best_idx


def _sample_partial(num_frames: int, ratio: float, step: int, seed: int) -> torch.Tensor:
    """Sample a random subset of frames for full→partial consistency."""
    count = max(2, min(num_frames, int(round(num_frames * float(ratio)))))
    generator = torch.Generator(device="cpu").manual_seed(int(seed) + 997 + int(step))
    order = torch.randperm(num_frames, generator=generator)[:count]
    return torch.sort(order).values


def _as_window_tensor(
    value: Any,
    window_idx: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype | None = None,
    dim: int = 0,
) -> torch.Tensor:
    tensor = torch.as_tensor(value, device=device, dtype=dtype)
    return tensor.index_select(dim, window_idx.to(device))


def _sample_loss_params_from_sequence(
    name: str,
    sample: Any | None,
    window_idx: torch.Tensor,
    *,
    device: torch.device,
) -> dict[str, Any]:
    """Attach optional sequence-level self-supervision signals to a loss call."""
    if sample is None:
        return {}

    if name == "track_reprojection" and getattr(sample, "tracks_uv", None) is not None:
        params: dict[str, Any] = {
            "tracks_uv": _as_window_tensor(
                sample.tracks_uv, window_idx, device=device, dtype=torch.float32, dim=1
            ),
        }
        if getattr(sample, "track_visibility", None) is not None:
            params["track_visibility"] = _as_window_tensor(
                sample.track_visibility, window_idx, device=device, dtype=torch.bool, dim=1
            )
        if getattr(sample, "track_confidence", None) is not None:
            params["track_confidence"] = _as_window_tensor(
                sample.track_confidence, window_idx, device=device, dtype=torch.float32, dim=1
            )
        if getattr(sample, "static_mask_nhw", None) is not None:
            params["static_mask_nhw"] = _as_window_tensor(
                sample.static_mask_nhw, window_idx, device=device, dtype=torch.bool, dim=0
            )
        return params

    if name == "match_reprojection" and getattr(sample, "matches", None):
        params = {"matches": sample.matches, "frame_indices": window_idx.to(device)}
        if getattr(sample, "static_mask_nhw", None) is not None:
            params["static_mask_nhw"] = _as_window_tensor(
                sample.static_mask_nhw, window_idx, device=device, dtype=torch.bool, dim=0
            )
        return params

    if name == "sparse_geometric" and getattr(sample, "static_mask_nhw", None) is not None:
        return {
            "static_mask_nhw": _as_window_tensor(
                sample.static_mask_nhw, window_idx, device=device, dtype=torch.bool, dim=0
            ),
        }

    if name == "ba_distill":
        params: dict[str, Any] = {"frame_indices": window_idx.to(device)}
        if getattr(sample, "matches", None):
            params["matches"] = sample.matches
        if getattr(sample, "tracks_uv", None) is not None:
            params["tracks_uv"] = _as_window_tensor(
                sample.tracks_uv, window_idx, device=device, dtype=torch.float32, dim=1
            )
        if getattr(sample, "track_visibility", None) is not None:
            params["track_visibility"] = _as_window_tensor(
                sample.track_visibility, window_idx, device=device, dtype=torch.bool, dim=1
            )
        if getattr(sample, "track_confidence", None) is not None:
            params["track_confidence"] = _as_window_tensor(
                sample.track_confidence, window_idx, device=device, dtype=torch.float32, dim=1
            )
        if getattr(sample, "static_mask_nhw", None) is not None:
            params["static_mask_nhw"] = _as_window_tensor(
                sample.static_mask_nhw, window_idx, device=device, dtype=torch.bool, dim=0
            )
        return params

    return {}


def _attach_prediction_side_inputs(
    name: str,
    prediction: dict[str, torch.Tensor],
    sample: Any | None,
    window_idx: torch.Tensor,
    *,
    device: torch.device,
) -> None:
    """Attach dense side inputs that are consumed from the prediction dict."""
    if (
        name != "flow_supervision"
        or sample is None
        or getattr(sample, "flow_nhw2", None) is None
    ):
        return
    if window_idx.numel() < 2:
        return
    expected = torch.arange(
        int(window_idx[0]),
        int(window_idx[0]) + int(window_idx.numel()),
        dtype=window_idx.dtype,
    )
    if not torch.equal(window_idx.cpu(), expected):
        return
    flow_idx = window_idx[:-1]
    prediction["flow_nhw2"] = _as_window_tensor(
        sample.flow_nhw2,
        flow_idx,
        device=device,
        dtype=torch.float32,
        dim=0,
    )


def _scalar_for_row(value: Any) -> float | int:
    if value is None:
        return float("nan")
    if isinstance(value, int):
        return value
    if torch.is_tensor(value):
        return float(value.detach().cpu())
    return float(value)


def _compute_losses(
    wrapper,
    rgb_window: torch.Tensor,
    config: TTAConfig,
    step: int,
    *,
    sample: Any | None = None,
    window_idx: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Compute all active objectives for a window of frames.

    Returns a dict with keys:
        total: scalar loss sum (weighted)
        rows: per-loss scalar metrics for logging
        prediction: cached forward pass (from the first objective that produces one)
    """
    objective_names = tuple(config.objectives.names)
    needs_features = any(
        LOSS_REGISTRY[name].get("needs_features", False)
        for name in objective_names
    )
    total = rgb_window.new_zeros(())
    rows: dict[str, Any] = {}
    prediction = None
    teacher_cache = None
    student_cache = None
    teacher_full_cache = None
    student_full_cache = None

    for name in objective_names:
        entry = LOSS_REGISTRY[name]
        params = resolve_loss_params(name, getattr(config.objectives, name, {}))
        weight = float(config.objectives.weights.get(name, 1.0))

        if entry["is_param_loss"]:
            # Parameter-level losses (e.g., regularization) are applied in the
            # outer loop after backward, not here.
            continue

        if entry["needs_wrapper"]:
            # --- Losses that need the wrapper object (e.g., subset_consistency) ---
            loss = entry["fn"](
                wrapper,
                rgb_window,
                seed=config.seed,
                step=step,
                **params,
            )
            total = total + weight * loss["loss"]
            for key, value in loss.items():
                rows[f"loss_{name}_{key}" if key != "loss" else f"loss_{name}"] = value

        elif entry["needs_teacher"]:
            # --- Teacher-student losses (teacher on full, student on partial) ---
            if teacher_cache is None:
                with torch.no_grad():
                    teacher_cache = _forward_depth_pose(
                        wrapper,
                        rgb_window,
                        use_adapters=False,
                        return_features=needs_features,
                    )
            if student_cache is None:
                partial_idx = _sample_partial(
                    rgb_window.shape[0],
                    float(params.pop("partial_ratio", 0.5)),
                    step,
                    config.seed,
                )
                student_cache = _forward_depth_pose(
                    wrapper,
                    rgb_window.index_select(0, partial_idx.to(rgb_window.device)),
                    use_adapters=True,
                    return_features=needs_features,
                )
            loss = entry["fn"](
                student_cache,
                teacher_cache,
                partial_idx.to(teacher_cache["depth_nhw"].device),
                **params,
            )
            total = total + weight * loss["loss"]
            for key, value in loss.items():
                rows[f"loss_{name}_{key}" if key != "loss" else f"loss_{name}"] = value

        elif entry.get("needs_teacher_full"):
            # --- Teacher-student losses (teacher and student on same full window) ---
            if teacher_full_cache is None:
                with torch.no_grad():
                    teacher_full_cache = _forward_depth_pose(
                        wrapper,
                        rgb_window,
                        use_adapters=False,
                        return_features=needs_features,
                    )
            if student_full_cache is None:
                student_full_cache = _forward_depth_pose(
                    wrapper,
                    rgb_window,
                    use_adapters=True,
                    return_features=needs_features,
                )
            if entry.get("needs_sequence_inputs", False) and window_idx is not None:
                params.update(
                    _sample_loss_params_from_sequence(
                        name,
                        sample,
                        window_idx,
                        device=rgb_window.device,
                    )
                )
            loss = entry["fn"](
                rgb_window,
                teacher_full_cache,
                student_full_cache,
                **params,
            )
            total = total + weight * loss["loss"]
            for key, value in loss.items():
                rows[f"loss_{name}_{key}" if key != "loss" else f"loss_{name}"] = value

        else:
            # --- Direct prediction-based losses ---
            if prediction is None:
                prediction = _forward_depth_pose(
                    wrapper,
                    rgb_window,
                    use_adapters=True,
                    return_features=needs_features,
                )
            if window_idx is not None:
                params.update(
                    _sample_loss_params_from_sequence(
                        name,
                        sample,
                        window_idx,
                        device=rgb_window.device,
                    )
                )
                _attach_prediction_side_inputs(
                    name,
                    prediction,
                    sample,
                    window_idx,
                    device=rgb_window.device,
                )
            loss = entry["fn"](rgb_window, prediction, **params)
            total = total + weight * loss["loss"]
            for key, value in loss.items():
                rows[f"loss_{name}_{key}" if key != "loss" else f"loss_{name}"] = value

    return {"total": total, "rows": rows, "prediction": prediction}


def _add_regularization(
    total: torch.Tensor,
    rows: dict[str, Any],
    wrapper,
    config: TTAConfig,
    initial: dict[str, torch.Tensor],
) -> torch.Tensor:
    if "regularization" not in config.objectives.names:
        return total
    reg = LOSS_REGISTRY["regularization"]["fn"](_named_trainable(wrapper), initial)
    total = total + float(config.objectives.weights.get("regularization", 1.0)) * reg
    rows["loss_regularization"] = reg
    return total


def _selection_enabled(config: TTAConfig) -> bool:
    return config.selection_metric in {"heldout_selfsup", "loss_total"}


def _selection_candidate(config: TTAConfig, step: int) -> bool:
    return int(step) >= int(config.selection_min_step)


def _snapshot_peft_state(wrapper) -> dict[str, torch.Tensor]:
    return wrapper.export_peft_state()


def _compute_selection_score(
    wrapper,
    rgb: torch.Tensor,
    config: TTAConfig,
    step: int,
    *,
    sample: Any | None,
    train_window_idx: torch.Tensor | None,
    initial: dict[str, torch.Tensor],
) -> dict[str, Any]:
    if config.selection_metric == "loss_total":
        window_idx = train_window_idx
        if window_idx is None:
            window_idx = _sample_window(rgb.shape[0], config.opt_window_size, step, config.seed)
    elif config.selection_metric == "heldout_selfsup":
        val_window = int(config.selection_window_size or config.opt_window_size)
        window_idx = _sample_heldout_window(
            rgb.shape[0],
            val_window,
            step + int(config.selection_window_offset),
            config.seed,
            train_window_idx,
        )
    else:
        return {}

    rgb_window = rgb.index_select(0, window_idx.to(rgb.device))
    eval_step = step + int(config.selection_window_offset)
    with torch.no_grad():
        result = _compute_losses(
            wrapper,
            rgb_window,
            config,
            eval_step,
            sample=sample,
            window_idx=window_idx,
        )
        total = result["total"]
        if bool(config.selection_include_regularization):
            total = _add_regularization(total, result["rows"], wrapper, config, initial)

    score = float(total.detach().cpu())
    row: dict[str, Any] = {
        "selection_score": score,
        "selection_metric": config.selection_metric,
        "selection_window_start": int(window_idx[0].item()),
        "selection_window_size": int(window_idx.numel()),
    }
    for key, value in result["rows"].items():
        row[f"selection_{key}"] = _scalar_for_row(value)
    return row


def _compute_safe_update_score(
    wrapper,
    rgb: torch.Tensor,
    config: TTAConfig,
    step: int,
    *,
    sample: Any | None,
    train_window_idx: torch.Tensor | None,
    initial: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Evaluate held-out self-supervised proxy for step-wise accept/reject."""
    val_window = int(config.selection_window_size or config.opt_window_size)
    window_idx = _sample_heldout_window(
        rgb.shape[0],
        val_window,
        step + int(config.selection_window_offset),
        config.seed,
        train_window_idx,
    )
    rgb_window = rgb.index_select(0, window_idx.to(rgb.device))
    eval_step = step + int(config.selection_window_offset)
    with torch.no_grad():
        result = _compute_losses(
            wrapper,
            rgb_window,
            config,
            eval_step,
            sample=sample,
            window_idx=window_idx,
        )
        total = result["total"]
        if bool(config.selection_include_regularization):
            total = _add_regularization(total, result["rows"], wrapper, config, initial)

    row: dict[str, float] = {
        "score": float(total.detach().cpu()),
        "safe_window_start": float(int(window_idx[0].item())),
        "safe_window_size": float(int(window_idx.numel())),
    }
    for key, value in result["rows"].items():
        row[key] = float(_scalar_for_row(value))
    return row


def _compute_step_metrics(wrapper, rgb_all: torch.Tensor, sample, metric_type: str) -> dict[str, float]:
    """Online evaluation of a metric during TTA (e.g., pose ATE, depth AbsRel).

    Requires ground truth from the ``SequenceSample`` to be available.
    When sample is None or ground truth is missing, returns an empty dict.
    """
    if sample is None:
        return {}
    try:
        from recon_tta.evaluation.depth import compute_depth_metrics, sequence_disparity_scale_shift_align
        from recon_tta.evaluation.pose import compute_pose_metrics
    except ImportError:
        return {}

    with torch.no_grad():
        pred = _forward_depth_pose(wrapper, rgb_all, use_adapters=True)
    pred_np = {k: v.cpu().numpy() for k, v in pred.items()}

    metrics = {}
    if "depth" in metric_type and sample.depth_gt_nhw is not None:
        aligned, _, _ = sequence_disparity_scale_shift_align(
            pred_np["depth_nhw"], sample.depth_gt_nhw, sample.depth_valid_mask_nhw
        )
        metrics.update(compute_depth_metrics(aligned, sample.depth_gt_nhw, sample.depth_valid_mask_nhw))

    if "pose" in metric_type and sample.extrinsics_c2w_n44 is not None:
        metrics.update(compute_pose_metrics(pred_np["c2w_n44"], sample.extrinsics_c2w_n44))

    return metrics


def adapt_sequence(
    wrapper,
    rgb_n3hw: torch.Tensor,
    config: TTAConfig,
    *,
    sample=None,
) -> dict[str, Any]:
    """Optimize PEFT parameters for one RGB sequence [N,3,H,W].

    Args:
        wrapper: ``VGGTPeftWrapper`` instance with ``load()`` already called.
        rgb_n3hw: Sequence tensor on CPU (or GPU) in [0, 255] or [0, 1].
        config: Full TTA configuration.
        sample: Optional ``SequenceSample`` for computing step metrics against
                ground truth during adaptation.

    Returns:
        Dict with ``peft_state``, ``metric_rows``, and optionally ``prediction``.
    """
    trainable = _configure_adapter(wrapper, config)
    initial = {name: p.detach().clone() for name, p in _named_trainable(wrapper).items()}
    optimizer = torch.optim.AdamW(trainable, lr=config.adapter.lr, weight_decay=config.adapter.weight_decay)

    rgb = rgb_n3hw.to(device=wrapper.device, dtype=torch.float32)
    rgb = rgb / 255.0 if torch.max(rgb) > 1.5 else rgb
    metric_rows = []

    # Early stopping: track loss over a sliding window
    loss_window = []
    early_stop_patience = getattr(config, "early_stop_patience", 0) or 0
    best_state: dict[str, torch.Tensor] | None = None
    best_step: int | None = None
    best_score = float("inf")
    best_selection_row: dict[str, Any] = {}
    safe_controller = (
        SafeUpdateController(config.safe_update)
        if bool(getattr(config.safe_update, "enabled", False))
        else None
    )

    if _selection_enabled(config):
        init_selection = _compute_selection_score(
            wrapper,
            rgb,
            config,
            -1,
            sample=sample,
            train_window_idx=None,
            initial=initial,
        )
        if init_selection:
            is_candidate = _selection_candidate(config, -1)
            if is_candidate:
                best_score = float(init_selection["selection_score"])
                best_step = -1
                best_state = _snapshot_peft_state(wrapper)
                best_selection_row = dict(init_selection)
            metric_rows.append(
                {
                    "step": -1,
                    "loss_total": None,
                    **init_selection,
                    "selection_candidate": bool(is_candidate),
                    "selection_best_score": best_score if best_state is not None else None,
                    "selection_best_step": best_step,
                    "selection_is_best": bool(is_candidate),
                }
            )

    for step in range(config.n_steps):
        window_idx = _sample_window(rgb.shape[0], config.opt_window_size, step, config.seed)
        rgb_window = rgb.index_select(0, window_idx.to(rgb.device))

        result = _compute_losses(
            wrapper,
            rgb_window,
            config,
            step,
            sample=sample,
            window_idx=window_idx,
        )
        total = result["total"]

        # Parameter-level regularization
        total = _add_regularization(total, result["rows"], wrapper, config, initial)

        safe_snapshot = None
        safe_before: dict[str, float] | None = None
        if safe_controller is not None:
            safe_snapshot = safe_controller.snapshot(wrapper, optimizer)
            safe_before = _compute_safe_update_score(
                wrapper,
                rgb,
                config,
                step,
                sample=sample,
                train_window_idx=window_idx,
                initial=initial,
            )

        optimizer.zero_grad(set_to_none=True)
        total.backward()
        if config.adapter.gradient_clip_norm > 0:
            torch.nn.utils.clip_grad_norm_(trainable, config.adapter.gradient_clip_norm)
        optimizer.step()

        loss_val = float(total.detach().cpu())
        row = {"step": step, "loss_total": loss_val}
        for key, value in result["rows"].items():
            row[key] = _scalar_for_row(value)

        if safe_controller is not None and safe_before is not None and safe_snapshot is not None:
            safe_after = _compute_safe_update_score(
                wrapper,
                rgb,
                config,
                step,
                sample=sample,
                train_window_idx=window_idx,
                initial=initial,
            )
            decision = safe_controller.should_accept(safe_before, safe_after)
            if not decision.accepted:
                safe_controller.restore(wrapper, optimizer, safe_snapshot)
            safe_controller.observe(decision, safe_after, wrapper)
            row.update(
                {
                    "safe_update_accepted": int(decision.accepted),
                    "safe_update_reason": decision.reason,
                    "heldout_loss_before": safe_before.get("score"),
                    "heldout_loss_after": safe_after.get("score"),
                    "heldout_loss_delta": safe_after.get("score") - safe_before.get("score"),
                    "track_residual_change": (
                        safe_after.get("loss_track_reprojection_reproj_error")
                        - safe_before.get("loss_track_reprojection_reproj_error")
                        if "loss_track_reprojection_reproj_error" in safe_after
                        and "loss_track_reprojection_reproj_error" in safe_before
                        else None
                    ),
                    "match_residual_change": (
                        safe_after.get("loss_match_reprojection_reproj_error")
                        - safe_before.get("loss_match_reprojection_reproj_error")
                        if "loss_match_reprojection_reproj_error" in safe_after
                        and "loss_match_reprojection_reproj_error" in safe_before
                        else None
                    ),
                    **safe_controller.log_metrics(),
                }
            )

        if (
            _selection_enabled(config)
            and (step % config.selection_interval == 0 or step == config.n_steps - 1)
        ):
            selection_row = _compute_selection_score(
                wrapper,
                rgb,
                config,
                step,
                sample=sample,
                train_window_idx=window_idx,
                initial=initial,
            )
            if selection_row:
                score = float(selection_row["selection_score"])
                is_candidate = _selection_candidate(config, step)
                is_best = is_candidate and score < best_score
                if is_best:
                    best_score = score
                    best_step = step
                    best_state = _snapshot_peft_state(wrapper)
                    best_selection_row = dict(selection_row)
                row.update(selection_row)
                row["selection_candidate"] = bool(is_candidate)
                row["selection_best_score"] = best_score if best_state is not None else None
                row["selection_best_step"] = best_step
                row["selection_is_best"] = bool(is_best)

        # Step metrics (online evaluation against ground truth)
        if (
            config.step_metric != "none"
            and config.step_metric_interval > 0
            and (step % config.step_metric_interval == 0 or step == config.n_steps - 1)
        ):
            step_metrics = _compute_step_metrics(wrapper, rgb, sample, config.step_metric)
            row.update(step_metrics)

        metric_rows.append(row)

        # Early stopping on loss plateau
        if early_stop_patience > 0:
            loss_window.append(loss_val)
            if len(loss_window) > early_stop_patience:
                loss_window.pop(0)
                if min(loss_window) >= loss_window[0] * 0.99:
                    break

    selection_summary: dict[str, Any] | None = None
    if best_state is not None:
        wrapper.load_peft_state(best_state)
        selection_summary = {
            "metric": config.selection_metric,
            "best_step": best_step,
            "best_score": best_score,
            "min_step": int(config.selection_min_step),
            **best_selection_row,
        }
    elif safe_controller is not None and safe_controller.best_state is not None:
        wrapper.load_peft_state(safe_controller.best_state)
        selection_summary = {
            "metric": "safe_update_best",
            "best_step": None,
            "best_score": safe_controller.best_score,
            "min_step": int(config.selection_min_step),
            **safe_controller.log_metrics(),
        }

    output: dict[str, Any] = {"peft_state": wrapper.export_peft_state(), "metric_rows": metric_rows}
    if selection_summary is not None:
        output["selection"] = selection_summary
    if config.save_pred_cache:
        with torch.no_grad():
            output["prediction"] = {
                k: v.detach().cpu()
                for k, v in _forward_depth_pose(wrapper, rgb, use_adapters=True).items()
            }
    return output
