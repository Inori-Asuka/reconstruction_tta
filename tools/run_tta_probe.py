#!/usr/bin/env python3
"""Run a sharded TTA probe matrix.

The probe config expands to one task per (group, sequence, adapter, loss).
Workers shard this deterministic task list by rank so the same script can
saturate one node or two nodes without distributed training.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
import traceback
from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from recon_tta.config import AdapterConfig, DataConfig, ObjectiveConfig, TTAConfig
from recon_tta.data import build_dataset, normalize_dataset_name
from recon_tta.data.correspondence.matches import build_or_load_sparse_matches
from recon_tta.data.correspondence.tracks import build_or_load_vggt_tracks
from recon_tta.evaluation.saved_state import run_saved_state_evaluation
from recon_tta.models import VGGTPeftWrapper
from recon_tta.training.trainer import adapt_run_root, run_tta
from recon_tta.utils.io import sanitize_name, write_json


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Sharded TTA probe runner")
    p.add_argument("--config", default="configs/experiments/track_late_select_probe.yaml")
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--output-root", default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--num-workers", type=int, default=1)
    p.add_argument("--worker-rank", type=int, default=0)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--window-size", type=int, default=None)
    p.add_argument("--only-groups", default=None, help="Comma-separated group ids")
    p.add_argument("--only-adapters", default=None, help="Comma-separated adapter types")
    p.add_argument("--only-losses", default=None, help="Comma-separated loss ids")
    p.add_argument("--limit-tasks", type=int, default=None)
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def _csv_set(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip() for item in value.split(",") if item.strip()}


def _load_yaml(path: str | Path) -> dict[str, Any]:
    payload = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected YAML mapping in {path}")
    return payload


def _run_name(group_id: str, sequence_id: str, adapter_id: str, loss_id: str) -> str:
    return "__".join(
        [
            "probe",
            sanitize_name(group_id),
            sanitize_name(sequence_id),
            sanitize_name(adapter_id),
            sanitize_name(loss_id),
        ]
    )


def _task_id(task: dict[str, Any]) -> str:
    return f"{task['group_id']}::{task['sequence_id']}::{task['adapter_id']}::{task['loss_id']}"


def build_tasks(probe: dict[str, Any], args: argparse.Namespace) -> list[dict[str, Any]]:
    groups_filter = _csv_set(args.only_groups)
    adapters_filter = _csv_set(args.only_adapters)
    losses_filter = _csv_set(args.only_losses)

    groups = probe.get("groups") or []
    adapters = probe.get("adapters") or []
    losses = probe.get("losses") or []
    tasks: list[dict[str, Any]] = []

    for group in groups:
        group_id = str(group["id"])
        if groups_filter is not None and group_id not in groups_filter:
            continue
        base_data = dict(group["data"])
        sequence_ids = [str(seq) for seq in base_data.pop("sequence_ids")]
        group_adapters = _csv_set(",".join(str(item) for item in group.get("adapters", [])))
        group_losses = _csv_set(",".join(str(item) for item in group.get("losses", [])))
        for sequence_id in sequence_ids:
            data = deepcopy(base_data)
            data["sequence_ids"] = [sequence_id]
            for adapter in adapters:
                adapter_type = str(adapter["type"])
                adapter_id = str(adapter.get("id") or adapter_type)
                if adapters_filter is not None and adapter_type not in adapters_filter and adapter_id not in adapters_filter:
                    continue
                if group_adapters is not None and adapter_type not in group_adapters and adapter_id not in group_adapters:
                    continue
                lr_map = group.get("lr") or {}
                lr = float(lr_map.get(adapter_id, lr_map.get(adapter_type, adapter.get("lr", 2.0e-4))))
                adapter_cfg = deepcopy(adapter)
                adapter_cfg.pop("id", None)
                adapter_cfg["lr"] = lr
                for loss in losses:
                    loss_id = str(loss["id"])
                    if losses_filter is not None and loss_id not in losses_filter:
                        continue
                    if group_losses is not None and loss_id not in group_losses:
                        continue
                    tasks.append(
                        {
                            "group_id": group_id,
                            "metric_focus": group.get("metric_focus"),
                            "eval_tasks": list(group.get("eval_tasks") or ("depth", "pose")),
                            "sequence_id": sequence_id,
                            "data": data,
                            "adapter_id": adapter_id,
                            "adapter": adapter_cfg,
                            "loss_id": loss_id,
                            "objectives": deepcopy(loss["objectives"]),
                            "track_cache": deepcopy(group.get("track_cache") or {}),
                        }
                    )
    if args.limit_tasks is not None:
        tasks = tasks[: int(args.limit_tasks)]
    return tasks


def build_tta_config(probe: dict[str, Any], args: argparse.Namespace, task: dict[str, Any]) -> TTAConfig:
    checkpoint = args.checkpoint or probe["checkpoint"]
    output_root = args.output_root or probe.get("output_root", "outputs/track_late_select_probe")
    n_steps = int(args.steps or probe.get("n_steps", 50))
    window_size = int(args.window_size or probe.get("opt_window_size", 8))
    selection_window_size = probe.get("selection_window_size")
    if selection_window_size is not None:
        selection_window_size = int(selection_window_size)
    run_name = _run_name(task["group_id"], task["sequence_id"], task["adapter_id"], task["loss_id"])
    return TTAConfig(
        checkpoint=str(checkpoint),
        run_name=run_name,
        output_root=str(output_root),
        device=args.device,
        # The worker already skips fully evaluated tasks. For partial/failed
        # tasks, overwriting the per-run directory is the right resume behavior.
        overwrite=True,
        seed=int(probe.get("seed", 47)),
        n_steps=n_steps,
        opt_window_size=window_size,
        early_stop_patience=int(probe.get("early_stop_patience", 0) or 0),
        save_pred_cache=bool(probe.get("save_pred_cache", False)),
        step_metric=str(probe.get("step_metric", "pose_ate_absrel")),
        step_metric_interval=int(probe.get("step_metric_interval", 10)),
        selection_metric=str(probe.get("selection_metric", "none")),
        selection_interval=int(probe.get("selection_interval", 10)),
        selection_window_size=selection_window_size,
        selection_min_step=int(probe.get("selection_min_step", -1)),
        selection_window_offset=int(probe.get("selection_window_offset", 100000)),
        selection_include_regularization=bool(probe.get("selection_include_regularization", False)),
        safe_update=dict(probe.get("safe_update") or {}),
        data=DataConfig(**task["data"]),
        adapter=AdapterConfig(**task["adapter"]),
        objectives=ObjectiveConfig(**task["objectives"]),
    )


def _eval_done(output_root: str | Path, dataset: str, adapter_type: str, run_name: str, eval_tasks: list[str]) -> bool:
    output_root = Path(output_root)
    for task in eval_tasks:
        if not (output_root / "eval" / task / dataset / adapter_type / run_name / "summary.json").is_file():
            return False
    return True


def _load_single_sample(config: TTAConfig):
    dataset_name = normalize_dataset_name(config.data.name)
    samples = list(
        build_dataset(
            dataset_name,
            root=config.data.root,
            scenes=config.data.scenes,
            sequence_ids=config.data.sequence_ids,
            num_frames=config.data.num_frames,
            frame_stride=config.data.frame_stride,
            sampling_strategy=config.data.sampling_strategy,
            max_candidate_frames=config.data.max_candidate_frames,
            max_sequences=config.data.max_sequences,
            split=config.data.split,
            image_width=config.data.image_width,
        )
    )
    if len(samples) != 1:
        raise RuntimeError(f"Expected exactly one sample for {config.run_name}, got {len(samples)}")
    return dataset_name, samples[0]


def _objective_names(task: dict[str, Any]) -> set[str]:
    return {str(name) for name in (task.get("objectives") or {}).get("names", [])}


def _loss_params(task: dict[str, Any], name: str) -> dict[str, Any]:
    params = (task.get("objectives") or {}).get(name) or {}
    return dict(params) if isinstance(params, dict) else {}


def _needs_match_cache(task: dict[str, Any]) -> bool:
    names = _objective_names(task)
    if "match_reprojection" in names:
        return True
    if "ba_distill" in names:
        return bool(_loss_params(task, "ba_distill").get("use_matches", True))
    return False


def _needs_track_cache(task: dict[str, Any]) -> bool:
    names = _objective_names(task)
    if "track_reprojection" in names:
        return True
    if "ba_distill" in names:
        return bool(_loss_params(task, "ba_distill").get("use_tracks", True))
    return False


def _attach_match_cache(sample, dataset_name: str, probe: dict[str, Any], task: dict[str, Any], config: TTAConfig) -> dict:
    if not _needs_match_cache(task):
        return {}
    match_cfg = dict(probe.get("match_cache") or {})
    if match_cfg.get("enabled", True) is False:
        return {}
    loss_cfg = _loss_params(task, "match_reprojection") or _loss_params(task, "ba_distill")
    edge_offsets = match_cfg.pop("edge_offsets", loss_cfg.pop("edge_offsets", (1,)))
    cache_root = match_cfg.pop("root", str(Path(config.output_root) / "match_cache"))
    matches, meta = build_or_load_sparse_matches(
        sample,
        dataset_name=dataset_name,
        cache_root=cache_root,
        edge_offsets=edge_offsets,
        max_features=int(match_cfg.pop("max_features", 4096)),
        max_matches_per_pair=int(match_cfg.pop("max_matches_per_pair", 512)),
        ratio=float(match_cfg.pop("ratio", 0.75)),
        min_inliers=int(match_cfg.pop("min_inliers", 32)),
        max_width=int(match_cfg.pop("max_width", 640)),
    )
    sample.matches = matches
    return meta


def _attach_track_cache(sample, dataset_name: str, probe: dict[str, Any], task: dict[str, Any], config: TTAConfig, wrapper) -> dict:
    if not _needs_track_cache(task):
        return {}
    track_cfg = dict(probe.get("track_cache") or {})
    track_cfg.update(dict(task.get("track_cache") or {}))
    if track_cfg.get("enabled", True) is False:
        return {}
    cache_root = track_cfg.pop("root", str(Path(config.output_root) / "track_cache"))
    tracks, meta = build_or_load_vggt_tracks(
        sample,
        dataset_name=dataset_name,
        cache_root=cache_root,
        wrapper=wrapper,
        max_query_points=int(track_cfg.pop("max_query_points", 512)),
        query_frame_count=int(track_cfg.pop("query_frame_count", 3)),
        max_width=int(track_cfg.pop("max_width", 640)),
        visibility_threshold=float(track_cfg.pop("visibility_threshold", 0.5)),
        confidence_threshold=float(track_cfg.pop("confidence_threshold", 0.2)),
        build_static_mask=bool(track_cfg.pop("build_static_mask", True)),
        static_mask_radius=int(track_cfg.pop("static_mask_radius", 8)),
        static_mask_quantile=float(track_cfg.pop("static_mask_quantile", 0.85)),
        static_mask_min_residual_px=float(track_cfg.pop("static_mask_min_residual_px", 2.0)),
        static_mask_from_geometry=bool(track_cfg.pop("static_mask_from_geometry", False)),
        static_mask_geometry_quantile=float(track_cfg.pop("static_mask_geometry_quantile", 0.85)),
        static_mask_geometry_min_px=float(track_cfg.pop("static_mask_geometry_min_px", 6.0)),
        geometry_filter=bool(track_cfg.pop("geometry_filter", True)),
        geometry_filter_offsets=tuple(int(v) for v in track_cfg.pop("geometry_filter_offsets", (1, 2, 4))),
        geometry_filter_quantile=float(track_cfg.pop("geometry_filter_quantile", 0.8)),
        geometry_filter_max_px=float(track_cfg.pop("geometry_filter_max_px", 20.0)),
    )
    sample.tracks_uv = tracks["tracks_uv"]
    sample.track_visibility = tracks["visibility"]
    sample.track_confidence = tracks["confidence"]
    if tracks.get("static_mask") is not None:
        sample.static_mask_nhw = tracks["static_mask"]
    return meta


def main() -> None:
    args = parse_args()
    probe = _load_yaml(args.config)
    tasks = build_tasks(probe, args)
    my_indices = list(range(args.worker_rank, len(tasks), args.num_workers))
    my_tasks = [tasks[i] for i in my_indices]

    print("=== TTA probe worker ===")
    print(f"  config: {args.config}")
    print(f"  device: {args.device}")
    print(f"  worker: {args.worker_rank}/{args.num_workers}")
    print(f"  total tasks: {len(tasks)}")
    print(f"  assigned tasks: {len(my_tasks)}")
    if args.dry_run:
        for i, task in zip(my_indices, my_tasks):
            print(f"{i:04d}  {_task_id(task)}")
        return

    output_root = Path(args.output_root or probe.get("output_root", "outputs/track_late_select_probe"))
    error_dir = output_root / "probe_errors"
    error_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = args.checkpoint or probe["checkpoint"]
    wrapper = VGGTPeftWrapper(str(checkpoint), device=args.device).load()
    print(f"  model loaded: {checkpoint} on {wrapper.device}")

    completed = skipped = failed = 0
    for task_idx, task in zip(my_indices, my_tasks):
        config = build_tta_config(probe, args, task)
        dataset_name = normalize_dataset_name(config.data.name)
        eval_tasks = list(task["eval_tasks"])
        task_label = f"[{task_idx:04d}/{len(tasks):04d}] {_task_id(task)}"
        if not args.overwrite and _eval_done(config.output_root, dataset_name, config.adapter.type, config.run_name, eval_tasks):
            print(f"SKIP {task_label}")
            skipped += 1
            continue

        print(f"RUN  {task_label}  steps={config.n_steps} lr={config.adapter.lr:g}")
        start = time.time()
        try:
            dataset_name, sample = _load_single_sample(config)
            match_meta = _attach_match_cache(sample, dataset_name, probe, task, config)
            track_meta = _attach_track_cache(sample, dataset_name, probe, task, config, wrapper)
            run_tta(config, dataset=[sample], wrapper=wrapper)
            run_root = adapt_run_root(config, dataset_name)
            metadata = {
                "task_index": task_idx,
                "task_id": _task_id(task),
                "group_id": task["group_id"],
                "metric_focus": task.get("metric_focus"),
                "sequence_id": task["sequence_id"],
                "dataset": dataset_name,
                "adapter": config.adapter.type,
                "adapter_id": task["adapter_id"],
                "loss_id": task["loss_id"],
                "lr": config.adapter.lr,
                "n_steps": config.n_steps,
                "opt_window_size": config.opt_window_size,
                "eval_tasks": eval_tasks,
                "match_cache": match_meta,
                "track_cache": track_meta,
                "elapsed_s_adapt_plus_eval": None,
            }
            run_saved_state_evaluation(
                run_root,
                tasks=eval_tasks,
                dataset=[sample],
                config=config,
                save_pred=False,
                overwrite=True,
                wrapper=wrapper,
            )
            metadata["elapsed_s_adapt_plus_eval"] = time.time() - start
            write_json(run_root / "probe_task.json", metadata)
            print(f"DONE {task_label}  elapsed={metadata['elapsed_s_adapt_plus_eval']:.1f}s")
            completed += 1
        except Exception:
            failed += 1
            err = traceback.format_exc()
            error_path = error_dir / f"{sanitize_name(config.run_name)}.txt"
            error_path.write_text(err)
            print(f"FAIL {task_label}  see {error_path}")
            gc.collect()
            try:
                import torch

                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass

    print(f"=== worker complete: done={completed} skipped={skipped} failed={failed} ===")


if __name__ == "__main__":
    main()
