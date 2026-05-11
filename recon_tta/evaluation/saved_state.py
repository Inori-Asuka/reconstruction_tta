"""Evaluate saved per-sequence VGGT TTA adapter states."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from recon_tta.config import TTAConfig
from recon_tta.datasets import build_dataset, normalize_dataset_name
from recon_tta.evaluation.depth import compute_depth_metrics, sequence_disparity_scale_shift_align
from recon_tta.evaluation.pose import compute_pose_metrics
from recon_tta.evaluation.reconstruction import compute_reconstruction_metrics, depth_prediction_to_world_points, flatten_valid_points
from recon_tta.datasets.sample import depth_sequence_to_world_points
from recon_tta.models import VGGTPeftWrapper
from recon_tta.training.state import load_peft_state
from recon_tta.utils.io import mean_numeric, prepare_output_dir, save_npy, sequence_dir, write_standard_outputs
from recon_tta.utils.transforms import rgb_nhwc_to_n3hw


def _eval_root(config: TTAConfig, task: str, dataset_name: str) -> Path:
    return Path(config.output_root) / "eval" / task / dataset_name / config.adapter.type / config.run_name


def _inject_adapter(wrapper, config: TTAConfig) -> None:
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


class SavedStateAdapter:
    def __init__(self, adapt_run_root: str | Path, config: TTAConfig, *, wrapper=None) -> None:
        self.adapt_run_root = Path(adapt_run_root)
        self.config = config
        self.wrapper = wrapper or VGGTPeftWrapper(config.checkpoint, device=config.device).load()

    def load_sequence_state(self, sequence_id: str) -> None:
        payload = load_peft_state(sequence_dir(self.adapt_run_root, sequence_id) / "peft_state.pt")
        self.wrapper.reset()
        _inject_adapter(self.wrapper, self.config)
        self.wrapper.load_peft_state(payload["peft_state"])

    def predict(self, rgb_nhwc: np.ndarray) -> dict[str, np.ndarray]:
        with torch.no_grad():
            output = self.wrapper.forward_depth_pose(rgb_nhwc_to_n3hw(rgb_nhwc), use_adapters=True)
        return {key: value.detach().cpu().numpy().astype(np.float32) for key, value in output.items()}


def evaluate_depth(adapter: SavedStateAdapter, dataset, output_dir: Path, *, save_pred: bool, overwrite: bool) -> dict:
    output_dir = prepare_output_dir(output_dir, overwrite=overwrite)
    rows = []
    for sample in tqdm(dataset, desc="eval:depth", dynamic_ncols=True):
        adapter.load_sequence_state(sample.sequence_id)
        pred = adapter.predict(sample.rgb_nhwc)
        aligned, scale, shift = sequence_disparity_scale_shift_align(pred["depth_nhw"], sample.depth_gt_nhw, sample.depth_valid_mask_nhw)
        rows.append({"sequence_id": sample.sequence_id, "num_frames": sample.num_frames, "disp_scale": scale, "disp_shift": shift, **compute_depth_metrics(aligned, sample.depth_gt_nhw, sample.depth_valid_mask_nhw)})
        if save_pred:
            seq_dir = sequence_dir(output_dir / "pred", sample.sequence_id)
            save_npy(seq_dir / "depth.npy", pred["depth_nhw"])
            save_npy(seq_dir / "depth_aligned.npy", aligned)
    summary = {"task": "depth", "num_sequences": len(rows), "save_pred": save_pred, **mean_numeric([{k: v for k, v in row.items() if k != "sequence_id"} for row in rows])}
    write_standard_outputs(output_dir, summary, rows)
    return summary


def evaluate_pose(adapter: SavedStateAdapter, dataset, output_dir: Path, *, save_pred: bool, overwrite: bool) -> dict:
    output_dir = prepare_output_dir(output_dir, overwrite=overwrite)
    rows = []
    for sample in tqdm(dataset, desc="eval:pose", dynamic_ncols=True):
        adapter.load_sequence_state(sample.sequence_id)
        pred = adapter.predict(sample.rgb_nhwc)
        rows.append({"sequence_id": sample.sequence_id, "num_frames": sample.num_frames, **compute_pose_metrics(pred["c2w_n44"], sample.extrinsics_c2w_n44)})
        if save_pred:
            seq_dir = sequence_dir(output_dir / "pred", sample.sequence_id)
            save_npy(seq_dir / "pose_c2w.npy", pred["c2w_n44"])
            save_npy(seq_dir / "pose_w2c.npy", pred["w2c_n44"])
            save_npy(seq_dir / "intrinsics.npy", pred["intrinsics_n33"])
    summary = {"task": "pose", "num_sequences": len(rows), "save_pred": save_pred, **mean_numeric([{k: v for k, v in row.items() if k != "sequence_id"} for row in rows])}
    write_standard_outputs(output_dir, summary, rows)
    return summary


def evaluate_reconstruction(adapter: SavedStateAdapter, dataset, output_dir: Path, *, save_pred: bool, overwrite: bool) -> dict:
    output_dir = prepare_output_dir(output_dir, overwrite=overwrite)
    rows = []
    for sample in tqdm(dataset, desc="eval:reconstruction", dynamic_ncols=True):
        adapter.load_sequence_state(sample.sequence_id)
        pred = adapter.predict(sample.rgb_nhwc)
        pred_points = flatten_valid_points(depth_prediction_to_world_points(pred), sample.depth_valid_mask_nhw)
        gt_pointmap = sample.pointmap_world_nhw3
        if gt_pointmap is None:
            gt_pointmap = depth_sequence_to_world_points(sample.depth_gt_nhw, sample.intrinsics_n33, sample.extrinsics_c2w_n44)
        gt_points = flatten_valid_points(gt_pointmap, sample.depth_valid_mask_nhw)
        rows.append({"sequence_id": sample.sequence_id, "num_frames": sample.num_frames, **compute_reconstruction_metrics(pred_points, gt_points)})
        if save_pred:
            seq_dir = sequence_dir(output_dir / "pred", sample.sequence_id)
            save_npy(seq_dir / "pred_points.npy", pred_points)
            save_npy(seq_dir / "gt_points.npy", gt_points)
    summary = {"task": "reconstruction", "num_sequences": len(rows), "save_pred": save_pred, **mean_numeric([{k: v for k, v in row.items() if k != "sequence_id"} for row in rows])}
    write_standard_outputs(output_dir, summary, rows)
    return summary


TASKS = {"depth": evaluate_depth, "pose": evaluate_pose, "reconstruction": evaluate_reconstruction}


def load_adapt_config(adapt_run_root: str | Path) -> TTAConfig:
    payload = json.loads((Path(adapt_run_root) / "adapt_config.json").read_text())
    return TTAConfig.from_dict(payload)


def evaluate_frozen_baseline(
    wrapper,
    dataset,
    output_dir: str | Path,
    *,
    tasks: list[str] | tuple[str, ...] = ("depth", "pose"),
    save_pred: bool = False,
    overwrite: bool = False,
) -> dict[str, dict]:
    """Evaluate the frozen VGGT model (no adaptation) as a baseline.

    Args:
        wrapper: ``VGGTPeftWrapper`` with ``load()`` already called, no adapters injected.
        dataset: Iterable of ``SequenceSample``.
        output_dir: Directory for results.
        tasks: Which metric tasks to compute.
        save_pred: If True, save per-sequence predictions.
        overwrite: If True, overwrite existing results.

    Returns:
        Dict mapping task name to summary dict.
    """
    output_dir = Path(output_dir)
    results = {}
    samples = list(dataset)

    if "depth" in tasks:
        depth_dir = prepare_output_dir(output_dir / "depth", overwrite=overwrite)
        depth_rows = []
        for sample in tqdm(samples, desc="eval:depth(frozen)", dynamic_ncols=True):
            with torch.no_grad():
                pred = wrapper.forward_depth_pose(rgb_nhwc_to_n3hw(sample.rgb_nhwc), use_adapters=False)
            pred_np = {k: v.cpu().numpy() for k, v in pred.items()}
            aligned, scale, shift = sequence_disparity_scale_shift_align(
                pred_np["depth_nhw"], sample.depth_gt_nhw, sample.depth_valid_mask_nhw
            )
            depth_rows.append({
                "sequence_id": sample.sequence_id,
                "num_frames": sample.num_frames,
                "disp_scale": scale,
                "disp_shift": shift,
                **compute_depth_metrics(aligned, sample.depth_gt_nhw, sample.depth_valid_mask_nhw),
            })
            if save_pred:
                seq_dir = sequence_dir(depth_dir / "pred", sample.sequence_id)
                save_npy(seq_dir / "depth.npy", pred_np["depth_nhw"])
        depth_summary = {"task": "depth_frozen", "num_sequences": len(depth_rows), **mean_numeric([{k: v for k, v in row.items() if k != "sequence_id"} for row in depth_rows])}
        write_standard_outputs(depth_dir, depth_summary, depth_rows)
        results["depth"] = depth_summary

    if "pose" in tasks:
        pose_dir = prepare_output_dir(output_dir / "pose", overwrite=overwrite)
        pose_rows = []
        for sample in tqdm(samples, desc="eval:pose(frozen)", dynamic_ncols=True):
            with torch.no_grad():
                pred = wrapper.forward_depth_pose(rgb_nhwc_to_n3hw(sample.rgb_nhwc), use_adapters=False)
            pred_np = {k: v.cpu().numpy() for k, v in pred.items()}
            pose_rows.append({
                "sequence_id": sample.sequence_id,
                "num_frames": sample.num_frames,
                **compute_pose_metrics(pred_np["c2w_n44"], sample.extrinsics_c2w_n44),
            })
            if save_pred:
                seq_dir = sequence_dir(pose_dir / "pred", sample.sequence_id)
                save_npy(seq_dir / "pose_c2w.npy", pred_np["c2w_n44"])
        pose_summary = {"task": "pose_frozen", "num_sequences": len(pose_rows), **mean_numeric([{k: v for k, v in row.items() if k != "sequence_id"} for row in pose_rows])}
        write_standard_outputs(pose_dir, pose_summary, pose_rows)
        results["pose"] = pose_summary

    return results


def run_saved_state_evaluation(
    adapt_run_root: str | Path,
    *,
    tasks: list[str] | tuple[str, ...] = ("depth", "pose", "reconstruction"),
    dataset=None,
    config: TTAConfig | None = None,
    save_pred: bool = False,
    overwrite: bool = False,
    wrapper=None,
) -> dict[str, dict]:
    config = config or load_adapt_config(adapt_run_root)
    dataset_name = normalize_dataset_name(config.data.name)
    adapter = SavedStateAdapter(adapt_run_root, config, wrapper=wrapper)
    cached_dataset = None if dataset is None else list(dataset)
    results = {}
    for task in tasks:
        if task not in TASKS:
            raise ValueError(f"Unsupported eval task: {task}")
        samples = cached_dataset if cached_dataset is not None else build_dataset(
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
        results[task] = TASKS[task](adapter, samples, _eval_root(config, task, dataset_name), save_pred=save_pred, overwrite=overwrite)
    return results
