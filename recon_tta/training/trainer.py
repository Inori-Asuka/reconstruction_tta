"""Dataset-level TTA runner."""

from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from recon_tta.config import TTAConfig
from recon_tta.data import build_dataloader, build_dataset, normalize_dataset_name
from recon_tta.models import VGGTPeftWrapper
from recon_tta.training.optimize import adapt_sequence
from recon_tta.training.state import save_peft_state
from recon_tta.utils.io import mean_numeric, prepare_output_dir, save_npy, sequence_dir, write_json, write_jsonl, write_standard_outputs
from recon_tta.utils.torch_utils import seed_everything
from recon_tta.utils.transforms import rgb_nhwc_to_n3hw


def adapt_run_root(config: TTAConfig, dataset_name: str | None = None) -> Path:
    dataset = dataset_name or normalize_dataset_name(config.data.name)
    return Path(config.output_root) / "adapt" / dataset / config.adapter.type / config.run_name


def _save_prediction_cache(seq_dir: Path, pred: dict) -> None:
    pred_dir = seq_dir / "pred"
    save_npy(pred_dir / "depth.npy", pred["depth_nhw"].numpy())
    save_npy(pred_dir / "depth_conf.npy", pred["depth_conf_nhw"].numpy())
    save_npy(pred_dir / "pose_w2c.npy", pred["w2c_n44"].numpy())
    save_npy(pred_dir / "pose_c2w.npy", pred["c2w_n44"].numpy())
    save_npy(pred_dir / "intrinsics.npy", pred["intrinsics_n33"].numpy())


def run_tta(config: TTAConfig, *, dataset=None, wrapper=None) -> dict:
    seed_everything(config.seed)
    dataset_name = normalize_dataset_name(config.data.name)
    samples = dataset or build_dataset(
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
    loader = build_dataloader(
        samples,
        num_workers=config.data.num_workers,
        pin_memory=config.data.pin_memory,
        prefetch_factor=config.data.prefetch_factor,
        persistent_workers=config.data.persistent_workers,
    )
    run_root = prepare_output_dir(adapt_run_root(config, dataset_name), overwrite=config.overwrite)
    write_json(run_root / "adapt_config.json", config.to_dict())
    wrapper = wrapper or VGGTPeftWrapper(config.checkpoint, device=config.device).load()

    rows = []
    total_frames = 0
    for sample in tqdm(loader, desc=f"tta:{dataset_name}", dynamic_ncols=True):
        total_frames += sample.num_frames
        seq_dir = sequence_dir(run_root, sample.sequence_id)
        result = adapt_sequence(wrapper, rgb_nhwc_to_n3hw(sample.rgb_nhwc), config, sample=sample)
        save_peft_state(
            seq_dir / "peft_state.pt",
            sequence_id=sample.sequence_id,
            adapter_type=config.adapter.type,
            checkpoint=config.checkpoint,
            peft_state=result["peft_state"],
        )
        write_json(seq_dir / "adapt_config.json", {**config.to_dict(), "sequence_id": sample.sequence_id})
        write_jsonl(seq_dir / "adapt_metrics.jsonl", result["metric_rows"])
        if "prediction" in result:
            _save_prediction_cache(seq_dir, result["prediction"])
        if "selection" in result:
            write_json(seq_dir / "selection.json", result["selection"])
        final = result["metric_rows"][-1] if result["metric_rows"] else {}
        summary_row = {"sequence_id": sample.sequence_id, "num_frames": sample.num_frames}
        summary_row.update({k: v for k, v in final.items() if k != "step"})
        if "selection" in result:
            summary_row.update({k: v for k, v in result["selection"].items() if k != "metric"})
            summary_row["selection_metric"] = result["selection"].get("metric")
        rows.append(summary_row)

    summary = {
        "task": "vggt_tta",
        "dataset": dataset_name,
        "checkpoint": config.checkpoint,
        "run_name": config.run_name,
        "adapter_type": config.adapter.type,
        "objectives": list(config.objectives.names),
        "num_sequences": len(rows),
        "num_frames": total_frames,
        **mean_numeric([{k: v for k, v in row.items() if k != "sequence_id"} for row in rows]),
    }
    write_standard_outputs(run_root, summary, rows)
    return summary
