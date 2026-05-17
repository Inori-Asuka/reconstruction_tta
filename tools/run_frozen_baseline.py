#!/usr/bin/env python3
"""Single-GPU frozen baseline worker.

Evaluates the frozen VGGT model on one shard of a dataset, writing partial
results to a rank-specific output directory.  Multiple workers can run in
parallel on different GPUs to saturate a multi-GPU or multi-node system.

Usage:
    python tools/run_frozen_baseline.py \
        --config configs/experiments/frozen_baseline_datasets.yaml \
        --dataset 7scenes \
        --output-root outputs/frozen_baseline \
        --device cuda:0 \
        --num-workers 16 --worker-rank 0

    # Or with JSON override for a single dataset:
    python tools/run_frozen_baseline.py \
        --dataset-config '{"name":"7scenes","num_frames":120,"frame_stride":1,"tasks":["depth","pose"]}' \
        --output-root outputs/frozen_baseline \
        --device cuda:0
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Frozen VGGT baseline worker")
    # Either --config + --dataset (picks one entry from the matrix) or --dataset-config (inline)
    p.add_argument("--config", type=str, default=None,
                   help="Path to dataset matrix YAML")
    p.add_argument("--dataset", type=str, default=None,
                   help="Dataset name to evaluate (must match an entry in --config)")
    p.add_argument("--dataset-config", type=str, default=None,
                   help="JSON string with a single dataset entry (overrides --config/--dataset)")
    p.add_argument("--output-root", type=str, required=True,
                   help="Root directory for results")
    p.add_argument("--device", type=str, default="cuda:0",
                   help="Torch device string (e.g. cuda:0, cuda:1)")
    p.add_argument("--num-workers", type=int, default=1,
                   help="Total number of workers across all GPUs")
    p.add_argument("--worker-rank", type=int, default=0,
                   help="Rank of this worker (0 .. num_workers-1)")
    p.add_argument("--checkpoint", type=str,
                   default="/wly/Proj/Reconstruction_TTA/checkpoint/model.pt",
                   help="Path to VGGT checkpoint")
    p.add_argument("--tasks", type=str, nargs="+", default=None,
                   help="Tasks to evaluate (overrides dataset config)")
    p.add_argument("--no-save-pred", action="store_true",
                   help="Do not save per-sequence prediction files")
    return p.parse_args()


def load_dataset_entry(args: argparse.Namespace) -> dict:
    """Resolve a single dataset entry from CLI args."""
    if args.dataset_config:
        return json.loads(args.dataset_config)
    if args.config and args.dataset:
        matrix = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
        for entry in matrix["datasets"]:
            if entry["name"] == args.dataset:
                return dict(entry)
        raise ValueError(f"Dataset '{args.dataset}' not found in {args.config}")
    raise ValueError("Either --dataset-config or (--config + --dataset) required")


def main() -> None:
    args = parse_args()

    entry = load_dataset_entry(args)
    dataset_name = entry.pop("name")
    tasks = args.tasks or entry.pop("tasks", ["depth", "pose"])
    split = entry.pop("split", None)

    # Remaining keys are passed as kwargs to build_dataset
    dataset_kwargs = {k: v for k, v in entry.items() if v is not None}
    dataset_kwargs.setdefault("sampling_strategy", "uniform")

    print(f"=== Frozen baseline worker rank {args.worker_rank}/{args.num_workers} ===")
    print(f"  dataset: {dataset_name}")
    print(f"  split: {split}")
    print(f"  tasks: {tasks}")
    print(f"  dataset_kwargs: {dataset_kwargs}")
    print(f"  device: {args.device}")
    print(f"  output: {args.output_root}")

    # --- Late imports after potential sys.path manipulation ---
    import torch
    from recon_tta.data import build_dataset, normalize_dataset_name
    from recon_tta.evaluation.saved_state import evaluate_frozen_baseline
    from recon_tta.models import VGGTPeftWrapper
    from recon_tta.utils.io import prepare_output_dir

    normalized = normalize_dataset_name(dataset_name)

    # --- Build dataset ---
    build_kwargs = dict(dataset_kwargs)
    if split:
        build_kwargs["split"] = split
    # Some datasets need root from config if not in the entry
    if "root" not in build_kwargs:
        build_kwargs["root"] = None  # let the loader use its default

    # If the config pins concrete sequence_ids, shard those lightweight IDs
    # before loading image/depth arrays.  This avoids every worker materializing
    # the full dataset just to discard most sequences.
    explicit_sequence_ids = build_kwargs.get("sequence_ids")
    if explicit_sequence_ids is not None:
        all_sequence_ids = [str(item) for item in explicit_sequence_ids]
        total_sequences = len(all_sequence_ids)
        my_indices = list(range(args.worker_rank, total_sequences, args.num_workers))
        my_sequence_ids = [all_sequence_ids[i] for i in my_indices]
        print(f"  Total sequences: {total_sequences} (explicit sequence_ids)")
        print(
            "  Worker shard: "
            f"{len(my_sequence_ids)} sequences "
            f"(indices {my_indices[0] if my_indices else 'none'}..{my_indices[-1] if my_indices else 'none'})"
        )
        if not my_sequence_ids:
            print("  No sequences assigned to this worker — exiting before model load.")
            return
        build_kwargs["sequence_ids"] = my_sequence_ids
        print(f"  Assigned sequence_ids: {my_sequence_ids}")
        print(f"  Building dataset: {normalized} with {build_kwargs}")
        my_samples = list(build_dataset(normalized, **build_kwargs))
    else:
        print(f"  Building dataset: {normalized} with {build_kwargs}")
        all_samples = list(build_dataset(normalized, **build_kwargs))
        total_sequences = len(all_samples)
        print(f"  Total sequences: {total_sequences}")

        if total_sequences == 0:
            print("  No sequences found — exiting.")
            return

        # Fallback for configs without explicit IDs: shard after loading.
        my_indices = list(range(args.worker_rank, total_sequences, args.num_workers))
        my_samples = [all_samples[i] for i in my_indices]
        print(
            "  Worker shard: "
            f"{len(my_samples)} sequences "
            f"(indices {my_indices[0] if my_indices else 'none'}..{my_indices[-1] if my_indices else 'none'})"
        )

    if not my_samples:
        print("  No sequences assigned to this worker — exiting.")
        return

    # --- Load model ---
    print(f"  Loading VGGT from {args.checkpoint} ...")
    wrapper = VGGTPeftWrapper(args.checkpoint, device=args.device).load()
    print(f"  Model loaded on {wrapper.device}")

    # --- Output directory ---
    rank_dir = Path(args.output_root) / normalized / f"rank_{args.worker_rank:04d}_of_{args.num_workers:04d}"
    rank_dir.mkdir(parents=True, exist_ok=True)

    # --- Evaluate ---
    save_pred = not args.no_save_pred
    t_start = time.time()
    try:
        results = evaluate_frozen_baseline(
            wrapper,
            my_samples,
            output_dir=rank_dir,
            tasks=tuple(tasks),
            save_pred=save_pred,
            overwrite=True,
        )
    except Exception:
        # Write error marker so the aggregator knows this rank failed
        err_path = rank_dir / "ERROR.txt"
        err_path.write_text(traceback.format_exc())
        print(f"  ERROR saved to {err_path}")
        raise

    elapsed = time.time() - t_start
    print(f"  Completed in {elapsed:.1f}s ({elapsed/60:.1f}m)")

    # Write .done marker
    (rank_dir / ".done").write_text(
        json.dumps({"worker_rank": args.worker_rank, "num_workers": args.num_workers,
                     "num_sequences": len(my_samples), "elapsed_s": elapsed,
                     "tasks": tasks, "results": {k: {kk: float(vv) if not isinstance(vv, str) else vv
                                                      for kk, vv in v.items()}
                                                  for k, v in results.items()}},
                   indent=2)
    )
    print(f"  Done marker written to {rank_dir / '.done'}")

    # Print quick summary
    for task_name, task_result in results.items():
        summary_keys = [k for k in task_result if k not in ("task", "num_sequences", "save_pred")]
        values = {k: task_result[k] for k in summary_keys if isinstance(task_result[k], (int, float))}
        print(f"  [{task_name}] {values}")


if __name__ == "__main__":
    main()
