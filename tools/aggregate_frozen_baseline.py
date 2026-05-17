#!/usr/bin/env python3
"""Aggregate partial frozen-baseline results from multiple workers.

Scans a directory tree for rank_*/ subdirectories produced by
``run_frozen_baseline.py``, merges per-rank metrics, and writes unified
``summary.json`` / ``summary.csv`` files.  Also prints a formatted table.

Usage:
    python tools/aggregate_frozen_baseline.py outputs/frozen_baseline

    # Only print, don't write merged files:
    python tools/aggregate_frozen_baseline.py outputs/frozen_baseline --no-write
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path


METRIC_EXCLUDE = {"task", "num_sequences", "save_pred"}


def find_rank_dirs(root: Path) -> dict[str, list[Path]]:
    """Scan root for per-dataset rank directories.

    Returns:
        Dict mapping dataset_name -> sorted list of rank_dir Paths.
    """
    datasets: dict[str, list[Path]] = {}
    for rank_dir in sorted(root.rglob("rank_*_of_*")):
        # rank_dir.parent is the dataset directory
        if not (rank_dir / ".done").exists():
            continue
        ds_name = rank_dir.parent.name
        datasets.setdefault(ds_name, []).append(rank_dir)
    return datasets


def load_rank_results(rank_dir: Path) -> dict:
    """Load the .done marker containing summary results."""
    return json.loads((rank_dir / ".done").read_text())


def load_task_rows(rank_dir: Path, task_name: str) -> list[dict]:
    path = rank_dir / task_name / "metrics_per_sequence.jsonl"
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text().splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def mean_numeric(rows: list[dict]) -> dict[str, float]:
    out: dict[str, float] = {}
    keys = sorted(set().union(*(row.keys() for row in rows)) if rows else [])
    for key in keys:
        vals = []
        for row in rows:
            value = row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                value = float(value)
                if not math.isnan(value):
                    vals.append(value)
        if vals:
            out[key] = sum(vals) / len(vals)
    return out


def collect_all_metrics(root: Path) -> dict[str, dict]:
    """Collect per-dataset aggregated metrics.

    Returns:
        Dict mapping dataset_name -> {task_name: {metric_name: value, ...}}.
    """
    datasets = find_rank_dirs(root)
    all_results: dict[str, dict] = {}

    for ds_name, rank_dirs in sorted(datasets.items()):
        total_sequences = 0
        task_rows: dict[str, list[dict]] = {}
        task_summary_accum: dict[str, dict[str, list[float]]] = {}

        for rank_dir in rank_dirs:
            try:
                info = load_rank_results(rank_dir)
            except Exception:
                print(f"  [WARN] Failed to load {rank_dir / '.done'}")
                continue

            total_sequences += info.get("num_sequences", 0)

            for task_name, task_metrics in info.get("results", {}).items():
                rows = load_task_rows(rank_dir, task_name)
                if rows:
                    task_rows.setdefault(task_name, []).extend(rows)
                    continue

                # Fallback for older outputs that only have per-rank summaries.
                if task_name not in task_summary_accum:
                    task_summary_accum[task_name] = {}
                for k, v in task_metrics.items():
                    if isinstance(v, (int, float)):
                        task_summary_accum[task_name].setdefault(k, []).append(float(v))

        task_avgs: dict[str, dict[str, float]] = {}
        for task_name, rows in task_rows.items():
            task_avgs[task_name] = mean_numeric(
                [{k: v for k, v in row.items() if k != "sequence_id"} for row in rows]
            )
            task_avgs[task_name]["num_sequences"] = len(rows)

        # Older outputs: average across worker summaries as a best-effort
        # fallback. New outputs use the exact per-sequence rows above.
        for task_name, metric_lists in task_summary_accum.items():
            if task_name in task_avgs:
                continue
            task_avgs[task_name] = {
                k: sum(vals) / max(len(vals), 1) for k, vals in metric_lists.items()
            }

        all_results[ds_name] = {
            "num_sequences": total_sequences,
            "num_workers": len(rank_dirs),
            "tasks": task_avgs,
        }

    return all_results


def print_markdown_table(all_results: dict[str, dict]) -> None:
    """Print a markdown table with key metrics across datasets."""
    # Determine which metrics to show (union across all datasets)
    metric_keys = set()
    for ds_results in all_results.values():
        for task_metrics in ds_results["tasks"].values():
            metric_keys.update(k for k in task_metrics.keys() if k not in METRIC_EXCLUDE)

    # Prioritize common metrics
    priority_order = [
        "AbsRel", "RMSE", "Delta1",           # depth
        "ATE", "RPE_trans", "RPE_rot",        # pose
        "Acc", "Comp", "Overall", "CompletionRatio005",  # reconstruction
    ]
    ordered_keys = [k for k in priority_order if k in metric_keys]
    ordered_keys += sorted(metric_keys - set(ordered_keys))

    # Table header
    header = ["Dataset", "#Seq"] + ordered_keys
    col_widths = [max(len(h), 12) for h in header]
    col_widths[0] = max(col_widths[0], 18)

    def fmt_row(cols):
        return " | ".join(str(c).ljust(w) for c, w in zip(cols, col_widths))

    print("\n" + "=" * (sum(col_widths) + 3 * (len(col_widths) - 1)))
    print("FROZEN VGGT BASELINE RESULTS")
    print("=" * (sum(col_widths) + 3 * (len(col_widths) - 1)))
    print(fmt_row(header))
    print(" | ".join("-" * w for w in col_widths))

    for ds_name, ds_results in sorted(all_results.items()):
        row = [ds_name, str(ds_results["num_sequences"])]
        for key in ordered_keys:
            # Find the value from whichever task has it
            val = None
            for task_metrics in ds_results["tasks"].values():
                if key in task_metrics:
                    val = task_metrics[key]
                    break
            if val is not None:
                row.append(f"{val:.4f}")
            else:
                row.append("—")
        print(fmt_row(row))

    print(" | ".join("-" * w for w in col_widths))
    print()


def main() -> None:
    p = argparse.ArgumentParser(description="Aggregate frozen baseline results")
    p.add_argument("root", type=str, help="Root output directory")
    p.add_argument("--no-write", action="store_true",
                   help="Only print table, do not write merged files")
    p.add_argument("--csv", type=str, default=None,
                   help="Write CSV to this path (default: <root>/summary.csv)")
    args = p.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"ERROR: {root} is not a directory")
        sys.exit(1)

    all_results = collect_all_metrics(root)

    if not all_results:
        print("No completed rank directories found.")
        sys.exit(1)

    # Print table
    print_markdown_table(all_results)

    if args.no_write:
        return

    # Write JSON summary
    summary_path = root / "summary.json"
    summary_path.write_text(json.dumps(all_results, indent=2))
    print(f"  JSON summary → {summary_path}")

    # Write CSV
    csv_path = Path(args.csv) if args.csv else root / "summary.csv"
    _write_csv(csv_path, all_results)
    print(f"  CSV summary  → {csv_path}")


def _write_csv(csv_path: Path, all_results: dict) -> None:
    """Write a simple CSV with one row per dataset."""
    import csv

    metric_keys = set()
    for ds_results in all_results.values():
        for task_metrics in ds_results["tasks"].values():
            metric_keys.update(k for k in task_metrics.keys() if k not in METRIC_EXCLUDE)

    priority_order = [
        "AbsRel", "RMSE", "Delta1", "ATE", "RPE_trans", "RPE_rot",
        "Acc", "Comp", "Overall", "CompletionRatio005",
    ]
    ordered_keys = [k for k in priority_order if k in metric_keys]
    ordered_keys += sorted(metric_keys - set(ordered_keys))

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "num_sequences"] + ordered_keys)
        for ds_name, ds_results in sorted(all_results.items()):
            row = [ds_name, ds_results["num_sequences"]]
            for key in ordered_keys:
                val = None
                for task_metrics in ds_results["tasks"].values():
                    if key in task_metrics:
                        val = task_metrics[key]
                        break
                row.append(f"{val:.4f}" if val is not None else "")
            writer.writerow(row)


if __name__ == "__main__":
    main()
