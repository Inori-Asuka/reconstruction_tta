#!/usr/bin/env python3
"""Aggregate TTA probe eval summaries and compare against baseline rows."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Aggregate TTA probe outputs")
    p.add_argument("root", nargs="?", default="outputs/track_late_select_probe")
    p.add_argument("--baseline-root", default="outputs/frozen_baseline")
    p.add_argument("--csv", default=None)
    return p.parse_args()


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def _parse_run_name(run_name: str) -> dict[str, str]:
    """Best-effort metadata recovery while a run is still writing files."""
    parts = run_name.split("__")
    if len(parts) < 5 or parts[0] != "probe":
        return {}
    sequence_id = "__".join(parts[2:-2]).replace("__", "/")
    return {
        "group_id": parts[1],
        "sequence_id": sequence_id,
        "adapter_id": parts[-2],
        "loss_id": parts[-1],
    }


def _sanitize_name(name: str) -> str:
    return name.replace("\\", "__").replace("/", "__").replace(" ", "_")


def _selection_path(run_root: Path, seq: str) -> Path | None:
    candidates = [run_root / _sanitize_name(seq) / "selection.json"] if seq else []
    if "/" not in seq and seq:
        candidates.extend(run_root.glob(f"*__{_sanitize_name(seq)}/selection.json"))
    for path in candidates:
        if path.is_file():
            return path
    matches = list(run_root.glob("*/selection.json"))
    if len(matches) == 1:
        return matches[0]
    return None


def _iter_baseline_rows(baseline_root: Path):
    for path in baseline_root.glob("*/rank_*_of_*/*/metrics_per_sequence.jsonl"):
        dataset = path.parts[-4]
        task = path.parts[-2]
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            seq = str(row["sequence_id"])
            if dataset == "co3dv2" and seq.startswith("cake/"):
                seq = seq.split("/", 1)[1]
            yield dataset, task, seq, row


def load_baseline_map(baseline_root: Path) -> dict[tuple[str, str, str], dict]:
    out: dict[tuple[str, str, str], dict] = {}
    for dataset, task, seq, row in _iter_baseline_rows(baseline_root):
        out.setdefault((dataset, task, seq), row)
    return out


def _metric_delta(task: str, baseline: dict | None, final: dict) -> tuple[str | None, float | None, float | None, float | None]:
    if task == "depth":
        key = "AbsRel"
        lower_is_better = True
    elif task == "pose":
        key = "ATE"
        lower_is_better = True
    else:
        return None, None, None, None
    if baseline is None or key not in baseline or key not in final:
        return key, None, None, None
    b = float(baseline[key])
    f = float(final[key])
    delta = b - f if lower_is_better else f - b
    rel = delta / abs(b) if b else None
    return key, b, f, rel


def collect(root: Path, baseline_root: Path) -> list[dict]:
    baseline = load_baseline_map(baseline_root)
    rows = []
    for eval_summary in sorted(root.glob("eval/*/*/*/*/summary.json")):
        task = eval_summary.parts[-5]
        dataset = eval_summary.parts[-4]
        adapter = eval_summary.parts[-3]
        run_name = eval_summary.parts[-2]
        final = _load_json(eval_summary)
        task_path = root / "adapt" / dataset / adapter / run_name / "probe_task.json"
        meta = _parse_run_name(run_name)
        if task_path.is_file():
            meta.update(_load_json(task_path))
        seq = str(meta.get("sequence_id") or "")
        run_root = root / "adapt" / dataset / adapter / run_name
        selection_path = _selection_path(run_root, seq)
        selection = _load_json(selection_path) if selection_path is not None else {}
        b_key = (dataset, task, seq)
        metric, b_val, f_val, rel = _metric_delta(task, baseline.get(b_key), final)
        row = {
            "group_id": meta.get("group_id"),
            "dataset": dataset,
            "sequence_id": seq,
            "adapter": adapter,
            "adapter_id": meta.get("adapter_id") or meta.get("adapter") or adapter,
            "loss_id": meta.get("loss_id"),
            "lr": meta.get("lr"),
            "n_steps": meta.get("n_steps"),
            "task": task,
            "metric": metric,
            "baseline": b_val,
            "final": f_val,
            "improvement_rel": rel,
            "num_frames": final.get("num_frames"),
            "loss_focus": meta.get("metric_focus"),
            "metadata_complete": task_path.is_file(),
        }
        if selection:
            row["selection_metric"] = selection.get("metric")
            row["selection_min_step"] = selection.get("min_step")
            row["selection_best_step"] = selection.get("best_step")
            row["selection_best_score"] = selection.get("best_score")
            row["selection_window_start"] = selection.get("selection_window_start")
        for key in ("AbsRel", "RMSE", "Delta1", "ATE", "RPE_trans", "RPE_rot", "align_scale"):
            if key in final:
                row[key] = final[key]
        rows.append(row)
    return rows


def print_summary(rows: list[dict]) -> None:
    if not rows:
        print("No eval summaries found.")
        return
    print(f"TTA probe rows: {len(rows)}")
    grouped: dict[tuple[str, str, str, str], list[dict]] = {}
    for row in rows:
        grouped.setdefault(
            (
                str(row.get("group_id") or "unknown"),
                str(row.get("adapter_id") or row.get("adapter") or "unknown"),
                str(row.get("loss_id") or "unknown"),
                str(row.get("task") or "unknown"),
            ),
            [],
        ).append(row)
    print("\nMean relative improvement by group/adapter/loss/task:")
    for key, vals in sorted(grouped.items()):
        rels = [v["improvement_rel"] for v in vals if isinstance(v.get("improvement_rel"), (int, float))]
        if not rels:
            continue
        mean_rel = sum(rels) / len(rels)
        print(f"  {key[0]:24s} {key[1]:4s} {key[2]:12s} {key[3]:5s} n={len(rels):2d} mean_rel={mean_rel:+.3%}")

    print("\nBest final result per group/task:")
    best: dict[tuple[str, str], dict] = {}
    for row in rows:
        if row.get("final") is None:
            continue
        key = (str(row.get("group_id") or "unknown"), str(row.get("task") or "unknown"))
        if key not in best or float(row["final"]) < float(best[key]["final"]):
            best[key] = row
    for key, row in sorted(best.items()):
        rel = row.get("improvement_rel")
        rel_s = "n/a" if rel is None else f"{rel:+.2%}"
        print(
            f"  {key[0]:24s} {key[1]:5s} {str(row.get('adapter') or 'unknown'):4s} "
            f"{str(row.get('adapter_id') or row.get('adapter') or 'unknown'):12s} "
            f"{str(row.get('loss_id') or 'unknown'):12s} {str(row.get('sequence_id') or ''):18s} "
            f"baseline={row.get('baseline')} final={row.get('final')} rel={rel_s}"
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = sorted(set().union(*(row.keys() for row in rows)) if rows else [])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    root = Path(args.root)
    rows = collect(root, Path(args.baseline_root))
    print_summary(rows)
    out_json = root / "probe_summary.json"
    out_json.write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    out_csv = Path(args.csv) if args.csv else root / "probe_summary.csv"
    write_csv(out_csv, rows)
    print(f"\nJSON: {out_json}")
    print(f"CSV:  {out_csv}")


if __name__ == "__main__":
    main()
