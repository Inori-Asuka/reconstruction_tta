#!/usr/bin/env python
"""Evaluate saved VGGT TTA adapter states."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recon_tta.evaluation.saved_state import run_saved_state_evaluation


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate saved TTA states")
    parser.add_argument("--adapt-run-root", required=True)
    parser.add_argument("--config", default="configs/evaluation/saved_state.yaml")
    parser.add_argument("--task", nargs="*", default=None)
    parser.add_argument("--save-pred", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    payload = yaml.safe_load(Path(args.config).read_text()) if args.config else {}
    tasks = args.task or payload.get("tasks", ["depth", "pose", "reconstruction"])
    run_saved_state_evaluation(
        args.adapt_run_root,
        tasks=tasks,
        save_pred=bool(args.save_pred or payload.get("save_pred", False)),
        overwrite=bool(args.overwrite or payload.get("overwrite", False)),
    )


if __name__ == "__main__":
    main()

