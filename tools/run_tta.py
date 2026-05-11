#!/usr/bin/env python
"""Run VGGT test-time adaptation from a YAML config."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recon_tta.config import load_config
from recon_tta.training import run_tta


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run VGGT sequence-level TTA")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-root", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = load_config(
        args.config,
        overrides={
            "checkpoint": args.checkpoint,
            "output_root": args.output_root,
            "run_name": args.run_name,
            "device": args.device,
            "overwrite": True if args.overwrite else None,
        },
    )
    run_tta(config)


if __name__ == "__main__":
    main()

