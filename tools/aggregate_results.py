#!/usr/bin/env python
"""Print summary.json rows under an experiment root."""

from __future__ import annotations

import argparse
from pathlib import Path

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recon_tta.evaluation.summarize import collect_summaries


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default="outputs")
    args = parser.parse_args(argv)
    for row in collect_summaries(args.root):
        print(row)


if __name__ == "__main__":
    main()

