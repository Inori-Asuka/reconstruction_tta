"""Small package entrypoint: python -m recon_tta <tta|eval>."""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in {"-h", "--help"}:
        print("usage: python -m recon_tta <tta|eval> [options]")
        return
    command, rest = argv[0], argv[1:]
    if command == "tta":
        from tools.run_tta import main as run_tta_main

        run_tta_main(rest)
    elif command == "eval":
        from tools.run_evaluation import main as run_eval_main

        run_eval_main(rest)
    else:
        raise SystemExit(f"unknown command: {command}")

