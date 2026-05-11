#!/usr/bin/env python
"""Pre-extract large benchmark archives used by the TTA loaders."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from zipfile import BadZipFile, ZipFile


DEFAULT_ROOTS = {
    "co3dv2": Path("/wly/data/Co3Dv2"),
    "kitti": Path("/wly/data/kitti"),
    "spring": Path("/wly/data/Spring"),
}
SPRING_MINIMAL = ("train_cam_data.zip", "train_frame_left.zip", "train_disp1_left.zip")
SPRING_FULL_TRAIN = SPRING_MINIMAL + (
    "train_frame_right.zip",
    "train_disp1_right.zip",
    "train_disp2_FW_left.zip",
    "train_disp2_BW_left.zip",
    "train_disp2_FW_right.zip",
    "train_disp2_BW_right.zip",
    "train_maps.zip",
)


def _marker(zip_path: Path) -> Path:
    return zip_path.with_name(f".extracted_{zip_path.name}.ok")


def _first_file(zip_path: Path) -> str | None:
    try:
        with ZipFile(zip_path) as handle:
            return next((name for name in handle.namelist() if name and not name.endswith("/")), None)
    except BadZipFile:
        return None


def _already_extracted(zip_path: Path, out_dir: Path) -> bool:
    if _marker(zip_path).exists():
        return True
    first = _first_file(zip_path)
    return first is not None and (out_dir / first).exists()


def _unzip(zip_path: Path, out_dir: Path, *, dry_run: bool) -> bool:
    if not zip_path.exists():
        print(f"[missing] {zip_path}", flush=True)
        return False
    first = _first_file(zip_path)
    if first is None:
        print(f"[bad-zip] {zip_path}", flush=True)
        return False
    if _already_extracted(zip_path, out_dir):
        print(f"[skip] {zip_path.name}", flush=True)
        return False
    print(f"[extract] {zip_path} -> {out_dir}", flush=True)
    if dry_run:
        return True
    out_dir.mkdir(parents=True, exist_ok=True)
    result = subprocess.run(["unzip", "-q", "-n", str(zip_path), "-d", str(out_dir)], check=False)
    if result.returncode != 0:
        print(f"[failed] {zip_path} returncode={result.returncode}", flush=True)
        return False
    _marker(zip_path).write_text("ok\n")
    return True


def prepare_kitti(root: Path, *, dry_run: bool) -> int:
    count = 0
    for zip_path in sorted(root.glob("*.zip")):
        count += int(_unzip(zip_path, root, dry_run=dry_run))
    return count


def prepare_spring(root: Path, *, mode: str, dry_run: bool) -> int:
    names = SPRING_MINIMAL if mode == "minimal" else SPRING_FULL_TRAIN
    count = 0
    for name in names:
        count += int(_unzip(root / name, root, dry_run=dry_run))
    return count


def _co3d_categories(zip_path: Path) -> list[str]:
    try:
        with ZipFile(zip_path) as handle:
            cats = sorted({name.split("/", 1)[0] for name in handle.namelist() if "/" in name})
    except BadZipFile:
        return []
    return cats


def prepare_co3dv2(root: Path, categories: tuple[str, ...], *, dry_run: bool) -> int:
    wanted = {item.lower() for item in categories}
    count = 0
    for zip_path in sorted(root.glob("*.zip")):
        cats = _co3d_categories(zip_path)
        matched = [cat for cat in cats if not wanted or cat.lower() in wanted]
        if not matched:
            continue
        if all((root / cat / "frame_annotations.jgz").exists() for cat in matched):
            print(f"[skip] {zip_path.name} ({', '.join(matched)})")
            continue
        count += int(_unzip(zip_path, root, dry_run=dry_run))
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Pre-extract dataset archives for reconstruction TTA")
    parser.add_argument("--datasets", nargs="+", default=["kitti", "spring"], choices=["kitti", "spring", "co3dv2", "all"])
    parser.add_argument("--co3d-categories", nargs="*", default=["cake"], help="CO3Dv2 categories to extract; empty means all")
    parser.add_argument("--spring-mode", choices=["minimal", "full-train"], default="minimal")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--kitti-root", default=str(DEFAULT_ROOTS["kitti"]))
    parser.add_argument("--spring-root", default=str(DEFAULT_ROOTS["spring"]))
    parser.add_argument("--co3dv2-root", default=str(DEFAULT_ROOTS["co3dv2"]))
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    datasets = {"kitti", "spring", "co3dv2"} if "all" in args.datasets else set(args.datasets)
    total = 0
    if "kitti" in datasets:
        total += prepare_kitti(Path(args.kitti_root), dry_run=args.dry_run)
    if "spring" in datasets:
        total += prepare_spring(Path(args.spring_root), mode=args.spring_mode, dry_run=args.dry_run)
    if "co3dv2" in datasets:
        total += prepare_co3dv2(Path(args.co3dv2_root), tuple(args.co3d_categories), dry_run=args.dry_run)
    print(f"[done] archives scheduled/extracted: {total}")


if __name__ == "__main__":
    main()
