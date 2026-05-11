# Reconstruction_TTA

`Reconstruction_TTA` is a compact research baseline for sequence-level VGGT
test-time adaptation.  The repository is intentionally organized around the
experimental workflow:

```text
datasets -> models -> training/objectives -> evaluation -> analysis
```

The first version supports VGGT with LoRA or VPT adapters, three objectives
(`photometric`, `full_partial`, `regularization`), unified sequence loading,
saved-adapter evaluation, and reproducible config-driven runs.
VPT can be restricted with `adapter.vpt_layers`; LoRA can use `adapter.lora_layers`
and, when needed, `adapter.lora_layers_pattern` to point at `blocks`,
`frame_blocks`, or `global_blocks`.

## Environment

All VGGT experiments are intended to run in:

```bash
conda env create -f envs/environment.vggt.yml
conda activate meta-tta-recon-vggt
pip install -e ".[dev]"
```

PyTorch wheels are pinned in the environment file rather than in
`pyproject.toml`, because CUDA builds are environment-specific.

Before any experiment, use the same environment:

```bash
conda activate meta-tta-recon-vggt
```

## Third-Party Code

`third_party/vggt` contains the official VGGT code from
`facebookresearch/vggt`.  The project code does not edit official VGGT files;
LoRA and VPT are injected by `recon_tta.models.peft`.

Future tracker, flow, matcher, or keypoint extractors should follow the same
rule: official code lives under `third_party/`, while dataset-side cache
generation and loading live in `recon_tta.datasets`.

## Quick Smoke Run

```bash
python tools/run_tta.py --config configs/experiments/smoke_7scenes.yaml
python tools/run_evaluation.py \
  --config configs/evaluation/saved_state.yaml \
  --adapt-run-root outputs/adapt/7scenes/vpt/smoke_7scenes
```

The smoke config assumes `/wly/ckpt/vggt/model.pt` and `/wly/data/7-scenes`.
Adjust the YAML paths for your machine if needed.

## Dataset Entrypoints

Built-in loaders now cover `/wly/data/ETH3D`, `/wly/data/DTU`,
`/wly/data/Co3Dv2`, `/wly/data/kitti`, `/wly/data/Neural-RGBD`, and
`/wly/data/Spring`; see `configs/datasets/*.yaml`.

For archive-heavy roots, run the local extraction helper once before long
experiments:

```bash
python tools/prepare_datasets.py --datasets kitti spring --spring-mode minimal
```
