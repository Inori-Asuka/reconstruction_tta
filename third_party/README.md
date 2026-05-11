# Third-Party Code

This directory stores official upstream code used by the experiments.

- `vggt/`: official VGGT code from `facebookresearch/vggt`
  (https://github.com/facebookresearch/vggt), copied as read-only upstream
  source.

Do not edit third-party source files for project-specific behavior.  Put local
adapters, PEFT injection, and preprocessing code under `recon_tta/`.

Future dependencies should follow the same layout, for example:

- `co-tracker/` for tracker-cache generation.
- `LightGlue/` for matcher-cache generation.

Recommended upstreams for future extensions:

- CoTracker: https://github.com/facebookresearch/co-tracker
- LightGlue: https://github.com/cvg/LightGlue
