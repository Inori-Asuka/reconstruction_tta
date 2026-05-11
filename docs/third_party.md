# Third-Party Code

VGGT is stored under `third_party/vggt` and is treated as read-only upstream
source from the official repository: https://github.com/facebookresearch/vggt.
Project-specific LoRA/VPT logic is implemented in `recon_tta.models.peft` so
that differences from the official implementation remain easy to inspect.

Future external models should be used as preprocessing/cache generators rather
than being called inside every TTA optimization step.

Current dataset loaders reuse official data conventions without vendoring extra
code: ETH3D/DTU/NRGBD follow the VGGT/extreme-view-3dfm-gen-eval loaders,
CO3Dv2 follows the VGGT/DUSt3R annotation conversion, and Spring follows CUT3R's
official preprocessing assumptions.

Suggested official upstreams for later cache-backed objectives:

- CoTracker: https://github.com/facebookresearch/co-tracker
- LightGlue: https://github.com/cvg/LightGlue
