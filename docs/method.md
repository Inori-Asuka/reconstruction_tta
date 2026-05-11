# Method

The baseline freezes VGGT and optimizes a small adapter per test sequence.
Each sequence starts from the original checkpoint, injects either VPT or LoRA,
and runs a short self-supervised inner loop.

Implemented objectives:

- Photometric reprojection with depth smoothness.
- Full-window teacher to partial-window student consistency.
- Adapter-delta regularization.
- Agreement-filtered multi-context consistency inspired by Test3R / Free Geometry.
- Pointmap, depth, pose, feature, track, match, flow, ordinal, temporal, and
  confidence-weighted self-training variants for ablation.
