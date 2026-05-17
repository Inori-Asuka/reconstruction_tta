# Self-Supervised TTA Objectives

All objectives are implemented in `recon_tta.training.loss` and discoverable
through the `LOSS_REGISTRY`.  To add a new objective, implement the loss
function, register it, and add the corresponding config block — the training
loop requires no modification.

See also: `vggt_tta_self_supervised_losses.md` (in the reference repo) for
detailed motivation and theoretical background.

---

## Implemented Objectives

### 0. Pseudo-BA Distillation (`ba_distill`)

Uses frozen VGGT geometry as a stop-gradient pseudo target, filters sparse
match/track factors by static masks and frozen-geometry reprojection residual,
then optimizes the adapted model with robust sparse reprojection plus conservative
pose/depth/scale priors.  This is the current next-stage geometry anchor; it
does not depend on an external BA solver.

---

### 1. Photometric Reprojection (`photometric`)

**Reference:** Monodepth2 (Godard et al., ICCV 2019)

Self-supervised multi-frame reprojection loss using SSIM + L1 photometric
error, with optional auto-masking and edge-aware smoothness.

```
L = 0.85 * SSIM(I_ref, Î_ref) + 0.15 * |I_ref - Î_ref|₁ + λ_smooth * L_smooth
```

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `edge_offsets` | `[1]` | Frame-gap sizes for (src, ref) pairs |
| `lambda_photo` | `1.0` | Photometric term weight |
| `lambda_smooth` | `1e-3` | Smoothness term weight |
| `use_confidence_weight` | `false` | Weight by VGGT depth confidence |
| `use_auto_mask` | `false` | Monodepth2 auto-masking |
| `bidirectional` | `false` | Evaluate both forward and backward |

**Pros:** Fully self-supervised, no external data.
**Cons:** Fragile photometric assumptions (brightness constancy, static scenes).

---

### 2. Full-Partial Consistency (`full_partial`)

**Reference:** "Free Geometry" (Chng et al., 2024)

Teacher-student: frozen VGGT sees the full window, adapted VGGT sees a random
subset.  Enforces consistency on overlapping frames via scale-invariant depth
and relative pose losses.

```
L = L_depth(D_student, D_teacher) + λ_pose * L_pose(T_student, T_teacher)
```

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `lambda_pose` | `0.1` | Pose consistency weight |
| `partial_ratio` | `0.5` | Fraction of frames in student subset |

**Pros:** No external model needed, fits VGGT multi-view structure.
**Cons:** May reinforce VGGT's own biases.

---

### 3. Regularization (`regularization`)

L2 penalty on PEFT parameter drift from initial values.

```
L = mean_θ ((θ_current - θ_initial)²)
```

**Config keys:** none (weight controlled via `objectives.weights.regularization`).

---

### 4. Track-based Reprojection (`track_reprojection`)

**Reference:** vggt_tta_self_supervised_losses.md §3

Uses pre-computed point tracks (CoTracker, TAPIR, VGGT track head) to
supervise depth and pose via geometric reprojection.

```
L = Σ w_ijk * Huber( π(K_j·T_j⁻¹·T_i·D_i(p_i^k)·K_i⁻¹·p̃_i^k) − p_j^k )
```

Requires `tracks_uv`, `track_visibility` (and optionally `track_confidence`)
to be present in the `SequenceSample`.

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `edge_offsets` | `[1]` | Frame-gap sizes |
| `bidirectional` | `false` | Bidirectional reprojection |
| `huber_delta` | `1.0` | Huber loss delta (pixels) |
| `min_depth` | `1e-4` | Min depth for valid backprojection |

**Pros:** Strong geometric supervision, constraints depth + pose jointly.
**Cons:** Requires external tracker, needs static-scene filtering.

Round9 adds an important practical variant for this repo: use the VGGT
checkpoint's own `track_head` to precompute tracks once per sequence, then
apply frozen-geometry filtering and residual trimming before the TTA loop.
This is much stronger than plain pairwise match reprojection, but it can be
unstable on highly dynamic scenes without a good static mask.

---

### 5. Matcher-based Reprojection (`match_reprojection`)

**Reference:** vggt_tta_self_supervised_losses.md §4

Sparse correspondence reprojection using pre-computed feature matches
(LoFTR, RoMa, SuperPoint+SuperGlue).

```
L = Σ w_m * Huber( π(K_j·T_j⁻¹·T_i·D_i(p_i^m)·K_i⁻¹·p̃_i^m) − p_j^m )
```

Requires `matches` (list of per-pair dicts) in the `SequenceSample`.

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `huber_delta` | `1.0` | Huber loss delta (pixels) |
| `min_depth` | `1e-4` | Min depth for valid backprojection |
| `max_reproj_px` | `50.0` | Per-match reprojection error clamp |

**Pros:** Simpler than track-based, fast to implement.
**Cons:** Pairwise (no temporal linking), matcher errors propagate.

---

### 6. Subset Consistency (`subset_consistency`)

**Reference:** Test3R-style (vggt_tta_self_supervised_losses.md §6)

Two overlapping subsets run independently through VGGT; overlap frames must
agree in depth and pose.  Gradients flow through subset A only.

```
L = Σ_{v∈A∩B} ||D_v^A − D_v^B|| + λ_pose * d(T_v^A, T_v^B)
```

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `overlap_ratio` | `0.5` | Fraction of subset A also in subset B |
| `subset_ratio` | `0.7` | Fraction of total frames per subset |
| `lambda_pose` | `0.1` | Pose consistency weight |

**Pros:** No external models needed, good for meta-learning.
**Cons:** Both subsets could be consistently wrong.

---

### 7. Pointmap Cross-view Consistency (`pointmap_consistency`)

**Reference:** vggt_tta_self_supervised_losses.md §8

VGGT's predicted world-coordinate pointmaps should agree when transformed
between frames.

```
L = Σ || T_j⁻¹·T_i·X_i(p) − X_j(p̂_j) ||
```

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `edge_offsets` | `[1]` | Frame-gap sizes |
| `bidirectional` | `false` | Bidirectional evaluation |
| `sample_stride` | `4` | Pixel stride for subsampling |
| `huber_delta` | `0.1` | Huber loss delta (meters) |
| `min_depth` | `1e-4` | Min depth threshold |

**Pros:** Uses VGGT's own output, fast.
**Cons:** Can be self-consistent but wrong (depth + pose co-drift).

---

### 8. Consensus Consistency (`consensus_consistency`)

**Reference:** Test3R (Yuan et al., 2025), Free Geometry (Dai & Yang, 2026)

Runs frozen VGGT on two overlapping frame contexts.  For shared frames, it keeps
only depth pixels that agree across contexts and are confident, then trains the
adapted VGGT prediction to match this consensus.  This gives a stronger anchor
than pure adapted-vs-adapted subset consistency and is useful when no external
tracks, matches, or flow are available.

```
L = Σ stable(p) · |log D_student(p) - consensus(log D_frozen^A, log D_frozen^B)|
    + λ_pose * L_pose
```

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `overlap_ratio` | `0.5` | Fraction of each context shared by both contexts |
| `subset_ratio` | `0.7` | Fraction of the current window per context |
| `lambda_pose` | `0.05` | Relative-pose anchor weight |
| `confidence_power` | `1.0` | Exponent for VGGT depth confidence |
| `agreement_quantile` | `0.7` | Keep the most stable pixels by context agreement |
| `min_depth` | `1e-4` | Minimum valid depth |

**Pros:** No external model, lower drift than plain self-training.
**Cons:** Extra forward passes per TTA step.

---

### 9. Frozen-Teacher Feature Reprojection (`teacher_feature_metric`)

Uses frozen VGGT features as a fixed correspondence field, then optimizes the
adapted model's depth/pose/intrinsics so that source-view features reproject
onto reference-view features.  This avoids the loophole in plain
`feature_metric`, where the adapter can partially move the feature space itself.

```
L = Σ stable(p) · Huber(
    F_teacher_ref(p) - F_teacher_src(π(K_src T_src^-1 T_ref D_student(p) K_ref^-1 p))
)
```

`feature_key` selects the frozen feature source:

| Value | Meaning |
|---|---|
| `features_s2chw` | final VGGT aggregator patch features |
| `dino_features_schw` | frozen DINO patch-embed features |

**Config keys:**
| Key | Default | Description |
|---|---|---|
| `feature_key` | `features_s2chw` | Teacher feature tensor to use |
| `edge_offsets` | `[1]` | Frame-gap sizes |
| `bidirectional` | `false` | Evaluate both directions |
| `huber_delta` | `0.25` | Huber delta in feature-distance space |
| `normalize_features` | `true` | L2-normalize channels before comparison |
| `use_confidence_weight` | `true` | Weight by frozen VGGT depth confidence |
| `confidence_power` | `1.0` | Confidence exponent |
| `residual_quantile` | `0.8` | Keep lowest-residual valid pixels |
| `min_depth` | `1e-4` | Minimum valid depth |

Round6 adds an especially important variant: freeze DINO, inject LoRA only into
VGGT aggregator `frame_blocks/global_blocks` layers `[4, 11, 17, 23]`, and use
`feature_key: dino_features_schw` for the reprojection signal.

---

## Recommended First-Stage Ablation

Per the reference doc recommendation, test each loss individually before
combining:

| Priority | Loss | External Model Needed? |
|---|---|---|
| 1 | `consensus_consistency` | No |
| 2 | `full_partial` | No |
| 3 | `subset_consistency` | No |
| 4 | `pointmap_consistency` | No |
| 5 | `track_reprojection` | Yes (tracker) |
| 6 | `match_reprojection` | Yes (matcher) |
| 7 | `photometric` | No |

For a quick baseline that requires no external models, start with
`consensus_consistency`, then compare against `full_partial` and
`subset_consistency`.

---

## Adding a New Objective

1. Create `recon_tta/training/loss/my_loss.py` with a function:
   ```python
   def compute_my_loss(rgb, prediction, *, param1=default1, ...) -> dict:
       return {"loss": loss_tensor, "extra_metric": value}
   ```

2. Register in `LOSS_REGISTRY` (in `__init__.py`):
   ```python
   "my_loss": {
       "fn": compute_my_loss,
       "default_params": {"param1": default1},
       "needs_teacher": False,
       "needs_wrapper": False,
       "is_param_loss": False,
   }
   ```

3. Add config field in `ObjectiveConfig`:
   ```python
   my_loss: dict[str, Any] = field(default_factory=dict)
   ```

4. Create a config YAML and run.
