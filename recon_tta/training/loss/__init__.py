"""Self-supervised TTA objectives with extensible registry.

To add a new loss:
  1. Implement a function with signature compatible with the registry entry.
  2. Register it in ``LOSS_REGISTRY`` with its name, default params, and metadata.
  3. Add the corresponding config field in ``ObjectiveConfig``.
The training loop discovers and dispatches losses through the registry.
"""

from __future__ import annotations

from typing import Any

from .ba_distill import compute_ba_distill_loss
from .consensus_consistency import compute_consensus_consistency_loss
from .conf_self_training import compute_conf_self_training_loss
from .depth_consistency import compute_depth_consistency_loss
from .feature_metric import compute_feature_metric_loss
from .flow_supervision import compute_flow_supervision_loss
from .full_partial import compute_full_partial_loss, relative_pose_loss, scale_invariant_depth_loss
from .match_reprojection import compute_match_reprojection_loss
from .ordinal_depth import compute_ordinal_depth_loss
from .photometric import SSIM, compute_photometric_loss
from .pointmap_consistency import compute_pointmap_consistency_loss
from .pose_cycle import compute_pose_cycle_loss
from .regularization import compute_adapter_delta_l2
from .sparse_geometric import compute_sparse_geometric_loss
from .subset_consistency import compute_subset_consistency_loss
from .temporal_smoothness import compute_temporal_smoothness_loss
from .teacher_feature_metric import compute_teacher_feature_metric_loss
from .track_reprojection import compute_track_reprojection_loss

# ---------------------------------------------------------------------------
# Loss registry
# ---------------------------------------------------------------------------
# Each entry maps a canonical loss name (str) to a dict with:
#   fn                  – callable that computes the loss
#   default_params      – dict of default keyword arguments for the loss function
#   needs_teacher       – bool, requires frozen-teacher on full window, student on partial
#   needs_teacher_full  – bool, requires frozen-teacher on full window, student on same full window
#   needs_wrapper       – bool, the loss fn requires the wrapper object (not just tensors)
#   needs_features      – bool, the loss needs VGGT aggregator features in the prediction
#   is_param_loss       – bool, the loss operates on parameters, not tensor outputs
# ---------------------------------------------------------------------------

LOSS_REGISTRY: dict[str, dict[str, Any]] = {
    "photometric": {
        "fn": compute_photometric_loss,
        "default_params": {
            "edge_offsets": (1,),
            "lambda_photo": 1.0,
            "lambda_smooth": 1.0e-3,
            "use_confidence_weight": False,
            "use_auto_mask": False,
            "bidirectional": False,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "full_partial": {
        "fn": compute_full_partial_loss,
        "default_params": {"lambda_pose": 0.1, "partial_ratio": 0.5},
        "needs_teacher": True,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "regularization": {
        "fn": compute_adapter_delta_l2,
        "default_params": {},
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": True,
    },
    "track_reprojection": {
        "fn": compute_track_reprojection_loss,
        "default_params": {
            "edge_offsets": (1,),
            "bidirectional": False,
            "huber_delta": 1.0,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "match_reprojection": {
        "fn": compute_match_reprojection_loss,
        "default_params": {
            "huber_delta": 1.0,
            "min_depth": 1.0e-4,
            "max_reproj_px": 50.0,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "subset_consistency": {
        "fn": compute_subset_consistency_loss,
        "default_params": {
            "overlap_ratio": 0.5,
            "subset_ratio": 0.7,
            "lambda_pose": 0.1,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": True,
        "needs_features": False,
        "is_param_loss": False,
    },
    "pointmap_consistency": {
        "fn": compute_pointmap_consistency_loss,
        "default_params": {
            "edge_offsets": (1,),
            "bidirectional": False,
            "sample_stride": 4,
            "huber_delta": 0.1,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "feature_metric": {
        "fn": compute_feature_metric_loss,
        "default_params": {
            "edge_offsets": (1,),
            "bidirectional": False,
            "huber_delta": 0.5,
            "feature_lambda": 1.0,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": True,
        "is_param_loss": False,
    },
    "teacher_feature_metric": {
        "fn": compute_teacher_feature_metric_loss,
        "default_params": {
            "edge_offsets": (1,),
            "bidirectional": False,
            "huber_delta": 0.25,
            "normalize_features": True,
            "use_confidence_weight": True,
            "confidence_power": 1.0,
            "residual_quantile": 0.8,
            "min_depth": 1.0e-4,
            "feature_key": "features_s2chw",
        },
        "needs_teacher": False,
        "needs_teacher_full": True,
        "needs_wrapper": False,
        "needs_features": True,
        "is_param_loss": False,
    },
    "ba_distill": {
        "fn": compute_ba_distill_loss,
        "default_params": {
            "edge_offsets": (1, 2),
            "bidirectional": False,
            "lambda_reproj": 1.0,
            "lambda_pose": 0.05,
            "lambda_point": 0.1,
            "lambda_scale": 0.01,
            "huber_delta": 3.0,
            "residual_trim_quantile": 0.7,
            "min_factors": 100,
            "min_depth": 1.0e-4,
            "max_reproj_px": 5.0,
            "use_tracks": True,
            "use_matches": True,
            "use_static_mask": True,
            "use_frozen_residual_filter": True,
            "max_frozen_reproj_px": 5.0,
            "detach_target": True,
            "sim3_align": True,
        },
        "needs_teacher": False,
        "needs_teacher_full": True,
        "needs_wrapper": False,
        "needs_features": False,
        "needs_sequence_inputs": True,
        "is_param_loss": False,
    },
    # -----------------------------------------------------------------------
    # New objectives
    # -----------------------------------------------------------------------
    "pose_cycle": {
        "fn": compute_pose_cycle_loss,
        "default_params": {
            "max_triplets": 20,
            "lambda_trans": 1.0,
            "sample_stride": 1,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "depth_consistency": {
        "fn": compute_depth_consistency_loss,
        "default_params": {
            "edge_offsets": (1,),
            "bidirectional": False,
            "min_depth": 1.0e-4,
            "sample_stride": 2,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "ordinal_depth": {
        "fn": compute_ordinal_depth_loss,
        "default_params": {
            "margin": 0.05,
            "num_pairs_per_frame": 500,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": True,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "temporal_smoothness": {
        "fn": compute_temporal_smoothness_loss,
        "default_params": {
            "lambda_temporal": 1.0e-2,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "flow_supervision": {
        "fn": compute_flow_supervision_loss,
        "default_params": {
            "edge_offsets": (1,),
            "bidirectional": False,
            "sample_stride": 4,
            "huber_delta": 1.0,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "conf_self_training": {
        "fn": compute_conf_self_training_loss,
        "default_params": {
            "lambda_pose": 0.1,
            "conf_power": 2.0,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": True,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
    "consensus_consistency": {
        "fn": compute_consensus_consistency_loss,
        "default_params": {
            "overlap_ratio": 0.5,
            "subset_ratio": 0.7,
            "lambda_pose": 0.05,
            "confidence_power": 1.0,
            "agreement_quantile": 0.7,
            "min_depth": 1.0e-4,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": True,
        "needs_features": False,
        "is_param_loss": False,
    },
    "sparse_geometric": {
        "fn": compute_sparse_geometric_loss,
        "default_params": {
            "num_points": 512,
            "edge_offsets": (1, 2),
            "huber_delta": 1.0,
            "min_depth": 1.0e-4,
            "lambda_3d": 0.1,
            "max_reproj_px": 30.0,
        },
        "needs_teacher": False,
        "needs_teacher_full": False,
        "needs_wrapper": False,
        "needs_features": False,
        "is_param_loss": False,
    },
}

SUPPORTED_OBJECTIVES = frozenset(LOSS_REGISTRY)


def resolve_loss_params(name: str, user_params: dict[str, Any]) -> dict[str, Any]:
    """Merge user-provided loss params with registry defaults."""
    entry = LOSS_REGISTRY[name]
    merged = dict(entry["default_params"])
    merged.update({k: v for k, v in user_params.items() if v is not None})
    return merged


__all__ = [
    "LOSS_REGISTRY",
    "SSIM",
    "SUPPORTED_OBJECTIVES",
    "compute_adapter_delta_l2",
    "compute_ba_distill_loss",
    "compute_consensus_consistency_loss",
    "compute_conf_self_training_loss",
    "compute_depth_consistency_loss",
    "compute_feature_metric_loss",
    "compute_flow_supervision_loss",
    "compute_full_partial_loss",
    "compute_match_reprojection_loss",
    "compute_ordinal_depth_loss",
    "compute_photometric_loss",
    "compute_pointmap_consistency_loss",
    "compute_pose_cycle_loss",
    "compute_subset_consistency_loss",
    "compute_temporal_smoothness_loss",
    "compute_track_reprojection_loss",
    "relative_pose_loss",
    "resolve_loss_params",
    "scale_invariant_depth_loss",
]
