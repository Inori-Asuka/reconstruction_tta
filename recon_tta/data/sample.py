"""Unified sequence sample protocol used by training and evaluation."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1.0e-8


def invert_se3(se3: np.ndarray) -> np.ndarray:
    """Invert one or more 4x4 camera transforms."""
    array = np.asarray(se3, dtype=np.float32)
    single = array.ndim == 2
    if single:
        array = array[None]
    rot = array[:, :3, :3]
    trans = array[:, :3, 3:]
    rot_t = np.transpose(rot, (0, 2, 1))
    inv = np.tile(np.eye(4, dtype=np.float32)[None], (array.shape[0], 1, 1))
    inv[:, :3, :3] = rot_t
    inv[:, :3, 3:] = -rot_t @ trans
    return inv[0] if single else inv


def depth_to_world_points(depth_hw: np.ndarray, intr_33: np.ndarray, c2w_44: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth_hw, dtype=np.float32)
    height, width = depth.shape
    ys, xs = np.indices((height, width), dtype=np.float32)
    fx, fy = intr_33[0, 0], intr_33[1, 1]
    cx, cy = intr_33[0, 2], intr_33[1, 2]
    x = (xs - cx) * depth / max(float(fx), EPS)
    y = (ys - cy) * depth / max(float(fy), EPS)
    cam = np.stack([x, y, depth], axis=-1)
    world = cam @ c2w_44[:3, :3].T + c2w_44[:3, 3]
    world[(~np.isfinite(depth)) | (depth <= EPS)] = 0.0
    return world.astype(np.float32)


def depth_sequence_to_world_points(
    depth_nhw: np.ndarray,
    intrinsics_n33: np.ndarray,
    c2w_n44: np.ndarray,
) -> np.ndarray:
    return np.stack(
        [depth_to_world_points(depth_nhw[i], intrinsics_n33[i], c2w_n44[i]) for i in range(depth_nhw.shape[0])],
        axis=0,
    ).astype(np.float32)


@dataclass
class SequenceSample:
    """Unified per-sequence data protocol consumed by training and evaluation.

    All array fields follow the ``[N, ...]`` convention where N = num_frames.
    Correspondences (tracks, matches) are optional and lazy-loaded for the
    track_reprojection and match_reprojection objectives.
    """

    sequence_id: str
    image_paths: list[str]
    rgb_nhwc: np.ndarray
    depth_gt_nhw: np.ndarray
    depth_valid_mask_nhw: np.ndarray
    intrinsics_n33: np.ndarray
    extrinsics_c2w_n44: np.ndarray
    extrinsics_w2c_n44: np.ndarray
    pointmap_world_nhw3: np.ndarray | None = None
    # --- Optional pre-computed correspondences ---
    tracks_uv: np.ndarray | None = None          # [T, N, 2] float32, NaN for invisible
    track_visibility: np.ndarray | None = None    # [T, N] bool
    track_confidence: np.ndarray | None = None    # [T, N] float32 in [0,1]
    matches: list[dict] | None = None             # per-pair match dicts (see match_reprojection.py)
    flow_nhw2: np.ndarray | None = None            # [N-1, H, W, 2] dense optical flow for consecutive frames
    static_mask_nhw: np.ndarray | None = None       # [N,H,W] bool, True = usable static pixel

    def __post_init__(self) -> None:
        self.image_paths = [str(path) for path in self.image_paths]
        self.rgb_nhwc = np.asarray(self.rgb_nhwc)
        self.depth_gt_nhw = np.asarray(self.depth_gt_nhw, dtype=np.float32)
        self.depth_valid_mask_nhw = np.asarray(self.depth_valid_mask_nhw, dtype=bool)
        self.intrinsics_n33 = np.asarray(self.intrinsics_n33, dtype=np.float32)
        self.extrinsics_c2w_n44 = np.asarray(self.extrinsics_c2w_n44, dtype=np.float32)
        self.extrinsics_w2c_n44 = np.asarray(self.extrinsics_w2c_n44, dtype=np.float32)
        if self.pointmap_world_nhw3 is not None:
            self.pointmap_world_nhw3 = np.asarray(self.pointmap_world_nhw3, dtype=np.float32)
        if self.tracks_uv is not None:
            self.tracks_uv = np.asarray(self.tracks_uv, dtype=np.float32)
        if self.track_visibility is not None:
            self.track_visibility = np.asarray(self.track_visibility, dtype=bool)
        if self.track_confidence is not None:
            self.track_confidence = np.asarray(self.track_confidence, dtype=np.float32)
        if self.flow_nhw2 is not None:
            self.flow_nhw2 = np.asarray(self.flow_nhw2, dtype=np.float32)
        if self.static_mask_nhw is not None:
            self.static_mask_nhw = np.asarray(self.static_mask_nhw, dtype=bool)
        self._validate_shapes()

    @property
    def num_frames(self) -> int:
        return len(self.image_paths)

    @property
    def image_hw(self) -> tuple[int, int]:
        return tuple(int(v) for v in self.rgb_nhwc.shape[1:3])

    def subset(self, indices: np.ndarray | list[int]) -> "SequenceSample":
        idx = np.asarray(indices, dtype=np.int64)
        pointmap = None if self.pointmap_world_nhw3 is None else self.pointmap_world_nhw3[idx]
        return SequenceSample(
            sequence_id=self.sequence_id,
            image_paths=[self.image_paths[int(i)] for i in idx],
            rgb_nhwc=self.rgb_nhwc[idx],
            depth_gt_nhw=self.depth_gt_nhw[idx],
            depth_valid_mask_nhw=self.depth_valid_mask_nhw[idx],
            intrinsics_n33=self.intrinsics_n33[idx],
            extrinsics_c2w_n44=self.extrinsics_c2w_n44[idx],
            extrinsics_w2c_n44=self.extrinsics_w2c_n44[idx],
            pointmap_world_nhw3=pointmap,
        )

    def _validate_shapes(self) -> None:
        n = len(self.image_paths)
        if self.rgb_nhwc.shape[0] != n or self.rgb_nhwc.shape[-1] != 3:
            raise ValueError("rgb_nhwc must have shape [N,H,W,3]")
        if self.depth_gt_nhw.shape != self.depth_valid_mask_nhw.shape:
            raise ValueError("depth and valid mask shapes must match")
        if self.depth_gt_nhw.shape[0] != n:
            raise ValueError("depth frame count must match image_paths")
        if self.intrinsics_n33.shape != (n, 3, 3):
            raise ValueError("intrinsics_n33 must have shape [N,3,3]")
        if self.extrinsics_c2w_n44.shape != (n, 4, 4) or self.extrinsics_w2c_n44.shape != (n, 4, 4):
            raise ValueError("extrinsics must have shape [N,4,4]")
