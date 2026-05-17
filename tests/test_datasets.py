from pathlib import Path
from zipfile import ZipFile

import gzip
import json
import numpy as np
import pytest
from PIL import Image

from recon_tta.data.datasets.co3dv2 import iter_co3dv2_sequences
from recon_tta.data.datasets.dtu import iter_dtu_sequences
from recon_tta.data.datasets.eth3d import iter_eth3d_sequences
from recon_tta.data.datasets.kitti_depth import iter_kitti_depth_sequences
from recon_tta.data.datasets.manifest import iter_manifest_sequences
from recon_tta.data.datasets.neural_rgbd import iter_neural_rgbd_sequences
from recon_tta.data.sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from recon_tta.data.sampling import select_frame_indices
from recon_tta.data.datasets.spring import iter_spring_sequences


def test_sequence_sample_and_sampling():
    rgb = np.zeros((3, 4, 5, 3), dtype=np.uint8)
    depth = np.ones((3, 4, 5), dtype=np.float32)
    valid = np.ones_like(depth, dtype=bool)
    intr = np.repeat(np.eye(3, dtype=np.float32)[None], 3, axis=0)
    c2w = np.repeat(np.eye(4, dtype=np.float32)[None], 3, axis=0)
    sample = SequenceSample("seq", ["a", "b", "c"], rgb, depth, valid, intr, invert_se3(c2w), c2w)
    assert sample.subset([0, 2]).num_frames == 2
    assert select_frame_indices(10, num_frames=3, sampling_strategy="uniform").tolist() == [0, 4, 9]


def test_manifest_loader_roundtrip(tmp_path: Path):
    image = np.zeros((4, 5, 3), dtype=np.uint8)
    Image.fromarray(image).save(tmp_path / "rgb.png")
    np.save(tmp_path / "depth.npy", np.ones((4, 5), dtype=np.float32))
    np.save(tmp_path / "valid.npy", np.ones((4, 5), dtype=bool))
    np.save(tmp_path / "intr.npy", np.eye(3, dtype=np.float32))
    np.save(tmp_path / "c2w.npy", np.eye(4, dtype=np.float32))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        '{"sequences":[{"sequence_id":"s0","frames":[{"rgb":"rgb.png","depth":"depth.npy","valid_mask":"valid.npy","intrinsics":"intr.npy","c2w":"c2w.npy"}]}]}'
    )
    sample = next(iter_manifest_sequences(root=str(manifest)))
    assert sample.sequence_id == "s0"
    assert sample.rgb_nhwc.shape == (1, 4, 5, 3)
    assert depth_sequence_to_world_points(sample.depth_gt_nhw, sample.intrinsics_n33, sample.extrinsics_c2w_n44).shape[-1] == 3


def _save_rgb(path: Path, shape=(4, 5, 3)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros(shape, dtype=np.uint8)).save(path)


def test_eth3d_loader_smoke(tmp_path: Path):
    scene = tmp_path / "relief"
    _save_rgb(scene / "images" / "custom_undistorted" / "DSC_0001.JPG")
    (scene / "ground_truth_depth" / "custom_undistorted").mkdir(parents=True)
    np.ones((4, 5), dtype=np.float32).tofile(scene / "ground_truth_depth" / "custom_undistorted" / "DSC_0001.JPG")
    (scene / "custom_undistorted_cam").mkdir(parents=True)
    np.savez(scene / "custom_undistorted_cam" / "DSC_0001.npz", intrinsics=np.eye(3, dtype=np.float32), extrinsics=np.eye(4, dtype=np.float32))
    sample = next(iter_eth3d_sequences(root=str(tmp_path), image_width=5))
    assert sample.sequence_id == "relief"
    assert sample.depth_gt_nhw.shape == (1, 4, 5)


def test_dtu_loader_smoke(tmp_path: Path):
    scene = tmp_path / "scan1"
    _save_rgb(scene / "images" / "00000000.jpg", shape=(4, 5, 3))
    (scene / "depths").mkdir(parents=True)
    np.save(scene / "depths" / "00000000.npy", np.ones((4, 5), dtype=np.float32))
    _save_rgb(scene / "binary_masks" / "00000000.png", shape=(4, 5))
    (scene / "cams").mkdir(parents=True)
    (scene / "cams" / "00000000_cam.txt").write_text(
        "extrinsic\n1 0 0 0\n0 1 0 0\n0 0 1 0\n0 0 0 1\n\nintrinsic\n1 0 0\n0 1 0\n0 0 1\n\n0 1\n"
    )
    sample = next(iter_dtu_sequences(root=str(tmp_path), image_width=5))
    assert sample.extrinsics_w2c_n44.shape == (1, 4, 4)


def test_neural_rgbd_loader_smoke(tmp_path: Path):
    scene = tmp_path / "staircase"
    _save_rgb(scene / "images" / "img0.png", shape=(4, 5, 3))
    (scene / "depth").mkdir(parents=True)
    Image.fromarray(np.full((4, 5), 1000, dtype=np.int32)).save(scene / "depth" / "depth0.png")
    (scene / "focal.txt").write_text("5.0")
    (scene / "poses.txt").write_text("\n".join(["1 0 0 0", "0 1 0 0", "0 0 1 0", "0 0 0 1"]))
    sample = next(iter_neural_rgbd_sequences(root=str(tmp_path), image_width=5))
    assert sample.intrinsics_n33[0, 0, 0] == 5.0


def test_kitti_depth_loader_smoke(tmp_path: Path):
    root = tmp_path / "depth_selection" / "val_selection_cropped"
    name = "2011_09_26_drive_0002_sync_image_0000000005_image_02"
    _save_rgb(root / "image" / f"{name}.png", shape=(4, 5, 3))
    (root / "groundtruth_depth").mkdir(parents=True)
    depth_name = "2011_09_26_drive_0002_sync_groundtruth_depth_0000000005_image_02.png"
    Image.fromarray(np.full((4, 5), 256, dtype=np.uint16)).save(root / "groundtruth_depth" / depth_name)
    (root / "intrinsics").mkdir(parents=True)
    (root / "intrinsics" / f"{name}.txt").write_text("1 0 0 0 1 0 0 0 1")
    sample = next(iter_kitti_depth_sequences(root=str(tmp_path)))
    assert sample.sequence_id == "2011_09_26_drive_0002_sync/image_02"
    assert float(sample.depth_gt_nhw[0, 0, 0]) == 1.0


def test_co3dv2_zip_loader_smoke(tmp_path: Path):
    ann = {
        "sequence_name": "seq0",
        "frame_number": 0,
        "image": {"path": "cake/seq0/images/frame000001.jpg", "size": [4, 5]},
        "depth": {"path": "cake/seq0/depths/frame000001.jpg.geometric.png", "scale_adjustment": 1.0},
        "viewpoint": {"R": np.eye(3).tolist(), "T": [0, 0, 1], "focal_length": [1.0, 1.0], "principal_point": [0.0, 0.0]},
    }
    with ZipFile(tmp_path / "co3d.zip", "w") as zf:
        zf.writestr("cake/frame_annotations.jgz", gzip.compress(json.dumps([ann]).encode()))
        buf = Path(tmp_path / "im.jpg")
        _save_rgb(buf, shape=(5, 4, 3))
        zf.write(buf, "cake/seq0/images/frame000001.jpg")
        depth = np.ones((5, 4), dtype=np.float16)
        Image.fromarray(np.frombuffer(depth.tobytes(), dtype=np.uint16).reshape(5, 4)).save(buf.with_suffix(".png"))
        zf.write(buf.with_suffix(".png"), "cake/seq0/depths/frame000001.jpg.geometric.png")
    sample = next(iter_co3dv2_sequences(root=str(tmp_path), image_width=4))
    assert sample.sequence_id == "cake/seq0"
    assert sample.rgb_nhwc.shape[:3] == (1, 5, 4)


def test_co3dv2_dedupes_dir_and_zip_sources(tmp_path: Path):
    ann = {
        "sequence_name": "seq0",
        "frame_number": 0,
        "image": {"path": "cake/seq0/images/frame000001.jpg", "size": [4, 5]},
        "depth": {"path": "cake/seq0/depths/frame000001.jpg.geometric.png", "scale_adjustment": 1.0},
        "viewpoint": {"R": np.eye(3).tolist(), "T": [0, 0, 1], "focal_length": [1.0, 1.0], "principal_point": [0.0, 0.0]},
    }
    category_dir = tmp_path / "cake"
    category_dir.mkdir()
    (category_dir / "frame_annotations.jgz").write_bytes(gzip.compress(json.dumps([ann]).encode()))
    _save_rgb(category_dir / "seq0" / "images" / "frame000001.jpg", shape=(5, 4, 3))
    depth = np.ones((5, 4), dtype=np.float16)
    depth_png = np.frombuffer(depth.tobytes(), dtype=np.uint16).reshape(5, 4)
    depth_path = category_dir / "seq0" / "depths" / "frame000001.jpg.geometric.png"
    depth_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(depth_png).save(depth_path)

    with ZipFile(tmp_path / "co3d.zip", "w") as zf:
        zf.writestr("cake/frame_annotations.jgz", gzip.compress(json.dumps([ann]).encode()))
        zf.write(category_dir / "seq0" / "images" / "frame000001.jpg", "cake/seq0/images/frame000001.jpg")
        zf.write(depth_path, "cake/seq0/depths/frame000001.jpg.geometric.png")

    samples = list(iter_co3dv2_sequences(root=str(tmp_path), scenes=["cake"], sequence_ids=["seq0"], image_width=4))
    assert [sample.sequence_id for sample in samples] == ["cake/seq0"]


def test_spring_extracted_loader_smoke(tmp_path: Path):
    h5py = pytest.importorskip("h5py")
    seq = tmp_path / "spring" / "train" / "0001"
    _save_rgb(seq / "frame_left" / "frame_left_0001.png", shape=(4, 5, 3))
    (seq / "disp1_left").mkdir(parents=True)
    with h5py.File(seq / "disp1_left" / "disp1_left_0001.dsp5", "w") as handle:
        handle.create_dataset("disparity", data=np.ones((4, 5), dtype=np.float32))
    (seq / "cam_data").mkdir()
    (seq / "cam_data" / "intrinsics.txt").write_text("10 10 2 2\n")
    (seq / "cam_data" / "extrinsics.txt").write_text("1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n")
    sample = next(iter_spring_sequences(root=str(tmp_path), image_width=5))
    assert sample.sequence_id == "0001"
    assert np.isclose(sample.depth_gt_nhw[0, 0, 0], 0.65)


def test_spring_mixed_extracted_and_zip_loader_smoke(tmp_path: Path):
    h5py = pytest.importorskip("h5py")
    seq = tmp_path / "spring" / "train" / "0001"
    _save_rgb(seq / "frame_left" / "frame_left_0001.png", shape=(4, 5, 3))
    (seq / "cam_data").mkdir()
    (seq / "cam_data" / "intrinsics.txt").write_text("10 10 2 2\n")
    (seq / "cam_data" / "extrinsics.txt").write_text("1 0 0 0 0 1 0 0 0 0 1 0 0 0 0 1\n")

    dsp = tmp_path / "disp1_left_0001.dsp5"
    with h5py.File(dsp, "w") as handle:
        handle.create_dataset("disparity", data=np.ones((4, 5), dtype=np.float32))
    with ZipFile(tmp_path / "train_disp1_left.zip", "w") as zf:
        zf.write(dsp, "spring/train/0001/disp1_left/disp1_left_0001.dsp5")

    sample = next(iter_spring_sequences(root=str(tmp_path), image_width=5))
    assert sample.sequence_id == "0001"
    assert np.isclose(sample.depth_gt_nhw[0, 0, 0], 0.65)
