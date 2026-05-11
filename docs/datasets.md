# Datasets

All loaders return `SequenceSample`, a single protocol with RGB, depth,
intrinsics, camera poses, and optional world point maps.  New datasets should
either implement a concise loader under `recon_tta.datasets` or use the manifest
format.

## Built-In Roots

- `eth3d`: `/wly/data/ETH3D`, custom-undistorted RGB, float32 depth binaries, and
  `.npz` cameras. The implementation follows the VGGT/Free-Geometry ETH3D
  convention: camera files provide OpenCV world-to-camera extrinsics.
- `dtu`: `/wly/data/DTU`, MVSNet-style `images/depths/binary_masks/cams`.
  Camera `extrinsic` matrices are treated as OpenCV world-to-camera.
- `co3dv2`: `/wly/data/Co3Dv2`, official extracted category folders or category
  zip shards. Annotations are read from `frame_annotations.jgz` following the
  VGGT/DUSt3R CO3D conversion from PyTorch3D NDC camera parameters to OpenCV
  intrinsics and extrinsics.
- `kitti_depth`: `/wly/data/kitti/depth_selection/val_selection_cropped`,
  grouped by drive and camera. It provides metric sparse depth and intrinsics;
  poses are identity because the depth-selection split does not include odometry.
- `neural_rgbd`: `/wly/data/Neural-RGBD`, `images/depth/poses.txt/focal.txt`.
  Poses follow the reference GL-to-CV axis conversion before building w2c.
- `spring`: `/wly/data/Spring`, either extracted official layout or the local
  official zip files. Disparity `.dsp5` is converted to metric depth with
  baseline `0.065` m, matching CUT3R preprocessing.

Use `conda activate meta-tta-recon-vggt` before running loaders that need
optional dependencies such as `h5py` for Spring disparity.

## Archive Preparation

Some local roots still contain official zip archives.  Random access from zip is
supported for Co3Dv2 and Spring, but repeated TTA runs are faster if the needed
parts are extracted once:

```bash
conda activate meta-tta-recon-vggt
python tools/prepare_datasets.py --datasets kitti spring --spring-mode minimal
```

`spring --spring-mode minimal` extracts only the files used by the current TTA
loader: `train_cam_data.zip`, `train_frame_left.zip`, and
`train_disp1_left.zip`.  It deliberately does not extract right views, flow, or
extra disparity-change archives.

Co3Dv2 is much larger, so extraction is category-selective:

```bash
python tools/prepare_datasets.py --datasets co3dv2 --co3d-categories cake
```

The tool writes `.extracted_*.ok` markers next to archives and uses `unzip -n`,
so it is safe to rerun.
