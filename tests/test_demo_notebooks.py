from __future__ import annotations

import json
from pathlib import Path

import pytest


DEMO_DIR = Path(__file__).resolve().parents[1] / "demo"
NOTEBOOKS = (
    "1.photometric.ipynb",
    "6.tracker.ipynb",
    "7.matcher.ipynb",
)
LEGACY_STRINGS = (
    "recon_mtta",
    "Reconstruction_Meta_TTA",
    "load_assets/vpt_init_tokens/vggt_vpt-16.pt",
)


@pytest.mark.parametrize("name", NOTEBOOKS)
def test_demo_notebooks_parse_and_bootstrap(name: str) -> None:
    path = DEMO_DIR / name
    assert path.exists()

    raw = path.read_text(encoding="utf-8")
    json.loads(raw)

    for legacy in LEGACY_STRINGS:
        assert legacy not in raw

    data = json.loads(raw)
    first_code_cell = next(cell["source"] for cell in data["cells"] if cell["cell_type"] == "code")
    if isinstance(first_code_cell, list):
        first_code_cell = "".join(first_code_cell)
    assert "REPO_ROOT" in first_code_cell
    assert "recon_tta.datasets" in first_code_cell
    assert "from recon_tta.models import VGGTPeftWrapper" in raw


def test_demo_notebooks_do_not_include_copy() -> None:
    assert not (DEMO_DIR / "7.matcher copy.ipynb").exists()


def test_recon_tta_smoke_imports() -> None:
    from recon_tta.datasets import build_dataset, normalize_dataset_name
    from recon_tta.datasets.sampling import select_frame_indices
    from recon_tta.evaluation.depth import compute_depth_metrics, sequence_disparity_scale_shift_align
    from recon_tta.evaluation.pose import estimate_similarity
    from recon_tta.models import VGGTPeftWrapper
    from recon_tta.models.preprocess import prepare_images
    from recon_tta.training.loss.match_reprojection import compute_match_reprojection_loss
    from recon_tta.training.loss.photometric import compute_photometric_loss
    from recon_tta.training.loss.regularization import compute_adapter_delta_l2
    from recon_tta.training.loss.track_reprojection import compute_track_reprojection_loss

    assert callable(build_dataset)
    assert callable(normalize_dataset_name)
    assert callable(select_frame_indices)
    assert callable(compute_depth_metrics)
    assert callable(sequence_disparity_scale_shift_align)
    assert callable(estimate_similarity)
    assert callable(VGGTPeftWrapper)
    assert callable(prepare_images)
    assert callable(compute_match_reprojection_loss)
    assert callable(compute_photometric_loss)
    assert callable(compute_adapter_delta_l2)
    assert callable(compute_track_reprojection_loss)
