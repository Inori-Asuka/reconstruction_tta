from pathlib import Path
import json

import numpy as np
import torch
import torch.nn as nn

from recon_tta.config import AdapterConfig, DataConfig, ObjectiveConfig, TTAConfig
from recon_tta.data.sample import SequenceSample, depth_sequence_to_world_points, invert_se3
from recon_tta.evaluation.saved_state import run_saved_state_evaluation
from recon_tta.training.trainer import run_tta


def make_sample() -> SequenceSample:
    n, h, w = 3, 6, 8
    rgb = np.zeros((n, h, w, 3), dtype=np.uint8)
    for i in range(n):
        rgb[i, :, :, 0] = np.linspace(0, 255, w, dtype=np.uint8)[None]
        rgb[i, :, :, 1] = np.linspace(0, 255, h, dtype=np.uint8)[:, None]
    depth = np.ones((n, h, w), dtype=np.float32) * 2.0
    valid = np.ones_like(depth, dtype=bool)
    intr = np.repeat(np.eye(3, dtype=np.float32)[None], n, axis=0)
    intr[:, 0, 0] = intr[:, 1, 1] = 50.0
    intr[:, 0, 2] = w / 2
    intr[:, 1, 2] = h / 2
    c2w = np.repeat(np.eye(4, dtype=np.float32)[None], n, axis=0)
    c2w[:, 0, 3] = np.arange(n, dtype=np.float32) * 0.1
    return SequenceSample(
        "dummy/seq",
        [f"frame-{i}.png" for i in range(n)],
        rgb,
        depth,
        valid,
        intr,
        c2w,
        invert_se3(c2w),
        depth_sequence_to_world_points(depth, intr, c2w),
    )


class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.translation = nn.Parameter(torch.tensor(0.1))


class DummyWrapper:
    def __init__(self):
        self.device = torch.device("cpu")
        self.model = DummyModel()
        self.adapter_type = None

    def load(self):
        return self

    def reset(self):
        self.model = DummyModel()
        self.adapter_type = None

    def inject_vpt(self, token_len: int, init_path: str | None, layers=None):
        self.adapter_type = "vpt"
        self.model.translation.requires_grad_(True)

    def inject_lora(self, rank: int, alpha: float, target_modules: list[str], layers=None, layers_pattern=None):
        self.adapter_type = "lora"
        self.model.translation.requires_grad_(True)

    def get_trainable_parameters(self):
        return [self.model.translation]

    def export_peft_state(self):
        return {"translation": self.model.translation.detach().clone()}

    def load_peft_state(self, state):
        self.model.translation.data.copy_(state["translation"].to(dtype=self.model.translation.dtype))

    def forward_depth_pose(self, rgb_n3hw, *, use_adapters=True, return_features=False):
        n, _c, h, w = rgb_n3hw.shape
        depth = torch.ones(n, h, w) * 2.0
        conf = torch.ones(n, h, w)
        intr = torch.eye(3).repeat(n, 1, 1)
        intr[:, 0, 0] = intr[:, 1, 1] = 50.0
        intr[:, 0, 2] = w / 2
        intr[:, 1, 2] = h / 2
        c2w = torch.eye(4).repeat(n, 1, 1)
        offsets = torch.arange(n, dtype=torch.float32) * self.model.translation
        c2w[:, 0, 3] = offsets
        w2c = torch.eye(4).repeat(n, 1, 1)
        w2c[:, 0, 3] = -offsets
        return {"depth_nhw": depth, "depth_conf_nhw": conf, "intrinsics_n33": intr, "c2w_n44": c2w, "w2c_n44": w2c}


def make_config(tmp_path: Path) -> TTAConfig:
    return TTAConfig(
        checkpoint="dummy",
        run_name="smoke",
        output_root=str(tmp_path),
        device="cpu",
        overwrite=True,
        n_steps=2,
        opt_window_size=2,
        save_pred_cache=True,
        data=DataConfig(name="manifest", root="unused"),
        adapter=AdapterConfig(type="vpt", lr=1.0e-3),
        objectives=ObjectiveConfig(names=("photometric",), weights={"photometric": 1.0}, photometric={"lambda_smooth": 0.0}),
    )


def test_tta_and_saved_eval_smoke(tmp_path: Path):
    sample = make_sample()
    config = make_config(tmp_path)
    summary = run_tta(config, dataset=[sample], wrapper=DummyWrapper())
    assert summary["num_sequences"] == 1
    run_root = tmp_path / "adapt" / "manifest" / "vpt" / "smoke"
    assert (run_root / "dummy__seq" / "peft_state.pt").exists()
    results = run_saved_state_evaluation(
        run_root,
        tasks=["depth", "pose", "reconstruction"],
        dataset=[sample],
        config=config,
        wrapper=DummyWrapper(),
        overwrite=True,
        save_pred=True,
    )
    assert set(results) == {"depth", "pose", "reconstruction"}
    assert (tmp_path / "eval" / "depth" / "manifest" / "vpt" / "smoke" / "summary.json").exists()


def test_tta_selection_writes_best_state(tmp_path: Path):
    sample = make_sample()
    config = make_config(tmp_path)
    config.run_name = "selection"
    config.n_steps = 3
    config.selection_metric = "heldout_selfsup"
    config.selection_interval = 1
    config.save_pred_cache = False
    summary = run_tta(config, dataset=[sample], wrapper=DummyWrapper())
    run_root = tmp_path / "adapt" / "manifest" / "vpt" / "selection"
    seq_dir = run_root / "dummy__seq"
    assert summary["num_sequences"] == 1
    assert (seq_dir / "selection.json").exists()
    assert (seq_dir / "peft_state.pt").exists()
    rows = (seq_dir / "adapt_metrics.jsonl").read_text().splitlines()
    assert any('"selection_score"' in row for row in rows)


def test_tta_selection_respects_min_step(tmp_path: Path):
    sample = make_sample()
    config = make_config(tmp_path)
    config.run_name = "selection_min_step"
    config.n_steps = 4
    config.selection_metric = "heldout_selfsup"
    config.selection_interval = 1
    config.selection_min_step = 2
    config.save_pred_cache = False
    run_tta(config, dataset=[sample], wrapper=DummyWrapper())
    selection_path = tmp_path / "adapt" / "manifest" / "vpt" / "selection_min_step" / "dummy__seq" / "selection.json"
    selection = json.loads(selection_path.read_text())
    assert selection["best_step"] >= 2


def test_tta_safe_update_logs_accept_or_rollback(tmp_path: Path):
    sample = make_sample()
    config = make_config(tmp_path)
    config.run_name = "safe_update"
    config.n_steps = 2
    config.selection_metric = "none"
    config.safe_update.enabled = True
    config.safe_update.keep_best_state = True
    config.save_pred_cache = False
    run_tta(config, dataset=[sample], wrapper=DummyWrapper())
    rows = [
        json.loads(line)
        for line in (
            tmp_path
            / "adapt"
            / "manifest"
            / "vpt"
            / "safe_update"
            / "dummy__seq"
            / "adapt_metrics.jsonl"
        ).read_text().splitlines()
    ]
    assert any("safe_update_accepted" in row for row in rows)
    assert any("safe_accept_ratio" in row for row in rows)
