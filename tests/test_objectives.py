import torch

from recon_tta.training.loss.consensus_consistency import compute_consensus_consistency_loss
from recon_tta.training.loss.ba_distill import compute_ba_distill_loss
from recon_tta.training.loss.full_partial import compute_full_partial_loss
from recon_tta.training.loss.photometric import compute_photometric_loss
from recon_tta.training.loss.pointmap_consistency import compute_pointmap_consistency_loss
from recon_tta.training.loss.regularization import compute_adapter_delta_l2
from recon_tta.training.loss.teacher_feature_metric import compute_teacher_feature_metric_loss


def _prediction(n=2, h=6, w=8):
    c2w = torch.eye(4).repeat(n, 1, 1)
    w2c = torch.eye(4).repeat(n, 1, 1)
    intr = torch.eye(3).repeat(n, 1, 1)
    intr[:, 0, 0] = intr[:, 1, 1] = 50.0
    intr[:, 0, 2] = w / 2
    intr[:, 1, 2] = h / 2
    return {
        "depth_nhw": torch.ones(n, h, w) * 2.0,
        "depth_conf_nhw": torch.ones(n, h, w),
        "c2w_n44": c2w,
        "w2c_n44": w2c,
        "intrinsics_n33": intr,
    }


def test_photometric_identical_frames_is_small():
    rgb = torch.rand(1, 3, 6, 8).repeat(2, 1, 1, 1)
    pred = _prediction()
    loss = compute_photometric_loss(rgb, pred, lambda_smooth=0.0)
    assert float(loss["loss"]) < 1.0e-5


def test_full_partial_and_regularization():
    teacher = _prediction(3)
    student = {key: value[:2].clone() for key, value in teacher.items()}
    out = compute_full_partial_loss(student, teacher, torch.tensor([0, 2]))
    assert out["loss"].ndim == 0
    p = torch.nn.Parameter(torch.ones(2))
    reg = compute_adapter_delta_l2({"p": p}, {"p": torch.zeros(2)})
    assert reg.ndim == 0


class _ConsensusWrapper:
    def __init__(self):
        self.delta = torch.nn.Parameter(torch.tensor(0.2))

    def forward_depth_pose(self, rgb_n3hw, *, use_adapters=True):
        n, _c, h, w = rgb_n3hw.shape
        x = torch.linspace(0.0, 1.0, w, device=rgb_n3hw.device).view(1, 1, w)
        depth = 2.0 + 0.2 * x.expand(n, h, w)
        if use_adapters:
            depth = depth + self.delta * x.expand(n, h, w)
        conf = torch.ones_like(depth)
        intr = torch.eye(3, device=rgb_n3hw.device).repeat(n, 1, 1)
        intr[:, 0, 0] = intr[:, 1, 1] = 50.0
        intr[:, 0, 2] = w / 2
        intr[:, 1, 2] = h / 2
        c2w = torch.eye(4, device=rgb_n3hw.device).repeat(n, 1, 1)
        w2c = torch.eye(4, device=rgb_n3hw.device).repeat(n, 1, 1)
        return {
            "depth_nhw": depth,
            "depth_conf_nhw": conf,
            "c2w_n44": c2w,
            "w2c_n44": w2c,
            "intrinsics_n33": intr,
        }


def test_consensus_consistency_backpropagates():
    wrapper = _ConsensusWrapper()
    rgb = torch.rand(5, 3, 6, 8)
    out = compute_consensus_consistency_loss(
        wrapper,
        rgb,
        lambda_pose=0.0,
        agreement_quantile=1.0,
        seed=3,
    )
    assert out["loss"].ndim == 0
    out["loss"].backward()
    assert wrapper.delta.grad is not None
    assert float(wrapper.delta.grad.abs()) > 0.0


def test_pointmap_consistency_uses_world_coordinates():
    n, h, w = 2, 10, 12
    pred = _prediction(n=n, h=h, w=w)
    pred["intrinsics_n33"][:, 0, 0] = pred["intrinsics_n33"][:, 1, 1] = 10.0
    pred["c2w_n44"][1, 0, 3] = 0.2
    pred["w2c_n44"][1, 0, 3] = -0.2
    rgb = torch.zeros(n, 3, h, w)
    out = compute_pointmap_consistency_loss(
        rgb,
        pred,
        edge_offsets=(1,),
        bidirectional=True,
        sample_stride=1,
    )
    assert float(out["loss"]) < 1.0e-5


def test_teacher_feature_metric_backpropagates_to_student_geometry():
    n, h, w = 2, 14, 14
    pred = _prediction(n=n, h=h, w=w)
    feature = torch.zeros(n, 2, 2, 2)
    feature[:, 0] = torch.tensor([[0.0, 1.0], [0.0, 1.0]])
    feature[:, 1] = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    teacher = {**pred, "features_s2chw": feature}
    student = {key: value.clone() for key, value in pred.items()}
    student["c2w_n44"].requires_grad_(True)
    student["w2c_n44"].requires_grad_(True)
    student["depth_nhw"].requires_grad_(True)
    student["c2w_n44"].data[1, 0, 3] = 0.2
    student["w2c_n44"].data[1, 0, 3] = -0.2
    rgb = torch.zeros(n, 3, h, w)
    out = compute_teacher_feature_metric_loss(
        rgb,
        teacher,
        student,
        residual_quantile=1.0,
        use_confidence_weight=False,
        feature_key="features_s2chw",
    )
    assert out["loss"].ndim == 0
    out["loss"].backward()
    assert student["depth_nhw"].grad is not None
    assert float(student["depth_nhw"].grad.abs().sum()) > 0.0


def test_ba_distill_uses_sparse_matches_and_backpropagates():
    n, h, w = 2, 10, 12
    teacher = _prediction(n=n, h=h, w=w)
    student = {key: value.clone() for key, value in teacher.items()}
    student["depth_nhw"].requires_grad_(True)
    student["c2w_n44"].requires_grad_(True)
    student["w2c_n44"].requires_grad_(True)
    student["c2w_n44"].data[1, 0, 3] = 0.2
    student["w2c_n44"].data[1, 0, 3] = -0.2
    matches = [
        {
            "i": 0,
            "j": 1,
            "pts_i": torch.tensor([[4.0, 4.0], [6.0, 4.0], [5.0, 6.0]]),
            "pts_j": torch.tensor([[4.0, 4.0], [6.0, 4.0], [5.0, 6.0]]),
            "conf": torch.ones(3),
        }
    ]
    out = compute_ba_distill_loss(
        torch.zeros(n, 3, h, w),
        teacher,
        student,
        matches=matches,
        frame_indices=torch.arange(n),
        min_factors=1,
        use_tracks=False,
        residual_trim_quantile=1.0,
        use_frozen_residual_filter=True,
        max_frozen_reproj_px=5.0,
    )
    assert out["loss"].ndim == 0
    assert out["ba_num_factors"] > 0
    out["loss"].backward()
    assert student["depth_nhw"].grad is not None
    assert float(student["depth_nhw"].grad.abs().sum()) > 0.0


def test_ba_distill_no_factors_is_zero():
    teacher = _prediction()
    student = {key: value.clone() for key, value in teacher.items()}
    out = compute_ba_distill_loss(
        torch.zeros(2, 3, 6, 8),
        teacher,
        student,
        matches=None,
        tracks_uv=None,
        min_factors=1,
    )
    assert float(out["loss"]) == 0.0
    assert float(out["ba_target_available"]) == 0.0
