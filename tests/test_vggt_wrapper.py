import torch
import torch.nn as nn

from recon_tta.models import peft as peft_module
from recon_tta.models import vggt as wrapper_module


class FakeRecordingBlock(nn.Module):
    def __init__(self, records: list[int]):
        super().__init__()
        self.records = records

    def forward(self, tokens):
        self.records.append(int(tokens.shape[1]))
        return tokens


class FakePatchEmbed(nn.Module):
    def __init__(self, *, depth: int = 24, embed_dim: int = 8, base_tokens: int = 3):
        super().__init__()
        self.embed_dim = embed_dim
        self.base_tokens = base_tokens
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.num_register_tokens = 0
        self.chunked_blocks = False
        self.use_reentrant = False
        self.recorded_lengths: list[int] = []
        self.blocks = nn.ModuleList([FakeRecordingBlock(self.recorded_lengths) for _ in range(depth)])
        self.norm = nn.Identity()
        self.prompt_tokens = nn.Parameter(torch.zeros(1, 1, 2, embed_dim))

    def init_prompt_tokens(self, token_len: int, init_method: str):
        self.prompt_tokens = nn.Parameter(torch.full((len(self.blocks), 1, token_len, self.embed_dim), 0.5))
        self.token_len = token_len

    def prepare_tokens_with_masks(self, x, masks=None):
        batch = int(x.shape[0])
        return torch.zeros(batch, self.base_tokens, self.embed_dim, device=x.device, dtype=x.dtype)

    def forward_features(self, x, masks=None):
        tokens = self.prepare_tokens_with_masks(x, masks)
        normed = self.norm(tokens)
        return {
            "x_norm_clstoken": normed[:, 0],
            "x_norm_regtokens": normed[:, 1 : self.num_register_tokens + 1],
            "x_norm_patchtokens": normed[:, self.num_register_tokens + 1 :],
            "x_prenorm": tokens,
            "masks": masks,
        }


class FakeAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.patch_embed = FakePatchEmbed()

    def forward(self, images):
        return [images.mean(dim=(-2, -1))], 0


class FakeCameraHead(nn.Module):
    def forward(self, tokens):
        b, s = tokens[-1].shape[:2]
        return [torch.zeros(b, s, 9, device=tokens[-1].device)]


class FakeDepthHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(2.0))

    def forward(self, tokens, images, patch_start_idx):
        b, s, _c, h, w = images.shape
        return self.scale * torch.ones(b, s, h, w, 1, device=images.device), torch.ones(b, s, h, w, device=images.device)


class FakeVGGT(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = FakeAggregator()
        self.camera_head = FakeCameraHead()
        self.depth_head = FakeDepthHead()
        self.point_head = None

    @classmethod
    def from_pretrained(cls, checkpoint):
        return cls()


def fake_pose(pose_enc, image_size_hw):
    b, s, _ = pose_enc.shape
    h, w = image_size_hw
    ext = torch.zeros(b, s, 3, 4, device=pose_enc.device)
    ext[..., 0, 0] = ext[..., 1, 1] = ext[..., 2, 2] = 1
    intr = torch.eye(3, device=pose_enc.device).view(1, 1, 3, 3).repeat(b, s, 1, 1)
    intr[..., 0, 0] = intr[..., 1, 1] = 50
    intr[..., 0, 2] = w / 2
    intr[..., 1, 2] = h / 2
    return ext, intr


def fake_inv(se3):
    return torch.eye(4, device=se3.device).repeat(se3.shape[0], 1, 1)


def fake_lora(model, *, rank, alpha, target_modules, layers=None, layers_pattern=None):
    patch_embed = model.aggregator.patch_embed
    patch_embed.register_parameter("lora_adapter", nn.Parameter(torch.tensor(1.0)))
    patch_embed.lora_layers = None if layers is None else tuple(int(layer) for layer in layers)
    if isinstance(layers_pattern, str) or layers_pattern is None:
        patch_embed.lora_layers_pattern = layers_pattern
    else:
        patch_embed.lora_layers_pattern = tuple(str(item) for item in layers_pattern)
    return model


def test_wrapper_state_and_forward(monkeypatch):
    monkeypatch.setattr(wrapper_module, "VGGT", FakeVGGT)
    monkeypatch.setattr(wrapper_module, "pose_encoding_to_extri_intri", fake_pose)
    monkeypatch.setattr(wrapper_module, "closed_form_inverse_se3", fake_inv)
    monkeypatch.setattr(wrapper_module, "inject_lora", fake_lora)
    wrapper = wrapper_module.VGGTPeftWrapper("fake", device="cpu").load()
    wrapper.reset()
    wrapper.inject_vpt(token_len=4, init_path=None)
    state = wrapper.export_peft_state()
    wrapper.load_peft_state(state)
    assert "aggregator.patch_embed.prompt_tokens" in state
    wrapper.reset()
    wrapper.inject_lora(rank=4, alpha=8, target_modules=["qkv"], layers=[4, 11, 17, 23], layers_pattern="blocks")
    lora_state = wrapper.export_peft_state()
    assert "aggregator.patch_embed.lora_adapter" in lora_state
    assert wrapper.model.aggregator.patch_embed.lora_layers == (4, 11, 17, 23)
    assert wrapper.model.aggregator.patch_embed.lora_layers_pattern == "blocks"
    out = wrapper.forward_depth_pose(torch.ones(2, 3, 8, 10))
    assert out["depth_nhw"].shape == (2, 8, 10)
    assert out["c2w_n44"].shape == (2, 4, 4)


def test_vpt_layer_selection(monkeypatch):
    monkeypatch.setattr(wrapper_module, "VGGT", FakeVGGT)
    monkeypatch.setattr(wrapper_module, "pose_encoding_to_extri_intri", fake_pose)
    monkeypatch.setattr(wrapper_module, "closed_form_inverse_se3", fake_inv)
    wrapper = wrapper_module.VGGTPeftWrapper("fake", device="cpu").load()
    wrapper.reset()
    wrapper.inject_vpt(token_len=4, init_path=None, layers=[4, 11, 17, 23])

    patch_embed = wrapper.model.aggregator.patch_embed
    state = wrapper.export_peft_state()
    assert state["aggregator.patch_embed.prompt_tokens"].shape[0] == 4

    patch_embed.recorded_lengths.clear()
    patch_embed.forward_features(torch.zeros(1, 3, 8, 8))
    assert patch_embed.recorded_lengths[4] == 7
    assert patch_embed.recorded_lengths[11] == 7
    assert patch_embed.recorded_lengths[17] == 7
    assert patch_embed.recorded_lengths[23] == 7
    assert all(length in {3, 7} for length in patch_embed.recorded_lengths)


def test_lora_layer_pattern_helper():
    cfg = peft_module._build_lora_config_kwargs(
        rank=4,
        alpha=8,
        target_modules=["qkv"],
        layers=[4, 11, 17, 23],
        layers_pattern=["frame_blocks"],
    )
    assert cfg["layers_to_transform"] == [4, 11, 17, 23]
    assert cfg["layers_pattern"] == "frame_blocks"
