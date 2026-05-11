from pathlib import Path

from recon_tta.config import TTAConfig, load_config


def test_load_smoke_config():
    cfg = load_config("configs/experiments/smoke_7scenes.yaml")
    assert isinstance(cfg, TTAConfig)
    assert cfg.adapter.type == "vpt"
    assert cfg.objectives.names == ("photometric",)


def test_load_vpt_layers_config(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
checkpoint: /tmp/vggt.pt
data:
  name: 7scenes
adapter:
  type: vpt
  vpt_layers: [4, 11, 17, 23]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = load_config(config_path)
    assert cfg.adapter.type == "vpt"
    assert cfg.adapter.vpt_layers == (4, 11, 17, 23)


def test_load_lora_layers_config(tmp_path: Path):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(
        """
checkpoint: /tmp/vggt.pt
data:
  name: 7scenes
adapter:
  type: lora
  lora_layers: [4, 11, 17, 23]
  lora_layers_pattern: [frame_blocks]
""".strip()
        + "\n",
        encoding="utf-8",
    )

    cfg = load_config(config_path)
    assert cfg.adapter.type == "lora"
    assert cfg.adapter.lora_layers == (4, 11, 17, 23)
    assert cfg.adapter.lora_layers_pattern == ("frame_blocks",)
