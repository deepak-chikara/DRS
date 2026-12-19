"""Config loading tests."""

from pathlib import Path

from drs.config import load_config


def test_load_default_config():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    assert cfg.mode == "file"
    assert cfg.ground_id == "default"
    assert "lbw" in cfg.video_path.lower() or cfg.video_path.endswith(".mp4")
    assert cfg.dual_camera_enabled is False


def test_load_dual_camera_example(tmp_path: Path):
    yaml_text = """
mode: file
video: test_end.mp4
dual_camera:
  enabled: true
  leg_side_video: test_leg.mp4
  sync_max_diff_ms: 50
"""
    cfg_path = tmp_path / "match.yaml"
    cfg_path.write_text(yaml_text, encoding="utf-8")
    (tmp_path / "test_end.mp4").write_bytes(b"x")
    (tmp_path / "test_leg.mp4").write_bytes(b"x")
    cfg = load_config(cfg_path)
    assert cfg.dual_camera_enabled is True
    assert cfg.sync_max_diff_ms == 50
    assert cfg.video_path_leg_side.endswith("test_leg.mp4")
