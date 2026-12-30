"""After stump calibration is saved, the current clip reloads with the new corridor."""

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from drs.app.main_window import MainWindow
from drs.config import load_config


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _write_clip(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for value in (20, 80, 140, 200):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()


def test_saved_calibration_reloads_the_current_clip(tmp_path, monkeypatch):
    _app()
    clip = tmp_path / "review.mp4"
    _write_clip(clip)
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    cfg.mode = "file"
    cfg.dual_camera_enabled = False
    cfg.video_path = str(clip)
    window = MainWindow(cfg)
    started: list[str] = []
    monkeypatch.setattr(window, "_start_worker", lambda: started.append(window.config.video_path))
    try:
        window._reload_current_clip_after_calibration()
        assert started == [str(clip)]
        assert "new stump corridor" in window._status.currentMessage().lower()

        started.clear()
        window.config.mode = "live"
        window._reload_current_clip_after_calibration()
        assert started == []

        source = (root / "drs" / "app" / "main_window.py").read_text(encoding="utf-8")
        calibrate = source.split("def _calibrate(", 1)[1].split("def _reload_current_clip_after_calibration", 1)[0]
        assert "_reload_current_clip_after_calibration()" in calibrate
    finally:
        window.close()
