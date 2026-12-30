"""Recorded review opens paused, and calibration uses the frame on screen."""

from pathlib import Path

import cv2
import numpy as np

from drs.app.playback_worker import PlaybackWorker
from drs.config import load_config
from drs.engine import DRSEngine
from drs.ui.calibrate_stumps import read_calibration_frame
from drs.ui.playback import ViewMode


def _write_clip(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for value in (20, 80, 140, 200):
        frame = np.full((48, 64, 3), value, dtype=np.uint8)
        writer.write(frame)
    writer.release()


def test_recorded_clip_starts_paused_and_calibrates_the_frame_on_screen(tmp_path):
    clip = tmp_path / "review.mp4"
    _write_clip(clip)
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.mode = "file"
    cfg.video_path = str(clip)
    cfg.dual_camera_enabled = False

    engine = DRSEngine(cfg)
    ok, err = engine.open()
    assert ok, err
    worker = PlaybackWorker(engine)
    try:
        worker.start_paused()
        assert worker.playback.mode == ViewMode.PAUSED
        assert worker.playback.frame_pos == 0
        assert worker.review_frame_index() == 0

        worker._last_processed_pos = 2
        shown = worker.capture_calibration_frame()
        first = read_calibration_frame(str(clip), 0)
        third = read_calibration_frame(str(clip), 2)
        assert shown is not None and first is not None and third is not None
        assert abs(float(shown.mean()) - float(third.mean())) < abs(float(shown.mean()) - float(first.mean()))
        assert worker.review_frame_index() == 2
    finally:
        engine.close()


def test_main_window_opens_a_recorded_clip_paused():
    source = Path(__file__).resolve().parent.parent / "drs" / "app" / "main_window.py"
    text = source.read_text(encoding="utf-8")
    start = text.split("def _start_worker", 1)[1].split("def _on_frame_ready", 1)[0]
    assert "start_paused()" in start
    assert "self._worker.play()" not in start
