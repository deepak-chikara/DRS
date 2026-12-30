"""Timeline and overlay use the same 0-based frame number."""

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import QApplication

from drs.app.timeline_widget import TimelineWidget
from drs.config import load_config
from drs.detectors.hybrid import HybridResult
from drs.state import DRSState
from drs.ui.display import draw_overlays
from drs.ui.playback import review_frame_label


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_timeline_and_overlay_show_the_same_zero_based_frame():
    _app()
    timeline = TimelineWidget()
    timeline.set_position(47, 316)
    assert timeline._frame_label.text() == "Frame 47/315"
    assert review_frame_label(47) == "Frame 47"

    frame = np.full((80, 120, 3), 40, dtype=np.uint8)
    result = HybridResult(
        ball_x=0,
        ball_y=0,
        ball_source="",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=[],
        frame_index=47,
    )
    root = Path(__file__).resolve().parent.parent
    config = load_config(root / "config" / "default.yaml")
    drawn = draw_overlays(frame, result, DRSState(), config)
    blank = HybridResult(
        ball_x=0,
        ball_y=0,
        ball_source="",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=[],
        frame_index=-1,
    )
    unmarked = draw_overlays(frame, blank, DRSState(), config)
    assert drawn.shape == frame.shape
    assert not np.array_equal(drawn[-20:, :90], unmarked[-20:, :90])
    source = (root / "drs" / "ui" / "display.py").read_text(encoding="utf-8")
    assert "review_frame_label(result.frame_index)" in source
    assert 'f"f{result.frame_index}"' not in source
