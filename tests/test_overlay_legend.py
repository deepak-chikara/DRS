"""Overlay legend matches the current Pad, Bat, ball, pitch, impact, and trail marks."""

from pathlib import Path

import numpy as np

from drs.config import load_config
from drs.detectors.hybrid import HybridResult
from drs.detectors.pad_detector import PadSighting
from drs.state import DRSState
from drs.ui.display import (
    BALL_RING_COLOR,
    BAT_BOX_COLOR,
    IMPACT_MARK_COLOR,
    OVERLAY_LEGEND,
    PAD_BOX_COLOR,
    PITCH_MARK_COLOR,
    draw_overlays,
)


def _has_color(frame: np.ndarray, color: tuple[int, int, int]) -> bool:
    return bool(np.any(np.all(frame == color, axis=2)))


def test_overlay_legend_matches_current_marks():
    names = [name for name, _meaning in OVERLAY_LEGEND]
    assert names == [
        "Magenta Pad box",
        "Orange Bat box",
        "Cyan ball ring",
        "Pitch label",
        "Impact label",
        "Ball trail",
    ]

    root = Path(__file__).resolve().parent.parent
    guide = (root / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
    for name in names:
        assert name in guide
    assert "Cyan dot" not in guide
    assert "Red contour" not in guide

    frame = np.full((240, 320, 3), 30, dtype=np.uint8)
    result = HybridResult(
        ball_x=160,
        ball_y=120,
        ball_source="flight",
        ball_confidence=0.9,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=[],
        pad_sighting=PadSighting(
            found=True,
            pad_box=(40, 80, 36, 70),
            bat_box=(90, 70, 28, 50),
        ),
        frame_index=4,
    )
    state = DRSState()
    state.pitch_point = (150, 180)
    state.impact_point = (200, 150)
    state.contact_kind = "pad"
    state.trajectory_points = [(120.0, 100.0), (140.0, 110.0), (160.0, 120.0)]
    config = load_config(root / "config" / "default.yaml")
    drawn = draw_overlays(frame, result, state, config)

    assert _has_color(drawn, PAD_BOX_COLOR)
    assert _has_color(drawn, BAT_BOX_COLOR)
    assert _has_color(drawn, BALL_RING_COLOR)
    assert _has_color(drawn, PITCH_MARK_COLOR)
    assert _has_color(drawn, IMPACT_MARK_COLOR)
    # Trail uses cyan shades, not the old legend marks.
    assert np.any((drawn[:, :, 1] > 90) & (drawn[:, :, 2] > 90) & (drawn[:, :, 0] == 0))
