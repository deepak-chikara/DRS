"""Overlay caption lists marks that are actually present on the frame."""

from pathlib import Path

from drs.detectors.hybrid import HybridResult
from drs.detectors.pad_detector import PadSighting
from drs.state import DRSState
from drs.ui.display import overlay_frame_caption, present_overlay_marks


def _result(**kwargs) -> HybridResult:
    values = dict(
        ball_x=0,
        ball_y=0,
        ball_source="",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=[],
        frame_index=12,
        ball_frame_index=12,
        pad_frame_index=12,
        pitch_frame_index=12,
    )
    values.update(kwargs)
    return HybridResult(**values)


def test_caption_lists_only_marks_that_are_present():
    empty = _result()
    state = DRSState()
    assert present_overlay_marks(empty, state) == []
    assert overlay_frame_caption(empty, state) == "Frame 12"
    assert "ball/bat/pad/pitch" not in overlay_frame_caption(empty, state)

    ball_only = _result(ball_x=80, ball_y=90)
    assert overlay_frame_caption(ball_only, state) == "Frame 12 ball"

    pad_and_bat = _result(
        pad_sighting=PadSighting(
            found=True,
            pad_box=(10, 20, 16, 30),
            bat_box=(30, 18, 12, 22),
        )
    )
    assert overlay_frame_caption(pad_and_bat, state) == "Frame 12 bat/pad"

    state.pitch_point = (40, 70)
    full = _result(
        ball_x=80,
        ball_y=90,
        pad_sighting=PadSighting(
            found=True,
            pad_box=(10, 20, 16, 30),
            bat_box=(30, 18, 12, 22),
        ),
    )
    assert overlay_frame_caption(full, state) == "Frame 12 ball/bat/pad/pitch"

    source = Path(__file__).resolve().parent.parent / "drs" / "ui" / "display.py"
    text = source.read_text(encoding="utf-8")
    assert 'label += " ball/bat/pad/pitch"' not in text
