"""Dual view marks which half is end-on and which is leg-side."""

import numpy as np
from PySide6.QtWidgets import QApplication

from drs.app.dual_video_widget import DualVideoWidget
from drs.fusion.dual_display import (
    END_ON_PANEL_LABEL,
    LEG_SIDE_PANEL_LABEL,
    compose_dual_panels,
)


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_dual_view_marks_end_on_and_leg_side():
    _app()
    widget = DualVideoWidget()
    try:
        assert widget._end_on_mark.text() == f"Left: {END_ON_PANEL_LABEL}"
        assert widget._leg_side_mark.text() == f"Right: {LEG_SIDE_PANEL_LABEL}"
        assert "End-on" in widget._end_on_mark.text()
        assert "Leg-side" in widget._leg_side_mark.text()
    finally:
        widget.close()

    end_on = np.full((40, 60, 3), 30, dtype=np.uint8)
    leg_side = np.full((40, 60, 3), 80, dtype=np.uint8)
    composed = compose_dual_panels(end_on, leg_side, sync_ok=True, sync_ms=12)
    # The role labels sit on the top bar, left half then right half.
    assert composed.shape[0] > end_on.shape[0]
    left_bar = composed[:28, :60]
    right_bar = composed[:28, 64:]
    assert np.any(left_bar != 24)
    assert np.any(right_bar != 24)
    assert END_ON_PANEL_LABEL.startswith("End-on")
    assert LEG_SIDE_PANEL_LABEL.startswith("Leg-side")
