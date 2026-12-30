"""Calibration window shows the next stump name and the click order."""

import numpy as np

from drs.ui.calibrate_stumps import (
    StumpCalibrationUI,
    next_stump_name,
    stump_click_order_text,
    stump_click_prompt,
)


def test_calibration_window_shows_next_stump_and_order():
    order = stump_click_order_text()
    assert "1 striker off" in order
    assert "2 striker leg" in order
    assert "3 bowler off" in order
    assert "4 bowler leg" in order

    assert next_stump_name(0) == "striker off"
    assert next_stump_name(1) == "striker leg"
    assert "Next: striker off" in stump_click_prompt(0)
    assert "Next: bowler leg" in stump_click_prompt(3)
    assert order in stump_click_prompt(0)

    frame = np.full((180, 320, 3), 40, dtype=np.uint8)
    ui = StumpCalibrationUI(frame)
    assert not np.array_equal(ui.display[:36], ui.view[:36])

    ui.points.append((20, 40))
    ui.display = ui.view.copy()
    ui._paint_prompt()
    assert next_stump_name(len(ui.points)) == "striker leg"
    assert "Next: striker leg" in stump_click_prompt(len(ui.points))
