"""Pitch geometry and green-mat vs soil surface tests."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from drs.fusion.calibration import (
    PITCH_TO_STUMP_WIDTH,
    StumpPoints,
    corridor_bounds_at_y,
    pitch_bounds_at_y,
    pitch_strip_polygon,
)
from drs.config import DRSConfig
from drs.detectors.hybrid import HybridResult
from drs.state import DRSState
from drs.ui.display import draw_overlays
from pitch import (
    SURFACE_GREEN_MAT,
    SURFACE_SOIL,
    classify_pitch_surface,
    detect_pitch_surface,
    green_mat_mask,
    pitch,
    soil_mask,
)


def _stumps() -> StumpPoints:
    # Narrow corridor so the 10 ft strip still fits inside a 640 px frame.
    return StumpPoints(
        striker_off=(308, 80),
        striker_leg=(332, 80),
        bowler_off=(305, 300),
        bowler_leg=(335, 300),
    )


def _green_mat_frame(width: int = 640, height: int = 360) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (130, 132, 128)  # gray floor
    # Wide green mat, wider than the 10 ft strip.
    cv2.rectangle(frame, (40, 60), (600, 320), (70, 140, 75), -1)
    return frame


def _soil_frame(width: int = 640, height: int = 360) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (50, 120, 55)  # grass outfield
    cv2.rectangle(frame, (230, 40), (410, 330), (70, 130, 175), -1)  # tan soil
    return frame


def _washed_mat_frame(width: int = 640, height: int = 480) -> np.ndarray:
    """Dim indoor net: washed-out green mat, beige net at the top, pale floor lines."""
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = (122, 124, 125)  # gray floor
    cv2.rectangle(frame, (0, 0), (width - 1, 70), (111, 124, 127), -1)  # beige net
    cv2.rectangle(frame, (80, 160), (560, 340), (107, 115, 104), -1)  # washed mat
    cv2.line(frame, (40, 400), (600, 400), (131, 132, 134), 3)  # floor line
    cv2.line(frame, (40, 440), (600, 440), (131, 132, 134), 3)
    return frame


def _washed_stumps() -> StumpPoints:
    return StumpPoints(
        striker_off=(308, 180),
        striker_leg=(332, 180),
        bowler_off=(305, 330),
        bowler_leg=(335, 330),
    )


def test_pitch_is_ten_feet_with_stumps_in_the_middle():
    stumps = _stumps()
    for y in (80, 190, 300):
        cmin, cmax = corridor_bounds_at_y(stumps, y)
        pmin, pmax = pitch_bounds_at_y(stumps, y)
        corridor_w = cmax - cmin
        pitch_w = pmax - pmin
        corridor_cx = 0.5 * (cmin + cmax)
        pitch_cx = 0.5 * (pmin + pmax)
        assert pitch_cx == pytest.approx(corridor_cx, abs=1e-6)
        assert pitch_w == pytest.approx(corridor_w * PITCH_TO_STUMP_WIDTH, rel=1e-6)
        # Equal margin left and right of the stump corridor.
        assert (cmin - pmin) == pytest.approx(pmax - cmax, abs=1e-6)


def test_pitch_strip_polygon_follows_perspective():
    stumps = _stumps()
    poly = pitch_strip_polygon(stumps, 80, 300, frame_w=640, frame_h=360)
    top_w = int(poly[1][0][0] - poly[0][0][0])
    bot_w = int(poly[2][0][0] - poly[3][0][0])
    assert bot_w > top_w
    mid_y = 190
    pmin, pmax = pitch_bounds_at_y(stumps, mid_y)
    assert pmin < 320 < pmax
    assert top_w < 640
    assert bot_w < 640


def test_green_mat_mask_keeps_mat_and_drops_gray_floor():
    frame = _green_mat_frame()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = green_mat_mask(hsv)
    assert mask[180, 320] > 0
    assert mask[10, 10] == 0
    assert classify_pitch_surface(frame, area_min=200) == SURFACE_GREEN_MAT
    contours, surface = detect_pitch_surface(frame, area_min=1000)
    assert surface == SURFACE_GREEN_MAT
    assert contours
    assert cv2.contourArea(contours[0]) > 1000


def test_soil_mask_keeps_soil_strip_and_drops_grass():
    frame = _soil_frame()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = soil_mask(hsv)
    assert mask[180, 320] > 0
    assert mask[180, 40] == 0
    assert classify_pitch_surface(frame, area_min=200) == SURFACE_SOIL
    contours, surface = detect_pitch_surface(frame, area_min=1000)
    assert surface == SURFACE_SOIL
    assert contours
    x, y, w, h = cv2.boundingRect(contours[0])
    assert w < frame.shape[1] * 0.6
    assert x > 100


def test_calibrated_pitch_uses_corridor_not_wide_mat_blob():
    frame = _green_mat_frame()
    stumps = _stumps()
    contours = pitch(frame, area_min=1000, stump_points=stumps)
    assert len(contours) == 1
    contour = contours[0]
    y = 190
    pmin, pmax = pitch_bounds_at_y(stumps, y)
    # Anchored strip stays near the 10 ft bounds, not the full mat (x=40..600).
    assert cv2.pointPolygonTest(contour, (int(pmin) + 3, y), False) >= 0
    assert cv2.pointPolygonTest(contour, (int(pmax) - 3, y), False) >= 0
    assert cv2.pointPolygonTest(contour, (int(pmin) - 12, y), False) < 0
    assert cv2.pointPolygonTest(contour, (int(pmax) + 12, y), False) < 0
    # A point on the mat but outside the 10 ft strip is not on the pitch.
    assert cv2.pointPolygonTest(contour, (60, y), False) < 0
    # Stump centre is on the pitch.
    assert cv2.pointPolygonTest(contour, (320, y), False) >= 0


def test_uncalibrated_pitch_still_finds_green_mat_surface():
    frame = _green_mat_frame()
    contours = pitch(frame, area_min=1000)
    assert contours
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    assert w > 400
    assert classify_pitch_surface(frame, area_min=200) == SURFACE_GREEN_MAT


def _read_frame(path: Path, index: int = 0):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok or frame is None:
        return None
    return frame


def test_real_8k_clip_pitch_covers_stump_strip_not_full_width_blob():
    root = Path(__file__).resolve().parent.parent
    video = root / "lbw.mp4"
    if not video.is_file():
        pytest.skip("lbw.mp4 not present")
    frame = _read_frame(video, 0)
    assert frame is not None
    stumps = StumpPoints(
        striker_off=(2226, 2953),
        striker_leg=(2438, 2997),
        bowler_off=(2166, 4936),
        bowler_leg=(2397, 4936),
    )
    small = cv2.resize(frame, (1512, 2688), interpolation=cv2.INTER_AREA)
    sx = frame.shape[1] / small.shape[1]
    sy = frame.shape[0] / small.shape[0]
    small_stumps = StumpPoints(
        striker_off=(int(round(2226 / sx)), int(round(2953 / sy))),
        striker_leg=(int(round(2438 / sx)), int(round(2997 / sy))),
        bowler_off=(int(round(2166 / sx)), int(round(4936 / sy))),
        bowler_leg=(int(round(2397 / sx)), int(round(4936 / sy))),
    )
    assert classify_pitch_surface(small, area_min=400) == SURFACE_GREEN_MAT
    contours = pitch(small, area_min=2000, stump_points=small_stumps)
    assert contours
    contour = contours[0]
    y = int(round(4000 / sy))
    pmin, pmax = pitch_bounds_at_y(small_stumps, y)
    assert cv2.pointPolygonTest(contour, (int(pmin) + 4, y), False) >= 0
    assert cv2.pointPolygonTest(contour, (int(pmax) - 4, y), False) >= 0
    assert cv2.pointPolygonTest(contour, (int(pmin) - 20, y), False) < 0
    assert cv2.pointPolygonTest(contour, (int(pmax) + 20, y), False) < 0
    # Must not be the old full-width blob.
    assert (pmax - pmin) < small.shape[1] * 0.85
    cx = 0.5 * (pmin + pmax)
    assert cv2.pointPolygonTest(contour, (int(cx), y), False) >= 0
    # Far left of the frame is mat or floor, not the 10 ft strip.
    assert cv2.pointPolygonTest(contour, (20, y), False) < 0


def test_overlay_draws_four_corner_pitch_box():
    frame = _green_mat_frame()
    stumps = _stumps()
    contours = pitch(frame, area_min=1000, stump_points=stumps)
    assert contours
    result = HybridResult(
        ball_x=0,
        ball_y=0,
        ball_source="none",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=contours,
    )
    cfg = DRSConfig(pitch_area_min=1000, batsman_area_min=5000)
    out = draw_overlays(frame, result, DRSState(), cfg, stumps)
    green = (out[:, :, 1] > 200) & (out[:, :, 0] < 80) & (out[:, :, 2] < 80)
    assert int(green.sum()) > 200
    y = 190
    pmin, pmax = pitch_bounds_at_y(stumps, y)
    # The drawn outline sits on the 10 ft edges, not only on the frame border.
    assert green[y, max(0, int(pmin) - 1) : int(pmin) + 3].any()
    assert green[y, int(pmax) - 2 : min(frame.shape[1], int(pmax) + 3)].any()


def test_eight_k_pitch_outline_stays_visible_when_scaled_down():
    """A 2 px line on an 8K frame vanishes after the review window scales it."""
    frame = np.zeros((7680, 4320, 3), dtype=np.uint8)
    frame[:, :] = (32, 90, 48)
    stumps = StumpPoints(
        striker_off=(2226, 2953),
        striker_leg=(2438, 2997),
        bowler_off=(2166, 4936),
        bowler_leg=(2397, 4936),
    )
    contour = pitch_strip_polygon(stumps, 2953, 4936, frame_w=4320, frame_h=7680)
    result = HybridResult(
        ball_x=0,
        ball_y=0,
        ball_source="none",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=[contour],
    )
    cfg = DRSConfig(pitch_area_min=50000)
    out = draw_overlays(frame, result, DRSState(), cfg, stumps)
    small = cv2.resize(out, (540, 960), interpolation=cv2.INTER_AREA)
    green = (small[:, :, 1] > 160) & (small[:, :, 1] > small[:, :, 0] + 30) & (small[:, :, 1] > small[:, :, 2] + 30)
    assert int(green.sum()) > 400


def test_washed_out_mat_is_green_not_soil():
    frame = _washed_mat_frame()
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = green_mat_mask(hsv, frame)
    assert mask[250, 320] > 0
    assert mask[20, 320] == 0
    assert mask[400, 320] == 0
    assert classify_pitch_surface(frame, area_min=200) == SURFACE_GREEN_MAT


def test_beige_net_and_floor_lines_do_not_stretch_pitch_to_frame():
    frame = _washed_mat_frame()
    stumps = _washed_stumps()
    contours = pitch(frame, area_min=800, stump_points=stumps)
    assert len(contours) == 1
    contour = contours[0]
    _x, y, _w, h = cv2.boundingRect(contour)
    assert y > 40
    assert y + h < frame.shape[0] - 40
    assert h < frame.shape[0] * 0.7
    # Stump centre stays on the strip; the beige net does not.
    assert cv2.pointPolygonTest(contour, (320, 250), False) >= 0
    assert cv2.pointPolygonTest(contour, (320, 20), False) < 0
    assert cv2.pointPolygonTest(contour, (320, 440), False) < 0


def test_playing_clip_pitch_box_stays_around_calibrated_stumps():
    video = Path(r"C:\Users\Laptop\Desktop\Test Videos\20261219_142848.mp4")
    if not video.is_file():
        pytest.skip("playing clip not present")
    frame = _read_frame(video, 0)
    assert frame is not None
    stumps = StumpPoints(
        striker_off=(619, 898),
        striker_leg=(683, 917),
        bowler_off=(608, 1178),
        bowler_leg=(690, 1184),
    )
    assert classify_pitch_surface(frame, area_min=400) == SURFACE_GREEN_MAT
    contours = pitch(frame, area_min=2000, stump_points=stumps)
    assert contours
    contour = contours[0]
    x, y, w, h = cv2.boundingRect(contour)
    assert y > 100
    assert y + h < frame.shape[0] - 100
    assert h < frame.shape[0] * 0.5
    assert w < frame.shape[1]
    cy = 1040
    assert cv2.pointPolygonTest(contour, (650, cy), False) >= 0
    result = HybridResult(
        ball_x=0,
        ball_y=0,
        ball_source="none",
        ball_confidence=0.0,
        ball_overlay=None,
        batsman_contours=[],
        yolo_person=None,
        pitch_contours=contours,
    )
    cfg = DRSConfig(pitch_area_min=50000)
    out = draw_overlays(frame, result, DRSState(), cfg, stumps)
    green = (out[:, :, 1] > 200) & (out[:, :, 0] < 80) & (out[:, :, 2] < 80)
    assert int(green.sum()) > 400
