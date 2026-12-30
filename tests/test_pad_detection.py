"""Pad sighting, bat-or-pad contact, and in-line checks."""

from pathlib import Path

import cv2
import numpy as np

from drs.config import DRSConfig
from drs.decision.events import EventDetector
from drs.decision.verdict import VerdictEngine
from drs.detectors.hybrid import HybridDetector
from drs.detectors.pad_detector import (
    PadDetector,
    PadSighting,
    box_contour,
    corridor_drawable,
)
from drs.fusion.calibration import StumpPoints
from drs.state import DRSState


def _stumps() -> StumpPoints:
    return StumpPoints(
        striker_off=(280, 250),
        striker_leg=(360, 250),
        bowler_off=(270, 330),
        bowler_leg=(370, 330),
    )


def _pad_frame(
    *,
    pad: bool = True,
    bat: bool = False,
    curtain: bool = True,
    ball: tuple[int, int] | None = None,
) -> np.ndarray:
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    frame[:, :] = (36, 92, 50)
    if curtain:
        frame[40:250, 180:460] = (210, 210, 214)
    # Crease figure: shirt, then strapped pads in front of the stumps.
    if pad:
        frame[118:168, 292:348] = (150, 90, 40)
        frame[168:248, 286:354] = (228, 228, 232)
        for y in (180, 196, 212, 228):
            cv2.line(frame, (288, y), (352, y), (30, 30, 30), 2)
        cv2.line(frame, (320, 170), (320, 246), (50, 50, 50), 1)
        frame[246:258, 292:318] = (20, 20, 20)
        frame[246:258, 322:348] = (20, 20, 20)
    if bat:
        cv2.rectangle(frame, (248, 150), (268, 246), (40, 90, 150), -1)
        cv2.rectangle(frame, (252, 142), (264, 156), (30, 30, 30), -1)
    so, sl, bo, bl = (280, 250), (360, 250), (270, 330), (370, 330)
    cv2.line(frame, so, bo, (40, 180, 220), 2)
    cv2.line(frame, sl, bl, (40, 180, 220), 2)
    if ball is not None:
        cv2.circle(frame, ball, 6, (18, 18, 28), -1)
    return frame


def _sighting(
    pad_box=(286, 168, 68, 80),
    bat_box=None,
    *,
    found=True,
    in_front=True,
    fits=True,
) -> PadSighting:
    return PadSighting(
        found=found,
        pad_box=pad_box if found else None,
        bat_box=bat_box,
        batsman_box=(280, 110, 80, 150) if found else None,
        pad_contour=box_contour(pad_box) if found else None,
        confidence=0.8,
        in_front_of_wicket=in_front,
        corridor_fits=fits,
        source="test",
    )


def _detector() -> EventDetector:
    return EventDetector(
        DRSConfig(
            delivery_motion_min_px=4,
            delivery_motion_frames=2,
            impact_distance_px=15,
            pitch_area_min=1000,
        )
    )


def _step_ball(state: DRSState, x: int, y: int) -> None:
    state.update_ball_prev()
    state.ball.x = x
    state.ball.y = y
    state.update_ball_diff()


def test_empty_frame_has_no_pad():
    detector = PadDetector(use_yolo=False)
    frame = np.full((360, 640, 3), 40, dtype=np.uint8)
    sighting = detector.detect(frame, _stumps())
    assert not sighting.found


def test_curtain_alone_is_not_a_pad():
    detector = PadDetector(use_yolo=False)
    sighting = detector.detect(_pad_frame(pad=False, curtain=True), _stumps())
    assert not sighting.found


def test_pad_is_sighted_in_front_of_the_wicket():
    detector = PadDetector(use_yolo=False)
    sighting = detector.detect(_pad_frame(pad=True), _stumps())
    assert sighting.found
    assert sighting.pad_box is not None
    assert sighting.in_front_of_wicket
    px, py, pw, ph = sighting.pad_box
    assert 250 <= px <= 340
    assert py + ph >= 230


def test_pad_is_not_marked_on_every_blank_frame():
    detector = PadDetector(use_yolo=False)
    marks = 0
    blank = np.full((360, 640, 3), 36, dtype=np.uint8)
    for _ in range(8):
        if detector.detect(blank, _stumps()).found:
            marks += 1
    assert marks == 0


def test_bounce_without_pitch_latch_can_still_review():
    events = _detector()
    state = DRSState()
    sighting = _sighting(bat_box=(248, 150, 22, 96))
    # Down the pitch, bounce, then the ball vanishes near the batsman.
    path = [(320, 160), (320, 190), (320, 230), (320, 210), (318, 200)]
    for x, y in path:
        _step_ball(state, x, y)
        events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    _step_ball(state, 0, 0)
    events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.contact_kind in ("review", "bat", "pad")


def test_flying_ball_before_pitch_is_not_contact():
    events = _detector()
    state = DRSState()
    sighting = _sighting(bat_box=(248, 150, 80, 40))
    path = [(300, 160), (280, 175), (262, 190), (258, 200)]
    for x, y in path:
        _step_ball(state, x, y)
        events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.contact_kind == ""
    assert state.pad_detected is False


def test_ball_jump_alone_does_not_mark_pad():
    events = _detector()
    state = DRSState()
    for y, y_prev in ((200, 190), (210, 200), (180, 210), (140, 180)):
        _step_ball(state, 320, y)
        state.ball.y_prev = y_prev
        state.ball.prev_y_diff = y - y_prev
        events.process_frame(state, [], [], pad_sighting=PadSighting(), stump_points=_stumps())
    assert state.pad_detected is False
    assert state.contact_kind == ""
    assert state.pad_sighted is False


def test_settled_ball_beside_the_pad_is_not_contact():
    events = _detector()
    state = DRSState()
    sighting = _sighting()
    # Latch a delivery, then hold the ball on the mat below the pad face.
    path = [(400, 180), (400, 210), (400, 250), (400, 268), (400, 268), (400, 268), (400, 268)]
    state.pitch_point = (400, 250)
    for x, y in path:
        _step_ball(state, x, y)
        events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.pad_detected is False
    assert state.contact_kind != "pad"
    _step_ball(state, 0, 0)
    events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.contact_kind != "review"
    assert state.pad_detected is False


def test_ball_on_pad_face_is_pad_contact():
    events = _detector()
    state = DRSState()
    sighting = _sighting(bat_box=(240, 150, 22, 90))
    path = [(320, 170), (320, 190), (320, 210), (322, 220)]
    state.pitch_point = (320, 200)
    for x, y in path:
        _step_ball(state, x, y)
        events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.contact_kind == "pad"
    assert state.pad_detected is True
    engine = VerdictEngine(DRSConfig())
    state.ball.confidence = 0.9
    state.ball.source = "tracker"
    state.trajectory_pitch_points = [(0.5, 0.8), (0.5, 0.6), (0.5, 0.4), (0.5, 0.3), (0.5, 0.2)]
    engine.evaluate(state, _stumps())
    assert state.verdict == "OUT"


def test_ball_on_bat_first_is_not_pad():
    events = _detector()
    state = DRSState()
    sighting = _sighting(bat_box=(248, 150, 22, 96))
    path = [(300, 160), (280, 175), (262, 190), (258, 200)]
    state.pitch_point = (300, 180)
    for x, y in path:
        _step_ball(state, x, y)
        events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.contact_kind == "bat"
    assert state.pad_detected is False
    engine = VerdictEngine(DRSConfig())
    state.ball.confidence = 0.9
    state.ball.source = "tracker"
    state.trajectory_pitch_points = [(0.5, 0.8), (0.5, 0.6), (0.5, 0.4), (0.5, 0.3), (0.5, 0.2)]
    engine.evaluate(state, _stumps())
    assert state.verdict == "NOT OUT"
    assert "bat" in state.verdict_reason.lower()


def test_unclear_bat_or_pad_is_review():
    events = _detector()
    state = DRSState()
    # Bat overlaps the pad face, so first contact cannot be separated.
    sighting = _sighting(pad_box=(286, 168, 68, 80), bat_box=(292, 176, 50, 60))
    path = [(320, 160), (320, 180), (320, 200), (318, 205)]
    state.pitch_point = (320, 190)
    for x, y in path:
        _step_ball(state, x, y)
        events.process_frame(state, [], [], pad_sighting=sighting, stump_points=_stumps(), frame_shape=(360, 640))
    assert state.contact_kind == "review"
    engine = VerdictEngine(DRSConfig())
    engine.evaluate(state, _stumps())
    assert state.verdict == "REVIEW"


def test_pad_outside_corridor_is_not_out():
    state = DRSState()
    state.pad_detected = True
    state.pad_sighted = True
    state.corridor_fits_pad = True
    state.contact_kind = "pad"
    state.impact_point = (250, 220)
    state.ball.x = 250
    state.ball.y = 220
    state.bat_leg = 248
    state.ball.confidence = 0.9
    state.ball.source = "tracker"
    state.trajectory_pitch_points = [(0.2, 0.8), (0.2, 0.6), (0.2, 0.4), (0.2, 0.3), (0.2, 0.2)]
    VerdictEngine(DRSConfig()).evaluate(state, _stumps())
    assert state.verdict == "NOT OUT"


def test_corridor_mismatch_is_review():
    state = DRSState()
    state.pad_detected = True
    state.pad_sighted = True
    state.corridor_fits_pad = False
    state.contact_kind = "pad"
    state.impact_point = (320, 220)
    state.ball.x = 320
    state.ball.y = 220
    state.bat_leg = 248
    state.ball.confidence = 0.9
    state.ball.source = "tracker"
    state.trajectory_pitch_points = [(0.5, 0.8), (0.5, 0.6), (0.5, 0.4), (0.5, 0.3), (0.5, 0.2)]
    VerdictEngine(DRSConfig()).evaluate(state, _stumps())
    assert state.verdict == "REVIEW"


def test_color_mode_does_not_use_the_rgb_batsman_mask():
    detector = HybridDetector(
        detection_mode="color",
        hsv_values={},
        rgb_lower=np.array([112, 0, 181]),
        rgb_upper=np.array([255, 255, 255]),
        canny1=100,
        canny2=200,
        detection_scale=1.0,
    )
    detector.set_stump_points(_stumps())
    # A bright curtain fills the old RGB window. It must not become a pad.
    frame = _pad_frame(pad=False, curtain=True)
    result = detector.process(frame)
    assert result.pad_sighting is not None
    assert result.pad_sighting.found is False
    assert result.batsman_contours == []


def test_bat_is_found_on_synthetic_blade():
    detector = PadDetector(use_yolo=False)
    sighting = detector.detect(_pad_frame(pad=True, bat=True), _stumps())
    assert sighting.found
    assert sighting.bat_box is not None
    bx, by, bw, bh = sighting.bat_box
    assert bh > bw
    assert bx < 300
    assert bx + bw < 340


def test_curtain_fold_beside_the_batsman_is_not_the_bat():
    frame = _pad_frame(pad=True, bat=True)
    # A wood-coloured fold to the right of the figure is not the blade in the hands.
    cv2.rectangle(frame, (400, 130), (428, 230), (40, 90, 150), -1)
    sighting = PadDetector(use_yolo=False).detect(frame, _stumps())
    assert sighting.found
    assert sighting.bat_box is not None
    bx, _by, bw, _bh = sighting.bat_box
    assert bx + bw < 390


def test_pale_blade_in_the_hands_is_the_bat():
    frame = _pad_frame(pad=True, bat=False)
    # A pale blade held in front of the shirt, not a wood post beside the figure.
    cv2.rectangle(frame, (250, 128), (286, 168), (150, 145, 138), -1)
    cv2.rectangle(frame, (400, 130), (428, 230), (40, 90, 150), -1)
    sighting = PadDetector(use_yolo=False).detect(frame, _stumps())
    assert sighting.found
    assert sighting.bat_box is not None
    bx, by, bw, bh = sighting.bat_box
    assert bx < 310
    assert by < 190
    assert bx + bw < 390


def test_mismatched_corridor_is_not_drawn_on_the_wrong_frame():
    stumps = StumpPoints((619, 898), (683, 917), (608, 1178), (690, 1184))
    sighting = _sighting(fits=False)
    assert corridor_drawable(stumps, 1080, 1920, _sighting(fits=True))
    assert not corridor_drawable(stumps, 4320, 7680, sighting)
    assert not corridor_drawable(stumps, 1080, 1920, sighting)


def test_real_clip_pad_sighting_if_present():
    clip = Path(r"C:/Users/Laptop/Desktop/Test Videos/20261219_142848.mp4")
    if not clip.is_file():
        return
    cap = cv2.VideoCapture(str(clip))
    frame = None
    for _ in range(1):
        ok, frame = cap.read()
        assert ok
    cap.release()
    stumps = StumpPoints((619, 898), (683, 917), (608, 1178), (690, 1184))
    sighting = PadDetector(use_yolo=True).detect(frame, stumps)
    assert sighting.found
    assert sighting.pad_box is not None
    assert sighting.in_front_of_wicket
