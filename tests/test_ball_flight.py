import numpy as np

from drs.detectors.ball_flight import BallFlightTracker
from drs.detectors.hybrid import HybridDetector


def _paint_ball(frame: np.ndarray, cx: int, cy: int, radius: int = 6) -> None:
    yy, xx = np.ogrid[: frame.shape[0], : frame.shape[1]]
    frame[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius] = (18, 18, 28)


def _blank(height: int = 240, width: int = 360) -> np.ndarray:
    frame = np.full((height, width, 3), 210, dtype=np.uint8)
    frame[:, :] = (186, 196, 188)
    return frame


def test_flight_follows_a_small_moving_ball():
    tracker = BallFlightTracker(use_yolo=False)
    hits = []
    for i in range(12):
        frame = _blank()
        cx = 28 + i * 26
        cy = 36 + i * 18
        _paint_ball(frame, cx, cy)
        found = tracker.update(frame)
        if found is not None:
            hits.append((found, (cx, cy)))

    assert len(hits) >= 5
    for found, expected in hits:
        assert abs(found[0] - expected[0]) <= 10
        assert abs(found[1] - expected[1]) <= 10


def test_flight_ignores_a_static_mark():
    tracker = BallFlightTracker(use_yolo=False)
    found_any = False
    for _ in range(12):
        frame = _blank()
        frame[40:54, 70:84] = (18, 18, 28)
        found_any = tracker.update(frame) is not None or found_any
    assert not found_any


def test_flight_stays_empty_when_nothing_moves():
    tracker = BallFlightTracker(use_yolo=False)
    hits = 0
    for _ in range(10):
        if tracker.update(_blank()) is not None:
            hits += 1
    assert hits == 0


def test_flight_coasts_through_a_short_miss():
    tracker = BallFlightTracker(use_yolo=False)
    coast = []
    locked = False
    for i in range(12):
        frame = _blank()
        cx = 24 + i * 26
        cy = 30 + i * 16
        visible = i < 9
        if visible:
            _paint_ball(frame, cx, cy)
        found = tracker.update(frame)
        if found is not None:
            locked = True
        if locked and not visible and found is not None:
            coast.append((found, (cx, cy)))

    assert locked
    assert len(coast) >= 2
    for found, expected in coast:
        assert abs(found[0] - expected[0]) <= 28
        assert abs(found[1] - expected[1]) <= 28


def test_flight_does_not_lock_onto_slow_drift():
    tracker = BallFlightTracker(use_yolo=False)
    hits = 0
    for i in range(14):
        frame = _blank()
        _paint_ball(frame, 40 + i * 4, 80 + i * 3, radius=7)
        if tracker.update(frame) is not None:
            hits += 1
    assert hits == 0


def test_flight_keeps_the_ball_after_a_bounce():
    tracker = BallFlightTracker(use_yolo=False)
    hits = []
    positions = []
    for i in range(8):
        positions.append((28 + i * 26, 36 + i * 16))
    # Pitch, then the ball turns back and slows toward the batsman.
    bx, by = positions[-1]
    for i in range(1, 7):
        positions.append((bx + i * 8, by - i * 10))
    for i, (cx, cy) in enumerate(positions):
        frame = _blank()
        _paint_ball(frame, cx, cy)
        found = tracker.update(frame)
        if found is not None:
            hits.append((i, found, (cx, cy)))

    late = [item for item in hits if item[0] >= 8]
    assert len(late) >= 4
    for _i, found, expected in late:
        assert abs(found[0] - expected[0]) <= 12
        assert abs(found[1] - expected[1]) <= 12


def test_flight_keeps_a_slow_ball_on_the_mat():
    tracker = BallFlightTracker(use_yolo=False)
    hits = []
    positions = []
    for i in range(8):
        positions.append((24 + i * 26, 30 + i * 16))
    bx, by = positions[-1]
    for i in range(1, 8):
        positions.append((bx + i * 5, by + i * 3))
    for i, (cx, cy) in enumerate(positions):
        frame = _blank()
        _paint_ball(frame, cx, cy, radius=5)
        found = tracker.update(frame)
        if found is not None:
            hits.append((i, found, (cx, cy)))

    late = [item for item in hits if item[0] >= 9]
    assert len(late) >= 4
    for _i, found, expected in late:
        assert abs(found[0] - expected[0]) <= 12
        assert abs(found[1] - expected[1]) <= 12


def test_flight_does_not_jump_from_the_mat_onto_a_pad():
    tracker = BallFlightTracker(use_yolo=False)
    hits = []
    positions = []
    for i in range(8):
        positions.append((28 + i * 26, 36 + i * 16))
    bx, by = positions[-1]
    for i in range(1, 6):
        positions.append((bx + i * 4, by - i * 6))
    for i, (cx, cy) in enumerate(positions):
        frame = _blank()
        _paint_ball(frame, cx, cy)
        if i >= 8:
            # A pad-like block sits above the ball after the bounce.
            frame[cy - 48 : cy - 18, cx - 10 : cx + 16] = (40, 40, 48)
        found = tracker.update(frame)
        if found is not None:
            hits.append((i, found, (cx, cy)))

    late = [item for item in hits if item[0] >= 8]
    assert len(late) >= 3
    for _i, found, expected in late:
        assert abs(found[0] - expected[0]) <= 12
        assert abs(found[1] - expected[1]) <= 12


def test_flight_follows_a_small_roll_after_the_ball_settles():
    tracker = BallFlightTracker(use_yolo=False)
    hits = []
    positions = []
    for i in range(8):
        positions.append((28 + i * 26, 36 + i * 16))
    bx, by = positions[-1]
    for i in range(1, 5):
        positions.append((bx + i * 3, by - i * 4))
    # The ball then sits, and rolls a few pixels toward the shoe.
    sx, sy = positions[-1]
    for _ in range(5):
        positions.append((sx, sy))
    positions.append((sx + 6, sy - 4))
    positions.append((sx + 7, sy - 3))
    for i, (cx, cy) in enumerate(positions):
        frame = _blank()
        _paint_ball(frame, cx, cy, radius=5)
        found = tracker.update(frame)
        if found is not None:
            hits.append((i, found, (cx, cy)))

    late = [item for item in hits if item[0] >= len(positions) - 2]
    assert len(late) == 2
    for _i, found, expected in late:
        assert abs(found[0] - expected[0]) <= 12
        assert abs(found[1] - expected[1]) <= 12


def test_flight_drops_when_a_shoe_covers_the_mat_ball():
    tracker = BallFlightTracker(use_yolo=False)
    hits = []
    positions = []
    for i in range(8):
        positions.append((28 + i * 26, 36 + i * 16))
    bx, by = positions[-1]
    for i in range(1, 5):
        positions.append((bx + i * 3, by - i * 3))
    sx, sy = positions[-1]
    for _ in range(6):
        positions.append((sx, sy))
    cover_from = len(positions)
    for _ in range(4):
        positions.append((sx, sy))
    for i, (cx, cy) in enumerate(positions):
        frame = _blank()
        if i < cover_from:
            _paint_ball(frame, cx, cy, radius=5)
        else:
            # A shoe-sized block covers the ball and the old rest point.
            frame[cy - 18 : cy + 22, cx - 8 : cx + 28] = (28, 28, 34)
        found = tracker.update(frame)
        hits.append((i, found))

    held = [item for item in hits if 10 <= item[0] < cover_from and item[1] is not None]
    assert len(held) >= 4
    covered = [item for item in hits if item[0] >= cover_from + 1]
    assert covered
    assert all(item[1] is None for item in covered)


def test_flight_idle_frames_before_delivery_stay_empty():
    tracker = BallFlightTracker(use_yolo=False)
    early = 0
    for _ in range(8):
        if tracker.update(_blank()) is not None:
            early += 1
    hits = 0
    for i in range(10):
        frame = _blank()
        _paint_ball(frame, 30 + i * 26, 34 + i * 16)
        if tracker.update(frame) is not None:
            hits += 1
    assert early == 0
    assert hits >= 4


def test_color_mode_uses_the_flight_tracker():
    detector = HybridDetector(
        detection_mode="color",
        hsv_values={"hmin": 10, "smin": 44, "vmin": 192, "hmax": 125, "smax": 114, "vmax": 255},
        rgb_lower=np.array([112, 0, 181]),
        rgb_upper=np.array([255, 255, 255]),
        canny1=100,
        canny2=200,
        detection_scale=1.0,
    )
    hits = []
    for i in range(12):
        frame = _blank(360, 480)
        # A bright patch the old HSV rule could grab, standing still.
        frame[20:48, 20:48] = (230, 230, 230)
        cx = 40 + i * 28
        cy = 50 + i * 18
        _paint_ball(frame, cx, cy)
        result = detector.process(frame)
        if result.ball_x or result.ball_y:
            hits.append((result, (cx, cy)))

    assert len(hits) >= 4
    for result, expected in hits:
        assert result.ball_source == "tracker"
        assert abs(result.ball_x - expected[0]) <= 12
        assert abs(result.ball_y - expected[1]) <= 12
