import numpy as np

from drs.detectors.sightscreen import SightScreenTracker


def test_sightscreen_follows_a_dark_ball_on_white():
    tracker = SightScreenTracker()
    hits = []
    for i in range(16):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        if i >= 4:
            cx = 36 + (i - 4) * 16
            cy = 48 + (i - 4) * 12
            yy, xx = np.ogrid[:240, :320]
            frame[(yy - cy) ** 2 + (xx - cx) ** 2 <= 36] = (20, 20, 30)
        found = tracker.update(frame)
        if found is not None:
            hits.append((i, found, (cx, cy)))

    assert len(hits) >= 4
    for _i, found, expected in hits:
        assert abs(found[0] - expected[0]) <= 8
        assert abs(found[1] - expected[1]) <= 8


def test_sightscreen_ignores_a_static_mark():
    tracker = SightScreenTracker()
    found_any = False
    for _ in range(12):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        frame[40:52, 70:82] = (20, 20, 30)
        found_any = tracker.update(frame) is not None or found_any
    assert not found_any


def _paint_ball(frame: np.ndarray, cx: int, cy: int, radius: int = 6) -> None:
    yy, xx = np.ogrid[: frame.shape[0], : frame.shape[1]]
    frame[(yy - cy) ** 2 + (xx - cx) ** 2 <= radius * radius] = (20, 20, 30)


def test_sightscreen_keeps_the_ball_beside_a_moving_batsman():
    tracker = SightScreenTracker()
    hits = []
    for i in range(14):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        if i >= 1:
            cx = 30 + (i - 1) * 14
            cy = 40 + (i - 1) * 10
            _paint_ball(frame, cx, cy, radius=5)
            if i >= 7:
                # Large moving body 15px from the ball center. The old gap
                # filter dropped the ball here.
                rect_x = cx + 15
                rect_y = cy - 20
                frame[rect_y : rect_y + 50, rect_x : rect_x + 60] = (12, 12, 16)
            found = tracker.update(frame)
            if found is not None:
                hits.append((i, found, (cx, cy)))

    assert len(hits) >= 6
    for i, found, expected in hits:
        if i < 7:
            continue
        assert abs(found[0] - expected[0]) <= 18
        assert abs(found[1] - expected[1]) <= 18


def test_sightscreen_coasts_through_a_short_occlusion():
    tracker = SightScreenTracker()
    last = None
    coast = []
    for i in range(12):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        visible = i < 8
        cx = 28 + i * 14
        cy = 36 + i * 10
        if visible:
            _paint_ball(frame, cx, cy)
        found = tracker.update(frame)
        if visible and found is not None:
            last = found
        if not visible and found is not None:
            coast.append((found, (cx, cy)))

    assert last is not None
    assert len(coast) >= 2
    for found, expected in coast:
        assert abs(found[0] - expected[0]) <= 24
        assert abs(found[1] - expected[1]) <= 24


def test_sightscreen_stays_on_the_locked_ball():
    tracker = SightScreenTracker()
    locked_hits = []
    for i in range(16):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        if i >= 1:
            cx = 24 + (i - 1) * 12
            cy = 30 + (i - 1) * 9
            _paint_ball(frame, cx, cy)
        if i >= 8:
            # A second, longer flight must not steal the lock.
            ox = 30 + (i - 8) * 18
            oy = 170 + (i - 8) * 4
            _paint_ball(frame, ox, oy)
        found = tracker.update(frame)
        if i >= 8 and found is not None:
            locked_hits.append((found, (cx, cy), (ox, oy)))

    assert len(locked_hits) >= 4
    for found, ball, other in locked_hits:
        assert abs(found[0] - ball[0]) + abs(found[1] - ball[1]) < abs(found[0] - other[0]) + abs(
            found[1] - other[1]
        )


def test_sightscreen_follows_a_bounce_back_toward_the_batsman():
    tracker = SightScreenTracker()
    hits = []
    for i in range(14):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        if i >= 1:
            if i <= 8:
                cx = 40 + (i - 1) * 12
                cy = 36 + (i - 1) * 14
            else:
                cx = 40 + 7 * 12 - (i - 8) * 6
                cy = 36 + 7 * 14 - (i - 8) * 28
            _paint_ball(frame, cx, cy, radius=5)
            found = tracker.update(frame)
            if found is not None:
                hits.append((i, found, (cx, cy)))
        else:
            tracker.update(frame)

    late = [item for item in hits if item[0] >= 9]
    assert len(late) >= 3
    for _i, found, expected in late:
        assert abs(found[0] - expected[0]) <= 18
        assert abs(found[1] - expected[1]) <= 18


def test_sightscreen_does_not_jump_to_a_distant_object():
    tracker = SightScreenTracker()
    stray = []
    for i in range(18):
        frame = np.full((240, 320, 3), 230, dtype=np.uint8)
        if 1 <= i <= 8:
            _paint_ball(frame, 30 + (i - 1) * 14, 40 + (i - 1) * 10)
        if i >= 12:
            _paint_ball(frame, 36 + (i - 12) * 14, 190)
        found = tracker.update(frame)
        if i >= 12 and found is not None:
            stray.append(found)

    for found in stray:
        assert found[1] < 170


def test_sightscreen_follows_a_color_hint_onto_the_pitch():
    tracker = SightScreenTracker()
    followed = []
    for i in range(12):
        frame = np.full((240, 320, 3), 210, dtype=np.uint8)
        cx = 40 + i * 12
        cy = 48 + i * 11
        hint = (cx, cy) if i < 7 else None
        if i >= 7:
            _paint_ball(frame, cx, cy, radius=5)
        found = tracker.update(frame, hint=hint)
        if found is not None:
            followed.append((i, found, (cx, cy)))

    late = [item for item in followed if item[0] >= 7]
    assert len(late) >= 3
    for _i, found, expected in late:
        assert abs(found[0] - expected[0]) <= 20
        assert abs(found[1] - expected[1]) <= 20
