"""Follow a small cricket ball through a clip.

Colour footage is converted to LAB lightness before anything is measured.
The review window still shows the original frame. A ball is accepted only
after a short, fast flight. After that lock, the same path is held when the
ball pitches, slows, or turns back toward the batsman. Idle frames stay empty:
a blob that never flies is not a ball.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

_MAX_SIDE = 960
_MIN_STEP = 22.0
_MAX_STEP = 84.0
_LOCK_POINTS = 4
_LOCK_TRAVEL = 78.0
_LOCK_DARK = 26.0
_COAST_FRAMES = 2
_NEW_FLIGHT_DARK = 36.0
_HOLD_DARK = 14.0
_LANDED_DARK = 4.0
_LANDED_CONTRAST = 7.0
_LANDED_RADIUS = 36
_LANDED_AREA = 200.0
_LANDED_SIDE = 26
_LANDED_COMPACT = 28
_LANDED_DRIFT = 9.0


class _Track:
    def __init__(self, point: tuple[int, int], darker: float) -> None:
        self.points = [point]
        self.darker = [darker]
        self.missed = 0
        self.locked = False
        self.landed = False
        self.settled: tuple[int, int] | None = None
        self.seen = 1

    @property
    def last(self) -> tuple[int, int]:
        return self.points[-1]

    def velocity(self) -> tuple[float, float]:
        if len(self.points) < 2:
            return 0.0, 0.0
        span = min(3, len(self.points) - 1)
        return (
            (self.points[-1][0] - self.points[-1 - span][0]) / span,
            (self.points[-1][1] - self.points[-1 - span][1]) / span,
        )

    def predict(self) -> tuple[float, float]:
        # After the pitch the old flight velocity points the wrong way.
        if self.landed:
            return float(self.last[0]), float(self.last[1])
        vx, vy = self.velocity()
        ahead = self.missed + 1
        return self.last[0] + vx * ahead, self.last[1] + vy * ahead

    def location(self) -> tuple[float, float]:
        if self.missed == 0:
            return float(self.last[0]), float(self.last[1])
        vx, vy = self.velocity()
        # A pitched ball has already slowed. Coasting on the old flight
        # velocity walks the mark off the ball and onto empty mat.
        if self.landed or (self.locked and math.hypot(vx, vy) < _MIN_STEP):
            return float(self.last[0]), float(self.last[1])
        return self.last[0] + vx * self.missed, self.last[1] + vy * self.missed

    def travel(self) -> float:
        if len(self.points) < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.points[0], self.points[-1]
        return math.hypot(x1 - x0, y1 - y0)

    def median_dark(self) -> float:
        values = sorted(self.darker[-6:])
        return values[len(values) // 2]

    def confirmed(self, width: int) -> bool:
        if self.seen < _LOCK_POINTS or len(self.points) < _LOCK_POINTS:
            return False
        steps = []
        for i in range(1, len(self.points)):
            dx = self.points[i][0] - self.points[i - 1][0]
            dy = self.points[i][1] - self.points[i - 1][1]
            steps.append((dx, dy, math.hypot(dx, dy)))
        recent = steps[-3:]
        if any(step[2] < _MIN_STEP or step[2] > _MAX_STEP for step in recent):
            return False
        if self.travel() < _LOCK_TRAVEL:
            return False
        if self.median_dark() < _LOCK_DARK:
            return False
        for i in range(1, len(recent)):
            ax, ay, al = recent[i - 1]
            bx, by, bl = recent[i]
            if (ax * bx + ay * by) / (al * bl) < 0.52:
                return False
        edge = sum(1 for x, _y in self.points[-4:] if x < 16 or x > width - 16)
        return edge < 3

    def stalled(self) -> bool:
        if len(self.points) < 4:
            return False
        recent = self.points[-4:]
        moved = math.hypot(recent[-1][0] - recent[0][0], recent[-1][1] - recent[0][1])
        return moved < 16.0

    def slowed_or_turned(self) -> bool:
        if len(self.points) < 3:
            return False
        ax = self.points[-2][0] - self.points[-3][0]
        ay = self.points[-2][1] - self.points[-3][1]
        bx = self.points[-1][0] - self.points[-2][0]
        by = self.points[-1][1] - self.points[-2][1]
        prev_step = math.hypot(ax, ay)
        step = math.hypot(bx, by)
        if step < _MIN_STEP:
            return True
        if prev_step >= 8 and step >= 4:
            if (ax * bx + ay * by) / (prev_step * step) < 0.25:
                return True
        return False

    def pitch_ready(self) -> bool:
        """True once the flight has slowed. A mid-flight miss is not a pitch."""
        if self.landed:
            return True
        if len(self.points) < 4:
            return False
        steps = []
        for i in range(1, len(self.points)):
            dx = self.points[i][0] - self.points[i - 1][0]
            dy = self.points[i][1] - self.points[i - 1][1]
            steps.append(math.hypot(dx, dy))
        last = steps[-1]
        prev = steps[-2]
        if last < _MIN_STEP:
            return True
        return prev >= 16.0 and last <= prev * 0.75


class BallFlightTracker:
    """Track one delivery. Returns full-frame pixels, or None when no ball is held."""

    def __init__(self, model_path: str | None = None, use_yolo: bool = True) -> None:
        self._prev: np.ndarray | None = None
        self._tracks: list[_Track] = []
        self._focus: _Track | None = None
        self._cooldown = 0
        self._delivered = False
        self._yolo = None
        self._yolo_ready = False
        if use_yolo:
            self._load_yolo(model_path)

    def reset(self) -> None:
        self._prev = None
        self._tracks.clear()
        self._focus = None
        self._cooldown = 0
        self._delivered = False

    def update(self, frame: np.ndarray) -> tuple[int, int] | None:
        if frame is None:
            return None
        small, scale = _shrink(frame)
        gray = _lightness(small)
        if self._prev is None or self._prev.shape != gray.shape:
            self._prev = gray
            self._tracks.clear()
            self._focus = None
            return None

        blobs = _candidates(gray, self._prev)
        # YOLO is slow on CPU, and these indoor flights are motion-blurred.
        # Use it only to hold a lock the motion mask has just lost.
        if self._focus is not None and self._focus.locked:
            hint = self._yolo_hint(small)
            if hint is not None:
                blobs.append(hint)
        self._associate(blobs, gray, self._prev)
        self._choose_focus(gray.shape[1])
        self._prev = gray
        if self._cooldown > 0:
            self._cooldown -= 1
        if self._focus is None:
            return None
        x, y = self._focus.location()
        height, width = gray.shape
        if not (0 <= x < width and 0 <= y < height):
            self._drop_focus()
            return None
        inv = 1.0 / scale if scale else 1.0
        return int(round(x * inv)), int(round(y * inv))

    def _load_yolo(self, model_path: str | None) -> None:
        path = _resolve_ball_model(model_path)
        if path is None:
            return
        try:
            from ultralytics import YOLO

            self._yolo = YOLO(str(path))
            self._yolo_ready = True
        except Exception:
            self._yolo = None
            self._yolo_ready = False

    def _yolo_hint(self, small: np.ndarray) -> tuple[int, int, float, float] | None:
        # Motion carries the flight. YOLO is a hint when the ball is small and sharp.
        if not self._yolo_ready or self._yolo is None:
            return None
        if self._focus is None and self._cooldown > 0:
            return None
        try:
            result = self._yolo(small, verbose=False, conf=0.15)[0]
        except Exception:
            return None
        if result.boxes is None:
            return None
        best = None
        best_conf = 0.0
        height, width = small.shape[:2]
        for box in result.boxes:
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            bw, bh = x2 - x1, y2 - y1
            if bw < 4 or bh < 4 or max(bw, bh) > 90:
                continue
            if conf > best_conf:
                best_conf = conf
                best = (int((x1 + x2) / 2), int((y1 + y2) / 2), 40.0 + conf * 20.0, bw * bh)
        if best is None:
            return None
        if not (2 < best[0] < width - 2 and 2 < best[1] < height - 2):
            return None
        return best

    def _associate(
        self,
        blobs: list[tuple[int, int, float, float]],
        gray: np.ndarray,
        prev: np.ndarray,
    ) -> None:
        unused = set(range(len(blobs)))
        ordered = sorted(
            self._tracks,
            key=lambda track: (track is not self._focus, not track.locked, -track.seen),
        )
        for track in ordered:
            px, py = track.predict()
            speed = math.hypot(*track.velocity())
            if len(track.points) < 2:
                gate = 80.0
            elif track.locked:
                gate = min(72.0, max(32.0, speed * 1.45 + 14.0))
            else:
                gate = max(30.0, min(74.0, speed * 0.75 + 18.0))
            if track.locked and track.landed:
                # Stay on the rest point while that spot is still the ball.
                # Follow a short roll only after the rest point itself fades.
                anchor = track.settled if track.settled is not None else track.last
                held = _hold_landed(gray, anchor)
                if held is not None and track.settled is not None:
                    drift = math.hypot(held[0] - track.settled[0], held[1] - track.settled[1])
                    if drift > _LANDED_DRIFT:
                        held = None
                if held is not None:
                    self._append(track, held, gray.shape[1])
                else:
                    # A shoe, pad, or bat is wider than the ball. Do not coast
                    # the old mark onto that body after the ball is gone.
                    width = _blob_width(gray, int(anchor[0]), int(anchor[1]))
                    contrast = _local_contrast(gray, int(anchor[0]), int(anchor[1]))
                    if width >= _LANDED_COMPACT or contrast < _LANDED_CONTRAST:
                        track.missed = _COAST_FRAMES + 1
                    else:
                        track.missed += 1
                continue
            best_i = None
            best_d = gate
            min_d = 0.0 if track.locked else 10.0
            for i in unused:
                dist = math.hypot(blobs[i][0] - px, blobs[i][1] - py)
                if min_d <= dist < best_d:
                    best_d = dist
                    best_i = i
            taken = False
            if best_i is not None and track.locked and not _holdable(
                blobs[best_i], gray, landed=track.landed
            ):
                best_i = None
            if best_i is None and track.seen >= 2:
                if track.landed:
                    sought = _seek_local(
                        gray, prev, track.last, radius=_LANDED_RADIUS, min_dark=_LANDED_DARK
                    )
                else:
                    sought = _seek_local(gray, prev, (px, py), radius=46 if track.locked else 36)
                    if sought is None and track.locked:
                        sought = _seek_local(gray, prev, track.last, radius=40)
                if sought is not None and self._seek_ok(track, sought, gray):
                    step = math.hypot(sought[0] - track.last[0], sought[1] - track.last[1])
                    if track.landed:
                        slow_ok = step <= _LANDED_RADIUS
                    else:
                        slow_ok = track.locked and step <= 72
                    fast_ok = (not track.locked) and _MIN_STEP <= step <= _MAX_STEP
                    if slow_ok or fast_ok:
                        self._append(track, sought, gray.shape[1])
                        taken = True
            if not taken and best_i is None and track.locked:
                recovered = self._recover_landed(track, blobs, unused, gray, prev)
                if recovered is not None:
                    blob, blob_i = recovered
                    if blob_i is not None:
                        unused.remove(blob_i)
                    self._append(track, blob, gray.shape[1])
                    taken = True
            if not taken:
                if best_i is None:
                    track.missed += 1
                else:
                    unused.remove(best_i)
                    self._append(track, blobs[best_i], gray.shape[1])
        kept: list[_Track] = []
        for track in self._tracks:
            limit = _COAST_FRAMES if track.locked else 1
            if track.missed <= limit:
                kept.append(track)
        self._tracks = kept
        if self._focus is not None and self._focus not in self._tracks:
            self._drop_focus()
        for i in unused:
            self._tracks.append(_Track((blobs[i][0], blobs[i][1]), blobs[i][2]))

    def _append(self, track: _Track, blob: tuple[int, int, float, float], width: int) -> None:
        # Check the flight before this point. A reverse can make the latest
        # step look fast again, even though the ball has already pitched.
        was_ready = track.pitch_ready()
        track.points.append((int(blob[0]), int(blob[1])))
        track.darker.append(float(blob[2]))
        track.missed = 0
        track.seen += 1
        if len(track.points) > 18:
            track.points = track.points[-18:]
            track.darker = track.darker[-18:]
        if not track.locked and track.confirmed(width):
            track.locked = True
        if track.locked and len(track.points) >= 2:
            dx = track.points[-1][0] - track.points[-2][0]
            dy = track.points[-1][1] - track.points[-2][1]
            slowed = math.hypot(dx, dy) < _MIN_STEP
            # A bounce can reverse while the ball is still flying. After the
            # flight has already slowed, a reverse or a slow step is the pitch.
            if slowed or (was_ready and track.slowed_or_turned()):
                track.landed = True
        if track.landed and track.settled is None and len(track.points) >= 4:
            recent = track.points[-4:]
            moved = math.hypot(recent[-1][0] - recent[0][0], recent[-1][1] - recent[0][1])
            if moved < 10:
                track.settled = track.last

    def _seek_ok(
        self,
        track: _Track,
        sought: tuple[int, int, float, float],
        gray: np.ndarray,
    ) -> bool:
        if not track.locked:
            return True
        if _holdable(sought, gray, landed=track.landed):
            return True
        if track.landed:
            return False
        # A motion-blurred ball can be faint and still be the same flight.
        dx = sought[0] - track.last[0]
        dy = sought[1] - track.last[1]
        step = math.hypot(dx, dy)
        vx, vy = track.velocity()
        speed = math.hypot(vx, vy)
        if step < _MIN_STEP or speed < 8:
            return False
        align = (vx * dx + vy * dy) / (speed * step)
        return align > 0.55 and sought[2] >= 8.0 and sought[3] <= 720.0

    def _recover_landed(
        self,
        track: _Track,
        blobs: list[tuple[int, int, float, float]],
        unused: set[int],
        gray: np.ndarray,
        prev: np.ndarray,
    ) -> tuple[tuple[int, int, float, float], int | None] | None:
        """After a pitch the ball can slow, reverse, or sit on the mat."""
        best_i = None
        best_d = 48.0
        for i in unused:
            dist = math.hypot(blobs[i][0] - track.last[0], blobs[i][1] - track.last[1])
            if track.landed or track.pitch_ready():
                hold = _holdable(blobs[i], gray, landed=track.landed, faint=not track.landed)
            else:
                hold = _holdable(blobs[i], gray, landed=False)
            if dist < best_d and hold:
                best_d = dist
                best_i = i
        if best_i is not None and _pitch_candidate(track, blobs[best_i]):
            if track.landed and not _holdable(blobs[best_i], gray, landed=True):
                best_i = None
            else:
                return blobs[best_i], best_i
        min_dark = _LANDED_DARK if (track.landed or track.pitch_ready()) else _HOLD_DARK
        sought = _seek_local(gray, prev, track.last, radius=40, min_dark=min_dark)
        if sought is not None and _pitch_candidate(track, sought):
            if track.landed:
                ok = _holdable(sought, gray, landed=True)
            elif track.pitch_ready():
                ok = _holdable(sought, gray, faint=True)
            else:
                ok = _holdable(sought, gray, landed=False)
            if ok:
                return sought, None
        # A slowed or reversed ball can sit still on the mat. Motion then
        # disappears, but the ball is still a small dark spot near the last point.
        # Do not use that hold during a fast flight: crease marks look the same.
        if track.landed or track.pitch_ready():
            sought = _seek_landed(gray, track.last)
            if sought is not None and _pitch_candidate(track, sought):
                return sought, None
        return None

    def _choose_focus(self, width: int) -> None:
        if self._focus is not None:
            faded = (
                self._focus.missed == 0
                and not self._focus.landed
                and len(self._focus.darker) >= 2
                and self._focus.darker[-1] < 18
                and self._focus.darker[-2] < 18
            )
            stalled = (
                self._focus.stalled()
                and self._focus.travel() > 90
                and not self._focus.landed
            )
            # A pitched ball slows, turns, and sits closer to the mat. Those
            # are still the same delivery. Drop only after the ball is gone.
            if self._focus.missed > _COAST_FRAMES or faded or stalled:
                self._drop_focus()
            else:
                return
        ready = [
            track
            for track in self._tracks
            if track.locked and track.missed == 0 and track.confirmed(width)
        ]
        if self._delivered or self._cooldown > 0:
            ready = [track for track in ready if track.median_dark() >= _NEW_FLIGHT_DARK]
        if not ready:
            self._focus = None
            return
        self._focus = max(ready, key=lambda track: (track.median_dark(), track.travel()))

    def _drop_focus(self) -> None:
        if self._focus is not None:
            self._focus.locked = False
            self._delivered = True
        self._focus = None
        self._cooldown = 20


def _shrink(frame: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    long_side = max(height, width)
    if long_side <= _MAX_SIDE:
        return frame, 1.0
    scale = _MAX_SIDE / float(long_side)
    resized = cv2.resize(
        frame,
        (int(round(width * scale)), int(round(height * scale))),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale


def _lightness(bgr: np.ndarray) -> np.ndarray:
    """LAB L ignores hue, so a dim ball is not lost in shirt or mat colour."""
    lightness = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB)[:, :, 0]
    return cv2.GaussianBlur(lightness, (5, 5), 0)


def _candidates(gray: np.ndarray, prev: np.ndarray) -> list[tuple[int, int, float, float]]:
    diff = cv2.absdiff(gray, prev)
    _, mask = cv2.threshold(diff, 16, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    found: list[tuple[int, int, float, float]] = []
    height, width = gray.shape
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 12 or area > 820:
            continue
        _x, _y, box_w, box_h = cv2.boundingRect(contour)
        side = max(box_w, box_h)
        if min(box_w, box_h) < 2 or side > 74:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = int(moments["m10"] / moments["m00"])
        cy = int(moments["m01"] / moments["m00"])
        if not (2 < cx < width - 2 and 2 < cy < height - 2):
            continue
        darker = _darker_now(gray, prev, cx, cy)
        if darker < 16:
            continue
        found.append((cx, cy, darker, float(area)))
    return found


def _darker_now(gray: np.ndarray, prev: np.ndarray, cx: int, cy: int) -> float:
    height, width = gray.shape
    y0, y1 = max(0, cy - 6), min(height, cy + 7)
    x0, x1 = max(0, cx - 6), min(width, cx + 7)
    return float(prev[y0:y1, x0:x1].mean()) - float(gray[y0:y1, x0:x1].mean())


def _seek_local(
    gray: np.ndarray,
    prev: np.ndarray,
    last: tuple[float, float],
    radius: int,
    min_dark: float = 5.0,
) -> tuple[int, int, float, float] | None:
    """Pick up a faint ball the global mask missed, near the last or predicted point."""
    height, width = gray.shape
    x0 = max(0, int(last[0]) - radius)
    y0 = max(0, int(last[1]) - radius)
    x1 = min(width, int(last[0]) + radius + 1)
    y1 = min(height, int(last[1]) + radius + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    diff = cv2.absdiff(gray[y0:y1, x0:x1], prev[y0:y1, x0:x1])
    threshold = 8 if min_dark <= _LANDED_DARK else 11
    _, mask = cv2.threshold(diff, threshold, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[int, int, float, float] | None = None
    best_d = float(radius)
    max_area = 700
    max_side = 68
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 6 or area > max_area:
            continue
        _x, _y, box_w, box_h = cv2.boundingRect(contour)
        if max(box_w, box_h) > max_side or min(box_w, box_h) < 2:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = int(moments["m10"] / moments["m00"]) + x0
        cy = int(moments["m01"] / moments["m00"]) + y0
        dist = math.hypot(cx - last[0], cy - last[1])
        if dist >= best_d:
            continue
        darker = _darker_now(gray, prev, cx, cy)
        if darker < min_dark:
            # After a bounce the hole and the ball can share one motion blob.
            # The centroid then sits on the hole. The ball is the dark end.
            dark_pt = _darkest_in_contour(gray, contour, x0, y0)
            if dark_pt is not None:
                cx, cy = dark_pt
                dist = math.hypot(cx - last[0], cy - last[1])
                darker = _darker_now(gray, prev, cx, cy)
        if darker < min_dark or dist >= best_d:
            continue
        best_d = dist
        best = (cx, cy, darker, float(area))
    return best


def _darkest_in_contour(
    gray: np.ndarray,
    contour: np.ndarray,
    x0: int,
    y0: int,
) -> tuple[int, int] | None:
    _x, _y, box_w, box_h = cv2.boundingRect(contour)
    if box_w < 2 or box_h < 2:
        return None
    mask = np.zeros((box_h, box_w), dtype=np.uint8)
    shifted = contour.copy()
    shifted[:, :, 0] -= _x
    shifted[:, :, 1] -= _y
    cv2.drawContours(mask, [shifted], -1, 255, thickness=-1)
    region = gray[y0 + _y : y0 + _y + box_h, x0 + _x : x0 + _x + box_w]
    if region.size == 0 or region.shape != mask.shape:
        return None
    masked = np.where(mask > 0, region, 255)
    yy, xx = np.unravel_index(int(np.argmin(masked)), masked.shape)
    return int(xx) + x0 + _x, int(yy) + y0 + _y


def _hold_landed(
    gray: np.ndarray,
    last: tuple[int, int],
) -> tuple[int, int, float, float] | None:
    """Keep the pitched ball while it is still a dark spot near the last point.

    A shoe, pad, or bat can be darker, but it sits farther away. Jumping onto
    that body loses the ball. If the spot itself has gone, the hold ends.
    """
    contrast = _local_contrast(gray, int(last[0]), int(last[1]))
    width = _blob_width(gray, int(last[0]), int(last[1]))
    # A bat, pad, or shoe is a wider dark body. The ball stays a compact spot.
    if width >= _LANDED_COMPACT:
        return None
    # The ball on the mat barely moves. A shoe or pad a few pixels away is darker,
    # so stay on the spot already held while it is still a dark ball.
    if contrast >= _LANDED_CONTRAST:
        sought = _seek_landed(gray, last, radius=8)
        if sought is not None and _compact_ball(gray, sought[0], sought[1]):
            return sought
        return int(last[0]), int(last[1]), contrast, 16.0
    sought = _seek_landed(gray, last, radius=14)
    if sought is None or not _compact_ball(gray, sought[0], sought[1]):
        return None
    return sought


def _compact_ball(gray: np.ndarray, cx: int, cy: int) -> bool:
    return _blob_width(gray, int(cx), int(cy)) < _LANDED_COMPACT


def _blob_width(gray: np.ndarray, cx: int, cy: int) -> int:
    height, width = gray.shape
    y0, y1 = max(0, cy - 22), min(height, cy + 23)
    x0, x1 = max(0, cx - 22), min(width, cx + 23)
    patch = gray[y0:y1, x0:x1]
    if patch.size == 0:
        return 0
    blur = cv2.GaussianBlur(patch, (11, 11), 0)
    dark = cv2.subtract(blur, patch)
    _, mask = cv2.threshold(dark, 6, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = 0
    best_d = 99.0
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        x = moments["m10"] / moments["m00"] + x0
        y = moments["m01"] / moments["m00"] + y0
        dist = math.hypot(x - cx, y - cy)
        if dist < best_d:
            _bx, _by, box_w, box_h = cv2.boundingRect(contour)
            best_d = dist
            best = max(box_w, box_h)
    return best


def _seek_landed(
    gray: np.ndarray,
    last: tuple[int, int],
    radius: int = _LANDED_RADIUS,
) -> tuple[int, int, float, float] | None:
    """Hold a slowed ball that is still a small dark spot on the mat."""
    height, width = gray.shape
    x0 = max(0, int(last[0]) - radius)
    y0 = max(0, int(last[1]) - radius)
    x1 = min(width, int(last[0]) + radius + 1)
    y1 = min(height, int(last[1]) + radius + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = gray[y0:y1, x0:x1]
    blur = cv2.GaussianBlur(patch, (11, 11), 0)
    dark = cv2.subtract(blur, patch)
    _, mask = cv2.threshold(dark, 6, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[int, int, float, float] | None = None
    best_score = -1.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 4 or area > _LANDED_AREA:
            continue
        _x, _y, box_w, box_h = cv2.boundingRect(contour)
        if max(box_w, box_h) > _LANDED_SIDE or min(box_w, box_h) < 2:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = int(moments["m10"] / moments["m00"]) + x0
        cy = int(moments["m01"] / moments["m00"]) + y0
        dist = math.hypot(cx - last[0], cy - last[1])
        if dist > radius:
            continue
        contrast = _local_contrast(gray, cx, cy)
        if contrast < _LANDED_CONTRAST:
            continue
        # Stay with the ball already in hand. A farther pad seam can be darker.
        score = contrast - dist * 1.15
        if score > best_score:
            best_score = score
            best = (cx, cy, contrast, float(area))
    return best


def _local_contrast(gray: np.ndarray, cx: int, cy: int) -> float:
    height, width = gray.shape
    y0, y1 = max(0, cy - 5), min(height, cy + 6)
    x0, x1 = max(0, cx - 5), min(width, cx + 6)
    ry0, ry1 = max(0, cy - 14), min(height, cy + 15)
    rx0, rx1 = max(0, cx - 14), min(width, cx + 15)
    patch = gray[y0:y1, x0:x1]
    ring = gray[ry0:ry1, rx0:rx1]
    if patch.size == 0 or ring.size == 0:
        return 0.0
    return float(ring.mean()) - float(patch.mean())


def _pitch_candidate(track: _Track, blob: tuple[int, int, float, float]) -> bool:
    """A mid-flight miss must not snap onto a nearby mark. A pitch can reverse or slow."""
    dx = blob[0] - track.last[0]
    dy = blob[1] - track.last[1]
    step = math.hypot(dx, dy)
    if step > 48:
        return False
    if track.landed:
        return True
    vx, vy = track.velocity()
    speed = math.hypot(vx, vy)
    if step < 4:
        return False
    if speed < 8:
        return step <= 28
    align = (vx * dx + vy * dy) / (speed * step)
    if align < 0.25:
        return True
    return step < _MIN_STEP and speed >= _MIN_STEP


def _holdable(
    blob: tuple[int, int, float, float],
    gray: np.ndarray | None = None,
    landed: bool = False,
    faint: bool = False,
) -> bool:
    """A landed ball can fade. A pad, shirt, or shoe is larger or barely darker."""
    if not landed and not faint:
        return blob[2] >= _HOLD_DARK and blob[3] <= 720.0
    if blob[3] > 280.0:
        return False
    if landed and gray is not None:
        # Once the ball is on the mat, a pad edge can still change. The ball
        # stays a compact dark spot against the mat.
        return _local_contrast(gray, int(blob[0]), int(blob[1])) >= _LANDED_CONTRAST
    # The first pitched frame can be faint in both motion and contrast.
    return blob[2] >= _LANDED_DARK


def _resolve_ball_model(model_path: str | None) -> Path | None:
    names = []
    if model_path:
        names.append(Path(model_path))
    try:
        from drs.detectors.model_loader import bundled_models_dir, user_models_dir

        names.extend(
            [
                user_models_dir() / "cricket_ball_yolo.pt",
                bundled_models_dir() / "cricket_ball_yolo.pt",
            ]
        )
    except Exception:
        pass
    names.append(Path("models") / "cricket_ball_yolo.pt")
    for path in names:
        if path.is_file():
            return path
    return None
