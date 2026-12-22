"""Track a dark ball moving across a light sight screen.

The HSV color range is tuned for a bright ball. A motion-blurred ball on a
white net is darker than that range, so the color mask stays empty. This
tracker learns the still background and follows a small blob that stays
darker than the cloth around it.

Once that path is confirmed, the same ball stays locked through the pitch
and past the batsman. A pad or shirt can hide it for a few frames; the lock
coasts along the flight and picks the ball up again at impact.
"""

from __future__ import annotations

import math

import cv2
import numpy as np

_MAX_SIDE = 960
_MIN_STEP = 10.0
_MAX_STEP = 80.0
_COAST_FRAMES = 2


class _Track:
    def __init__(self, point: tuple[int, int]) -> None:
        self.points = [point]
        self.missed = 0
        self.locked = False

    @property
    def last(self) -> tuple[int, int]:
        return self.points[-1]

    def velocity(self) -> tuple[float, float]:
        if len(self.points) < 2:
            return 0.0, 0.0
        steps = [
            (
                self.points[i][0] - self.points[i - 1][0],
                self.points[i][1] - self.points[i - 1][1],
            )
            for i in range(1, len(self.points))
        ]
        vx, vy = float(steps[-1][0]), float(steps[-1][1])
        if len(steps) >= 3:
            lengths = sorted(math.hypot(dx, dy) for dx, dy in steps[:-1])
            typical = lengths[len(lengths) // 2]
            speed = math.hypot(vx, vy)
            # One blurred bounce must not fling the next search onto the batsman.
            if typical >= _MIN_STEP and speed > typical * 1.8:
                scale = (typical * 1.8) / speed
                vx, vy = vx * scale, vy * scale
        return vx, vy

    def predict(self) -> tuple[float, float]:
        vx, vy = self.velocity()
        x, y = self.last
        ahead = self.missed + 1
        return x + vx * ahead, y + vy * ahead

    def location(self) -> tuple[float, float]:
        if self.missed == 0:
            return float(self.last[0]), float(self.last[1])
        vx, vy = self.velocity()
        return self.last[0] + vx * self.missed, self.last[1] + vy * self.missed

    def travel(self) -> float:
        if len(self.points) < 2:
            return 0.0
        (x0, y0), (x1, y1) = self.points[0], self.points[-1]
        return math.hypot(x1 - x0, y1 - y0)

    def confirmed(self) -> bool:
        if len(self.points) < 4 or self.travel() < 40:
            return False
        steps = [
            (
                self.points[i][0] - self.points[i - 1][0],
                self.points[i][1] - self.points[i - 1][1],
            )
            for i in range(1, len(self.points))
        ]
        for dx, dy in steps:
            length = math.hypot(dx, dy)
            if length < _MIN_STEP or length > _MAX_STEP:
                return False
        for i in range(1, len(steps)):
            ax, ay = steps[i - 1]
            bx, by = steps[i]
            denom = math.hypot(ax, ay) * math.hypot(bx, by)
            if denom == 0 or (ax * bx + ay * by) / denom < 0.72:
                return False
        return True


class SightScreenTracker:
    def __init__(self) -> None:
        self._bg: np.ndarray | None = None
        self._prev_gray: np.ndarray | None = None
        self._tracks: list[_Track] = []
        self._focus: _Track | None = None
        self._anchor: tuple[float, float] | None = None
        self._impact_seen = False

    def reset(self) -> None:
        self._bg = None
        self._prev_gray = None
        self._tracks.clear()
        self._focus = None
        self._anchor = None
        self._impact_seen = False

    def update(
        self,
        frame: np.ndarray,
        hint: tuple[int, int] | None = None,
    ) -> tuple[int, int] | None:
        if frame is None:
            return None
        small, scale = _shrink(frame)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self._bg is None:
            self._bg = gray.astype(np.float32)
            return None

        diff = cv2.absdiff(gray, np.clip(self._bg, 0, 255).astype(np.uint8))
        still = diff < 12
        self._bg[still] = self._bg[still] * 0.85 + gray[still] * 0.15
        moving = ~still
        self._bg[moving] = self._bg[moving] * 0.995 + gray[moving].astype(np.float32) * 0.005

        hint_small = None
        if hint is not None and scale > 0:
            hint_small = (int(hint[0] * scale), int(hint[1] * scale))
        candidates, large = self._candidates(gray, diff)
        if hint_small is not None:
            candidates.append((hint_small[0], hint_small[1], True))
        self._associate(candidates, gray, large)
        self._update_focus(hint_small)
        self._prev_gray = gray
        if self._focus is None:
            return None
        x, y = self._focus.location()
        height, width = gray.shape
        if not (0 <= x < width and 0 <= y < height):
            self._focus = None
            return None
        return int(round(x / scale)), int(round(y / scale))

    def _update_focus(self, hint_small: tuple[int, int] | None) -> None:
        if self._focus is not None and self._focus not in self._tracks:
            self._focus = None
        # A color hit is the same ball. Follow that path once it has locked.
        if hint_small is not None:
            near = self._nearest_locked(hint_small, 48.0)
            if near is not None:
                self._focus = near
                if near.missed == 0:
                    self._anchor = near.location()
                return
        if (
            self._focus is not None
            and self._focus.locked
            and self._focus.missed <= _COAST_FRAMES
        ):
            if self._focus.missed == 0:
                self._anchor = self._focus.location()
            return
        # The ball already reached the bat. Keep that impact instead of following the pads.
        if self._impact_seen:
            self._focus = None
            return
        # The ball already had a path. Do not hand the lock to the batsman or a curtain.
        if self._anchor is not None:
            self._focus = self._nearest_locked(self._anchor, 60.0)
            if self._focus is not None and self._focus.missed == 0:
                self._anchor = self._focus.location()
            return
        ready = [track for track in self._tracks if track.locked and track.missed == 0]
        self._focus = max(ready, key=lambda track: track.travel()) if ready else None
        if self._focus is not None:
            self._anchor = self._focus.location()

    def _nearest_locked(
        self,
        point: tuple[int, int],
        gate: float,
    ) -> _Track | None:
        best: _Track | None = None
        best_d = gate
        for track in self._tracks:
            if not track.locked:
                continue
            dist = math.hypot(track.location()[0] - point[0], track.location()[1] - point[1])
            if dist < best_d:
                best_d = dist
                best = track
        return best

    def _associate(
        self,
        candidates: list[tuple[int, int, bool]],
        gray: np.ndarray,
        large: list,
    ) -> None:
        unused = set(range(len(candidates)))
        ordered = sorted(self._tracks, key=lambda track: (not track.locked, -len(track.points)))
        for track in ordered:
            px, py = track.predict()
            speed = math.hypot(*track.velocity())
            if len(track.points) < 2:
                gate = _MAX_STEP
            elif track.locked:
                # Stay with the ball. A wider gate walks off the pitch and onto the pads.
                gate = min(52.0, max(36.0, speed * 1.25 + 10.0))
            else:
                gate = max(22.0, speed * 0.55 + 18.0)
            best_i = self._closest(candidates, unused, px, py, gate, allow_loose=track.locked)
            if best_i is not None and not self._keeps_the_ball(track, candidates[best_i][:2], large):
                best_i = None
            if best_i is None and track.locked:
                # A bounce sits near the last point, not further along the old direction.
                lx, ly = track.last
                best_i = self._closest(
                    candidates, unused, lx, ly, 38.0, allow_loose=True, minimum=6.0
                )
                if best_i is not None and not self._keeps_the_ball(track, candidates[best_i][:2], large):
                    best_i = None
            appended = False
            if best_i is None and track.locked:
                sought = _seek_motion(self._prev_gray, gray, large, track.last)
                if sought is not None and self._keeps_the_ball(track, sought, large):
                    self._append(track, sought)
                    appended = True
            if not appended:
                if best_i is None:
                    track.missed += 1
                else:
                    unused.remove(best_i)
                    self._append(track, (candidates[best_i][0], candidates[best_i][1]))
            if _stuck(track):
                track.missed = _COAST_FRAMES + 1
                if self._focus is track:
                    self._focus = None
                    self._anchor = None

        kept: list[_Track] = []
        for track in self._tracks:
            limit = _COAST_FRAMES if track.locked else 1
            if track.missed <= limit:
                kept.append(track)
        self._tracks = kept
        for i in unused:
            if candidates[i][2]:
                self._tracks.append(_Track((candidates[i][0], candidates[i][1])))

    def _closest(
        self,
        candidates: list[tuple[int, int, bool]],
        unused: set[int],
        px: float,
        py: float,
        gate: float,
        *,
        allow_loose: bool,
        minimum: float = 0.0,
    ) -> int | None:
        best_i = None
        best_d = gate
        for i in unused:
            cx, cy, strict = candidates[i]
            if not strict and not allow_loose:
                continue
            dist = math.hypot(cx - px, cy - py)
            if minimum <= dist < best_d:
                best_d = dist
                best_i = i
        return best_i

    def _keeps_the_ball(self, track: _Track, point: tuple[int, int], large: list) -> bool:
        """A bounce on the pitch stays. A kick into the batsman is the impact, and the lock stops there."""
        if not track.locked or len(track.points) < 2:
            return True
        (x0, y0), (x1, y1) = track.points[-2], track.last
        vx, vy = x1 - x0, y1 - y0
        wx, wy = point[0] - x1, point[1] - y1
        step = math.hypot(wx, wy)
        speed = math.hypot(vx, vy)
        if speed < 1 or step <= 24:
            return True
        # A real bounce is a short kick. A long step from here is the pad or the glove.
        if step > 46:
            return False
        cosine = (vx * wx + vy * wy) / (speed * step)
        if cosine >= 0 or not large:
            return True
        depth = max(
            cv2.pointPolygonTest(body, (float(point[0]), float(point[1])), True) for body in large
        )
        if depth <= -18:
            return True
        last_depth = max(
            cv2.pointPolygonTest(body, (float(x1), float(y1)), True) for body in large
        )
        if last_depth > -40 and track.travel() > 80:
            self._impact_seen = True
        return False

    def _append(self, track: _Track, point: tuple[int, int]) -> None:
        track.points.append(point)
        track.missed = 0
        if not track.locked and track.confirmed():
            track.locked = True
        if len(track.points) > 12:
            track.points = track.points[-12:]

    def _candidates(
        self,
        gray: np.ndarray,
        diff: np.ndarray,
    ) -> tuple[list[tuple[int, int, bool]], list]:
        _, mask = cv2.threshold(diff, 12, 255, cv2.THRESH_BINARY)
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        height, width = diff.shape
        large = [c for c in contours if cv2.contourArea(c) > 1800]
        found: list[tuple[int, int, bool]] = []
        for contour in contours:
            area = cv2.contourArea(contour)
            loose_shape = 12 <= area <= 2200
            strict_shape = 16 <= area <= 900
            if not loose_shape:
                continue
            _x, _y, box_w, box_h = cv2.boundingRect(contour)
            side = max(box_w, box_h)
            short = min(box_w, box_h)
            if short < 3 or side > 80:
                continue
            ratio = box_w / float(box_h)
            if ratio < 0.25 or ratio > 4.0:
                continue
            moments = cv2.moments(contour)
            if moments["m00"] == 0:
                continue
            cx = int(moments["m10"] / moments["m00"])
            cy = int(moments["m01"] / moments["m00"])
            if not (0.04 * height < cy < 0.96 * height and 0.02 * width < cx < 0.98 * width):
                continue
            strict = (
                strict_shape
                and side <= 52
                and short >= 3
                and 0.32 <= ratio <= 3.1
                and 0.06 * height < cy < 0.94 * height
            )
            gap = None
            if large:
                gap = min(
                    abs(cv2.pointPolygonTest(body, (float(cx), float(cy)), True))
                    for body in large
                )
                if gap < 16:
                    strict = False
            if strict and _darker_than_surround(gray, contour, minimum=8.0):
                found.append((cx, cy, True))
                continue
            # On the pitch, or against the batsman, the ball is only a little
            # darker than the mat and sits close to a moving body.
            if gap is not None and gap < 4:
                continue
            if _darker_than_surround(gray, contour, minimum=3.0, allow_similar=True):
                found.append((cx, cy, False))
        return found, large


def _darker_than_surround(
    gray: np.ndarray,
    contour: np.ndarray,
    *,
    minimum: float,
    allow_similar: bool = False,
) -> bool:
    """A ball is a dark spot. Shirt edges and white crease marks are not."""
    blob = np.zeros(gray.shape, np.uint8)
    cv2.drawContours(blob, [contour], -1, 255, -1)
    ring = cv2.dilate(blob, np.ones((11, 11), np.uint8))
    ring_mask = (ring == 255) & (blob == 0)
    if int(ring_mask.sum()) < 8 or int((blob == 255).sum()) < 8:
        return False
    blob_mean = float(gray[blob == 255].mean())
    ring_mean = float(gray[ring_mask].mean())
    delta = ring_mean - blob_mean
    if delta >= minimum:
        return True
    # A ball on the mat can match the cloth. A white mark cannot.
    return allow_similar and blob_mean <= ring_mean + 6.0


def _stuck(track: _Track) -> bool:
    """A ball does not sit on one pixel. A pad or stump does."""
    if len(track.points) < 4:
        return False
    recent = track.points[-4:]
    return all(
        math.hypot(recent[i][0] - recent[i - 1][0], recent[i][1] - recent[i - 1][1]) < 8
        for i in range(1, 4)
    )


def _seek_motion(
    prev: np.ndarray | None,
    gray: np.ndarray,
    large: list,
    last: tuple[int, int],
) -> tuple[int, int] | None:
    """Follow a faint ball on the pitch that the background mask missed.

    The pixel the ball arrives on gets darker. The hole it left behind gets
    brighter, so the search ignores that residue and the batsman's body.
    """
    if prev is None or prev.shape != gray.shape:
        return None
    motion = cv2.absdiff(gray, prev)
    radius = 38
    height, width = gray.shape
    x0 = max(0, int(last[0]) - radius)
    y0 = max(0, int(last[1]) - radius)
    x1 = min(width, int(last[0]) + radius + 1)
    y1 = min(height, int(last[1]) + radius + 1)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    patch = motion[y0:y1, x0:x1]
    _threshold, mask = cv2.threshold(patch, 10, 255, cv2.THRESH_BINARY)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[int, int] | None = None
    best_d = float(radius)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 8 or area > 450:
            continue
        _x, _y, box_w, box_h = cv2.boundingRect(contour)
        if max(box_w, box_h) > 36 or min(box_w, box_h) < 2:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        cx = int(moments["m10"] / moments["m00"]) + x0
        cy = int(moments["m01"] / moments["m00"]) + y0
        dist = math.hypot(cx - last[0], cy - last[1])
        if dist < 6 or dist >= best_d:
            continue
        if int(prev[cy, cx]) - int(gray[cy, cx]) < 4:
            continue
        if large:
            depth = max(
                cv2.pointPolygonTest(body, (float(cx), float(cy)), True) for body in large
            )
            # The pads and gloves move more than the ball. Leave them alone.
            if depth > -16:
                continue
        best_d = dist
        best = (cx, cy)
    return best


def _shrink(frame: np.ndarray) -> tuple[np.ndarray, float]:
    height, width = frame.shape[:2]
    long_side = max(height, width)
    if long_side <= _MAX_SIDE:
        return frame, 1.0
    scale = _MAX_SIDE / long_side
    resized = cv2.resize(
        frame,
        (int(width * scale), int(height * scale)),
        interpolation=cv2.INTER_AREA,
    )
    return resized, scale
