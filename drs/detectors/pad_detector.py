"""Sight the batsman's pad in front of the wicket, and the bat beside it.

A pad mark is a sighting of the pad itself. Ball motion alone does not
create a pad. The bright RGB batsman mask is not used.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from drs.detectors.model_loader import resolve_yolo_model
from drs.fusion.calibration import (
    PITCH_TO_STUMP_WIDTH,
    StumpPoints,
    corridor_bounds_at_y,
    pitch_bounds_at_y,
)

_MAX_SIDE = 960
_PERSON_CONF = 0.25


@dataclass
class PadSighting:
    """One frame of pad and bat evidence, in full-frame pixels."""

    found: bool = False
    pad_box: tuple[int, int, int, int] | None = None  # x, y, w, h
    bat_box: tuple[int, int, int, int] | None = None
    batsman_box: tuple[int, int, int, int] | None = None
    pad_contour: np.ndarray | None = None
    bat_contour: np.ndarray | None = None
    confidence: float = 0.0
    in_front_of_wicket: bool = False
    corridor_fits: bool = False
    source: str = "none"
    frame_index: int = -1


def box_contour(box: tuple[int, int, int, int]) -> np.ndarray:
    x, y, w, h = box
    return np.array(
        [[[x, y]], [[x + w, y]], [[x + w, y + h]], [[x, y + h]]],
        dtype=np.int32,
    )


def box_center(box: tuple[int, int, int, int]) -> tuple[float, float]:
    x, y, w, h = box
    return x + 0.5 * w, y + 0.5 * h


def boxes_overlap(
    a: tuple[int, int, int, int],
    b: tuple[int, int, int, int],
    *,
    margin: int = 0,
) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (
        ax + aw < bx - margin
        or bx + bw < ax - margin
        or ay + ah < by - margin
        or by + bh < ay - margin
    )


def box_overlap_area(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x0 = max(ax, bx)
    y0 = max(ay, by)
    x1 = min(ax + aw, bx + bw)
    y1 = min(ay + ah, by + bh)
    if x1 <= x0 or y1 <= y0:
        return 0
    return int((x1 - x0) * (y1 - y0))


def corridor_drawable(
    stump_points: StumpPoints | None,
    frame_w: int,
    frame_h: int,
    sighting: PadSighting | None = None,
) -> bool:
    """True when the saved corridor belongs on this frame's wicket."""
    if not stump_points_fit_frame(stump_points, frame_w, frame_h):
        return False
    assert stump_points is not None
    striker_y = 0.5 * (stump_points.striker_off[1] + stump_points.striker_leg[1])
    # 1080p crease points land in the top of an 8K frame, off the wicket.
    if striker_y < frame_h * 0.22 or striker_y > frame_h * 0.78:
        return False
    if sighting is not None and sighting.found and not sighting.corridor_fits:
        return False
    return True


def box_distance(px: float, py: float, box: tuple[int, int, int, int]) -> float:
    """Distance from a point to a box. Zero when the point is inside."""
    x, y, w, h = box
    dx = 0.0 if x <= px <= x + w else min(abs(px - x), abs(px - (x + w)))
    dy = 0.0 if y <= py <= y + h else min(abs(py - y), abs(py - (y + h)))
    if x <= px <= x + w and y <= py <= y + h:
        return 0.0
    if x <= px <= x + w:
        return dy
    if y <= py <= y + h:
        return dx
    return float((dx * dx + dy * dy) ** 0.5)


def _clip_box(
    x: int, y: int, w: int, h: int, frame_w: int, frame_h: int
) -> tuple[int, int, int, int] | None:
    x0 = max(0, x)
    y0 = max(0, y)
    x1 = min(frame_w, x + w)
    y1 = min(frame_h, y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return x0, y0, x1 - x0, y1 - y0


def stump_points_fit_frame(
    stump_points: StumpPoints | None,
    frame_w: int,
    frame_h: int,
) -> bool:
    if stump_points is None or not stump_points.is_valid():
        return False
    for x, y in (
        stump_points.striker_off,
        stump_points.striker_leg,
        stump_points.bowler_off,
        stump_points.bowler_leg,
    ):
        if x < 0 or y < 0 or x >= frame_w or y >= frame_h:
            return False
    return True


def corridor_matches_pad(
    pad_box: tuple[int, int, int, int] | None,
    stump_points: StumpPoints | None,
    frame_w: int,
    frame_h: int,
) -> bool:
    """True when the calibrated corridor sits on the same wicket as the pad."""
    if pad_box is None or not stump_points_fit_frame(stump_points, frame_w, frame_h):
        return False
    assert stump_points is not None
    px, py, pw, ph = pad_box
    pad_cx = px + 0.5 * pw
    pad_bottom = py + ph
    striker_y = 0.5 * (stump_points.striker_off[1] + stump_points.striker_leg[1])
    stump_w = abs(stump_points.striker_leg[0] - stump_points.striker_off[0])
    stump_w = max(stump_w, 8.0)
    # The pad feet sit on the crease. A corridor drawn on empty mat is not this wicket.
    if abs(pad_bottom - striker_y) > max(stump_w * 1.6, ph * 0.22):
        return False
    x_min, x_max = corridor_bounds_at_y(stump_points, pad_bottom)
    corridor_cx = 0.5 * (x_min + x_max)
    pitch_half = 0.5 * max(x_max - x_min, 1.0) * PITCH_TO_STUMP_WIDTH
    return abs(pad_cx - corridor_cx) <= max(pitch_half * 0.85, stump_w * 4.0)


class PadDetector:
    """Find the pad and bat on each frame."""

    def __init__(self, yolo_model: str = "yolov8n.pt", use_yolo: bool = True):
        self.use_yolo = use_yolo
        self._model = None
        self._available = False
        self._last_person: tuple[int, int, int, int] | None = None
        if use_yolo:
            self._init_model(yolo_model)

    def _init_model(self, yolo_model: str) -> None:
        try:
            from ultralytics import YOLO

            self._model = YOLO(resolve_yolo_model(yolo_model))
            self._available = True
        except Exception:
            self._model = None
            self._available = False

    def reset(self) -> None:
        self._last_person = None

    def detect(
        self,
        frame: np.ndarray,
        stump_points: StumpPoints | None = None,
        *,
        small: np.ndarray | None = None,
        sx: float | None = None,
        sy: float | None = None,
        frame_index: int = -1,
    ) -> PadSighting:
        if frame is None or frame.size == 0:
            return PadSighting(frame_index=frame_index)

        frame_h, frame_w = frame.shape[:2]
        if small is None:
            scale = min(1.0, _MAX_SIDE / float(max(frame_h, frame_w)))
            if scale < 1.0:
                small = cv2.resize(
                    frame,
                    (max(1, int(round(frame_w * scale))), max(1, int(round(frame_h * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
            else:
                small = frame
            sx = frame_w / float(small.shape[1])
            sy = frame_h / float(small.shape[0])
        else:
            if sx is None:
                sx = frame_w / float(small.shape[1])
            if sy is None:
                sy = frame_h / float(small.shape[0])

        small_stumps = _scale_stumps(stump_points, 1.0 / sx, 1.0 / sy)
        # 8K calibration scaled onto a 1080p frame can land inside the shrink
        # even though those points are off the real picture. Rank on this frame only.
        if stump_points is not None and not stump_points_fit_frame(stump_points, frame_w, frame_h):
            small_stumps = None
        batsman = self._find_batsman(small, small_stumps)
        source = "yolo" if batsman is not None and batsman[4] == "yolo" else "crease"
        if batsman is None:
            batsman = self._find_batsman_classical(small, small_stumps)
            source = "crease"
        if batsman is None:
            return PadSighting(frame_index=frame_index)

        bx, by, bw, bh, _ = batsman
        pad_box_s = self._pad_box_in_person(small, (bx, by, bw, bh))
        if pad_box_s is None:
            return PadSighting(frame_index=frame_index)

        bat_box_s = self._find_bat(small, (bx, by, bw, bh), pad_box_s, small_stumps)

        pad_box = _scale_box(pad_box_s, sx, sy, frame_w, frame_h)
        batsman_box = _scale_box((bx, by, bw, bh), sx, sy, frame_w, frame_h)
        bat_box = _scale_box(bat_box_s, sx, sy, frame_w, frame_h) if bat_box_s else None
        if pad_box is None or batsman_box is None:
            return PadSighting(frame_index=frame_index)
        self._last_person = (bx, by, bw, bh)

        fits = corridor_matches_pad(pad_box, stump_points, frame_w, frame_h)
        in_front = fits or _pad_near_stumps(pad_box, stump_points, frame_w, frame_h)
        if stump_points is None or not stump_points.is_valid():
            in_front = True
        elif not stump_points_fit_frame(stump_points, frame_w, frame_h):
            in_front = True

        return PadSighting(
            found=True,
            pad_box=pad_box,
            bat_box=bat_box,
            batsman_box=batsman_box,
            pad_contour=box_contour(pad_box),
            bat_contour=box_contour(bat_box) if bat_box else None,
            confidence=0.74 if source == "yolo" else 0.58,
            in_front_of_wicket=in_front,
            corridor_fits=fits,
            source=source,
            frame_index=frame_index,
        )

    def _people(self, small: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        if not self._available or self._model is None:
            return []
        # After the batsman is found, search this frame around that figure.
        # A full-frame YOLO pass is only needed when the crop misses.
        if self._last_person is not None:
            cropped = self._people_in_last_box(small)
            if cropped:
                return cropped
        return self._people_in_image(small, 0, 0)

    def _people_in_last_box(self, small: np.ndarray) -> list[tuple[int, int, int, int, float]]:
        if self._last_person is None:
            return []
        height, width = small.shape[:2]
        x, y, w, h = self._last_person
        pad_x = max(24, int(w * 0.55))
        pad_y = max(24, int(h * 0.45))
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(width, x + w + pad_x)
        y1 = min(height, y + h + pad_y)
        if x1 - x0 < 32 or y1 - y0 < 32:
            return []
        crop = small[y0:y1, x0:x1]
        return self._people_in_image(crop, x0, y0)

    def _people_in_image(
        self,
        image: np.ndarray,
        offset_x: int,
        offset_y: int,
    ) -> list[tuple[int, int, int, int, float]]:
        if not self._available or self._model is None:
            return []
        results = self._model(image, verbose=False, conf=_PERSON_CONF)
        people: list[tuple[int, int, int, int, float]] = []
        for result in results:
            if result.boxes is None:
                continue
            names = result.names
            for box in result.boxes:
                name = names.get(int(box.cls[0]), "")
                if name != "person":
                    continue
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                people.append((
                    x1 + offset_x,
                    y1 + offset_y,
                    max(1, x2 - x1),
                    max(1, y2 - y1),
                    conf,
                ))
        return people

    def _find_batsman(
        self,
        small: np.ndarray,
        stump_points: StumpPoints | None,
    ) -> tuple[int, int, int, int, str] | None:
        people = self._people(small)
        if not people:
            return None
        h, w = small.shape[:2]
        best = None
        best_score = -1e9
        for x, y, bw, bh, conf in people:
            feet_x = x + 0.5 * bw
            feet_y = y + bh
            score = conf * 10.0
            if (
                stump_points is not None
                and stump_points.is_valid()
                and stump_points_fit_frame(stump_points, w, h)
            ):
                striker_y = 0.5 * (stump_points.striker_off[1] + stump_points.striker_leg[1])
                striker_x = 0.5 * (stump_points.striker_off[0] + stump_points.striker_leg[0])
                stump_w = max(8.0, abs(stump_points.striker_leg[0] - stump_points.striker_off[0]))
                # Closer to the camera than the crease is the bowler or a passer-by.
                score -= abs(feet_y - striker_y) / max(stump_w, 1.0)
                score -= abs(feet_x - striker_x) / max(stump_w * 2.0, 1.0)
                if feet_y > striker_y + stump_w * 5.5:
                    score -= 25.0
            else:
                # Prefer a figure standing on the far half of the mat.
                score -= abs(feet_y - h * 0.42) / max(h * 0.08, 1.0)
                score -= abs(feet_x - w * 0.55) / max(w * 0.12, 1.0)
            if score > best_score:
                best_score = score
                best = (x, y, bw, bh, "yolo")
        return best

    def _find_batsman_classical(
        self,
        small: np.ndarray,
        stump_points: StumpPoints | None,
    ) -> tuple[int, int, int, int, str] | None:
        """Fallback when YOLO is off: a structured pad figure in front of the crease."""
        h, w = small.shape[:2]
        if (
            stump_points is not None
            and stump_points.is_valid()
            and stump_points_fit_frame(stump_points, w, h)
        ):
            striker_y = 0.5 * (stump_points.striker_off[1] + stump_points.striker_leg[1])
            striker_x = 0.5 * (stump_points.striker_off[0] + stump_points.striker_leg[0])
            stump_w = max(8.0, abs(stump_points.striker_leg[0] - stump_points.striker_off[0]))
            bowler_y = 0.5 * (stump_points.bowler_off[1] + stump_points.bowler_leg[1])
            toward_bowler = 1.0 if bowler_y > striker_y else -1.0
            half_w = int(max(36, stump_w * 2.4))
            body_h = int(max(70, stump_w * 5.5))
            x0 = max(0, int(striker_x - half_w))
            x1 = min(w, int(striker_x + half_w))
            if toward_bowler > 0:
                y0 = max(0, int(striker_y - body_h))
                y1 = min(h, int(striker_y + stump_w * 1.2))
            else:
                y0 = max(0, int(striker_y - stump_w * 1.2))
                y1 = min(h, int(striker_y + body_h))
        else:
            x0, x1 = int(w * 0.28), int(w * 0.78)
            y0, y1 = int(h * 0.12), int(h * 0.62)

        roi = small[y0:y1, x0:x1]
        if roi.size == 0:
            return None
        pad_mask = _structured_pad_mask(roi)
        # Connected components, not outer contours: a curtain border can wrap the pads.
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(pad_mask, connectivity=8)
        best = None
        best_score = -1.0
        roi_w = max(1, x1 - x0)
        stump_w = 40.0
        if stump_points is not None and stump_points.is_valid():
            stump_w = max(8.0, abs(stump_points.striker_leg[0] - stump_points.striker_off[0]))
        for idx in range(1, count):
            x, y, bw, bh, area = stats[idx]
            if area < 40 or bw * bh < 60:
                continue
            if bh < bw * 0.7:
                continue
            # A curtain is a wide sheet. Pads are a compact pair of panels.
            if bw > roi_w * 0.55 or bw > stump_w * 2.8:
                continue
            if not _has_pad_structure(roi[y : y + bh, x : x + bw]):
                continue
            score = bh * 2.0 + area * 0.01 - abs((x + 0.5 * bw) - roi_w * 0.5)
            if score > best_score:
                best_score = score
                best = (int(x + x0), int(y + y0), int(bw), int(bh), "crease")
        if best is None:
            return None
        # The crease finder sees the pad panels. Grow upward so the bat search
        # still covers the hands and the blade.
        x, y, bw, bh, src = best
        grow = max(24, int(bh * 0.90))
        y2 = max(0, y - grow)
        return (x, y2, bw, bh + (y - y2), src)

    def _pad_box_in_person(
        self,
        small: np.ndarray,
        person: tuple[int, int, int, int],
    ) -> tuple[int, int, int, int] | None:
        x, y, w, h = person
        frame_h, frame_w = small.shape[:2]
        clipped = _clip_box(x, y, w, h, frame_w, frame_h)
        if clipped is None:
            return None
        x, y, w, h = clipped
        # Pads are the lower legs. Boots sit at the bottom of the person box.
        pad_top = y + int(h * 0.40)
        pad_bot = y + int(h * 0.92)
        pad = _clip_box(x + int(w * 0.08), pad_top, int(w * 0.84), max(8, pad_bot - pad_top), frame_w, frame_h)
        if pad is None:
            return None
        px, py, pw, ph = pad
        roi = small[py : py + ph, px : px + pw]
        if roi.size == 0 or not _has_pad_structure(roi):
            # Still accept a person in front of the crease when the pads are dim,
            # as long as the lower legs are not a smooth curtain.
            if roi.size == 0 or float(cv2.Canny(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), 40, 120).mean()) < 12:
                return None
        return pad

    def _find_bat(
        self,
        small: np.ndarray,
        person: tuple[int, int, int, int],
        pad_box: tuple[int, int, int, int],
        stump_points: StumpPoints | None,
    ) -> tuple[int, int, int, int] | None:
        h, w = small.shape[:2]
        x, y, bw, bh = person
        # Search the hands and the swing. A fixture past the far shoulder is not the bat.
        sx0 = max(0, x - int(bw * 0.95))
        sy0 = max(0, y - int(bh * 0.18))
        sx1 = min(w, x + bw + max(12, int(bw * 0.12)))
        sy1 = min(h, y + int(bh * 0.88))
        search = small[sy0:sy1, sx0:sx1]
        if search.size == 0:
            return None

        mask = _blade_mask(search)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        hands = _hands_band((x, y, bw, bh))
        hands_cx, hands_cy = box_center(hands)
        best = None
        best_score = 0.0
        min_area = max(24.0, bw * bh * 0.003)
        px, py, pw, ph = pad_box
        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area:
                continue
            rx, ry, rw, rh = cv2.boundingRect(cnt)
            rect = cv2.minAreaRect(cnt)
            (_cx, _cy), (rw2, rh2), _ang = rect
            long_side = max(rw2, rh2, rw, rh)
            short_side = max(1.0, min(rw2, rh2) if min(rw2, rh2) > 0 else min(rw, rh))
            aspect = long_side / short_side
            gx, gy = rx + sx0, ry + sy0
            cand = (gx, gy, rw, rh)
            near_hands = boxes_overlap(cand, hands, margin=10)
            min_aspect = 1.55 if near_hands else 2.2
            min_long = bh * (0.09 if near_hands else 0.14)
            compact_face = near_hands and min(rw, rh) >= 12 and max(rw, rh) <= max(28.0, bh * 0.42)
            if (aspect < min_aspect and not compact_face) or long_side < min_long:
                continue
            if _overlaps_stumps(cand, stump_points):
                continue
            # Pads are wide panels. A bat is a thin blade.
            if rw > pad_box[2] * 0.72 and rh > pad_box[3] * 0.55:
                continue
            if rw > pad_box[2] * 1.15 and rh > bh * 0.55:
                continue
            if rh > bh * 0.85:
                continue
            if rw * rh > pad_box[2] * pad_box[3] * 0.55:
                continue
            inside_pad = gx >= px and gy >= py and gx + rw <= px + pw and gy + rh <= py + ph
            # Thin marks fully inside the pad are straps, not the bat.
            if inside_pad and min(rw, rh) < max(8.0, pw * 0.14):
                continue
            pad_cover = box_overlap_area(cand, pad_box) / float(max(1, rw * rh))
            on_pad_face = gy + 0.5 * rh > py + ph * 0.42
            # A patch on the pad roll is not the blade. A bat held in the hands can overlap the pad box.
            if on_pad_face and pad_cover > 0.55 and aspect < 2.45 and min(rw, rh) > max(18.0, pw * 0.22):
                continue
            if on_pad_face and pad_cover > 0.70 and gy > py + int(ph * 0.18) and aspect < 2.8:
                continue
            overlap_w = max(0, min(gx + rw, px + pw) - max(gx, px))
            pad_edge = abs((gx + rw) - px) <= 14 or abs(gx - (px + pw)) <= 14
            if pad_edge and overlap_w > rw * 0.55 and rh > rw * 1.8 and abs(rh - ph) < ph * 0.55:
                continue
            # A net seam or curtain hem is a thin line, not a bat.
            if rw > bw * 1.05 and rh < 22:
                continue
            if gy + rh < y + int(bh * 0.10):
                continue
            # A wood post on the far side of the batsman is background, not the blade.
            if gx > x + int(bw * 0.82):
                continue
            if _is_shirt_blob(search[ry : ry + rh, rx : rx + rw], (rw, rh), (bw, bh)):
                continue
            if not _bat_belongs_to_batsman(cand, (x, y, bw, bh), pad_box):
                continue
            cx, cy = gx + 0.5 * rw, gy + 0.5 * rh
            dist_hands = ((cx - hands_cx) ** 2 + (cy - hands_cy) ** 2) ** 0.5
            # Cap aspect so a hairline pad edge does not beat a real blade.
            score = min(aspect, 6.0) * 7.0 + long_side * 0.18 + area * 0.03 - dist_hands * 0.06
            if not inside_pad:
                score += 10.0
            if near_hands:
                score += 28.0
            # A raised or swung bat sits nearer the hands than the boots.
            if cy < py + ph * 0.45:
                score += 8.0
            if boxes_overlap(cand, (x, y, bw, bh)):
                score += 8.0
            if score > best_score:
                best_score = score
                best = cand
        return best


def _scale_stumps(
    stump_points: StumpPoints | None, sx: float, sy: float
) -> StumpPoints | None:
    if stump_points is None:
        return None
    def _pt(p: tuple[int, int]) -> tuple[int, int]:
        return int(round(p[0] * sx)), int(round(p[1] * sy))
    return StumpPoints(
        striker_off=_pt(stump_points.striker_off),
        striker_leg=_pt(stump_points.striker_leg),
        bowler_off=_pt(stump_points.bowler_off),
        bowler_leg=_pt(stump_points.bowler_leg),
    )


def _scale_box(
    box: tuple[int, int, int, int] | None,
    sx: float,
    sy: float,
    frame_w: int,
    frame_h: int,
) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    x, y, w, h = box
    return _clip_box(
        int(round(x * sx)),
        int(round(y * sy)),
        max(1, int(round(w * sx))),
        max(1, int(round(h * sy))),
        frame_w,
        frame_h,
    )


def _pad_mask(roi: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
    lightness = cv2.createCLAHE(2.0, (8, 8)).apply(lab[:, :, 0])
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    light = ((lightness > 95) & (hsv[:, :, 1] < 85)).astype(np.uint8) * 255
    green = (
        (hsv[:, :, 0] > 35)
        & (hsv[:, :, 0] < 95)
        & (hsv[:, :, 1] > 40)
        & (hsv[:, :, 2] > 40)
    )
    light[green] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    light = cv2.morphologyEx(light, cv2.MORPH_CLOSE, kernel, iterations=2)
    light = cv2.morphologyEx(light, cv2.MORPH_OPEN, kernel, iterations=1)
    return light


def _structured_pad_mask(roi: np.ndarray) -> np.ndarray:
    """Keep light pad panels that have straps. Drop a smooth curtain."""
    light = _pad_mask(roi)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    edges = cv2.Canny(gray, 40, 120)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    structured = cv2.dilate(edges, kernel, iterations=1)
    joined = cv2.bitwise_and(light, structured)
    # Drop the thin curtain border, then join pad straps into one panel.
    opened = cv2.morphologyEx(
        joined, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    )
    close = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 11))
    return cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close, iterations=1)


def _has_pad_structure(roi: np.ndarray) -> bool:
    if roi is None or roi.size == 0 or roi.shape[0] < 8 or roi.shape[1] < 6:
        return False
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.createCLAHE(2.0, (8, 8)).apply(gray)
    edges = cv2.Canny(gray, 40, 120)
    # Pads have straps and ridges. A curtain is smoother.
    if float(edges.mean()) < 14.0:
        return False
    row = edges.mean(axis=1)
    strong_rows = int((row > 16).sum())
    return strong_rows >= max(3, roi.shape[0] // 12)


def _hands_band(person: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    px, py, pw, ph = person
    return (
        px - int(pw * 0.55),
        py + int(ph * 0.10),
        pw + int(pw * 0.70),
        int(ph * 0.52),
    )


def _blade_mask(roi: np.ndarray) -> np.ndarray:
    """Wood and pale blade pixels. The teal shirt is left out."""
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    wood = (hue >= 4) & (hue <= 35) & (sat >= 22) & (sat <= 210) & (val >= 28) & (val <= 220)
    # A willow face can read brown even when the hue is not in the warm wood band.
    face = (hue >= 95) & (hue <= 118) & (sat >= 80) & (sat <= 200) & (val >= 40) & (val <= 210)
    pale = (hue >= 85) & (hue <= 140) & (sat >= 16) & (sat <= 90) & (val >= 90) & (val <= 215)
    mask = np.where(wood | face | pale, 255, 0).astype(np.uint8)
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 35, 110)
    edges = cv2.dilate(edges, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    # Pale curtain has little edge. Keep a pale blade when its rim is visible,
    # and fill the blade face rather than only the rim pixels.
    pale_only = np.where(pale & ~wood & ~face, 255, 0).astype(np.uint8)
    edged_pale = cv2.bitwise_and(pale_only, edges)
    pale_blade = np.zeros_like(pale_only)
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(pale_only, connectivity=8)
    for idx in range(1, count):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < 18:
            continue
        region = labels == idx
        if int(edged_pale[region].sum()) < 255 * 6:
            continue
        pale_blade[region] = 255
    solid = np.where(wood | face, 255, 0).astype(np.uint8)
    out = cv2.bitwise_or(solid, pale_blade)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    # One close joins the blade face. A second close glued the bat to the shirt.
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=1)
    return cv2.morphologyEx(out, cv2.MORPH_OPEN, kernel)


def _is_shirt_blob(
    roi: np.ndarray,
    cand_size: tuple[int, int],
    person_size: tuple[int, int],
) -> bool:
    if roi is None or roi.size == 0:
        return False
    rw, rh = cand_size
    bw, bh = person_size
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    shirt = (
        (hsv[:, :, 0] >= 90)
        & (hsv[:, :, 0] <= 135)
        & (hsv[:, :, 1] >= 70)
        & (hsv[:, :, 2] >= 40)
        & (hsv[:, :, 2] <= 190)
    )
    if float(shirt.mean()) < 0.42:
        return False
    # A thin blade can share shirt hues. A shirt patch is a wide torso block.
    return rw > bw * 0.20 or rh > bh * 0.20


def _bat_belongs_to_batsman(
    bat_box: tuple[int, int, int, int],
    person: tuple[int, int, int, int],
    pad_box: tuple[int, int, int, int],
) -> bool:
    """Keep a blade in the hands. Drop a wood-coloured fold beside the batsman."""
    px, py, pw, ph = person
    bx, by, bw, bh = bat_box
    hands = _hands_band(person)
    overlap = box_overlap_area(bat_box, person)
    bat_area = max(1, bw * bh)
    beside_pad = boxes_overlap(bat_box, pad_box, margin=max(12, int(pad_box[2] * 0.35)))
    # A net post or curtain hem far from the body is not the bat.
    reach = (
        px - int(pw * 0.42),
        py,
        pw + int(pw * 0.58),
        ph,
    )
    if not boxes_overlap(bat_box, reach, margin=4):
        return False
    # A curtain blob beside the shirt does not share pixels with the batsman.
    if overlap <= 0:
        gap_x = 0
        if bx + bw < px:
            gap_x = px - (bx + bw)
        elif bx > px + pw:
            gap_x = bx - (px + pw)
        # A swung blade can leave the person box, but only from the hands.
        if gap_x > max(14, int(pw * 0.38)):
            return False
        # A distant upright post is not a swung blade. A blade beside the hands stays.
        if bh > bw * 2.6 and bh > ph * 0.32 and not boxes_overlap(bat_box, hands, margin=12):
            return False
        if not boxes_overlap(bat_box, hands, margin=12) and not beside_pad:
            return False
        return True
    if overlap / bat_area < 0.18 and not boxes_overlap(bat_box, hands, margin=8) and not beside_pad:
        return False
    # Boots and pad straps sit too low to be the bat in the hands.
    if by > py + int(ph * 0.72) and by > pad_box[1] + int(pad_box[3] * 0.55):
        return False
    return True


def _overlaps_stumps(
    box: tuple[int, int, int, int],
    stump_points: StumpPoints | None,
) -> bool:
    if stump_points is None or not stump_points.is_valid():
        return False
    x, y, w, h = box
    cx, cy = x + 0.5 * w, y + 0.5 * h
    for sy in (
        0.5 * (stump_points.striker_off[1] + stump_points.striker_leg[1]),
        0.5 * (stump_points.bowler_off[1] + stump_points.bowler_leg[1]),
    ):
        x_min, x_max = corridor_bounds_at_y(stump_points, sy)
        if x_min - 8 <= cx <= x_max + 8 and abs(cy - sy) < 40:
            return True
    return False


def _pad_near_stumps(
    pad_box: tuple[int, int, int, int],
    stump_points: StumpPoints | None,
    frame_w: int,
    frame_h: int,
) -> bool:
    if not stump_points_fit_frame(stump_points, frame_w, frame_h):
        return False
    assert stump_points is not None
    px, py, pw, ph = pad_box
    pad_cx = px + 0.5 * pw
    pad_bottom = py + ph
    striker_y = 0.5 * (stump_points.striker_off[1] + stump_points.striker_leg[1])
    stump_w = max(8.0, abs(stump_points.striker_leg[0] - stump_points.striker_off[0]))
    if abs(pad_bottom - striker_y) > stump_w * 4.5 and abs((py + 0.5 * ph) - striker_y) > stump_w * 6:
        return False
    left, right = pitch_bounds_at_y(stump_points, py + 0.5 * ph)
    return (left - stump_w) <= pad_cx <= (right + stump_w)
