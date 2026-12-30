"""Pitch surface detection: green mat or soil, optionally anchored to stumps."""

from __future__ import annotations

import cv2
import numpy as np

from drs.fusion.calibration import (
    StumpPoints,
    pitch_bounds_at_y,
    pitch_strip_polygon,
    stump_span_y,
)

SURFACE_GREEN_MAT = "green_mat"
SURFACE_SOIL = "soil"
SURFACE_UNKNOWN = "unknown"


def green_mat_mask(hsv: np.ndarray, bgr: np.ndarray | None = None) -> np.ndarray:
    """Green playing surface, including a washed-out indoor mat. Gray floor stays out."""
    mask = cv2.inRange(hsv, np.array([40, 16, 45], dtype=np.uint8), np.array([95, 255, 255], dtype=np.uint8))
    if bgr is not None and bgr.size:
        blue, green, red = cv2.split(bgr)
        green_dominant = (green > red) & (green > blue)
        mask = cv2.bitwise_and(mask, green_dominant.astype(np.uint8) * 255)
    return mask


def soil_mask(hsv: np.ndarray) -> np.ndarray:
    """Tan / brown soil pitch. Beige net, gray floor, and pale floor lines stay out."""
    return cv2.inRange(hsv, np.array([5, 45, 45], dtype=np.uint8), np.array([28, 200, 230], dtype=np.uint8))


def _clean_mask(mask: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _contours_from_mask(mask: np.ndarray, area_min: int) -> list:
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []
    filtered = [c for c in contours if cv2.contourArea(c) >= area_min]
    filtered.sort(key=cv2.contourArea, reverse=True)
    return filtered[:3]


def _bbox_fill(contour, frame_w: int, frame_h: int) -> float:
    _x, _y, bw, bh = cv2.boundingRect(contour)
    return float(bw * bh) / float(max(frame_w * frame_h, 1))


def _ground_contours(contours: list, frame_h: int) -> list:
    """Drop high blobs such as a beige net; the pitch sits lower in the frame."""
    if frame_h <= 0:
        return contours
    kept = []
    for contour in contours:
        moments = cv2.moments(contour)
        if moments["m00"] == 0:
            continue
        center_y = moments["m01"] / moments["m00"]
        if center_y > frame_h * 0.40:
            kept.append(contour)
    return kept


def classify_pitch_surface(img: np.ndarray, *, area_min: int = 500) -> str:
    """Return green_mat, soil, or unknown from colour masks."""
    if img is None or img.size == 0:
        return SURFACE_UNKNOWN

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    green = _clean_mask(green_mat_mask(hsv, img))
    soil = _clean_mask(soil_mask(hsv))
    h, w = img.shape[:2]
    green_cnts = _ground_contours(_contours_from_mask(green, area_min), h)
    soil_cnts = _ground_contours(_contours_from_mask(soil, area_min), h)
    green_area = float(cv2.contourArea(green_cnts[0])) if green_cnts else 0.0
    soil_area = float(cv2.contourArea(soil_cnts[0])) if soil_cnts else 0.0

    green_fill = _bbox_fill(green_cnts[0], w, h) if green_cnts else 0.0
    soil_fill = _bbox_fill(soil_cnts[0], w, h) if soil_cnts else 0.0

    # Outdoor soil: tan strip sitting in a larger green outfield.
    if (
        soil_cnts
        and soil_area >= area_min
        and soil_fill < 0.55
        and green_fill > 0.45
        and soil_area >= 0.08 * max(green_area, 1.0)
    ):
        return SURFACE_SOIL

    if green_cnts and green_area >= area_min and green_area >= soil_area:
        return SURFACE_GREEN_MAT
    if soil_cnts and soil_area >= area_min:
        return SURFACE_SOIL
    if green_cnts and green_area >= area_min:
        return SURFACE_GREEN_MAT
    return SURFACE_UNKNOWN


def detect_pitch_surface(img: np.ndarray, *, area_min: int = 50000) -> tuple[list, str]:
    """Find the playing-surface contours and whether they look like mat or soil."""
    if img is None or img.size == 0:
        return [], SURFACE_UNKNOWN

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    surface = classify_pitch_surface(img, area_min=max(200, area_min // 20))
    if surface == SURFACE_SOIL:
        mask = _clean_mask(soil_mask(hsv))
    elif surface == SURFACE_GREEN_MAT:
        mask = _clean_mask(green_mat_mask(hsv, img))
    else:
        green = _clean_mask(green_mat_mask(hsv, img))
        soil = _clean_mask(soil_mask(hsv))
        mask = cv2.bitwise_or(green, soil)

    contours = _ground_contours(_contours_from_mask(mask, area_min), img.shape[0])
    if not contours:
        contours = _contours_from_mask(mask, area_min)
    return contours[:3], surface


def _surface_rows_in_strip(
    mask: np.ndarray,
    stump_points: StumpPoints,
) -> tuple[int, int] | None:
    """Surface rows connected to the calibrated stump span, ignoring distant blobs."""
    h, w = mask.shape[:2]
    rows: list[int] = []
    step = 1 if h <= 2000 else 2
    for y in range(0, h, step):
        left, right = pitch_bounds_at_y(stump_points, float(y))
        x0 = max(0, int(np.floor(left)))
        x1 = min(w - 1, int(np.ceil(right)))
        if x1 <= x0:
            continue
        if np.count_nonzero(mask[y, x0 : x1 + 1]) >= max(3, (x1 - x0) // 8):
            rows.append(y)
    if len(rows) < 8:
        return None

    y_stump0, y_stump1 = stump_span_y(stump_points)
    gap = max(4, step * 3)
    segments: list[tuple[int, int]] = []
    start = prev = rows[0]
    for y in rows[1:]:
        if y - prev > gap:
            segments.append((start, prev))
            start = y
        prev = y
    segments.append((start, prev))

    overlapping = [
        seg for seg in segments
        if seg[1] >= y_stump0 - gap and seg[0] <= y_stump1 + gap
    ]
    if not overlapping:
        return None
    return min(seg[0] for seg in overlapping), max(seg[1] for seg in overlapping)


def anchored_pitch_contour(
    img: np.ndarray,
    stump_points: StumpPoints,
    surface_contours: list | None = None,
    *,
    area_min: int = 500,
    surface: str | None = None,
) -> np.ndarray | None:
    """10 ft pitch strip centred on the calibrated stumps, clipped to the surface length."""
    if img is None or img.size == 0 or stump_points is None or not stump_points.is_valid():
        return None

    h, w = img.shape[:2]
    y_stump0, y_stump1 = stump_span_y(stump_points)
    y0, y1 = y_stump0, y_stump1

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    if surface is None:
        surface = classify_pitch_surface(img, area_min=max(200, area_min // 20))
    if surface == SURFACE_SOIL:
        mask = _clean_mask(soil_mask(hsv))
    elif surface == SURFACE_GREEN_MAT:
        mask = _clean_mask(green_mat_mask(hsv, img))
    else:
        mask = cv2.bitwise_or(_clean_mask(green_mat_mask(hsv, img)), _clean_mask(soil_mask(hsv)))

    if surface_contours:
        drawn = np.zeros((h, w), dtype=np.uint8)
        cv2.drawContours(drawn, surface_contours, -1, 255, -1)
        mask = cv2.bitwise_or(mask, drawn)

    span = _surface_rows_in_strip(mask, stump_points)
    if span is not None:
        stump_h = max(8.0, y_stump1 - y_stump0)
        max_extend = max(16.0, 0.20 * stump_h)
        y0 = min(y0, max(float(span[0]), y_stump0 - max_extend))
        y1 = max(y1, min(float(span[1]), y_stump1 + max_extend))

    # Keep a strip even if the surface mask is broken by the batsman.
    if y1 - y0 < 8:
        y0, y1 = y_stump0, y_stump1

    contour = pitch_strip_polygon(stump_points, y0, y1, frame_w=w, frame_h=h)
    if cv2.contourArea(contour) < area_min:
        return None

    # If calibration does not land on this frame, do not emit an off-screen sliver.
    x, y, bw, bh = cv2.boundingRect(contour)
    if bw < 4 or bh < 4:
        return None
    if x >= w - 1 or y >= h - 1 or x + bw <= 1 or y + bh <= 1:
        return None
    return contour


def pitch(
    img,
    *,
    area_min: int = 50000,
    stump_points: StumpPoints | None = None,
):
    """
    Detect the cricket pitch region.

    Without stump calibration, returns green-mat or soil surface contours
    (largest first). With calibration, returns the 10 ft strip centred on
    the stumps. Empty list if none found.
    """
    contours, _surface = detect_pitch_surface(img, area_min=area_min)
    if stump_points is not None and stump_points.is_valid():
        anchored = anchored_pitch_contour(
            img, stump_points, contours, area_min=max(200, area_min // 10),
        )
        if anchored is not None:
            return [anchored]
    return contours
