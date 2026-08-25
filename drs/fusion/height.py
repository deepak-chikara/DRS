"""Leg-side camera: pixel coordinates to pitch length and height."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from drs.fusion.calibration import StumpPoints

STUMP_HEIGHT_M = 0.711
PITCH_LENGTH_M = 20.12
MAX_HEIGHT_M = 3.0


@dataclass
class HeightSample:
    pitch_length_norm: float
    height_m: float
    pixel_x: int
    pixel_y: int


def _end_centers(stump_points: StumpPoints) -> tuple[tuple[float, float], tuple[float, float]]:
    striker = (
        (stump_points.striker_off[0] + stump_points.striker_leg[0]) / 2.0,
        (stump_points.striker_off[1] + stump_points.striker_leg[1]) / 2.0,
    )
    bowler = (
        (stump_points.bowler_off[0] + stump_points.bowler_leg[0]) / 2.0,
        (stump_points.bowler_off[1] + stump_points.bowler_leg[1]) / 2.0,
    )
    return striker, bowler


def stump_pixel_height(stump_points: StumpPoints) -> float:
    """Estimate stump height in pixels from pitch span (0.711 m / 20.12 m)."""
    striker, bowler = _end_centers(stump_points)
    pitch_span_px = max(abs(bowler[0] - striker[0]), abs(bowler[1] - striker[1]))
    stump_px = pitch_span_px * (STUMP_HEIGHT_M / PITCH_LENGTH_M)
    return max(stump_px, 12.0)


def pixel_to_height_sample(
    x: int,
    y: int,
    stump_points: StumpPoints | None,
    *,
    frame_h: int = 720,
) -> HeightSample | None:
    """Map leg-side pixel to (length along pitch, height above ground in metres).

    Side-on cameras usually place pitch length along X; end-on-like mappings use Y.
    Orientation is chosen from which axis has the larger stump-end separation.
    """
    if x == 0 and y == 0:
        return None
    if stump_points is None or not stump_points.is_valid():
        return None

    striker, bowler = _end_centers(stump_points)
    dx = bowler[0] - striker[0]
    dy = bowler[1] - striker[1]
    length_along_x = abs(dx) >= abs(dy)

    if length_along_x:
        span = dx if abs(dx) > 1e-3 else 1.0
        ny = (float(x) - striker[0]) / span
        # Ground line interpolates stump-base Y along length.
        t = max(0.0, min(1.0, ny))
        ground_y = striker[1] + t * dy
    else:
        span = dy if abs(dy) > 1e-3 else 1.0
        ny = (float(y) - striker[1]) / span
        t = max(0.0, min(1.0, ny))
        ground_y = striker[1] + t * dy

    ny = max(0.0, min(1.0, ny))
    stump_px = stump_pixel_height(stump_points)
    m_per_px = STUMP_HEIGHT_M / max(stump_px, 1.0)
    height_m = max(0.0, (ground_y - float(y)) * m_per_px)
    if not np.isfinite(height_m):
        height_m = 0.0
    return HeightSample(
        pitch_length_norm=ny,
        height_m=min(height_m, MAX_HEIGHT_M),
        pixel_x=x,
        pixel_y=y,
    )


def build_height_profile(
    pixel_points: list[tuple[float, float]],
    stump_points: StumpPoints | None,
    *,
    frame_h: int = 720,
) -> list[tuple[float, float]]:
    """Build side-elevation profile (length_norm, height_m) from leg-side ball track."""
    profile: list[tuple[float, float]] = []
    for px, py in pixel_points:
        sample = pixel_to_height_sample(int(px), int(py), stump_points, frame_h=frame_h)
        if sample is not None:
            profile.append((sample.pitch_length_norm, sample.height_m))
    return profile


def predict_post_pad_path(
    profile: list[tuple[float, float]],
    *,
    steps: int = 8,
) -> list[tuple[float, float]]:
    """Extrapolate dashed post-pad path on side diagram (assist only)."""
    if len(profile) < 2:
        return []
    last = profile[-1]
    prev = profile[-2]
    d_len = last[0] - prev[0]
    d_h = last[1] - prev[1]
    if abs(d_len) < 1e-6:
        d_len = 0.02
    gravity = -0.08
    out = [last]
    lx, lh = last
    for _ in range(steps):
        lx += d_len * 0.85
        lh = max(0.0, lh + d_h * 0.5 + gravity)
        d_h = d_h * 0.7 + gravity
        out.append((min(1.0, lx), min(MAX_HEIGHT_M, lh)))
    return out


def height_hint_text(profile: list[tuple[float, float]]) -> str:
    """Human-readable stump height assist (not a verdict)."""
    if not profile:
        return ""
    last_h = profile[-1][1]
    if last_h < 0.35:
        return "Height hint: likely below bail height (assist only)"
    if last_h > 0.85:
        return "Height hint: above stump height (assist only)"
    return "Height hint: around stump height (assist only)"
