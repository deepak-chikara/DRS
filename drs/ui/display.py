"""Display and review UI helpers."""

from __future__ import annotations

import cv2
import numpy as np

from dataclasses import replace

from drs.config import DRSConfig
from drs.detectors.hybrid import HybridResult
from drs.detectors.pad_detector import PadSighting, corridor_drawable
from drs.fusion.calibration import StumpPoints
from drs.state import DRSState
from drs.ui.playback import ON_SCREEN_CONTROLS, review_frame_label
from drs.ui.stumps import draw_stump_corridor

_DISPLAY_SIDE = 1920

# Overlay marks. The legend uses the same names and colours as the drawing.
PAD_BOX_COLOR = (255, 0, 255)
BAT_BOX_COLOR = (0, 140, 255)
BALL_RING_COLOR = (0, 255, 255)
PITCH_MARK_COLOR = (255, 0, 0)
IMPACT_MARK_COLOR = (0, 0, 255)

OVERLAY_LEGEND: tuple[tuple[str, str], ...] = (
    ("Magenta Pad box", "Pad sighting"),
    ("Orange Bat box", "Bat sighting"),
    ("Cyan ball ring", "Current ball position after a locked flight"),
    ("Pitch label", "Ball pitch point"),
    ("Impact label", "Pad contact, Bat contact, or Contact?"),
    ("Ball trail", "Recent ball path"),
)


def overlay_key_text() -> str:
    """Short Qt overlay key listing the current marks."""
    return "Marks: " + " · ".join(name for name, _meaning in OVERLAY_LEGEND)


def present_overlay_marks(result: HybridResult, state: DRSState) -> list[str]:
    """Marks actually drawn on this frame, not detectors that merely ran."""
    marks: list[str] = []
    if result.ball_x or result.ball_y or state.ball.x or state.ball.y:
        marks.append("ball")
    sighting = result.pad_sighting
    bat_box = None
    pad_box = None
    if sighting is not None and sighting.found:
        pad_box = sighting.pad_box
        bat_box = sighting.bat_box
    if bat_box is None:
        bat_box = state.bat_box
    if pad_box is None:
        pad_box = state.pad_box
    if bat_box is not None:
        marks.append("bat")
    if pad_box is not None:
        marks.append("pad")
    if state.pitch_point is not None:
        marks.append("pitch")
    return marks


def overlay_frame_caption(result: HybridResult, state: DRSState) -> str:
    label = review_frame_label(result.frame_index)
    marks = present_overlay_marks(result, state)
    if marks:
        label += " " + "/".join(marks)
    return label


def _lift_dark_frame(img: np.ndarray) -> np.ndarray:
    """Indoor phone frames are dim. Lift them for display without changing detection."""
    if img is None or img.size == 0:
        return img
    if float(img.mean()) >= 128:
        return img.copy()
    height, width = img.shape[:2]
    work = img
    long_side = max(height, width)
    # CLAHE on a full 8K frame dominated review time. Lift a small copy, then
    # restore the recording size so overlays stay in the same pixels.
    if long_side > 960:
        scale = 960.0 / float(long_side)
        work = cv2.resize(
            img,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    lab = cv2.cvtColor(work, cv2.COLOR_BGR2LAB)
    lightness, a_channel, b_channel = cv2.split(lab)
    lightness = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(lightness)
    lifted = cv2.cvtColor(cv2.merge((lightness, a_channel, b_channel)), cv2.COLOR_LAB2BGR)
    if lifted.shape[0] != height or lifted.shape[1] != width:
        lifted = cv2.resize(lifted, (width, height), interpolation=cv2.INTER_LINEAR)
    return lifted


def match_panel_height(img: np.ndarray, target_height: int) -> np.ndarray:
    """Resize image to target height, preserving aspect ratio."""
    h, w = img.shape[:2]
    if h == target_height:
        return img
    scale = target_height / h
    new_w = max(1, int(w * scale))
    return cv2.resize(img, (new_w, target_height), interpolation=cv2.INTER_AREA)


def _display_view(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Draw 8K review marks on a 1920-long copy. Detection still uses the recording."""
    height, width = img.shape[:2]
    long_side = max(height, width)
    if long_side <= _DISPLAY_SIDE:
        return img, 1.0, 1.0
    scale = _DISPLAY_SIDE / float(long_side)
    small = cv2.resize(
        img,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return small, width / float(small.shape[1]), height / float(small.shape[0])


def _scale_point(point: tuple[int, int] | None, sx: float, sy: float) -> tuple[int, int] | None:
    if point is None:
        return None
    return int(round(point[0] / sx)), int(round(point[1] / sy))


def _scale_box(
    box: tuple[int, int, int, int] | None,
    sx: float,
    sy: float,
) -> tuple[int, int, int, int] | None:
    if box is None:
        return None
    x, y, w, h = box
    return (
        int(round(x / sx)),
        int(round(y / sy)),
        max(1, int(round(w / sx))),
        max(1, int(round(h / sy))),
    )


def _scale_contours(contours: list, sx: float, sy: float) -> list:
    if sx == 1.0 and sy == 1.0:
        return contours
    scaled = []
    for contour in contours:
        copy = contour.copy().astype(np.float64)
        copy[:, :, 0] /= sx
        copy[:, :, 1] /= sy
        scaled.append(copy.astype(np.int32))
    return scaled


def _scale_stumps(stump_points: StumpPoints | None, sx: float, sy: float) -> StumpPoints | None:
    if stump_points is None or (sx == 1.0 and sy == 1.0):
        return stump_points

    def _pt(point: tuple[int, int]) -> tuple[int, int]:
        return int(round(point[0] / sx)), int(round(point[1] / sy))

    return StumpPoints(
        striker_off=_pt(stump_points.striker_off),
        striker_leg=_pt(stump_points.striker_leg),
        bowler_off=_pt(stump_points.bowler_off),
        bowler_leg=_pt(stump_points.bowler_leg),
    )


def _scale_sighting(sighting: PadSighting | None, sx: float, sy: float) -> PadSighting | None:
    if sighting is None or (sx == 1.0 and sy == 1.0):
        return sighting
    return replace(
        sighting,
        pad_box=_scale_box(sighting.pad_box, sx, sy),
        bat_box=_scale_box(sighting.bat_box, sx, sy),
        batsman_box=_scale_box(sighting.batsman_box, sx, sy),
    )


def draw_overlays(
    img: np.ndarray,
    result: HybridResult,
    state: DRSState,
    config: DRSConfig,
    stump_points: StumpPoints | None = None,
    *,
    role: str = "end_on",
) -> np.ndarray:
    """Draw stump corridor, detection overlays, and verdict on a single result view.

    role=\"leg_side\" skips end-on pitch/impact/verdict markers (wrong pixel space).
    """
    view, sx, sy = _display_view(img)
    area_scale = 1.0 / (sx * sy)
    pitch_area_min = config.pitch_area_min * area_scale
    batsman_area_min = config.batsman_area_min * area_scale
    draw_stumps = _scale_stumps(stump_points, sx, sy)
    sighting = _scale_sighting(result.pad_sighting, sx, sy)
    pitch_contours = _scale_contours(result.pitch_contours, sx, sy)
    batsman_contours = _scale_contours(result.batsman_contours, sx, sy)
    ball_x = int(round(result.ball_x / sx)) if result.ball_x else 0
    ball_y = int(round(result.ball_y / sy)) if result.ball_y else 0
    pitch_point = _scale_point(state.pitch_point, sx, sy)
    impact_point = _scale_point(state.impact_point, sx, sy)

    out = _lift_dark_frame(view)
    frame_h, frame_w = out.shape[:2]
    if corridor_drawable(draw_stumps, frame_w, frame_h, sighting):
        out = draw_stump_corridor(out, draw_stumps, fill=True)

    # 8K frames are shown scaled down. A 2 px line disappears on the green mat.
    pitch_thickness = max(2, int(round(max(out.shape[:2]) / 400)))
    for cnt in pitch_contours:
        if cv2.contourArea(cnt) > pitch_area_min:
            cv2.drawContours(out, [cnt], -1, (0, 255, 0), pitch_thickness)

    pad_thickness = max(2, int(round(max(out.shape[:2]) / 500)))
    if sighting is not None and sighting.found and sighting.pad_box is not None:
        px, py, pw, ph = sighting.pad_box
        cv2.rectangle(out, (px, py), (px + pw, py + ph), PAD_BOX_COLOR, pad_thickness)
        cv2.putText(out, "Pad", (px, max(18, py - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, PAD_BOX_COLOR, 2)
        if sighting.bat_box is not None:
            bx, by, bw, bh = sighting.bat_box
            cv2.rectangle(out, (bx, by), (bx + bw, by + bh), BAT_BOX_COLOR, pad_thickness)
            cv2.putText(out, "Bat", (bx, max(18, by - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, BAT_BOX_COLOR, 2)
    else:
        for cnt in batsman_contours:
            if cv2.contourArea(cnt) > batsman_area_min:
                cv2.drawContours(out, [cnt], -1, (0, 0, 255), 2)

    if role != "leg_side":
        if pitch_point is not None:
            cv2.circle(out, pitch_point, 8, PITCH_MARK_COLOR, -1)
            cv2.putText(out, "Pitch", pitch_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, PITCH_MARK_COLOR, 2)

        if impact_point is not None:
            cv2.circle(out, impact_point, 10, IMPACT_MARK_COLOR, -1)
            label = "Impact"
            if state.contact_kind == "bat":
                label = "Bat contact"
            elif state.contact_kind == "pad":
                label = "Pad contact"
            elif state.contact_kind == "review":
                label = "Contact?"
            cv2.putText(out, label, impact_point, cv2.FONT_HERSHEY_SIMPLEX, 0.5, IMPACT_MARK_COLOR, 2)

    if role != "leg_side":
        trail = state.trajectory_points[-12:]
        for index, (tx, ty) in enumerate(trail):
            shade = 90 + int(140 * (index + 1) / max(1, len(trail)))
            cv2.circle(
                out,
                (int(round(tx / sx)), int(round(ty / sy))),
                4,
                (0, shade, shade),
                -1,
            )

    if ball_x != 0 or ball_y != 0:
        radius = max(18, int(max(out.shape[:2]) * 0.018))
        center = (ball_x, ball_y)
        cv2.circle(out, center, radius + 3, (0, 0, 0), 3)
        cv2.circle(out, center, radius, BALL_RING_COLOR, 3)
        cv2.circle(out, center, 5, BALL_RING_COLOR, -1)
        cv2.line(out, (center[0] - radius - 8, center[1]), (center[0] - radius + 2, center[1]), BALL_RING_COLOR, 2)
        cv2.line(out, (center[0] + radius - 2, center[1]), (center[0] + radius + 8, center[1]), BALL_RING_COLOR, 2)
        cv2.line(out, (center[0], center[1] - radius - 8), (center[0], center[1] - radius + 2), BALL_RING_COLOR, 2)
        cv2.line(out, (center[0], center[1] + radius - 2), (center[0], center[1] + radius + 8), BALL_RING_COLOR, 2)

    if role == "leg_side":
        if state.height_hint:
            cv2.putText(out, state.height_hint[:50], (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
        return out

    if state.last_motion_class != "Motion":
        cv2.putText(out, state.last_motion_class, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)

    if state.lbw_detected and not state.verdict:
        cv2.putText(out, "LBW?", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

    if state.verdict:
        colors = {
            "OUT": (0, 0, 255),
            "NOT OUT": (0, 200, 0),
            "REVIEW": (0, 165, 255),
        }
        color = colors.get(state.verdict, (255, 255, 255))
        cv2.putText(out, state.verdict, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 3)
        if state.verdict_reason:
            cv2.putText(out, state.verdict_reason[:55], (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

    if result.frame_index >= 0:
        label = overlay_frame_caption(result, state)
        cv2.putText(out, label, (10, out.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (220, 220, 220), 1)

    return out


def render_frame(
    img: np.ndarray,
    result: HybridResult,
    state: DRSState,
    config: DRSConfig,
    stump_points: StumpPoints | None = None,
) -> np.ndarray:
    """Headless frame render for Qt (no sidebar)."""
    return draw_overlays(img, result, state, config, stump_points)


def draw_controls_panel(height: int, width: int = 260) -> np.ndarray:
    """Draw a permanent on-screen panel with key badges and actions."""
    panel = np.zeros((height, width, 3), dtype=np.uint8)
    panel[:] = (28, 28, 28)

    cv2.rectangle(panel, (0, 0), (width - 1, height - 1), (0, 200, 200), 1)
    cv2.putText(panel, "CONTROLS", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)

    row_h = 34
    y = 48
    font = cv2.FONT_HERSHEY_SIMPLEX

    for key_label, action in ON_SCREEN_CONTROLS:
        if y + row_h > height - 8:
            break

        badge_w = max(52, 8 + len(key_label) * 11)
        badge_x1, badge_y1 = 10, y
        badge_x2, badge_y2 = 10 + badge_w, y + 24

        cv2.rectangle(panel, (badge_x1, badge_y1), (badge_x2, badge_y2), (50, 50, 50), -1)
        cv2.rectangle(panel, (badge_x1, badge_y1), (badge_x2, badge_y2), (0, 220, 220), 1)

        text_size = cv2.getTextSize(key_label, font, 0.45, 1)[0]
        key_x = badge_x1 + max(4, (badge_w - text_size[0]) // 2)
        cv2.putText(panel, key_label, (key_x, badge_y2 - 7), font, 0.45, (255, 255, 255), 1)

        action_x = badge_x2 + 8
        if action_x + 120 < width:
            cv2.putText(panel, action, (action_x, badge_y2 - 7), font, 0.4, (190, 190, 190), 1)
        else:
            cv2.putText(panel, action[:18], (10, badge_y2 + 14), font, 0.35, (190, 190, 190), 1)

        y += row_h

    return panel


def draw_status_banner(
    img: np.ndarray,
    playback_mode: str,
    *,
    frame_info: str = "",
) -> np.ndarray:
    """Draw mode and frame info banner at the bottom of the video area."""
    out = img.copy()
    banner_h = 32
    banner_y = out.shape[0] - banner_h
    cv2.rectangle(out, (0, banner_y), (out.shape[1], out.shape[0]), (0, 0, 0), -1)
    label = f"MODE: {playback_mode.upper()}"
    if frame_info:
        label += f"  |  {frame_info}"
    if playback_mode == "playing":
        label += "  |  Space = pause"
    cv2.putText(out, label, (10, out.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    return out


def attach_controls_sidebar(img: np.ndarray) -> np.ndarray:
    """Append the controls panel to the right of the main display."""
    controls = draw_controls_panel(img.shape[0])
    return np.hstack([img, controls])
