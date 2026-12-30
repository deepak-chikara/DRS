"""Build immutable delivery evidence snapshots from engine state."""

from __future__ import annotations

from drs.fusion.calibration import StumpPoints, corridor_bounds_at_y, is_inside_corridor
from drs.services.advisory.confidence import ConfidenceScorer
from drs.services.advisory.models import DeliveryEvidence
from drs.state import DRSState
from drs.ui.pitch_diagram import tracking_quality


def corridor_relative(x: int, y: int, stumps: StumpPoints | None) -> float | None:
    if stumps is None or not stumps.is_valid():
        return None
    x_min, x_max = corridor_bounds_at_y(stumps, float(y))
    width = max(x_max - x_min, 1.0)
    return max(0.0, min(1.0, (float(x) - x_min) / width))


def corridor_assessment(rel: float | None) -> str:
    if rel is None:
        return "unknown"
    if 0.42 <= rel <= 0.58:
        return "on wicket line (center of stump corridor)"
    if rel < 0.42:
        return "off-side of stump corridor"
    return "leg-side of stump corridor"


def _ball_path(state: DRSState) -> tuple[tuple[int, int], ...]:
    points: list[tuple[int, int]] = []
    for raw in state.trajectory_points:
        points.append((int(raw[0]), int(raw[1])))
    if not points and (state.ball.x or state.ball.y):
        points.append((int(state.ball.x), int(state.ball.y)))
    return tuple(points)


def _decision_point(state: DRSState) -> tuple[int, int] | None:
    if state.impact_point is not None:
        return state.impact_point
    if state.ball.x or state.ball.y:
        return (int(state.ball.x), int(state.ball.y))
    return None


def _in_line_result(
    point: tuple[int, int] | None,
    stump_points: StumpPoints | None,
) -> tuple[bool | None, str]:
    if point is None or stump_points is None or not stump_points.is_valid():
        return None, "unknown"
    inside = is_inside_corridor(point[0], point[1], stump_points)
    return inside, "in line" if inside else "not in line"


def infer_cv_verdict(
    state: DRSState,
    stump_points: StumpPoints | None,
    *,
    live: bool = False,
    finished: bool = False,
    in_progress: bool = False,
) -> tuple[str, str]:
    """Provisional OUT/NOT OUT/REVIEW from geometry when full verdict not latched yet."""
    if state.contact_kind == "bat":
        return "NOT OUT", "Ball hit the bat before the pad"
    if state.contact_kind == "review":
        return "REVIEW", "Bat or pad contact is not clear enough to decide"

    point = _decision_point(state)
    x = point[0] if point else 0
    y = point[1] if point else 0

    stump_ok = stump_points is not None and stump_points.is_valid()
    pad_event = (
        state.contact_kind == "pad"
        or state.pad_detected
        or state.last_motion_class == "Pad"
    )

    if pad_event and state.pad_sighted and not state.corridor_fits_pad:
        return "REVIEW", "Pad contact seen but stump corridor does not match this wicket"

    if pad_event and stump_ok and x != 0 and y != 0:
        inside = is_inside_corridor(x, y, stump_points)
        if inside:
            return "OUT", "Provisional: pad contact inside stump corridor"
        return "NOT OUT", "Provisional: pad contact outside stump corridor"

    rel = corridor_relative(x, y, stump_points) if x and y else None
    if stump_ok and rel is not None and state.ball.x != 0:
        line = corridor_assessment(rel)
        prefix = "Live tracking" if live else ("Playback" if in_progress else "Analysis")
        if 0.38 <= rel <= 0.62:
            return "REVIEW", f"{prefix}: ball {line} — likely hitting wickets if pad contact"
        return "REVIEW", f"{prefix}: ball {line}"

    tracked = len(state.trajectory_pitch_points)
    if finished and tracked == 0 and state.pitch_point is None and state.ball.x == 0:
        return "REVIEW", "No ball was found in this clip"
    if state.pitch_point is not None and (finished or state.ball.x == 0):
        return "REVIEW", "Ball tracked onto the pitch — pad contact was not confirmed"
    if tracked and (finished or state.ball.x == 0):
        return "REVIEW", f"Ball tracked across {tracked} frames — impact was not confirmed"

    if live and state.ball.x != 0:
        return "REVIEW", "Live ball tracking — awaiting pad/impact moment"

    if live:
        traj = len(state.trajectory_pitch_points)
        if stump_ok and traj == 0 and state.ball.x == 0:
            return "REVIEW", "Live analysis — ball not detected yet; stumps calibrated"
        return "REVIEW", "Live analysis — waiting for ball detection"

    if in_progress:
        if stump_ok and state.ball.x == 0 and tracked == 0:
            return "REVIEW", "Playback — ball not detected yet; stumps calibrated"
        return "REVIEW", "Playback — waiting for pad or impact"

    return "REVIEW", "Manual AI analysis — play to pad/LBW moment or scrub to impact frame"


def build_delivery_evidence(
    state: DRSState,
    *,
    mode: str,
    frame_pos: int,
    delivery_id: int,
    stump_points: StumpPoints | None,
    clip_path: str | None = None,
    scorer: ConfidenceScorer | None = None,
    manual: bool = False,
    live: bool = False,
    finished: bool = False,
    in_progress: bool = False,
    frame_index: int | None = None,
    ball_frame_index: int = -1,
    pad_frame_index: int = -1,
    pitch_frame_index: int = -1,
) -> DeliveryEvidence | None:
    live_camera = bool(live) and str(mode).lower() == "live"
    playback_active = bool(in_progress) and not live_camera
    ball_visible = state.ball.x != 0 or state.ball.y != 0
    if not state.verdict and not manual and not live_camera and not playback_active:
        return None
    if (live_camera or playback_active) and not ball_visible and not state.verdict and len(state.trajectory_pitch_points) == 0:
        if stump_points is None or not stump_points.is_valid():
            return None

    if state.verdict:
        cv_verdict = state.verdict
        cv_reason = state.verdict_reason
    else:
        cv_verdict, cv_reason = infer_cv_verdict(
            state,
            stump_points,
            live=live_camera,
            finished=finished,
            in_progress=playback_active or (manual and not live_camera),
        )

    traj_count = len(state.trajectory_pitch_points)
    if traj_count == 0 and ball_visible:
        traj_count = 1
    tq = tracking_quality(len(state.trajectory_pitch_points) or (1 if ball_visible else 0))
    stump_ok = stump_points is not None and stump_points.is_valid()
    bat_known = state.bat_leg != 10000 or state.pad_sighted

    scorer = scorer or ConfidenceScorer()

    ball_x = int(state.ball.x)
    ball_y = int(state.ball.y)
    if finished and ball_x == 0 and ball_y == 0 and state.trajectory_points:
        ball_x, ball_y = int(state.trajectory_points[-1][0]), int(state.trajectory_points[-1][1])
        ball_visible = True

    decision = _decision_point(state)
    if decision is None and ball_visible:
        decision = (ball_x, ball_y)
    rel = corridor_relative(decision[0], decision[1], stump_points) if decision else None
    in_line, in_line_result = _in_line_result(decision, stump_points)
    pad_contact = bool(state.pad_detected or state.contact_kind == "pad")

    confidence_report = scorer.score(
        ball_confidence=state.ball.confidence,
        ball_source=state.ball.source,
        trajectory_point_count=traj_count,
        tracking_quality=tq,
        stump_calibrated=stump_ok,
        bat_leg_known=bat_known,
        pad_detected=pad_contact,
        corridor_relative=rel,
        ball_visible=ball_visible,
        live_analysis=live_camera or playback_active,
    )

    current_frame = frame_pos if frame_index is None else frame_index
    stump_dict = stump_points.to_dict() if stump_ok and stump_points is not None else None

    return DeliveryEvidence(
        mode=mode,
        frame_pos=frame_pos,
        delivery_id=delivery_id,
        cv_verdict=cv_verdict,
        cv_reason=cv_reason,
        ball_x=ball_x,
        ball_y=ball_y,
        ball_source=state.ball.source,
        ball_confidence=state.ball.confidence,
        impact_point=state.impact_point,
        pitch_point=state.pitch_point,
        motion_class=state.last_motion_class,
        pad_detected=pad_contact,
        trajectory_point_count=traj_count,
        tracking_quality=tq,
        stump_calibrated=stump_ok,
        corridor_relative=rel,
        corridor_assessment=corridor_assessment(rel),
        confidence_report=confidence_report,
        clip_path=clip_path,
        live_analysis=live_camera,
        frame_index=current_frame,
        ball_path=_ball_path(state),
        pad_sighted=bool(state.pad_sighted),
        pad_contact=pad_contact,
        pad_box=state.pad_box,
        bat_box=state.bat_box,
        contact_kind=state.contact_kind,
        stump_points=stump_dict,
        corridor_fits_pad=bool(state.corridor_fits_pad),
        in_line=in_line,
        in_line_result=in_line_result,
        ball_frame_index=ball_frame_index,
        pad_frame_index=pad_frame_index,
        pitch_frame_index=pitch_frame_index,
    )
