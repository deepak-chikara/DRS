"""Decision logic for pitch, impact, and pad detection."""

from __future__ import annotations

import cv2

from drs.config import DRSConfig
from drs.detectors.pad_detector import PadSighting, box_distance
from drs.fusion.calibration import StumpPoints
from drs.state import DRSState


def ball_pitch_pad(
    x: int,
    x_prev: int,
    prev_x_diff: int,
    y: int,
    y_prev: int,
    prev_y_diff: int,
    bat_leg: int,
) -> tuple[str, int, int]:
    """Classify ball motion as Pad, Pitch, or Motion (from original main.py).

    Kept for callers that still inspect motion. Pad contact is no longer
    taken from this jump. A pad event needs a pad sighting and the ball path.
    """
    if x_prev == 0 and y_prev == 0:
        return "Motion", 0, 0

    if abs(x - x_prev) > 3 * abs(prev_x_diff) and abs(prev_x_diff) > 0:
        if y < bat_leg:
            return "Pad", x - x_prev, y - y_prev

    if y - y_prev < 0 and prev_y_diff > 0:
        if y < bat_leg:
            return "Pad", x - x_prev, y - y_prev
        return "Pitch", x - x_prev, y - y_prev

    return "Motion", x - x_prev, y - y_prev


class EventDetector:
    """Detect pitch point, impact, and pad events from per-frame state."""

    def __init__(self, config: DRSConfig):
        self.config = config
        self._delivery_motion_frames = 0
        self._delivery_latched = False
        self._ball_history: list[tuple[int, int]] = []
        self._last_moving_ball: tuple[int, int] | None = None
        self._missing_after_approach = 0
        self._contact_locked = False
        self._ball_has_pitched = False
        self._saw_downward_flight = False

    def reset(self) -> None:
        self._delivery_motion_frames = 0
        self._delivery_latched = False
        self._ball_history.clear()
        self._last_moving_ball = None
        self._missing_after_approach = 0
        self._contact_locked = False
        self._ball_has_pitched = False
        self._saw_downward_flight = False

    def _ball_speed(self, state: DRSState) -> float:
        b = state.ball
        return float((b.prev_x_diff ** 2 + b.prev_y_diff ** 2) ** 0.5)

    def _delivery_in_progress(self, state: DRSState) -> bool:
        """True once the ball is moving toward the batsman (post-release)."""
        if self._delivery_latched:
            return True

        b = state.ball
        min_motion = self.config.delivery_motion_min_px
        if b.x == 0 and b.y == 0:
            return False

        toward_batsman = b.prev_y_diff >= min_motion
        if self._ball_speed(state) >= min_motion and toward_batsman:
            self._delivery_motion_frames += 1
        elif self._delivery_motion_frames > 0:
            self._delivery_motion_frames -= 1

        if self._delivery_motion_frames >= self.config.delivery_motion_frames:
            self._delivery_latched = True
        return self._delivery_latched

    def process_frame(
        self,
        state: DRSState,
        pitch_contours: list,
        batsman_contours: list,
        *,
        pad_sighting: PadSighting | None = None,
        stump_points: StumpPoints | None = None,
        frame_shape: tuple[int, int] | None = None,
    ) -> None:
        x = state.ball.x
        y = state.ball.y
        min_motion = self.config.delivery_motion_min_px

        motion_class, _, _ = ball_pitch_pad(
            x,
            state.ball.x_prev,
            state.ball.prev_x_diff,
            y,
            state.ball.y_prev,
            state.ball.prev_y_diff,
            state.bat_leg,
        )
        state.last_motion_class = motion_class

        delivery_active = self._delivery_in_progress(state)
        if delivery_active and state.ball.prev_y_diff >= min_motion:
            self._saw_downward_flight = True
        if (
            delivery_active
            and self._saw_downward_flight
            and state.ball.prev_y_diff < 0
            and (x != 0 or y != 0)
        ):
            self._ball_has_pitched = True
        if state.pitch_point is not None:
            self._ball_has_pitched = True

        if state.pitch_point is None and delivery_active and x != 0 and y != 0:
            if state.ball.prev_y_diff < min_motion:
                state.pitch_counter = 0
            else:
                on_pitch = False
                for cnt in pitch_contours:
                    if cv2.contourArea(cnt) <= self.config.pitch_area_min:
                        continue
                    if cv2.pointPolygonTest(cnt, (x, y), False) >= 0:
                        on_pitch = True
                        break
                if on_pitch:
                    state.pitch_counter += 1
                else:
                    state.pitch_counter = 0
                if state.pitch_counter > self.config.pitch_stable_frames:
                    state.pitch_point = (x, y)

        sighting = pad_sighting or PadSighting()
        state.pad_sighted = bool(sighting.found)
        state.pad_box = sighting.pad_box if state.pad_sighted else None
        state.bat_box = sighting.bat_box if sighting.found else None
        state.corridor_fits_pad = bool(sighting.corridor_fits)
        if state.pad_box is not None:
            state.bat_leg = int(state.pad_box[1] + state.pad_box[3])
        else:
            state.bat_leg = 10000

        if x != 0 or y != 0:
            self._ball_history.append((x, y))
            if len(self._ball_history) > 24:
                self._ball_history = self._ball_history[-24:]
            if self._ball_speed(state) >= min_motion:
                self._last_moving_ball = (x, y)
            self._missing_after_approach = 0
        elif self._last_moving_ball is not None:
            # A ball that had already settled is not a contact when a shoe covers it.
            if not self._ball_is_settled() and not self._recently_settled():
                self._missing_after_approach += 1
            else:
                self._missing_after_approach = 0
                self._last_moving_ball = None

        # Contact is judged after the ball has pitched. A flying ball beside
        # the batsman is not a pad or bat hit. The bounce itself is enough:
        # the pitch-point latch can miss a short bounce.
        if not self._contact_locked and delivery_active and self._ball_has_pitched:
            self._judge_contact(state, sighting, stump_points, frame_shape)

        if state.lbw_detected or state.pad_detected:
            state.lbw_detected = state.lbw_detected or state.pad_detected

    def _judge_contact(
        self,
        state: DRSState,
        sighting: PadSighting,
        stump_points: StumpPoints | None,
        frame_shape: tuple[int, int] | None,
    ) -> None:
        pad_box = state.pad_box
        bat_box = state.bat_box
        if pad_box is None and bat_box is None:
            return

        radius = self._contact_radius(pad_box, stump_points, frame_shape)
        x, y = state.ball.x, state.ball.y
        ball_visible = x != 0 or y != 0

        if ball_visible:
            settled = self._ball_is_settled()
            pad_hit = pad_box is not None and self._ball_on_pad_face(x, y, pad_box, radius)
            bat_hit = bat_box is not None and box_distance(x, y, bat_box) <= radius
            if settled and not pad_hit and not bat_hit:
                return
            if pad_hit or bat_hit:
                self._lock_contact(state, x, y, pad_hit, bat_hit, pad_box, bat_box, radius)
                return

        # The tracker can lose the ball as it reaches the bat or pad.
        # That is a possible contact, not a confirmed hit.
        approach_pt = None
        if ball_visible:
            approach_pt = (x, y)
        elif self._last_moving_ball is not None and self._missing_after_approach <= 3:
            approach_pt = self._last_moving_ball
        if approach_pt is None or pad_box is None:
            return
        if (self._ball_is_settled() or self._recently_settled()) and ball_visible:
            return
        ax, ay = approach_pt
        approach = radius * 2.6
        if frame_shape is not None:
            approach = max(approach, max(frame_shape) * 0.07)
        near_pad = box_distance(ax, ay, pad_box) <= approach
        near_bat = bat_box is not None and box_distance(ax, ay, bat_box) <= approach
        approaching = self._path_approaching(pad_box, bat_box)
        if (near_pad or near_bat) and approaching and (not ball_visible or self._missing_after_approach > 0):
            self._contact_locked = True
            state.contact_kind = "review"
            state.impact_point = (ax, ay)
            state.impact_locked = True
            state.verdict = ""
            return
        if (near_pad or near_bat) and approaching and not ball_visible:
            self._contact_locked = True
            state.contact_kind = "review"
            state.impact_point = (ax, ay)
            state.impact_locked = True

    def _lock_contact(
        self,
        state: DRSState,
        x: int,
        y: int,
        pad_hit: bool,
        bat_hit: bool,
        pad_box: tuple[int, int, int, int] | None,
        bat_box: tuple[int, int, int, int] | None,
        radius: float,
    ) -> None:
        self._contact_locked = True
        state.impact_point = (x, y)
        state.impact_locked = True
        state.delivery_count += 1

        if pad_hit and bat_hit and pad_box is not None and bat_box is not None:
            pad_d = box_distance(x, y, pad_box)
            bat_d = box_distance(x, y, bat_box)
            if abs(pad_d - bat_d) <= max(6.0, radius * 0.45):
                state.contact_kind = "review"
                return
            if bat_d < pad_d:
                pad_hit, bat_hit = False, True
            else:
                pad_hit, bat_hit = True, False

        if bat_hit and not pad_hit:
            state.contact_kind = "bat"
            state.last_motion_class = "Bat"
            return
        if pad_hit and not bat_hit:
            # Bat first if an earlier path point was already on the bat.
            if bat_box is not None and self._earlier_bat_touch(bat_box, radius):
                state.contact_kind = "bat"
                state.last_motion_class = "Bat"
                return
            state.contact_kind = "pad"
            state.pad_detected = True
            state.last_motion_class = "Pad"
            state.lbw_detected = True
            return
        state.contact_kind = "review"

    def _earlier_bat_touch(self, bat_box: tuple[int, int, int, int], radius: float) -> bool:
        if len(self._ball_history) < 2:
            return False
        for px, py in self._ball_history[:-1]:
            if box_distance(px, py, bat_box) <= radius:
                return True
        return False

    def _ball_on_pad_face(
        self,
        x: int,
        y: int,
        pad_box: tuple[int, int, int, int],
        radius: float,
    ) -> bool:
        px, py, pw, ph = pad_box
        # A ball sitting on the mat beside the boots is below the pad face.
        if y > py + ph + radius * 0.35:
            return False
        return box_distance(x, y, pad_box) <= radius

    def _ball_is_settled(self) -> bool:
        if len(self._ball_history) < 4:
            return False
        recent = self._ball_history[-4:]
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        return (max(xs) - min(xs) <= 6) and (max(ys) - min(ys) <= 6)

    def _recently_settled(self) -> bool:
        if len(self._ball_history) < 8:
            return False
        recent = self._ball_history[-10:]
        xs = [p[0] for p in recent]
        ys = [p[1] for p in recent]
        return (max(xs) - min(xs) <= 12) and (max(ys) - min(ys) <= 20)

    def _path_approaching(
        self,
        pad_box: tuple[int, int, int, int] | None,
        bat_box: tuple[int, int, int, int] | None,
    ) -> bool:
        if len(self._ball_history) < 3:
            return False
        target = bat_box or pad_box
        if target is None:
            return False
        tx, ty = target[0] + 0.5 * target[2], target[1] + 0.5 * target[3]
        first = self._ball_history[0]
        last = self._ball_history[-1]
        d0 = ((first[0] - tx) ** 2 + (first[1] - ty) ** 2) ** 0.5
        d1 = ((last[0] - tx) ** 2 + (last[1] - ty) ** 2) ** 0.5
        return d1 + 8 < d0

    def _contact_radius(
        self,
        pad_box: tuple[int, int, int, int] | None,
        stump_points: StumpPoints | None,
        frame_shape: tuple[int, int] | None,
    ) -> float:
        base = float(max(self.config.impact_distance_px, 16))
        if stump_points is not None and stump_points.is_valid():
            stump_w = abs(stump_points.striker_leg[0] - stump_points.striker_off[0])
            base = max(base, stump_w * 0.28)
        if pad_box is not None:
            base = max(base, pad_box[2] * 0.12)
        if frame_shape is not None:
            base = max(base, max(frame_shape) * 0.012)
        return base
