"""Hybrid detector: YOLO primary, color-based fallback."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from drs.detectors.ball_flight import BallFlightTracker
from drs.detectors.pad_detector import PadDetector, PadSighting, stump_points_fit_frame
from drs.detectors.sightscreen import SightScreenTracker
from drs.detectors.yolo_detector import Detection, YOLODetector
from drs.fusion.calibration import StumpPoints
from drs.tracking.kalman_ball import BallTracker
from pitch import SURFACE_UNKNOWN, anchored_pitch_contour, detect_pitch_surface

_ANALYSIS_SIDE = 960


@dataclass
class HybridResult:
    ball_x: int
    ball_y: int
    ball_source: str
    ball_confidence: float
    ball_overlay: np.ndarray | None
    batsman_contours: list
    yolo_person: Detection | None
    pitch_contours: list
    pitch_surface: str = SURFACE_UNKNOWN
    pad_sighting: PadSighting | None = None
    frame_index: int = -1
    pitch_frame_index: int = -1
    ball_frame_index: int = -1
    pad_frame_index: int = -1


def _ground_pitch(contours: list, frame_h: int) -> list:
    """Keep the playing surface. A yellow-green net at the top of the frame is not the pitch."""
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
    return kept or contours


def analysis_frame(img: np.ndarray) -> tuple[np.ndarray, float, float]:
    """One shrink of the current frame, shared by ball, pad, bat, and pitch."""
    height, width = img.shape[:2]
    long_side = max(height, width)
    if long_side <= _ANALYSIS_SIDE:
        return img, 1.0, 1.0
    scale = _ANALYSIS_SIDE / float(long_side)
    small = cv2.resize(
        img,
        (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
        interpolation=cv2.INTER_AREA,
    )
    return small, width / float(small.shape[1]), height / float(small.shape[0])


def _scale_stumps(stump_points: StumpPoints | None, sx: float, sy: float) -> StumpPoints | None:
    if stump_points is None:
        return None

    def _pt(point: tuple[int, int]) -> tuple[int, int]:
        return int(round(point[0] * sx)), int(round(point[1] * sy))

    return StumpPoints(
        striker_off=_pt(stump_points.striker_off),
        striker_leg=_pt(stump_points.striker_leg),
        bowler_off=_pt(stump_points.bowler_off),
        bowler_leg=_pt(stump_points.bowler_leg),
    )


def _scale_contours(contours: list, sx: float, sy: float) -> list:
    if sx == 1.0 and sy == 1.0:
        return contours
    scaled = []
    for cnt in contours:
        c = cnt.copy().astype(np.float64)
        c[:, :, 0] *= sx
        c[:, :, 1] *= sy
        scaled.append(c.astype(np.int32))
    return scaled


class HybridDetector:
    def __init__(
        self,
        detection_mode: str,
        hsv_values: dict,
        rgb_lower: np.ndarray,
        rgb_upper: np.ndarray,
        canny1: int,
        canny2: int,
        yolo_model: str = "yolov8n.pt",
        yolo_ball_conf: float = 0.25,
        yolo_person_conf: float = 0.4,
        detection_scale: float = 1.0,
        pitch_cache_frames: int = 15,
    ):
        self.detection_mode = detection_mode
        self.hsv_values = hsv_values
        self.rgb_lower = rgb_lower
        self.rgb_upper = rgb_upper
        self.canny1 = canny1
        self.canny2 = canny2
        self.detection_scale = max(0.25, min(1.0, detection_scale))
        self.pitch_cache_frames = max(1, pitch_cache_frames)
        self._sightscreen = SightScreenTracker()
        self._flight = BallFlightTracker()
        self._pad = PadDetector(yolo_model=yolo_model, use_yolo=True)
        self.yolo = YOLODetector(yolo_model, yolo_ball_conf, yolo_person_conf) if detection_mode != "color" else None
        self.tracker = BallTracker()
        self._pitch_contours: list = []
        self._pitch_surface: str = SURFACE_UNKNOWN
        self._pitch_cache_counter = 0
        self._stump_points: StumpPoints | None = None

    def set_stump_points(self, stump_points: StumpPoints | None) -> None:
        """Use calibrated stumps as the 10 ft pitch-width anchor."""
        changed = stump_points != self._stump_points
        self._stump_points = stump_points
        if changed:
            self._pitch_contours = []
            self._pitch_cache_counter = 0

    def reset_tracker(self) -> None:
        self.tracker.reset()
        self._sightscreen.reset()
        self._flight.reset()
        self._pad.reset()

    def update_hsv(self, hsv_values: dict) -> None:
        self.hsv_values = dict(hsv_values)

    def _resize_for_detection(self, img: np.ndarray) -> tuple[np.ndarray, float, float]:
        h, w = img.shape[:2]
        scale = self.detection_scale
        if scale >= 1.0:
            return img, 1.0, 1.0
        sw = max(320, int(w * scale))
        sh = max(240, int(h * scale))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        return small, w / sw, h / sh

    def process(self, img: np.ndarray, frame_index: int = -1) -> HybridResult:
        # Ball, pad, bat, and pitch all read this shrink of the current frame.
        small, sx, sy = analysis_frame(img)
        long_side = max(img.shape[:2])
        scale = 1.0 if long_side <= _ANALYSIS_SIDE else (_ANALYSIS_SIDE / float(long_side))

        # The HSV largest-blob rule is not used: it locked onto noise on these clips.
        found = self._flight.update(img, small=small, scale=scale)
        if found is not None:
            color_x, color_y = found
        else:
            color_x, color_y = 0, 0

        pad_sighting = self._pad.detect(
            img,
            self._stump_points,
            small=small,
            sx=sx,
            sy=sy,
            frame_index=frame_index,
        )
        batsman_contours = []
        if pad_sighting.found and pad_sighting.pad_contour is not None:
            batsman_contours.append(pad_sighting.pad_contour)

        # Pitch is measured on this same frame. A cached outline from an earlier
        # frame would put the bounce test on a different picture from the ball.
        area_scale = (small.shape[0] * small.shape[1]) / float(img.shape[0] * img.shape[1])
        area_min = max(200, int(50000 * area_scale))
        surface_contours, surface = detect_pitch_surface(small, area_min=area_min)
        self._pitch_surface = surface
        stumps = self._stump_points
        small_stumps = None
        if stumps is not None and stump_points_fit_frame(stumps, img.shape[1], img.shape[0]):
            small_stumps = _scale_stumps(stumps, 1.0 / sx, 1.0 / sy)
        if small_stumps is not None and small_stumps.is_valid():
            anchored = anchored_pitch_contour(
                small,
                small_stumps,
                surface_contours,
                area_min=max(200, int(area_min * 0.15)),
                surface=surface,
            )
            if anchored is not None:
                self._pitch_contours = _scale_contours([anchored], sx, sy)
            else:
                self._pitch_contours = _ground_pitch(
                    _scale_contours(surface_contours, sx, sy),
                    img.shape[0],
                )
        else:
            self._pitch_contours = _ground_pitch(
                _scale_contours(surface_contours, sx, sy),
                img.shape[0],
            )
        pitch_contours = self._pitch_contours

        yolo_ball: Detection | None = None
        yolo_person: Detection | None = None

        yolo_small, yolo_sx, yolo_sy = small, sx, sy
        # Colour mode never runs this YOLO pass. Resizing the 8K frame for it
        # only slowed playback.
        if self.detection_mode in ("yolo", "hybrid") and self.detection_scale < 1.0:
            yolo_small, yolo_sx, yolo_sy = self._resize_for_detection(img)
        if self.detection_mode in ("yolo", "hybrid") and self.yolo and self.yolo.available:
            yolo_ball, yolo_person, _ = self.yolo.detect(yolo_small)
            if yolo_ball:
                yolo_ball = Detection(
                    int(yolo_ball.x * yolo_sx), int(yolo_ball.y * yolo_sy),
                    int(yolo_ball.width * yolo_sx), int(yolo_ball.height * yolo_sy),
                    yolo_ball.confidence, yolo_ball.class_name,
                )
            if yolo_person:
                yolo_person = Detection(
                    int(yolo_person.x * yolo_sx), int(yolo_person.y * yolo_sy),
                    int(yolo_person.width * yolo_sx), int(yolo_person.height * yolo_sy),
                    yolo_person.confidence, yolo_person.class_name,
                )

        ball_x, ball_y = 0, 0
        ball_source = "none"
        ball_conf = 0.0

        if color_x != 0 or color_y != 0:
            ball_x, ball_y = color_x, color_y
            ball_source = "tracker"
            ball_conf = 0.78
        elif self.detection_mode == "yolo" and yolo_ball:
            ball_x, ball_y = yolo_ball.x, yolo_ball.y
            ball_source = "yolo"
            ball_conf = yolo_ball.confidence
        # The flight tracker already coasts a short miss. Do not invent a ball
        # on idle frames from the Kalman filter.

        if ball_x != 0 or ball_y != 0:
            self.tracker.update(ball_x, ball_y)

        if pad_sighting.found and pad_sighting.batsman_box is not None:
            bx, by, bw, bh = pad_sighting.batsman_box
            yolo_person = Detection(
                bx + bw // 2,
                by + bh // 2,
                bw,
                bh,
                pad_sighting.confidence,
                "person",
                source=pad_sighting.source,
            )

        return HybridResult(
            ball_x=ball_x,
            ball_y=ball_y,
            ball_source=ball_source,
            ball_confidence=ball_conf,
            ball_overlay=None,
            batsman_contours=batsman_contours,
            yolo_person=yolo_person,
            pitch_contours=pitch_contours,
            pitch_surface=self._pitch_surface,
            pad_sighting=pad_sighting,
            frame_index=frame_index,
            pitch_frame_index=frame_index,
            ball_frame_index=frame_index,
            pad_frame_index=frame_index,
        )
