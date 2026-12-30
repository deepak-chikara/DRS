"""Headless DRS engine for Qt UI and programmatic use."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np

from drs.config import DRSConfig
from drs.decision.events import EventDetector
from drs.decision.verdict import VerdictEngine
from drs.detectors.hybrid import HybridDetector
from drs.fusion.calibration import PitchCalibration, StumpPoints, pixel_to_pitch_normalized
from drs.fusion.dual_display import compose_dual_panels
from drs.fusion.height import (
    height_hint_text,
    predict_post_pad_path,
    pixel_to_height_sample,
)
from drs.paths import app_root, user_calibration_dir, user_clips_dir, user_matches_dir, user_sessions_dir
from drs.recording.delivery_clip import DRSCallRecord, DeliveryClipExporter, export_drs_call_clip
from drs.recording.match_recorder import MatchRecorder
from drs.session.logger import ClipExporter, DeliveryRecord, SessionLog
from drs.sources import FilePrefetcher, ThreadedFrameGrabber, VideoSource, frame_for_archive
from drs.state import DRSState
from drs.sync.frame_sync import BufferedFrame, FrameSynchronizer, RingBuffer
from drs.ui.display import draw_overlays, render_frame
from drs.ui.playback import PlaybackState, ViewMode

logger = logging.getLogger("drs.engine")


def _same_flight(points: list[tuple[float, float]], x: int, y: int) -> bool:
    """True when a long step still follows the recent ball direction."""
    if len(points) < 2:
        return False
    (x0, y0), (x1, y1) = points[-2], points[-1]
    vx, vy = x1 - x0, y1 - y0
    wx, wy = float(x) - x1, float(y) - y1
    denom = ((vx * vx + vy * vy) * (wx * wx + wy * wy)) ** 0.5
    if denom == 0:
        return False
    return (vx * wx + vy * wy) / denom >= 0.7


class DRSEngine:
    """Core detection and playback logic without OpenCV windowing."""

    def __init__(self, config: DRSConfig):
        self.config = config
        self.state = DRSState()
        self.event_detector = EventDetector(config)
        self.verdict_engine = VerdictEngine(config)
        self.ring_buffer = RingBuffer(config.ring_buffer_capacity)
        self.session_log = SessionLog(ground_name=config.ground_id or "DRS Session")
        clips = user_clips_dir() if config.session_log_dir == "sessions" else Path(config.session_log_dir) / "clips"
        self.clip_exporter = ClipExporter(clips)
        self._delivery_clip_exporter = DeliveryClipExporter()
        self._match_recorder: MatchRecorder | None = None
        self._pitch_homography: np.ndarray | None = None
        self._drs_call_pending: float | None = None
        self._drs_delivery_id = 0

        hsv = config.ball_hsv or {
            "hmin": 10, "smin": 44, "vmin": 192,
            "hmax": 125, "smax": 114, "vmax": 255,
        }
        self.detector = self._make_detector()
        self.detector_leg: HybridDetector | None = None
        if config.dual_camera_enabled:
            self.detector_leg = self._make_detector()

        self._source: VideoSource | None = None
        self._source_leg: VideoSource | None = None
        self._grabber: ThreadedFrameGrabber | None = None
        self._grabber_leg: ThreadedFrameGrabber | None = None
        self._frame_sync: FrameSynchronizer | None = None
        self._current_leg_frame: np.ndarray | None = None
        self._leg_sync_ok = True
        self._video_fps = 30.0
        self._sequential_play = False
        self._stump_points: StumpPoints | None = None
        self._stump_points_leg: StumpPoints | None = None
        self._stump_points_locked = False
        self._stump_from_calibration = False
        self._last_verdict = ""
        self._last_analysis_frame = -1
        self._current_frame_index = -1
        self._ball_frame_index = -1
        self._pad_frame_index = -1
        self._pitch_frame_index = -1
        self._prime_stumps_on_open = False
        self._prefetch: FilePrefetcher | None = None
        self._prefetch_leg: FilePrefetcher | None = None
        self._archive_frame = None
        self._last_drs_call_record_path: Path | None = None
        self._load_calibration()
        self._sync_detector_stumps()

    def _make_detector(self) -> HybridDetector:
        hsv = self.config.ball_hsv or {
            "hmin": 10, "smin": 44, "vmin": 192,
            "hmax": 125, "smax": 114, "vmax": 255,
        }
        return HybridDetector(
            detection_mode=self.config.detection_mode,
            hsv_values=hsv,
            rgb_lower=np.array(self.config.batsman_rgb_lower),
            rgb_upper=np.array(self.config.batsman_rgb_upper),
            canny1=self.config.batsman_canny1,
            canny2=self.config.batsman_canny2,
            yolo_model=self.config.yolo_model,
            yolo_ball_conf=self.config.yolo_ball_confidence,
            yolo_person_conf=self.config.yolo_person_confidence,
            detection_scale=self.config.detection_scale,
            pitch_cache_frames=self.config.pitch_cache_frames,
        )

    @property
    def dual_mode(self) -> bool:
        return self.config.dual_camera_enabled

    @property
    def stump_points_leg(self) -> StumpPoints | None:
        return self._stump_points_leg

    @property
    def is_live(self) -> bool:
        return self.config.mode == "live"

    @property
    def current_frame_index(self) -> int:
        return self._current_frame_index

    @property
    def ball_frame_index(self) -> int:
        return self._ball_frame_index

    @property
    def pad_frame_index(self) -> int:
        return self._pad_frame_index

    @property
    def pitch_frame_index(self) -> int:
        return self._pitch_frame_index

    @property
    def match_recording_path(self) -> Path | None:
        if self._match_recorder:
            return self._match_recorder.current_path
        return None

    @property
    def recording_elapsed(self) -> float:
        if self._match_recorder:
            return self._match_recorder.elapsed_seconds
        return 0.0

    @property
    def stump_points(self) -> StumpPoints | None:
        return self._stump_points

    @property
    def video_fps(self) -> float:
        return self._video_fps

    @property
    def total_frames(self) -> int:
        if self._source and self.config.mode != "live":
            if self.dual_mode and self._source_leg:
                return min(self._source.total_frames, self._source_leg.total_frames)
            return self._source.total_frames
        return 0

    def _sync_detector_stumps(self) -> None:
        self.detector.set_stump_points(self._stump_points)
        if self.detector_leg is not None:
            self.detector_leg.set_stump_points(self._stump_points_leg)

    def set_stump_points(self, points: StumpPoints | None, *, from_calibration: bool = False) -> None:
        self._stump_points = points
        if points is not None:
            self._stump_points_locked = True
            self._stump_from_calibration = from_calibration
        self._sync_detector_stumps()

    def set_stump_points_leg(self, points: StumpPoints | None) -> None:
        self._stump_points_leg = points
        self._sync_detector_stumps()

    def reload_calibration(self) -> None:
        """Re-read calibration JSON into end-on / leg-side stump points."""
        self._stump_from_calibration = False
        self._stump_points_locked = False
        self._stump_points = None
        self._stump_points_leg = None
        self._pitch_homography = None
        self._load_calibration()
        self._sync_detector_stumps()

    def capture_live_frames(self) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Grab latest end-on and (if dual) leg-side frames for live calibration."""
        end_on = None
        leg = None
        if self._grabber:
            pkt = self._grabber.read_latest()
            if pkt is not None and pkt.frame is not None:
                end_on = pkt.frame.copy()
        if self._grabber_leg:
            pkt = self._grabber_leg.read_latest()
            if pkt is not None and pkt.frame is not None:
                leg = pkt.frame.copy()
        return end_on, leg

    def reset_auto_stump_lock(self) -> None:
        """Clear auto-derived stumps when opening a new video (keep file calibration)."""
        if self._stump_from_calibration:
            return
        self._stump_points = None
        self._stump_points_locked = False
        self._sync_detector_stumps()

    def _try_lock_stumps_from_pitch(
        self,
        pitch_contours: list,
        frame_h: int,
        frame_w: int | None = None,
    ) -> None:
        if self._stump_points_locked or self._stump_from_calibration:
            return
        from drs.ui.stumps import stump_points_from_pitch_contour

        derived = stump_points_from_pitch_contour(
            pitch_contours, self.config, frame_h, frame_w,
        )
        if derived is not None:
            self._stump_points = derived
            self._stump_points_locked = True
            self._sync_detector_stumps()
            logger.info("Locked stump corridor from pitch detection")

    def _load_calibration(self) -> None:
        if not self.config.calibration_file:
            user_cal = user_calibration_dir() / f"{self.config.ground_id}.json"
            if user_cal.is_file():
                self.config.calibration_file = str(user_cal)
            else:
                logger.warning("No stump calibration — using pitch heuristic lines")
                self._sync_detector_stumps()
                return

        cal_path = Path(self.config.calibration_file)
        if not cal_path.is_absolute():
            cal_path = app_root() / cal_path
        if not cal_path.is_file():
            cal_path = user_calibration_dir() / cal_path.name
        cal = PitchCalibration.load(cal_path)
        if cal is None:
            logger.error("Could not load calibration: %s", cal_path)
            self._sync_detector_stumps()
            return
        self._stump_points = (
            cal.get_stump_points("end_on")
            or cal.get_stump_points("primary")
        )
        self._stump_points_leg = cal.get_stump_points("leg_side")
        cam = (
            cal.cameras.get("end_on")
            or cal.cameras.get("primary")
            or next(iter(cal.cameras.values()), None)
        )
        if cam is not None:
            self._pitch_homography = cam.homography
        if self._stump_points:
            self._stump_points_locked = True
            self._stump_from_calibration = True
            logger.info("Loaded stump calibration for ground '%s'", cal.ground_id)
        self._sync_detector_stumps()

    def _open_live_camera(self, cam_key: str) -> tuple[VideoSource | None, ThreadedFrameGrabber | None, str]:
        cam = self.config.cameras.get(cam_key)
        # Fallbacks for older configs: primary→end_on, secondary→leg_side
        if (not cam or not cam.enabled) and cam_key == "end_on":
            cam = self.config.cameras.get("primary")
        if (not cam or not cam.enabled) and cam_key == "leg_side":
            cam = self.config.cameras.get("secondary")
        if not cam or not cam.enabled:
            return None, None, f"No camera configured: {cam_key}"
        source = VideoSource(cam.type, cam.source, cam.name or cam_key)
        grabber = ThreadedFrameGrabber(source)
        if not grabber.start():
            return None, None, f"Cannot open live camera: {cam_key} ({cam.type}:{cam.source})"
        return source, grabber, ""

    def open(self) -> tuple[bool, str]:
        if self.config.mode == "live":
            if self.dual_mode:
                self._source, self._grabber, err = self._open_live_camera("end_on")
                if not self._grabber:
                    return False, err or "Cannot open end-on camera."
                self._source_leg, self._grabber_leg, err = self._open_live_camera("leg_side")
                if not self._grabber_leg:
                    if self._grabber:
                        self._grabber.stop()
                        self._grabber = None
                    if self._source:
                        self._source.release()
                        self._source = None
                    return False, err or "Cannot open leg-side camera."
                # WiFi phone streams often need a wider window than USB.
                sync_ms = max(self.config.sync_max_diff_ms, 33)
                self._frame_sync = FrameSynchronizer(
                    max_diff_ms=sync_ms,
                    use_frame_index=False,
                )
            else:
                cam = self.config.cameras.get("primary") or self.config.cameras.get("end_on")
                if not cam or not cam.enabled:
                    return False, "No camera configured for live mode."
                self._source = VideoSource(cam.type, cam.source, cam.name)
                self._grabber = ThreadedFrameGrabber(self._source)
                if not self._grabber.start():
                    return False, f"Cannot open live camera ({cam.type}:{cam.source})."
            self._video_fps = 30.0
            self.reset_delivery()
            self.reset_auto_stump_lock()
            if self.config.recording_enabled:
                out_dir = (
                    Path(self.config.recording_output_dir)
                    if self.config.recording_output_dir
                    else user_matches_dir()
                )
                self._match_recorder = MatchRecorder(
                    self.config.ground_id,
                    self._video_fps,
                    enabled=True,
                    output_dir=out_dir,
                    segment_minutes=self.config.recording_segment_minutes,
                    record_width=self.config.recording_width,
                )
                self._match_recorder.start()
            return True, ""

        path = self.config.video_path
        if not Path(path).is_file():
            return False, f"Video file not found: {path}"

        if self.dual_mode:
            leg_path = self.config.video_path_leg_side
            if not leg_path or not Path(leg_path).is_file():
                return False, f"Leg-side video not found: {leg_path or '(not set)'}"
            self._source = VideoSource("file", path, "end_on")
            self._source_leg = VideoSource("file", leg_path, "leg_side")
            if not self._source.open() or not self._source_leg.open():
                return False, "Cannot open dual video files."
            if not self._source.probe() or not self._source_leg.probe():
                self._source.release()
                self._source_leg.release()
                return False, "Cannot decode dual video frames."
            self._video_fps = max(min(self._source.fps, self._source_leg.fps), 1.0)
        else:
            self._source = VideoSource("file", path, "video")
            if not self._source.open():
                return False, f"Cannot open video: {path}"
            if not self._source.probe():
                self._source.release()
                return False, f"Cannot decode video frames: {path}"
            self._video_fps = max(self._source.fps, 1.0)

        self._sequential_play = False
        self.reset_delivery()
        self.reset_auto_stump_lock()
        self._prime_stumps_on_open = not self._stump_from_calibration and not self._stump_points_locked
        return True, ""

    def _prime_stump_lock_from_video_start(self) -> None:
        """Lock stump corridor from the clearest early frame (wide striker-end pitch row)."""
        if self._stump_from_calibration or self._stump_points_locked:
            return
        if self._source is None or self.config.mode == "live":
            return

        from drs.ui.stumps import score_pitch_frame_for_stump_lock

        best_score = -1.0
        best_contours: list | None = None
        best_shape: tuple[int, int] | None = None
        scan_frames = min(20, max(1, self._source.total_frames))

        for frame_idx in range(scan_frames):
            self._source.seek(frame_idx)
            ret, frame = self._source.read()
            if not ret or frame is None:
                continue
            result = self.detector.process(frame, frame_index=frame_idx)
            score = score_pitch_frame_for_stump_lock(
                result.pitch_contours,
                self.config,
                frame.shape[0],
                frame.shape[1],
            )
            if score > best_score:
                best_score = score
                best_contours = result.pitch_contours
                best_shape = (frame.shape[0], frame.shape[1])

        if best_contours is not None and best_shape is not None:
            self._try_lock_stumps_from_pitch(
                best_contours, best_shape[0], best_shape[1],
            )

        self._source.seek(0)
        if self._source_leg is not None:
            self._source_leg.seek(0)

    def prime_stumps_if_needed(self) -> None:
        """Scan early frames for stump corridor once (deferred from open)."""
        if not self._prime_stumps_on_open or self.config.mode == "live":
            return
        self._prime_stump_lock_from_video_start()
        self._prime_stumps_on_open = False
        if self._source is not None:
            self._source.seek(0)
            self._sequential_play = False
        if self._source_leg is not None:
            self._source_leg.seek(0)

    def close(self) -> None:
        if self._match_recorder:
            self._match_recorder.stop()
            self._match_recorder = None
        if self._grabber_leg:
            self._grabber_leg.stop()
            self._grabber_leg = None
        if self._grabber:
            self._grabber.stop()
            self._grabber = None
        if self._source_leg:
            self._source_leg.release()
            self._source_leg = None
        self._stop_file_prefetch()
        if self._source:
            self._source.release()
            self._source = None
        self._frame_sync = None
        self._current_leg_frame = None
        self.session_log.save(user_sessions_dir())

    def finalize_tracked_delivery(self) -> None:
        """Mark the bounce when a short clip ends before the live pitch counter fills."""
        if self.state.pitch_point is not None or not self.state.trajectory_points:
            return
        import cv2

        for x, y in reversed(self.state.trajectory_points):
            point = (float(x), float(y))
            for contour in self.detector._pitch_contours:
                if cv2.contourArea(contour) <= self.config.pitch_area_min:
                    continue
                if cv2.pointPolygonTest(contour, point, False) >= 0:
                    self.state.pitch_point = (int(x), int(y))
                    return

    def reset_delivery(self) -> None:
        self.state.reset_delivery()
        self.event_detector.reset()
        self.detector.reset_tracker()
        if self.detector_leg:
            self.detector_leg.reset_tracker()
        self._last_verdict = ""

    def notify_frame_position(self, frame_pos: int) -> None:
        """Reset delivery state when jumping backward or skipping frames."""
        prev = self._last_analysis_frame
        if prev >= 0 and (frame_pos < prev or frame_pos - prev > 1):
            self.reset_delivery()
        self._last_analysis_frame = frame_pos

    def _collect_trajectory(self, x: int, y: int, frame_w: int, frame_h: int) -> None:
        if x == 0 and y == 0:
            return
        if self.state.impact_locked and len(self.state.trajectory_pitch_points) >= 4:
            return
        if not self.event_detector._delivery_in_progress(self.state):
            return

        nx, ny = pixel_to_pitch_normalized(
            x, y,
            frame_w=frame_w,
            frame_h=frame_h,
            homography=self._pitch_homography,
            stump_points=self._stump_points,
        )

        if self.state.trajectory_pitch_points:
            last_nx, last_ny = self.state.trajectory_pitch_points[-1]
            last_x, last_y = self.state.trajectory_points[-1]
            step = ((x - last_x) ** 2 + (y - last_y) ** 2) ** 0.5
            # Keep a normal frame-to-frame step, including a ball that travels down the frame.
            # A faster step is kept only when it continues the same flight onto the pitch.
            if step < 4 or step > 280 or (step > 180 and not _same_flight(self.state.trajectory_points, x, y)):
                return
            if abs(nx - last_nx) > 0.14 and abs(ny - last_ny) < 0.025:
                return

        self.state.trajectory_points.append((float(x), float(y)))
        self.state.trajectory_pitch_points.append((nx, ny))

    def trigger_drs_call(self) -> int:
        """Mark a DRS call; clip is finalized after post-roll seconds."""
        self._drs_delivery_id += 1
        self._drs_call_pending = time.time()
        self.state.delivery_count = self._drs_delivery_id
        return self._drs_delivery_id

    def finalize_drs_call_if_ready(self) -> Path | None:
        if self._drs_call_pending is None:
            return None
        if time.time() - self._drs_call_pending < self.config.clip_post_roll_seconds:
            return None
        call_time = self._drs_call_pending
        delivery_id = self._drs_delivery_id
        clip_path = export_drs_call_clip(
            self.ring_buffer.as_list(),
            call_time,
            delivery_id,
            self._video_fps,
            pre_seconds=self.config.clip_pre_roll_seconds,
            post_seconds=self.config.clip_post_roll_seconds,
            exporter=self._delivery_clip_exporter,
        )
        match_path = str(self.match_recording_path) if self.match_recording_path else None
        if clip_path:
            record = DRSCallRecord(
                delivery_id=delivery_id,
                timestamp=call_time,
                clip_path=str(clip_path),
                match_recording_path=match_path,
                trajectory_points=[[p[0], p[1]] for p in self.state.trajectory_pitch_points],
                pitch_point=list(self.state.pitch_point) if self.state.pitch_point else None,
                impact_point=list(self.state.impact_point) if self.state.impact_point else None,
                verdict=self.state.verdict,
                verdict_reason=self.state.verdict_reason,
                confidence_overall=self.state.confidence_overall,
                ai_advisory=None,
            )
            self._last_drs_call_record_path = self._delivery_clip_exporter.save_call_record(record)
        self._drs_call_pending = None
        return clip_path

    def process_frame(self, frame: np.ndarray, frame_index: int | None = None) -> np.ndarray:
        if frame_index is not None:
            self._current_frame_index = frame_index
        if self.dual_mode and self._current_leg_frame is not None:
            return self.process_dual_frames(frame, self._current_leg_frame)
        return self._process_end_on_frame(frame)

    def process_dual_frames(self, end_on: np.ndarray, leg_side: np.ndarray) -> np.ndarray:
        display_e = self._process_end_on_frame(end_on, record=False)
        # Height fusion only when cameras are within sync tolerance.
        display_l = self._process_leg_side_frame(leg_side, fuse_height=self._leg_sync_ok)
        sync_ms = self.state.sync_quality_ms
        composite = compose_dual_panels(
            display_e,
            display_l,
            sync_ok=self._leg_sync_ok,
            sync_ms=sync_ms,
        )
        if self._match_recorder and self.is_live:
            self._match_recorder.write(composite)
        return composite

    def _process_end_on_frame(self, frame: np.ndarray, *, record: bool = True) -> np.ndarray:
        self.state.update_ball_prev()
        result = self.detector.process(frame, frame_index=self._current_frame_index)
        self._ball_frame_index = result.ball_frame_index
        self._pad_frame_index = result.pad_frame_index
        self._pitch_frame_index = result.pitch_frame_index
        self._try_lock_stumps_from_pitch(result.pitch_contours, frame.shape[0], frame.shape[1])
        self.state.ball.x = result.ball_x
        self.state.ball.y = result.ball_y
        self.state.ball.source = result.ball_source
        self.state.ball.confidence = result.ball_confidence
        self.state.update_ball_diff()
        self.event_detector.process_frame(
            self.state,
            result.pitch_contours,
            result.batsman_contours,
            pad_sighting=result.pad_sighting,
            stump_points=self._stump_points,
            frame_shape=frame.shape[:2],
        )
        self._collect_trajectory(result.ball_x, result.ball_y, frame.shape[1], frame.shape[0])
        self.verdict_engine.evaluate(self.state, self._stump_points)
        self._maybe_log_delivery()
        display = render_frame(frame, result, self.state, self.config, self._stump_points)
        if record and self._match_recorder and self.is_live:
            self._match_recorder.write(frame)
        return display

    def _process_leg_side_frame(self, frame: np.ndarray, *, fuse_height: bool = True) -> np.ndarray:
        if self.detector_leg is None:
            return frame
        result = self.detector_leg.process(frame, frame_index=self._current_frame_index)
        if fuse_height:
            self._collect_leg_trajectory(result.ball_x, result.ball_y, frame.shape[0])
        elif self._stump_points_leg is None or not self._stump_points_leg.is_valid():
            self.state.height_hint = "Height: calibrate leg-side stumps (Tools → Calibrate Dual)"
        elif not self._leg_sync_ok:
            self.state.height_hint = "Height paused — cameras out of sync"
        return draw_overlays(
            frame, result, self.state, self.config, self._stump_points_leg, role="leg_side",
        )

    def _collect_leg_trajectory(self, x: int, y: int, frame_h: int) -> None:
        if x == 0 and y == 0:
            return
        if not self.event_detector._delivery_in_progress(self.state):
            return
        if self._stump_points_leg is None or not self._stump_points_leg.is_valid():
            self.state.height_hint = "Height: calibrate leg-side stumps (Tools → Calibrate Dual)"
            return
        if self.state.trajectory_leg_points:
            lx, ly = self.state.trajectory_leg_points[-1]
            if (x - lx) ** 2 + (y - ly) ** 2 < 4:
                return
        self.state.trajectory_leg_points.append((float(x), float(y)))
        sample = pixel_to_height_sample(x, y, self._stump_points_leg, frame_h=frame_h)
        if sample is not None:
            self.state.height_profile.append((sample.pitch_length_norm, sample.height_m))
            self.state.height_hint = height_hint_text(self.state.height_profile)
        if self.state.impact_locked and len(self.state.height_profile) >= 2:
            self.state.post_pad_profile = predict_post_pad_path(self.state.height_profile)

    def _maybe_log_delivery(self) -> None:
        if not self.state.verdict or self.state.verdict == self._last_verdict:
            return
        self._last_verdict = self.state.verdict
        self.session_log.add_delivery(
            DeliveryRecord(
                delivery_id=self.state.delivery_count or len(self.session_log.deliveries) + 1,
                timestamp=time.time(),
                lbw_detected=self.state.lbw_detected,
                pad_detected=self.state.pad_detected,
                pitch_point=self.state.pitch_point,
                impact_point=self.state.impact_point,
                motion_class=self.state.last_motion_class,
                fused_ball=self.state.fused_ball_pitch,
                verdict=self.state.verdict,
                verdict_reason=self.state.verdict_reason,
                confidence_overall=self.state.confidence_overall,
                ai_advisory=self._ai_advisory_dict_from_state(),
            )
        )
        logger.info(
            "Verdict: %s (%.0f%% confidence) — %s",
            self.state.verdict,
            self.state.confidence_overall * 100,
            self.state.verdict_reason,
        )

    def apply_advisory_result(self, result) -> None:
        """Apply AI advisory to runtime state (main thread only)."""
        from drs.services.advisory.models import AdvisoryResult

        if not isinstance(result, AdvisoryResult):
            return
        self.state.ai_verdict = result.recommended_verdict
        self.state.ai_summary = result.summary
        self.state.ai_pending = False

        if self._last_drs_call_record_path and self._last_drs_call_record_path.is_file():
            from drs.recording.delivery_clip import patch_call_record_ai
            patch_call_record_ai(self._last_drs_call_record_path, result.to_dict())

        self._log_ai_audit(result)

    def _log_ai_audit(self, result) -> None:
        from drs.services.advisory.prompts import PROMPT_VERSION

        if not self.session_log.deliveries:
            return
        record = self.session_log.deliveries[-1]
        record.ai_advisory = {
            **result.to_dict(),
            "prompt_version": PROMPT_VERSION,
            "model": result.model or self.config.ollama_model,
            "provider": result.provider or self.config.ai_provider,
        }

    def _ai_advisory_dict_from_state(self) -> dict | None:
        if not self.state.ai_verdict:
            return None
        return {
            "recommended_verdict": self.state.ai_verdict,
            "summary": self.state.ai_summary,
        }

    def read_frame(self, playback: PlaybackState) -> tuple[np.ndarray | None, bool]:
        if playback.mode == ViewMode.BUFFER:
            entry = self.ring_buffer.get_at(playback.buffer_index)
            if entry is None:
                return None, False
            frame = entry.combined_frame if entry.combined_frame is not None else entry.primary_frame
            return frame, True

        if self.config.mode == "live":
            pkt = self._grabber.read_next() if self._grabber else None
            if pkt is None:
                return None, False
            self._current_frame_index = max(0, pkt.frame_index - 1)
            if self.dual_mode and self._grabber_leg and self._frame_sync:
                pkt_leg = self._grabber_leg.read_next()
                synced = self._frame_sync.sync(pkt, pkt_leg)
                self.state.sync_quality_ms = synced.sync_delta_ms
                self._leg_sync_ok = synced.synced
                self._current_leg_frame = (
                    synced.secondary.frame.copy()
                    if synced.secondary is not None
                    else None
                )
            else:
                self._current_leg_frame = None
                self._leg_sync_ok = True
            return pkt.frame, True

        if self._source is None:
            return None, False

        if playback.mode == ViewMode.PLAYING:
            if not self._sequential_play:
                self._stop_file_prefetch()
                if playback.frame_pos > 0:
                    self._source.seek(playback.frame_pos)
                    if self.dual_mode and self._source_leg:
                        self._source_leg.seek(playback.frame_pos)
                self._sequential_play = True
                self._start_file_prefetch()
            elif self._prefetch is None:
                self._start_file_prefetch()
            packet = self._prefetch.read_next() if self._prefetch else None
            if packet is None or packet.frame is None:
                return None, False
            frame = packet.frame
            self._archive_frame = packet.archive_frame
            self._current_frame_index = max(0, packet.frame_index - 1)
            leg_ok = True
            if self.dual_mode and self._source_leg:
                packet_leg = self._prefetch_leg.read_next() if self._prefetch_leg else None
                leg_ok = packet_leg is not None and packet_leg.frame is not None
                self._current_leg_frame = packet_leg.frame.copy() if leg_ok else None
                self._leg_sync_ok = leg_ok
                self.state.sync_quality_ms = 0.0 if leg_ok else None
            else:
                self._current_leg_frame = None
            return frame, bool(frame is not None and leg_ok)

        self._stop_file_prefetch()
        self._sequential_play = False
        self._source.seek(playback.frame_pos)
        if self.dual_mode and self._source_leg:
            self._source_leg.seek(playback.frame_pos)
        ret, frame = self._source.read()
        if ret:
            self._current_frame_index = max(0, self._source.frame_index - 1)
        if self.dual_mode and self._source_leg:
            ret_leg, leg_frame = self._source_leg.read()
            self._current_leg_frame = leg_frame.copy() if ret_leg and leg_frame is not None else None
            self._leg_sync_ok = self._current_leg_frame is not None
            return frame, bool(ret and frame is not None and self._current_leg_frame is not None)
        self._current_leg_frame = None
        return frame, bool(ret and frame is not None)

    def on_playback_action(self, action: str | None, playback: PlaybackState, prev_mode: ViewMode) -> None:
        if action in ("restart", "jump_start"):
            self.reset_delivery()
            self._last_analysis_frame = -1
        if action in ("restart", "jump_start", "step_back", "step_forward", "jump_end", "pause"):
            self._stop_file_prefetch()
            self._sequential_play = False
        if action == "restart" and self._source:
            self._source.seek(0)
            if self._source_leg is not None:
                self._source_leg.seek(0)
            playback.frame_pos = 0
            self.reset_auto_stump_lock()
            self._prime_stump_lock_from_video_start()
        if action == "pause":
            if playback.mode == ViewMode.PAUSED and prev_mode == ViewMode.PLAYING:
                playback.frame_pos = max(0, playback.frame_pos - 1)
                self._sequential_play = False
            elif playback.mode == ViewMode.PLAYING and prev_mode == ViewMode.PAUSED:
                self._sequential_play = True

    def _start_file_prefetch(self) -> None:
        if self._source is None or self.config.mode == "live":
            return
        self._stop_file_prefetch()
        self._prefetch = FilePrefetcher(self._source)
        self._prefetch.start()
        if self.dual_mode and self._source_leg is not None:
            self._prefetch_leg = FilePrefetcher(self._source_leg)
            self._prefetch_leg.start()

    def _stop_file_prefetch(self) -> None:
        if self._prefetch is not None:
            self._prefetch.stop()
            self._prefetch = None
        if self._prefetch_leg is not None:
            self._prefetch_leg.stop()
            self._prefetch_leg = None

    def push_buffer(self, frame: np.ndarray, display: np.ndarray) -> None:
        secondary = frame_for_archive(self._current_leg_frame)
        primary = self._archive_frame if self._archive_frame is not None else frame_for_archive(frame)
        self._archive_frame = None
        self.ring_buffer.push(BufferedFrame(
            timestamp=time.time(),
            primary_frame=primary,
            secondary_frame=secondary,
            state_snapshot={"verdict": self.state.verdict},
            combined_frame=frame_for_archive(display),
        ))

    def save_clip(self, playback: PlaybackState) -> Path | None:
        frames = self.ring_buffer.as_list()
        if not frames:
            return None
        if playback.mode == ViewMode.BUFFER:
            clip = [frames[playback.buffer_index]]
        else:
            clip = frames[-min(150, len(frames)):]
        return self.clip_exporter.export(clip, self.state.delivery_count or 1, self._video_fps)
