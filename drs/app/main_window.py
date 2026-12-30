"""DRS Pro main window."""

from __future__ import annotations

import logging
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QIcon, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QFileDialog,
    QDockWidget,
    QLabel,
    QMainWindow,
    QMessageBox,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from drs import __app_name__, __version__
from drs.app.about_dialog import AboutDialog
from drs.app.advisory_panel import AdvisoryPanel, advisory_panel_title
from drs.app.advisory_worker import AdvisoryWorker
from drs.app.dual_calibrate_dialog import DualCalibrateDialog
from drs.app.dual_video_widget import DualVideoWidget
from drs.app.pitch_diagram_widget import PitchDiagramWidget
from drs.app.playback_worker import PlaybackWorker
from drs.app.settings_dialog import SettingsDialog
from drs.app.setup_wizard import SetupWizard
from drs.app.timeline_widget import TimelineWidget
from drs.app.video_widget import VideoWidget
from drs.config import DRSConfig, save_config
from drs.grounds import apply_ground_preset, save_ground_preset
from drs.app.clip_browser_dialog import ClipBrowserDialog
from drs.app.live_setup_dialog import LiveSetupDialog
from drs.engine import DRSEngine
from drs.fusion.calibration import PitchCalibration
from drs.paths import app_root, bundled_doc_path, user_calibration_dir, user_config_path
from drs.services.advisory.factory import create_advisory_service
from drs.services.advisory.models import AdvisoryResult, DeliveryEvidence
from drs.ui.calibrate_stumps import calibrate_stumps_on_frame, read_calibration_frame
from drs.ui.display import overlay_key_text
from drs.ui.playback import ViewMode, speed_readout_text


def playback_status_error(msg: str) -> str:
    """Status text for a playback or detection error, with the next action."""
    text = (msg or "").strip() or "Playback error"
    lower = text.lower()
    if "detect" in lower or "yolo" in lower:
        action = "Step to another frame, or lower Detection scale in Settings"
    elif "camera" in lower or "live" in lower:
        action = "Check the camera, then continue"
    elif "frame" in lower:
        action = "Step back, seek, or press R to restart"
    else:
        action = "Continue reviewing, or reopen the video"
    if action.lower() in lower:
        return text
    return f"{text} — {action}"


def review_stopped_text(msg: str) -> str:
    """Modal text for a failure that stops the review, with the next action."""
    text = (msg or "").strip() or "Review stopped"
    lower = text.lower()
    if "camera" in lower or "live" in lower:
        action = "Check the camera, then start the live match again from File → Start Live Match."
    else:
        action = "Open another video with File → Open Video."
    if action.lower() in lower:
        return text
    return f"{text}\n\n{action}"

logger = logging.getLogger("drs.app")


class MainWindow(QMainWindow):
    def __init__(self, config: DRSConfig, app_icon: QIcon | None = None):
        super().__init__()
        self.config = config
        self.setWindowTitle(__app_name__)
        if app_icon is not None and not app_icon.isNull():
            self.setWindowIcon(app_icon)
        self.resize(1280, 720)

        self._engine = DRSEngine(config)
        self._worker: PlaybackWorker | None = None
        self._review_epoch = 0
        self._advisory_epoch = 0

        central = QWidget()
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        self._video_layout = layout
        self._video = VideoWidget()
        self._overlay_key = QLabel(overlay_key_text())
        self._overlay_key.setWordWrap(True)
        self._overlay_key.setStyleSheet("color: #cccccc; padding: 4px 8px;")
        self._timeline = TimelineWidget()
        layout.addWidget(self._video, stretch=1)
        layout.addWidget(self._overlay_key)
        layout.addWidget(self._timeline)

        self._diagram = PitchDiagramWidget()
        self._diagram_dock = QDockWidget("Pitch diagram", self)
        self._diagram_dock.setWidget(self._diagram)
        self._diagram_dock.setMinimumWidth(320)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self._diagram_dock)

        self._advisory_service = create_advisory_service(config)
        self._advisory_worker = AdvisoryWorker(self._advisory_service, self)
        self._advisory_panel = AdvisoryPanel()
        self._advisory_panel.set_provider_name(self._advisory_service.provider_name)
        self._advisory_status_label = ""
        self._advisory_result_provider = ""
        self._advisory_dock = QDockWidget("AI Review", self)
        self._advisory_dock.setWidget(self._advisory_panel)
        self._advisory_dock.setMinimumHeight(180)
        # Keep the two review docks apart so neither is hidden behind the other.
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self._advisory_dock)
        self.resizeDocks([self._diagram_dock], [360], Qt.Orientation.Horizontal)
        self.resizeDocks([self._advisory_dock], [220], Qt.Orientation.Vertical)
        if not config.ai_enabled:
            self._advisory_panel.set_enabled(False)
        else:
            self._advisory_worker.check_provider()
        self._update_advisory_title()
        self._advisory_worker.advisory_ready.connect(self._on_advisory_ready)
        self._advisory_worker.advisory_failed.connect(self._on_advisory_failed)
        self._advisory_worker.provider_status.connect(self._on_advisory_status)

        self._status = QStatusBar()
        self.setStatusBar(self._status)
        self._status.showMessage(f"{__app_name__} v{__version__} — Open a video to begin")
        self._speed = QLabel("Process — fps · Source — fps · —")
        self._status.addPermanentWidget(self._speed)

        self._build_menus()
        self._build_toolbar()
        self._bind_shortcuts()
        self._bind_timeline()

    def _build_menus(self) -> None:
        file_menu = self.menuBar().addMenu("&File")
        open_act = QAction("&Open Video...", self)
        open_act.triggered.connect(self._open_video)
        file_menu.addAction(open_act)
        dual_act = QAction("Open &Dual Review...", self)
        dual_act.triggered.connect(self._open_dual_review)
        file_menu.addAction(dual_act)
        live_act = QAction("Start &Live Match...", self)
        live_act.triggered.connect(self._start_live)
        file_menu.addAction(live_act)
        save_act = QAction("&Save Clip", self)
        save_act.triggered.connect(self._save_clip)
        file_menu.addAction(save_act)
        clips_act = QAction("&Browse Clips...", self)
        clips_act.triggered.connect(self._browse_clips)
        file_menu.addAction(clips_act)
        file_menu.addSeparator()
        exit_act = QAction("E&xit", self)
        exit_act.triggered.connect(self.close)
        file_menu.addAction(exit_act)

        tools_menu = self.menuBar().addMenu("&Tools")
        export_act = QAction("Export &Diagram Video...", self)
        export_act.triggered.connect(self._export_diagram)
        tools_menu.addAction(export_act)
        ai_act = QAction("Analyze Delivery with &AI", self)
        ai_act.triggered.connect(self._analyze_with_ai)
        tools_menu.addAction(ai_act)
        ai_settings_act = QAction("AI &Settings...", self)
        ai_settings_act.triggered.connect(self._settings)
        tools_menu.addAction(ai_settings_act)
        cal_act = QAction("&Calibrate Stumps...", self)
        cal_act.triggered.connect(self._calibrate)
        tools_menu.addAction(cal_act)
        dual_cal_act = QAction("Calibrate &Dual Cameras...", self)
        dual_cal_act.triggered.connect(self._calibrate_dual)
        tools_menu.addAction(dual_cal_act)
        setup_act = QAction("&Setup Wizard...", self)
        setup_act.triggered.connect(self._run_wizard)
        tools_menu.addAction(setup_act)
        settings_act = QAction("&Settings...", self)
        settings_act.triggered.connect(self._settings)
        tools_menu.addAction(settings_act)

        help_menu = self.menuBar().addMenu("&Help")
        guide_act = QAction("&User Guide", self)
        guide_act.triggered.connect(self._open_user_guide)
        help_menu.addAction(guide_act)
        help_menu.addSeparator()
        about_act = QAction("&About", self)
        about_act.triggered.connect(self._about)
        help_menu.addAction(about_act)

    def _build_toolbar(self) -> None:
        tb = QToolBar("Main")
        self.addToolBar(tb)
        for label, slot in (
            ("Open", self._open_video),
            ("Live", self._start_live),
            ("DRS Call", self._drs_call),
            ("Calibrate", self._calibrate),
            ("Save Clip", self._save_clip),
        ):
            act = QAction(label, self)
            act.triggered.connect(slot)
            tb.addAction(act)

    def _bind_shortcuts(self) -> None:
        QShortcut(QKeySequence(Qt.Key.Key_Space), self, self._toggle_play)
        QShortcut(QKeySequence("J"), self, lambda: self._step(1, back=True))
        QShortcut(QKeySequence("K"), self, lambda: self._step(1, back=False))
        QShortcut(QKeySequence("A"), self, lambda: self._step(5, back=True))
        QShortcut(QKeySequence("D"), self, lambda: self._step(5, back=False))
        QShortcut(QKeySequence("R"), self, self._restart)
        QShortcut(QKeySequence("S"), self, self._save_clip)
        QShortcut(QKeySequence("F9"), self, self._drs_call)
        QShortcut(QKeySequence(Qt.Key.Key_Home), self, self._jump_start)
        QShortcut(QKeySequence(Qt.Key.Key_End), self, self._jump_end)
        QShortcut(QKeySequence("B"), self, self._enter_buffer)
        QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._exit_buffer)

    def _bind_timeline(self) -> None:
        self._timeline.play_pause_clicked.connect(self._toggle_play)
        self._timeline.step_back_clicked.connect(lambda: self._step(5, back=True))
        self._timeline.step_forward_clicked.connect(lambda: self._step(5, back=False))
        self._timeline.step_back_one_clicked.connect(lambda: self._step(1, back=True))
        self._timeline.step_forward_one_clicked.connect(lambda: self._step(1, back=False))
        self._timeline.restart_clicked.connect(self._restart)
        self._timeline.position_changed.connect(self._seek)

    def _stop_worker(self) -> None:
        if self._worker:
            # A slow-to-exit thread must not keep painting the previous source.
            self._worker.blockSignals(True)
            self._worker.stop()
            self._worker = None

    def _swap_video_widget(self) -> None:
        dual = self.config.dual_camera_enabled
        if dual and not isinstance(self._video, DualVideoWidget):
            old = self._video
            self._video = DualVideoWidget()
            self._video_layout.replaceWidget(old, self._video)
            old.deleteLater()
        elif not dual and not isinstance(self._video, VideoWidget):
            old = self._video
            self._video = VideoWidget()
            self._video_layout.replaceWidget(old, self._video)
            old.deleteLater()

    def _start_worker(self) -> None:
        self._stop_worker()
        self._clear_review_result()
        self._swap_video_widget()
        self._engine = DRSEngine(self.config)
        self._worker = PlaybackWorker(self._engine, self)
        self._worker.frame_ready.connect(self._on_frame_ready)
        self._worker.position_changed.connect(self._on_position)
        self._worker.verdict_changed.connect(self._on_verdict)
        self._worker.playback_ended.connect(self._on_playback_ended)
        self._worker.error.connect(self._on_error)
        self._worker.warning.connect(self._on_warning)
        self._worker.speed_updated.connect(self._on_speed)
        self._worker.recording_status.connect(self._on_recording_status)
        self._worker.trajectory_updated.connect(self._on_trajectory)
        self._worker.drs_clip_ready.connect(self._on_drs_clip_ready)
        self._worker.delivery_evidence_ready.connect(self._on_delivery_evidence)
        self._refresh_advisory_service()
        if self.config.mode != "live":
            # Show the first usable frame and wait. Calibration uses this picture.
            self._worker.start_paused()
        self._worker.start()
        self._sync_play_toggle()
        self._timeline.set_buffer_mode(False)
        if self.config.mode != "live":
            self._status.showMessage("Paused on the first frame — Space to play, R to restart")

    def _on_frame_ready(self, frame) -> None:
        # Frames queued by a worker that has since been replaced must be dropped.
        if self.sender() is not self._worker:
            return
        self._video.show_frame(frame)
        self._sync_review_to_frame()

    def _clear_review_result(self) -> None:
        self._review_epoch += 1
        self._video.clear_verdict_banner()
        self._advisory_panel.clear()

    def _sync_review_to_frame(self) -> None:
        worker = self._worker
        if worker is None:
            return
        verdict = worker.engine.state.verdict or ""
        shown = getattr(self._video, "_verdict", "")
        if not verdict:
            if shown:
                self._clear_review_result()
            return
        if verdict != shown:
            self._on_verdict(verdict, worker.engine.state.verdict_reason or "")

    def _refresh_advisory_service(self) -> None:
        self._advisory_service = create_advisory_service(self.config)
        self._advisory_worker.set_service(self._advisory_service)
        self._advisory_panel.set_provider_name(self._advisory_service.provider_name)
        self._advisory_status_label = ""
        self._advisory_result_provider = ""
        if self.config.ai_enabled:
            self._advisory_panel.set_enabled(True)
            self._advisory_dock.show()
            self._advisory_worker.check_provider()
        else:
            self._advisory_panel.set_enabled(False)
            self._advisory_panel.set_provider_status(False, "Disabled — enable in Settings")
        self._update_advisory_title()

    def _update_advisory_title(self) -> None:
        provider = getattr(self._advisory_service, "provider_name", "") or ""
        if not self.config.ai_enabled:
            provider = "none"
        self._advisory_dock.setWindowTitle(
            advisory_panel_title(
                provider,
                self._advisory_status_label,
                self._advisory_result_provider,
            )
        )

    def _on_advisory_status(self, available: bool, label: str) -> None:
        self._advisory_status_label = label
        self._advisory_panel.set_provider_status(available, label)
        self._update_advisory_title()
        if self.config.ai_enabled and "Grok key is missing" in label:
            self._status.showMessage("Grok key is missing — using Ollama until XAI_API_KEY is set")
        elif self.config.ai_enabled and not available:
            if self._advisory_service.provider_name == "grok":
                self._status.showMessage("Grok key is missing — using Ollama until XAI_API_KEY is set")
            else:
                self._status.showMessage(
                    "AI enabled but Ollama offline — run: ollama serve && ollama pull llama3.2"
                )

    def _on_playback_ended(self) -> None:
        self._timeline.set_playing(False)
        self._timeline.set_buffer_mode(False)
        self._status.showMessage("End of video — press Play or R to restart")
        if not self._worker or not self.config.diagram_enabled:
            return
        st = self._worker.engine.state
        if not st.trajectory_pitch_points:
            return
        self._diagram.set_trajectory(
            list(st.trajectory_pitch_points),
            pitch_bounce=self._worker._plane_point(st.pitch_point),
            impact=self._worker._plane_point(st.impact_point),
            pixel_points=[(p[0], p[1]) for p in st.trajectory_points],
            frame_h=self._worker._last_frame_h,
            stump_points=self._worker.engine.stump_points,
            side_profile=list(st.height_profile) if st.height_profile else None,
            post_pad_profile=list(st.post_pad_profile) if st.post_pad_profile else None,
            height_hint=st.height_hint,
            animate=True,
        )

    def _open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open video", "", "Video (*.mp4 *.avi *.mov)")
        if not path:
            return
        self.config.dual_camera_enabled = False
        self._load_video_path(path)

    def _open_dual_review(self) -> None:
        end_path, _ = QFileDialog.getOpenFileName(
            self, "End-on video (line)", "", "Video (*.mp4 *.avi *.mov)",
        )
        if not end_path:
            return
        leg_path, _ = QFileDialog.getOpenFileName(
            self, "Leg-side video (height)", "", "Video (*.mp4 *.avi *.mov)",
        )
        if not leg_path:
            return
        self.config.mode = "file"
        self.config.dual_camera_enabled = True
        self.config.video_path = end_path
        self.config.video_path_leg_side = leg_path
        save_config(self.config, user_config_path())
        self._start_worker()
        self._status.showMessage(
            f"Dual review: {Path(end_path).name} + {Path(leg_path).name} — paused on the first frame, Space to play",
        )
        self._ask_to_calibrate_before_review()

    def _load_video_path(self, path: str) -> None:
        self.config.mode = "file"
        self.config.dual_camera_enabled = False
        self.config.video_path = path
        save_config(self.config, user_config_path())
        self._start_worker()
        self._status.showMessage(
            f"Loaded: {Path(path).name} — paused on the first frame, Space to play"
        )
        self._ask_to_calibrate_before_review()

    def _start_live(self) -> None:
        dlg = LiveSetupDialog(self.config, self)
        if not dlg.exec():
            return
        save_ground_preset(self.config)
        self._start_worker()
        self._status.showMessage("Live match — recording started (see status bar)")
        if MainWindow.needs_setup(self.config) or MainWindow.needs_dual_setup(self.config):
            if self.config.dual_camera_enabled:
                reply = QMessageBox.question(
                    self,
                    "Calibrate dual cameras",
                    "Dual cameras need stump calibration for this ground.\n\n"
                    "Calibrate end-on + leg-side from live views now?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self._calibrate_dual()
            else:
                reply = QMessageBox.question(
                    self,
                    "Calibrate stumps",
                    "No calibration for this ground.\n\nCalibrate stumps from the live camera now?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if reply == QMessageBox.StandardButton.Yes:
                    self._calibrate(from_live=True)

    def _ask_to_calibrate_before_review(self) -> None:
        """Ask to calibrate a newly opened file before the first delivery is judged."""
        if self.config.mode == "live":
            return
        if self.config.dual_camera_enabled:
            if not self.needs_dual_setup(self.config) and not self.needs_setup(self.config):
                return
            reply = QMessageBox.question(
                self,
                "Calibrate dual cameras",
                "This ground has no stump calibration.\n\n"
                "Calibrate end-on and leg-side from the frames on screen before the first delivery is judged?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._calibrate_dual()
            return
        if not self.needs_setup(self.config):
            return
        reply = QMessageBox.question(
            self,
            "Calibrate stumps",
            "This ground has no stump calibration.\n\n"
            "Calibrate stumps from the frame on screen before the first delivery is judged?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._calibrate()

    def _sync_play_toggle(self) -> None:
        playing = bool(self._worker and self._worker.playback.mode == ViewMode.PLAYING)
        self._timeline.set_playing(playing)

    def _play(self) -> None:
        if self._worker:
            self._worker.play()
            self._timeline.set_playing(True)
            self._timeline.set_buffer_mode(False)

    def _pause(self) -> None:
        if self._worker:
            self._worker.pause()
            self._timeline.set_playing(False)
            self._timeline.set_buffer_mode(False)

    def _toggle_play(self) -> None:
        if self._timeline.is_playing():
            self._pause()
        else:
            self._play()

    def _step(self, delta: int, back: bool) -> None:
        if not self._worker:
            return
        self._clear_review_result()
        if back:
            self._worker.step_back(delta)
        else:
            self._worker.step_forward(delta)
        self._timeline.set_playing(False)
        if self._worker.playback.mode != ViewMode.BUFFER:
            self._timeline.set_buffer_mode(False)

    def _restart(self) -> None:
        if self._worker:
            self._clear_review_result()
            self._worker.restart()
            self._timeline.set_playing(False)
            self._timeline.set_buffer_mode(False)

    def _seek(self, pos: int) -> None:
        if self._worker:
            self._clear_review_result()
            self._worker.seek(pos)
            self._timeline.set_playing(False)
            self._timeline.set_buffer_mode(False)

    def _drs_call(self) -> None:
        if not self._worker or not self._worker.engine.is_live:
            QMessageBox.information(self, "DRS Call", "Start a live match first (File → Start Live Match).")
            return
        self._worker.drs_call()
        self._status.showMessage(
            f"DRS call — saving clip (wait {self.config.clip_post_roll_seconds:.0f}s post-roll)..."
        )

    def _on_drs_clip_ready(self, clip_path: str) -> None:
        self._status.showMessage(f"DRS clip saved: {clip_path}")
        if self.config.ai_enabled and self._worker:
            self._worker.request_advisory(clip_path=clip_path)
        reply = QMessageBox.question(
            self,
            "DRS clip ready",
            f"Clip saved:\n{clip_path}\n\nOpen for frame-by-frame review?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if reply == QMessageBox.StandardButton.Yes:
            self._load_video_path(clip_path)

    def _on_recording_status(self, elapsed: float, path: str) -> None:
        mins = int(elapsed // 60)
        secs = int(elapsed % 60)
        name = Path(path).name if path else "starting..."
        self._status.showMessage(f"REC {mins:02d}:{secs:02d} — {name}")

    def _on_trajectory(self, payload) -> None:
        if not self.config.diagram_enabled:
            return
        if isinstance(payload, dict):
            points = payload.get("points", [])
            pitch_pt = payload.get("pitch_bounce")
            impact_pt = payload.get("impact")
            pixel_pts = payload.get("pixel_points")
            frame_h = payload.get("frame_h", 720)
            stump_points = payload.get("stump_points")
            animate = payload.get("animate", False)
            live_ball = payload.get("live_ball")
            live_pixel = payload.get("live_pixel")
            side_profile = payload.get("side_profile")
            post_pad_profile = payload.get("post_pad_profile")
            height_hint = payload.get("height_hint", "")
        else:
            points = list(payload)
            pitch_pt = None
            impact_pt = None
            pixel_pts = None
            frame_h = 720
            stump_points = None
            animate = False
            live_ball = None
            live_pixel = None
            side_profile = None
            post_pad_profile = None
            height_hint = ""
        if self._worker and not pitch_pt and self._worker.engine.state.pitch_point:
            pitch_pt = self._worker.engine.state.trajectory_pitch_points[-1] if self._worker.engine.state.trajectory_pitch_points else None
        self._diagram.set_trajectory(
            points,
            pitch_bounce=pitch_pt,
            impact=impact_pt,
            pixel_points=pixel_pts,
            frame_h=frame_h,
            stump_points=stump_points,
            side_profile=side_profile,
            post_pad_profile=post_pad_profile,
            height_hint=height_hint,
            animate=animate,
            live_ball=live_ball,
            live_pixel=live_pixel,
        )

    def _export_diagram(self) -> None:
        video = self.config.video_path
        if not Path(video).is_file():
            QMessageBox.warning(self, "Export diagram", "Open a video first.")
            return
        out, _ = QFileDialog.getSaveFileName(
            self, "Save diagram video", f"{Path(video).stem}_diagram.mp4", "Video (*.mp4)",
        )
        if not out:
            return
        try:
            from drs.analysis.video_trajectory import extract_trajectories_from_video
            from drs.ui.pitch_diagram import export_combined_diagram_video

            deliveries = extract_trajectories_from_video(video, self.config)
            if not deliveries:
                QMessageBox.warning(self, "Export diagram", "No ball trajectory detected in this video.")
                return
            best = max(deliveries, key=lambda d: len(d.pitch_points))
            export_combined_diagram_video(
                best.pitch_points,
                best.pixel_points,
                out,
                fps=24.0,
                frame_h=best.frame_h,
                pitch_bounce=best.pitch_bounce,
                impact=best.impact,
                stump_points=best.stump_points,
            )
            self._diagram.set_trajectory(
                best.pitch_points,
                pitch_bounce=best.pitch_bounce,
                impact=best.impact,
                pixel_points=best.pixel_points,
                frame_h=best.frame_h,
                stump_points=best.stump_points,
                animate=True,
            )
            QMessageBox.information(
                self, "Diagram exported",
                f"Saved: {out}\n\n{best.pitch_points.__len__()} tracking points from delivery #{best.delivery_index}.",
            )
        except Exception as exc:
            QMessageBox.critical(self, "Export diagram", str(exc))

    def _save_clip(self) -> None:
        if not self._worker:
            return
        path = self._worker.engine.save_clip(self._worker.playback)
        if path:
            self._status.showMessage(f"Clip saved: {path}")
            QMessageBox.information(self, "Clip saved", str(path))
        else:
            QMessageBox.warning(self, "Save clip", "Nothing in buffer to save.")

    def _calibrate(self, *, from_live: bool = False) -> None:
        # Dual live: prefer dual calibrate so end-on calibrate doesn't wipe leg_side.
        if self.config.dual_camera_enabled and (
            from_live or (self._worker and self._worker.engine.is_live)
        ):
            self._calibrate_dual()
            return

        frame = None
        if from_live or (self._worker and self._worker.engine.is_live):
            if not self._worker:
                QMessageBox.warning(self, "Calibrate", "Start live match first.")
                return
            frame = self._worker.capture_calibration_frame()
            if frame is None:
                QMessageBox.warning(self, "Calibrate", "Cannot read live camera frame.")
                return
        else:
            video = self.config.video_path
            if not Path(video).is_file():
                QMessageBox.warning(self, "Calibrate", "Open a video or start live match first.")
                return
            if self._worker and not self._worker.engine.is_live:
                frame = self._worker.capture_calibration_frame()
            else:
                frame = read_calibration_frame(video)
        if frame is None:
            QMessageBox.critical(self, "Calibrate", "Cannot read calibration frame.")
            return
        cam_name = "end_on" if self.config.dual_camera_enabled else "primary"
        cam = calibrate_stumps_on_frame(frame, camera_name=cam_name)
        if cam is None:
            return
        out = user_calibration_dir() / f"{self.config.ground_id}.json"
        # Preserve existing leg_side calibration when updating end-on only.
        existing = PitchCalibration.load(out) if out.is_file() else None
        cameras = dict(existing.cameras) if existing else {}
        cameras[cam_name] = cam
        if cam_name == "end_on" and "primary" in cameras:
            cameras.pop("primary", None)
        cal = PitchCalibration(
            ground_id=self.config.ground_id,
            pitch_length_m=existing.pitch_length_m if existing else 20.12,
            pitch_width_m=existing.pitch_width_m if existing else 3.05,
            cameras=cameras,
        )
        cal.save(out)
        self.config.calibration_file = str(out)
        save_config(self.config, user_config_path())
        save_ground_preset(self.config)
        target = self._worker.engine if self._worker else self._engine
        target.set_stump_points(cam.stump_points, from_calibration=True)
        QMessageBox.information(self, "Calibration saved", str(out))
        self._reload_current_clip_after_calibration()

    def _reload_current_clip_after_calibration(self) -> None:
        """Restart the open recorded clip so the new corridor is used immediately."""
        if self.config.mode == "live":
            return
        if self._worker and self._worker.engine.is_live:
            return
        video = self.config.video_path
        if not video or not Path(video).is_file():
            return
        self._start_worker()
        self._status.showMessage(
            "Calibration saved — clip reloaded with the new stump corridor"
        )

    def _calibrate_dual(self) -> None:
        live_e = live_l = None
        if self._worker:
            live_e, live_l = self._worker.capture_calibration_pair()
            if live_e is None:
                QMessageBox.warning(
                    self,
                    "Calibrate Dual",
                    "Cannot read end-on live frame. Check the camera stream.",
                )
                return
            if live_l is None and self.config.dual_camera_enabled:
                QMessageBox.warning(
                    self,
                    "Calibrate Dual",
                    "Cannot read leg-side live frame.\n\n"
                    "Check the second phone/stream, then try again.\n"
                    "Or browse two recorded files in the dialog.",
                )
        dlg = DualCalibrateDialog(
            self.config,
            self,
            live_end_on=live_e,
            live_leg_side=live_l,
        )
        if not dlg.exec():
            return
        if self._worker and self._worker.engine.is_live:
            self._worker.engine.reload_calibration()
            self._status.showMessage("Dual calibration applied — continue live match")
        else:
            if self._worker:
                self._worker.stop()
                self._worker = None
            self._start_worker()

    def _run_wizard(self) -> None:
        wizard = SetupWizard(self.config, self)
        if wizard.run_calibration():
            self._engine = DRSEngine(self.config)
            QMessageBox.information(self, "Setup complete", "Calibration saved. Open your video to begin.")

    def _settings(self) -> None:
        dlg = SettingsDialog(self.config, self)
        if dlg.exec():
            was_running = self._worker is not None
            self._refresh_advisory_service()
            if was_running:
                self._start_worker()
            msg = "Settings saved."
            if self.config.ai_enabled:
                msg += " AI Review enabled — use Tools → Analyze Delivery with AI after a pad/LBW moment."
            else:
                msg += " Reopen video to apply detection changes fully."
            self._status.showMessage(msg)

    def _about(self) -> None:
        AboutDialog(self).exec()

    def _on_position(self, pos: int, total: int) -> None:
        self._timeline.set_position(pos, total)
        self._timeline.set_total(total)

    def _on_verdict(self, verdict: str, reason: str) -> None:
        if self.sender() is not None and self.sender() is not self._worker:
            return
        if not verdict:
            self._clear_review_result()
            return
        conf_pct = 0
        ai_note = ""
        ai_verdict = ""
        if self._worker:
            conf_pct = int(self._worker.engine.state.confidence_overall * 100)
            if self._worker.engine.state.ai_verdict:
                ai_verdict = self._worker.engine.state.ai_verdict
                ai_note = f" — AI: {ai_verdict}"
        self._video.set_verdict_banner(
            verdict, confidence=conf_pct, ai_verdict=ai_verdict, reason=reason
        )
        self._status.showMessage(f"Verdict: {verdict} ({conf_pct}% confidence){ai_note} — {reason}")
        logger.info("UI verdict: %s (%d%%)", verdict, conf_pct)

    def _on_delivery_evidence(self, payload) -> None:
        if not self.config.ai_enabled:
            return
        if isinstance(payload, dict):
            evidence = payload.get("evidence")
            force = bool(payload.get("force", False))
        else:
            evidence = payload
            force = False
        if evidence is None:
            return
        self._advisory_panel.show_evidence(evidence)
        self._advisory_panel.set_analyzing()
        self._advisory_epoch = self._review_epoch
        self._advisory_worker.analyze(evidence, force=force)

    def _on_advisory_ready(self, result: AdvisoryResult) -> None:
        if self._advisory_epoch != self._review_epoch:
            return
        self._advisory_panel.show_result(result)
        self._advisory_result_provider = result.provider or ""
        self._update_advisory_title()
        if self._worker:
            self._worker.engine.apply_advisory_result(result)
            self._worker.engine.state.ai_pending = False
        ai = result.recommended_verdict
        self._status.showMessage(
            f"AI review: {ai} ({int(result.confidence * 100)}%) — {result.summary}"
        )

    def _on_advisory_failed(self, message: str) -> None:
        if self._advisory_epoch != self._review_epoch:
            return
        self._advisory_panel.show_error(message)
        if self._worker:
            self._worker.engine.state.ai_pending = False
            self._worker._ai_pending_since = 0.0

    def _analyze_with_ai(self) -> None:
        if not self.config.ai_enabled:
            reply = QMessageBox.question(
                self,
                "AI Advisory",
                "AI Review is not enabled.\n\nOpen Settings now to enable AI advisory?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if reply == QMessageBox.StandardButton.Yes:
                self._settings()
            return
        if not self._worker:
            QMessageBox.warning(self, "AI Advisory", "Open a video or start live match first.")
            return
        if self._advisory_service.provider_name == "none":
            QMessageBox.warning(self, "AI Advisory", "AI service not configured.")
            return
        if not self._advisory_service.is_available():
            if self._advisory_service.provider_name == "ollama":
                QMessageBox.warning(
                    self,
                    "Ollama offline",
                    "Grok key is missing, and Ollama is offline.\n\n"
                    "Set XAI_API_KEY to use Grok, or start Ollama:\n"
                    "1. Install Ollama from https://ollama.com\n"
                    "2. In a terminal: ollama pull llama3.2\n"
                    "3. Ensure Ollama is running (system tray)\n"
                    "4. Tools → Settings → Test Ollama",
                )
            else:
                QMessageBox.warning(
                    self,
                    "AI offline",
                    "The advisory model is not available.",
                )
            return
        ok = self._worker.request_advisory()
        if not ok:
            QMessageBox.information(
                self,
                "AI Advisory",
                "Could not build delivery evidence. Play or scrub to the LBW/pad moment "
                "(when OUT/NOT OUT/REVIEW appears), then try again.",
            )
            return
        self._status.showMessage("AI analysis requested — see AI Review panel…")

    def _on_warning(self, msg: str) -> None:
        logger.warning(msg)
        self._status.showMessage(playback_status_error(msg))

    def _on_error(self, msg: str) -> None:
        logger.error(msg)
        stopped = review_stopped_text(msg)
        self._status.showMessage(stopped.replace("\n\n", " — "))
        QMessageBox.critical(self, "Review stopped", stopped)

    def _on_speed(self, process_fps: float, source_fps: float, behind: bool) -> None:
        self._speed.setText(speed_readout_text(process_fps, source_fps, behind))

    def closeEvent(self, event) -> None:
        self._stop_worker()
        if self._advisory_worker.isRunning():
            self._advisory_worker.wait(3000)
        event.accept()

    def _browse_clips(self) -> None:
        ClipBrowserDialog(self, on_open_video=self._load_video_path).exec()

    def _open_user_guide(self) -> None:
        import os
        import subprocess
        import sys

        guide = bundled_doc_path("USER_GUIDE.md")
        dev_guide = app_root().parent / "docs" / "USER_GUIDE.md" if not guide.is_file() else guide
        path = guide if guide.is_file() else dev_guide
        if not path.is_file():
            QMessageBox.warning(self, "User Guide", "USER_GUIDE.md not found in installation.")
            return
        if sys.platform == "win32":
            os.startfile(path)  # noqa: S606
        else:
            subprocess.run(["xdg-open", str(path)], check=False)

    def _jump_start(self) -> None:
        if self._worker:
            self._clear_review_result()
            self._worker.jump_start()
            self._timeline.set_playing(False)
            self._timeline.set_buffer_mode(False)

    def _jump_end(self) -> None:
        if self._worker:
            self._clear_review_result()
            self._worker.jump_end()
            self._timeline.set_playing(False)
            self._timeline.set_buffer_mode(False)

    def _enter_buffer(self) -> None:
        if self._worker:
            self._worker.enter_buffer()
            self._timeline.set_playing(False)
            if len(self._worker.engine.ring_buffer) > 0:
                self._timeline.set_buffer_mode(True)
            else:
                self._timeline.set_buffer_mode(False)
                self._status.showMessage("No frames in the buffer yet — play or pause first, then press B")

    def _exit_buffer(self) -> None:
        if self._worker:
            self._worker.exit_buffer()
            self._timeline.set_playing(False)
            self._timeline.set_buffer_mode(False)

    @staticmethod
    def needs_setup(config: DRSConfig) -> bool:
        if config.calibration_file and Path(config.calibration_file).is_file():
            return False
        user_cal = user_calibration_dir() / f"{config.ground_id}.json"
        return not user_cal.is_file()

    @staticmethod
    def needs_dual_setup(config: DRSConfig) -> bool:
        """True when dual mode is on but leg_side stump calibration is missing."""
        if not config.dual_camera_enabled:
            return False
        path = Path(config.calibration_file) if config.calibration_file else (
            user_calibration_dir() / f"{config.ground_id}.json"
        )
        if not path.is_file():
            return True
        cal = PitchCalibration.load(path)
        if cal is None:
            return True
        leg = cal.get_stump_points("leg_side")
        return leg is None or not leg.is_valid()
