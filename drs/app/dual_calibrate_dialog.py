"""Calibrate end-on and leg-side cameras for dual LBW review."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
)

from drs.config import DRSConfig, resolve_calibration_path, save_config
from drs.fusion.calibration import PitchCalibration
from drs.paths import user_config_path
from drs.ui.calibrate_stumps import calibrate_stumps_on_frame, read_calibration_frame


class DualCalibrateDialog(QDialog):
    """Calibrate from two video files, or from live frames already captured."""

    def __init__(
        self,
        config: DRSConfig,
        parent=None,
        *,
        live_end_on: np.ndarray | None = None,
        live_leg_side: np.ndarray | None = None,
    ):
        super().__init__(parent)
        self.config = config
        self._live_end_on = live_end_on
        self._live_leg_side = live_leg_side
        self.setWindowTitle("Calibrate Dual Cameras")
        self.setMinimumWidth(500)

        form = QFormLayout()
        self._end_on = QLineEdit(config.video_path or "")
        btn_e = QPushButton("Browse end-on video…")
        btn_e.clicked.connect(lambda: self._browse(self._end_on))
        self._leg = QLineEdit(config.video_path_leg_side or "")
        btn_l = QPushButton("Browse leg-side video…")
        btn_l.clicked.connect(lambda: self._browse(self._leg))

        form.addRow("End-on video (line)", self._end_on)
        form.addRow("", btn_e)
        form.addRow("Leg-side video (height)", self._leg)
        form.addRow("", btn_l)

        live_note = ""
        if live_end_on is not None and live_leg_side is not None:
            live_note = (
                "Live frames captured — click OK to calibrate from the current camera views "
                "(video paths ignored)."
            )
        elif live_end_on is not None:
            live_note = (
                "End-on live frame ready; provide a leg-side video, or restart live dual "
                "so both cameras are available."
            )

        hint = QLabel(
            (live_note + "\n\n" if live_note else "")
            + "Click four stump bases on each frame: striker off/leg, bowler off/leg.\n"
            "End-on drives OUT/NOT OUT corridor; leg side drives height on the side diagram."
        )
        hint.setWordWrap(True)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._run)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)

    def _browse(self, field: QLineEdit) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Select video", "", "Video (*.mp4 *.avi *.mov)")
        if path:
            field.setText(path)

    def _run(self) -> None:
        frame_e = self._live_end_on
        frame_l = self._live_leg_side

        if frame_e is None or frame_l is None:
            end_path = self._end_on.text().strip()
            leg_path = self._leg.text().strip()
            if not Path(end_path).is_file() or not Path(leg_path).is_file():
                QMessageBox.warning(
                    self,
                    "Calibrate",
                    "Need both cameras.\n\n"
                    "Either start live dual match first, or browse two video files.",
                )
                return
            if frame_e is None:
                frame_e = read_calibration_frame(end_path)
            if frame_l is None:
                frame_l = read_calibration_frame(leg_path)
            self.config.video_path = end_path
            self.config.video_path_leg_side = leg_path

        if frame_e is None or frame_l is None:
            QMessageBox.critical(self, "Calibrate", "Cannot read calibration frames.")
            return

        cam_e = calibrate_stumps_on_frame(frame_e, camera_name="end_on")
        if cam_e is None:
            return
        cam_l = calibrate_stumps_on_frame(frame_l, camera_name="leg_side")
        if cam_l is None:
            return

        out = Path(resolve_calibration_path(self.config.ground_id))
        cal = PitchCalibration(
            ground_id=self.config.ground_id,
            pitch_length_m=20.12,
            pitch_width_m=3.05,
            cameras={"end_on": cam_e, "leg_side": cam_l},
        )
        cal.save(out)

        self.config.calibration_file = str(out)
        self.config.dual_camera_enabled = True
        save_config(self.config, user_config_path())
        QMessageBox.information(self, "Calibration saved", str(out))
        self.accept()
