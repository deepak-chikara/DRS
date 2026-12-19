"""Live match setup dialog — camera and detection without editing YAML."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
)

from drs.config import DRSConfig, save_config
from drs.grounds import apply_ground_preset, list_ground_ids, save_ground_preset
from drs.paths import user_config_path, user_matches_dir


class LiveSetupDialog(QDialog):
    def __init__(self, config: DRSConfig, parent=None):
        super().__init__(parent)
        self.config = config
        self.setWindowTitle("Live Match Setup")
        self.setMinimumWidth(460)

        form = QFormLayout()

        self._ground = QComboBox()
        self._ground.setEditable(True)
        for gid in list_ground_ids():
            self._ground.addItem(gid)
        idx = self._ground.findText(config.ground_id)
        if idx >= 0:
            self._ground.setCurrentIndex(idx)
        else:
            self._ground.setEditText(config.ground_id)
        form.addRow("Ground ID", self._ground)

        self._camera_type = QComboBox()
        self._camera_type.addItems(["USB webcam", "RTSP / IP camera"])
        primary = config.cameras.get("end_on") or config.cameras.get("primary")
        if primary and primary.type == "rtsp":
            self._camera_type.setCurrentIndex(1)
        form.addRow("End-on camera type", self._camera_type)

        self._source = QLineEdit()
        if primary:
            self._source.setText(str(primary.source))
        else:
            self._source.setText("0")
        self._source.setPlaceholderText("0 for first USB camera, or rtsp://...")
        form.addRow("End-on camera source", self._source)

        self._dual = QCheckBox("Enable dual cameras (end-on + leg side)")
        self._dual.setChecked(config.dual_camera_enabled)
        self._dual.toggled.connect(self._on_dual_toggled)
        form.addRow(self._dual)

        self._leg_type = QComboBox()
        self._leg_type.addItems(["USB webcam", "RTSP / IP camera"])
        leg = config.cameras.get("leg_side") or config.cameras.get("secondary")
        if leg and leg.type == "rtsp":
            self._leg_type.setCurrentIndex(1)
        form.addRow("Leg-side camera type", self._leg_type)

        self._leg_source = QLineEdit()
        if leg:
            self._leg_source.setText(str(leg.source))
        else:
            self._leg_source.setText("1")
        self._leg_source.setPlaceholderText("1 for second USB, or rtsp://...")
        form.addRow("Leg-side camera source", self._leg_source)

        self._sync_ms = QSpinBox()
        self._sync_ms.setRange(10, 200)
        default_sync = config.sync_max_diff_ms
        if config.dual_camera_enabled and default_sync < 80:
            default_sync = 80
        self._sync_ms.setValue(default_sync)
        form.addRow("Sync tolerance (ms)", self._sync_ms)

        self._detection = QComboBox()
        self._detection.addItems(["hybrid", "color", "yolo"])
        idx = self._detection.findText(config.detection_mode)
        if idx >= 0:
            self._detection.setCurrentIndex(idx)
        form.addRow("Detection mode", self._detection)

        self._scale = QDoubleSpinBox()
        self._scale.setRange(0.25, 1.0)
        self._scale.setSingleStep(0.05)
        self._scale.setValue(min(config.detection_scale, 0.5) if config.detection_scale > 0.5 else config.detection_scale)
        form.addRow("Detection scale (live)", self._scale)

        self._buffer = QSpinBox()
        self._buffer.setRange(15, 120)
        self._buffer.setValue(config.ring_buffer_seconds)
        form.addRow("Ring buffer (seconds)", self._buffer)

        self._record = QCheckBox("Record full match segments")
        self._record.setChecked(config.recording_enabled)
        form.addRow(self._record)

        self._rec_width = QSpinBox()
        self._rec_width.setRange(640, 3840)
        self._rec_width.setValue(config.recording_width or 1280)
        form.addRow("Recording width", self._rec_width)

        self._pre_roll = QDoubleSpinBox()
        self._pre_roll.setRange(2, 30)
        self._pre_roll.setValue(config.clip_pre_roll_seconds)
        form.addRow("DRS clip pre-roll (s)", self._pre_roll)

        self._post_roll = QDoubleSpinBox()
        self._post_roll.setRange(2, 30)
        self._post_roll.setValue(config.clip_post_roll_seconds)
        form.addRow("DRS clip post-roll (s)", self._post_roll)

        hint = QLabel(
            "End-on camera drives line/corridor verdict. Leg-side camera drives height on the side diagram.\n"
            "After starting, use Tools → Calibrate Dual Cameras for both views."
        )
        hint.setWordWrap(True)
        hint.setStyleSheet("color: #666;")

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self._apply)
        buttons.rejected.connect(self.reject)

        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("<b>Configure live match</b> — no YAML editing required."))
        layout.addLayout(form)
        layout.addWidget(hint)
        layout.addWidget(buttons)
        self._on_dual_toggled(self._dual.isChecked())

    def _on_dual_toggled(self, enabled: bool) -> None:
        self._leg_type.setEnabled(enabled)
        self._leg_source.setEnabled(enabled)
        self._sync_ms.setEnabled(enabled)
        if enabled and self._sync_ms.value() < 80:
            self._sync_ms.setValue(80)

    def _apply(self) -> None:
        ground = self._ground.currentText().strip() or "default"
        apply_ground_preset(self.config, ground)

        self.config.mode = "live"
        self.config.ground_id = ground
        is_rtsp = self._camera_type.currentIndex() == 1
        source_text = self._source.text().strip()
        if is_rtsp:
            source: str | int = source_text
            cam_type = "rtsp"
        else:
            try:
                source = int(source_text)
            except ValueError:
                source = 0
            cam_type = "usb"

        from drs.config import CameraConfig

        dual = self._dual.isChecked()
        self.config.dual_camera_enabled = dual
        self.config.sync_max_diff_ms = self._sync_ms.value()

        if dual:
            leg_rtsp = self._leg_type.currentIndex() == 1
            leg_text = self._leg_source.text().strip()
            if leg_rtsp:
                leg_source: str | int = leg_text
            else:
                try:
                    leg_source = int(leg_text or "1")
                except ValueError:
                    leg_source = 1
            leg_type = "rtsp" if leg_rtsp else "usb"
            self.config.cameras = {
                "end_on": CameraConfig("end_on", cam_type, source, True),
                "leg_side": CameraConfig("leg_side", leg_type, leg_source, True),
            }
        else:
            self.config.cameras = {
                "primary": CameraConfig("primary", cam_type, source, True),
            }
        self.config.detection_mode = self._detection.currentText()
        self.config.detection_scale = self._scale.value()
        self.config.ring_buffer_seconds = self._buffer.value()
        self.config.recording_enabled = self._record.isChecked()
        if not self.config.recording_output_dir:
            self.config.recording_output_dir = str(user_matches_dir())
        self.config.recording_width = self._rec_width.value()
        self.config.clip_pre_roll_seconds = self._pre_roll.value()
        self.config.clip_post_roll_seconds = self._post_roll.value()

        save_ground_preset(self.config)
        save_config(self.config, user_config_path())
        self.accept()
