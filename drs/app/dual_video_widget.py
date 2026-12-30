"""Split-screen video widget for dual-camera review."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from drs.app.image_utils import bgr_to_qimage
from drs.app.video_widget import style_verdict_banner, verdict_banner_text
from drs.fusion.dual_display import END_ON_PANEL_LABEL, LEG_SIDE_PANEL_LABEL


class DualVideoWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._banner = QLabel("", self)
        self._banner.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._banner.setWordWrap(True)
        self._banner.hide()
        self._end_on_mark = QLabel(f"Left: {END_ON_PANEL_LABEL}", self)
        self._leg_side_mark = QLabel(f"Right: {LEG_SIDE_PANEL_LABEL}", self)
        self._end_on_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._leg_side_mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._end_on_mark.setStyleSheet("color: #dddddd; padding: 4px; background: #2a2a2a;")
        self._leg_side_mark.setStyleSheet("color: #dddddd; padding: 4px; background: #2a2a2a;")
        roles = QHBoxLayout()
        roles.setContentsMargins(0, 0, 0, 0)
        roles.setSpacing(4)
        roles.addWidget(self._end_on_mark, stretch=1)
        roles.addWidget(self._leg_side_mark, stretch=1)
        self._label = QLabel("Open dual review to begin", self)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._label.setMinimumSize(640, 360)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._banner)
        layout.addLayout(roles)
        layout.addWidget(self._label, stretch=1)
        self._verdict = ""
        self._confidence = 0
        self._ai_verdict = ""
        self._reason = ""
        self._pixmap: QPixmap | None = None

    def show_frame(self, frame: np.ndarray | None) -> None:
        if frame is None:
            return
        img = bgr_to_qimage(frame)
        self._pixmap = QPixmap.fromImage(img)
        self._refresh_display()

    def show_message(self, text: str) -> None:
        self._label.setPixmap(QPixmap())
        self._label.setText(text)
        self._pixmap = None

    def set_verdict_banner(
        self,
        verdict: str,
        *,
        confidence: int = 0,
        ai_verdict: str = "",
        reason: str = "",
    ) -> None:
        self._verdict = verdict or ""
        self._confidence = confidence
        self._ai_verdict = ai_verdict or ""
        self._reason = reason or ""
        self._refresh_banner()
        self._refresh_display()

    def clear_verdict_banner(self) -> None:
        self._verdict = ""
        self._confidence = 0
        self._ai_verdict = ""
        self._reason = ""
        self._refresh_banner()
        self._refresh_display()

    def _refresh_banner(self) -> None:
        if not self._verdict:
            self._banner.clear()
            self._banner.hide()
            return
        self._banner.setText(
            verdict_banner_text(
                self._verdict, self._confidence, self._ai_verdict, self._reason
            )
        )
        style_verdict_banner(self._banner, self._verdict)
        self._banner.show()

    def _refresh_display(self) -> None:
        if self._pixmap is None or self._pixmap.isNull():
            return
        scaled = self._pixmap.scaled(
            self._label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._label.setPixmap(scaled)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._refresh_display()
