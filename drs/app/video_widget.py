"""Video display widget with a verdict banner above the picture."""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from drs.app.image_utils import bgr_to_qimage

_VERDICT_COLORS = {
    "OUT": "#c62828",
    "NOT OUT": "#2e7d32",
    "REVIEW": "#f9a825",
}


def verdict_banner_text(
    verdict: str,
    confidence: int = 0,
    ai_verdict: str = "",
    reason: str = "",
) -> str:
    text = verdict
    if confidence:
        text += f"  {confidence}%"
    if ai_verdict and ai_verdict != verdict:
        text += f"  · AI: {ai_verdict}"
    if reason:
        text += f"  — {reason}"
    return text


def style_verdict_banner(banner: QLabel, verdict: str) -> None:
    color = _VERDICT_COLORS.get(verdict, "#546e7a")
    banner.setStyleSheet(
        f"background: {color}; color: white; font-weight: bold; padding: 8px 12px;"
    )


class VideoWidget(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._banner = QLabel("", self)
        self._banner.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self._banner.setWordWrap(True)
        self._banner.hide()
        self._label = QLabel("Open a video to begin", self)
        self._label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._label.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._label.setMinimumSize(640, 360)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._banner)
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
        pix = QPixmap.fromImage(img)
        self._pixmap = pix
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
