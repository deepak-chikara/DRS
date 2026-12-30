"""Timeline and transport controls."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QWidget,
)

from drs.ui.playback import review_frame_label


class TimelineWidget(QWidget):
    play_pause_clicked = Signal()
    step_back_clicked = Signal()
    step_forward_clicked = Signal()
    step_back_one_clicked = Signal()
    step_forward_one_clicked = Signal()
    restart_clicked = Signal()
    position_changed = Signal(int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._slider = QSlider(Qt.Orientation.Horizontal)
        self._slider.setMinimum(0)
        self._slider.setMaximum(0)
        self._slider.sliderPressed.connect(self._on_slider_pressed)
        self._slider.sliderMoved.connect(self._on_slider_moved)
        self._slider.sliderReleased.connect(self._on_slider_released)
        self._slider.valueChanged.connect(self._on_value_changed)

        self._frame_label = QLabel(review_frame_label(0, 1))
        self._buffer_label = QLabel("")
        self._buffer_label.setVisible(False)
        self._btn_play_pause = QPushButton("Play")
        self._btn_play_pause.setToolTip("Play (Space)")
        self._btn_back = QPushButton("<<")
        self._btn_fwd = QPushButton(">>")
        self._btn_back_one = QPushButton("<")
        self._btn_fwd_one = QPushButton(">")
        self._btn_restart = QPushButton("Restart")
        self._btn_back.setToolTip("Back 5 frames (A)")
        self._btn_fwd.setToolTip("Forward 5 frames (D)")
        self._btn_back_one.setToolTip("Back 1 frame (J)")
        self._btn_fwd_one.setToolTip("Forward 1 frame (K)")

        self._btn_play_pause.clicked.connect(self.play_pause_clicked.emit)
        self._btn_back.clicked.connect(self.step_back_clicked.emit)
        self._btn_fwd.clicked.connect(self.step_forward_clicked.emit)
        self._btn_back_one.clicked.connect(self.step_back_one_clicked.emit)
        self._btn_fwd_one.clicked.connect(self.step_forward_one_clicked.emit)
        self._btn_restart.clicked.connect(self.restart_clicked.emit)

        row = QHBoxLayout(self)
        row.addWidget(self._btn_play_pause)
        row.addWidget(self._btn_back_one)
        row.addWidget(self._btn_back)
        row.addWidget(self._btn_fwd)
        row.addWidget(self._btn_fwd_one)
        row.addWidget(self._btn_restart)
        row.addWidget(self._slider, stretch=1)
        row.addWidget(self._buffer_label)
        row.addWidget(self._frame_label)

        self._updating = False
        self._dragging = False
        self._total = 1
        self._playing = False
        self._buffer_mode = False
        self.set_playing(False)
        self.set_buffer_mode(False)

    def _on_slider_pressed(self) -> None:
        self._dragging = True

    def _preview(self, pos: int) -> None:
        self._frame_label.setText(review_frame_label(pos, self._total))
        self.position_changed.emit(pos)

    def _on_slider_moved(self, pos: int) -> None:
        self._preview(pos)

    def _on_value_changed(self, pos: int) -> None:
        # A click on the groove jumps without a drag. Preview that frame too.
        if self._updating or self._dragging:
            return
        self._preview(pos)

    def _on_slider_released(self) -> None:
        self._dragging = False
        self._preview(self._slider.value())

    def is_playing(self) -> bool:
        return self._playing

    def set_playing(self, playing: bool) -> None:
        self._playing = bool(playing)
        if self._playing:
            self._btn_play_pause.setText("Pause")
            self._btn_play_pause.setToolTip("Pause (Space)")
        else:
            self._btn_play_pause.setText("Play")
            self._btn_play_pause.setToolTip("Play (Space)")

    def set_buffer_mode(self, active: bool) -> None:
        self._buffer_mode = bool(active)
        if self._buffer_mode:
            self._buffer_label.setText("Buffer mode — press Esc to leave")
            self._buffer_label.setVisible(True)
        else:
            self._buffer_label.setText("")
            self._buffer_label.setVisible(False)

    def set_total(self, total: int) -> None:
        self._updating = True
        self._total = max(total, 1)
        self._slider.setMaximum(max(0, total - 1))
        self._updating = False

    def set_position(self, pos: int, total: int) -> None:
        self._total = max(total, 1)
        if self._dragging or self._slider.isSliderDown():
            return
        self._updating = True
        self._slider.setValue(pos)
        self._frame_label.setText(review_frame_label(pos, total))
        self._updating = False
