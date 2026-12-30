"""Timeline slider previews the frame while it is dragged."""

from PySide6.QtWidgets import QApplication

from drs.app.timeline_widget import TimelineWidget


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_slider_previews_before_release():
    _app()
    timeline = TimelineWidget()
    seen: list[int] = []
    timeline.position_changed.connect(seen.append)
    timeline.set_total(40)
    timeline.set_position(0, 40)

    timeline._slider.sliderPressed.emit()
    timeline._slider.sliderMoved.emit(12)
    assert seen == [12]
    assert timeline._frame_label.text() == "Frame 12/39"

    # Playback updates must not yank the slider while the drag is still held.
    timeline.set_position(3, 40)
    assert timeline._slider.value() == 0

    timeline._slider.setValue(12)
    timeline._slider.sliderReleased.emit()
    assert seen[-1] == 12
    assert timeline._dragging is False
