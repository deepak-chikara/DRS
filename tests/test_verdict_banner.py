"""Verdict banner sits above the picture so top overlay labels stay visible."""

import numpy as np
from PySide6.QtGui import QColor
from PySide6.QtWidgets import QApplication

from drs.app.dual_video_widget import DualVideoWidget
from drs.app.video_widget import VideoWidget


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _green_top_frame() -> np.ndarray:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    frame[:48, :] = (0, 255, 0)
    return frame


def _top_pixel(widget) -> QColor:
    pixmap = widget._label.pixmap()
    assert pixmap is not None and not pixmap.isNull()
    image = pixmap.toImage()
    return image.pixelColor(8, 8)


def _assert_banner_above_picture(widget) -> None:
    widget.resize(640, 420)
    widget.show()
    widget.show_frame(_green_top_frame())
    widget.set_verdict_banner("OUT", confidence=80)
    QApplication.processEvents()
    widget._refresh_display()

    assert widget._banner.isVisible()
    assert "OUT" in widget._banner.text()
    assert widget._banner.geometry().bottom() <= widget._label.geometry().top()

    top = _top_pixel(widget)
    # The picture top stays the green overlay strip, not the red OUT banner.
    assert top.green() > 200
    assert top.red() < 40

    widget.clear_verdict_banner()
    assert widget._banner.isHidden()
    widget.close()


def test_verdict_banner_does_not_cover_picture_top():
    _app()
    _assert_banner_above_picture(VideoWidget())
    _assert_banner_above_picture(DualVideoWidget())
