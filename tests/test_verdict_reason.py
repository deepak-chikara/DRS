"""Verdict reason is shown on the banner, not only in the status bar."""

from pathlib import Path

from PySide6.QtWidgets import QApplication

from drs.app.dual_video_widget import DualVideoWidget
from drs.app.main_window import MainWindow
from drs.app.video_widget import VideoWidget
from drs.config import load_config


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_banner_shows_verdict_reason():
    _app()
    reason = "Pad contact inside stump corridor"
    for widget in (VideoWidget(), DualVideoWidget()):
        widget.set_verdict_banner("OUT", confidence=80, reason=reason)
        assert "OUT" in widget._banner.text()
        assert reason in widget._banner.text()
        widget.clear_verdict_banner()
        assert reason not in widget._banner.text()
        widget.close()

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    window = MainWindow(cfg)
    try:
        window._on_verdict("OUT", reason)
        assert reason in window._video._banner.text()
        assert reason in window._status.currentMessage()
    finally:
        window.close()
