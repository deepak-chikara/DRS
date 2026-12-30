"""Qt window shows a short overlay key listing the current marks."""

from pathlib import Path

from PySide6.QtWidgets import QApplication

from drs.app.main_window import MainWindow
from drs.config import load_config
from drs.ui.display import OVERLAY_LEGEND, overlay_key_text


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_qt_window_shows_overlay_key():
    _app()
    key = overlay_key_text()
    for name, _meaning in OVERLAY_LEGEND:
        assert name in key

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    window = MainWindow(cfg)
    try:
        assert window._overlay_key.text() == key
        assert "Magenta Pad box" in window._overlay_key.text()
        assert "Orange Bat box" in window._overlay_key.text()
        assert "Cyan ball ring" in window._overlay_key.text()
        assert "Pitch label" in window._overlay_key.text()
        assert "Impact label" in window._overlay_key.text()
        assert "Ball trail" in window._overlay_key.text()
        guide = (root / "docs" / "USER_GUIDE.md").read_text(encoding="utf-8")
        assert "overlay key under the picture" in guide
    finally:
        window.close()
