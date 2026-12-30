"""Buffer mode is shown on the timeline, with Esc named as the way out."""

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QApplication

from drs.app.main_window import MainWindow
from drs.app.timeline_widget import TimelineWidget
from drs.config import load_config
from drs.ui.playback import ViewMode


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_timeline_names_buffer_mode_and_esc():
    _app()
    timeline = TimelineWidget()
    assert timeline._buffer_label.isHidden() is True
    assert timeline._buffer_label.text() == ""

    timeline.set_buffer_mode(True)
    assert timeline._buffer_label.isHidden() is False
    assert timeline._buffer_label.text() == "Buffer mode — press Esc to leave"

    timeline.set_buffer_mode(False)
    assert timeline._buffer_label.isHidden() is True
    assert timeline._buffer_label.text() == ""


def test_b_shows_buffer_mode_and_esc_clears_it():
    _app()
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    window = MainWindow(cfg)
    entered: list[str] = []
    window._worker = SimpleNamespace(
        enter_buffer=lambda: entered.append("enter"),
        exit_buffer=lambda: entered.append("exit"),
        engine=SimpleNamespace(ring_buffer=[object()]),
        playback=SimpleNamespace(mode=ViewMode.PAUSED),
    )
    try:
        assert window._timeline._buffer_label.isHidden() is True
        window._enter_buffer()
        assert entered == ["enter"]
        assert window._timeline._buffer_label.isHidden() is False
        assert window._timeline._buffer_label.text() == "Buffer mode — press Esc to leave"

        window._exit_buffer()
        assert entered == ["enter", "exit"]
        assert window._timeline._buffer_label.isHidden() is True

        window._worker.engine.ring_buffer = []
        window._enter_buffer()
        assert window._timeline._buffer_label.isHidden() is True
        assert "buffer" in window._status.currentMessage().lower()

        source = (root / "drs" / "app" / "main_window.py").read_text(encoding="utf-8")
        assert 'QShortcut(QKeySequence("B"), self, self._enter_buffer)' in source
        assert "QShortcut(QKeySequence(Qt.Key.Key_Escape), self, self._exit_buffer)" in source
    finally:
        window._worker = None
        window.close()
