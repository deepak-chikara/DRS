"""Play and Pause are one toggle that shows the current state."""

from pathlib import Path
from types import SimpleNamespace

from PySide6.QtWidgets import QApplication, QPushButton

from drs.app.main_window import MainWindow
from drs.app.timeline_widget import TimelineWidget
from drs.config import load_config
from drs.ui.playback import ViewMode


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _transport_buttons(timeline: TimelineWidget) -> list[str]:
    return [btn.text() for btn in timeline.findChildren(QPushButton)]


def test_timeline_has_one_play_pause_toggle():
    _app()
    timeline = TimelineWidget()
    clicks: list[str] = []
    timeline.play_pause_clicked.connect(lambda: clicks.append("toggle"))

    labels = _transport_buttons(timeline)
    assert labels.count("Play") == 1
    assert "Pause" not in labels
    assert timeline._btn_play_pause.text() == "Play"
    assert timeline._btn_play_pause.isEnabled()

    timeline._btn_play_pause.click()
    assert clicks == ["toggle"]

    timeline.set_playing(True)
    assert timeline._btn_play_pause.text() == "Pause"
    assert timeline._btn_play_pause.isEnabled()
    assert "Play" not in _transport_buttons(timeline)

    timeline._btn_play_pause.click()
    assert clicks == ["toggle", "toggle"]

    timeline.set_playing(False)
    assert timeline._btn_play_pause.text() == "Play"


def test_main_window_toggle_shows_play_or_pause():
    _app()
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    cfg.diagram_enabled = False
    window = MainWindow(cfg)
    played: list[str] = []
    window._worker = SimpleNamespace(
        play=lambda: played.append("play"),
        pause=lambda: played.append("pause"),
        playback=SimpleNamespace(mode=ViewMode.PAUSED),
    )
    try:
        assert window._timeline._btn_play_pause.text() == "Play"
        window._timeline._btn_play_pause.click()
        assert played == ["play"]
        assert window._timeline._btn_play_pause.text() == "Pause"

        window._timeline._btn_play_pause.click()
        assert played == ["play", "pause"]
        assert window._timeline._btn_play_pause.text() == "Play"

        window._play()
        assert window._timeline._btn_play_pause.text() == "Pause"
        window._pause()
        assert window._timeline._btn_play_pause.text() == "Play"

        window._play()
        window._on_playback_ended()
        assert window._timeline._btn_play_pause.text() == "Play"

        bind = (root / "drs" / "app" / "main_window.py").read_text(encoding="utf-8")
        assert "play_pause_clicked.connect(self._toggle_play)" in bind
        assert "self._timeline.play_clicked" not in bind
        assert "self._timeline.pause_clicked" not in bind
    finally:
        window._worker = None
        window.close()
