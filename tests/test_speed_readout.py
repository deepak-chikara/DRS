"""Persistent speed readout shows process FPS, source FPS, and whether playback is behind."""

from pathlib import Path

from PySide6.QtWidgets import QApplication

from drs.app.main_window import MainWindow
from drs.app.playback_worker import PlaybackWorker
from drs.config import load_config
from drs.engine import DRSEngine
from drs.ui.playback import speed_readout_text


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_speed_readout_stays_visible():
    _app()
    assert speed_readout_text(12.0, 30.0, True) == "Process 12 fps · Source 30 fps · behind"
    assert speed_readout_text(30.0, 30.0, False) == "Process 30 fps · Source 30 fps · on time"

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    engine = DRSEngine(cfg)
    worker = PlaybackWorker(engine)
    seen: list[tuple[float, float, bool]] = []
    worker.speed_updated.connect(lambda process, source, behind: seen.append((process, source, behind)))

    worker._emit_speed(1.0 / 12.0)
    assert seen
    process_fps, source_fps, behind = seen[-1]
    assert abs(process_fps - 12.0) < 0.01
    assert source_fps == engine.video_fps
    assert behind is True

    worker._emit_speed(1.0 / max(engine.video_fps, 1.0))
    assert seen[-1][2] is False

    window = MainWindow(cfg)
    try:
        window._status.showMessage("Verdict: OUT")
        window._on_speed(12.0, 30.0, True)
        assert window._speed.text() == "Process 12 fps · Source 30 fps · behind"
        assert window._status.currentMessage() == "Verdict: OUT"
        window._on_speed(30.0, 30.0, False)
        assert window._speed.text() == "Process 30 fps · Source 30 fps · on time"
        assert window._status.currentMessage() == "Verdict: OUT"
    finally:
        window.close()
