"""Playback and detection errors go to the status bar; stop failures stay modal."""

from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox

from drs.app.main_window import MainWindow, playback_status_error, review_stopped_text
from drs.config import load_config


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_status_errors_name_the_next_action_and_stop_failures_stay_modal(monkeypatch):
    _app()
    assert playback_status_error("Could not read frame 12") == (
        "Could not read frame 12 — Step back, seek, or press R to restart"
    )
    assert playback_status_error("Detection failed on this frame: boom") == (
        "Detection failed on this frame: boom — Step to another frame, or lower Detection scale in Settings"
    )
    assert playback_status_error("Live camera frame missed") == (
        "Live camera frame missed — Check the camera, then continue"
    )
    stopped = review_stopped_text("Cannot open video: clip.mp4")
    assert "Cannot open video: clip.mp4" in stopped
    assert "File → Open Video" in stopped
    camera_stop = review_stopped_text("Cannot open live camera (usb:0).")
    assert "Start Live Match" in camera_stop

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    window = MainWindow(cfg)
    dialogs: list[tuple[str, str]] = []

    def fake_critical(_parent, title, text, *_args, **_kwargs):
        dialogs.append((title, text))
        return QMessageBox.StandardButton.Ok

    monkeypatch.setattr(QMessageBox, "critical", fake_critical)
    try:
        window._on_warning("Could not read frame 12")
        assert dialogs == []
        assert window._status.currentMessage() == (
            "Could not read frame 12 — Step back, seek, or press R to restart"
        )

        window._on_warning("Detection failed on this frame: boom")
        assert dialogs == []
        assert "Detection scale" in window._status.currentMessage()

        window._on_error("Video file not found: missing.mp4")
        assert len(dialogs) == 1
        assert dialogs[0][0] == "Review stopped"
        assert "File → Open Video" in dialogs[0][1]
        assert "File → Open Video" in window._status.currentMessage()

        source = (root / "drs" / "app" / "main_window.py").read_text(encoding="utf-8")
        assert "self._worker.warning.connect(self._on_warning)" in source
        worker = (root / "drs" / "app" / "playback_worker.py").read_text(encoding="utf-8")
        assert "warning = Signal(str)" in worker
        assert "Detection failed on this frame" in worker
    finally:
        window.close()
