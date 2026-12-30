"""Opening a file with no ground calibration asks to calibrate first."""

from pathlib import Path

from PySide6.QtWidgets import QApplication, QMessageBox

from drs.app.main_window import MainWindow
from drs.config import load_config


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _window() -> MainWindow:
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    cfg.mode = "file"
    cfg.dual_camera_enabled = False
    return MainWindow(cfg)


def test_file_open_asks_to_calibrate_when_ground_has_none(monkeypatch):
    _app()
    window = _window()
    asked: list[str] = []
    calibrated: list[bool] = []

    def fake_question(_parent, title, text, *_args, **_kwargs):
        asked.append(f"{title}: {text}")
        return QMessageBox.StandardButton.Yes

    monkeypatch.setattr(QMessageBox, "question", fake_question)
    monkeypatch.setattr(window, "_calibrate", lambda **_kwargs: calibrated.append(True))
    monkeypatch.setattr(MainWindow, "needs_setup", staticmethod(lambda _config: True))
    try:
        window._ask_to_calibrate_before_review()
        assert asked
        assert "no stump calibration" in asked[0].lower()
        assert "before the first delivery is judged" in asked[0].lower()
        assert calibrated == [True]

        asked.clear()
        calibrated.clear()
        monkeypatch.setattr(MainWindow, "needs_setup", staticmethod(lambda _config: False))
        window._ask_to_calibrate_before_review()
        assert asked == []
        assert calibrated == []

        source = (Path(__file__).resolve().parent.parent / "drs" / "app" / "main_window.py").read_text(
            encoding="utf-8"
        )
        assert source.count("_ask_to_calibrate_before_review()") >= 2
    finally:
        window.close()
