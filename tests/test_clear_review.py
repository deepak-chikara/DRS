"""Verdict banner and AI review clear when the reviewed frame is no longer current."""

from pathlib import Path

import cv2
import numpy as np
from PySide6.QtWidgets import QApplication

from drs.app.main_window import MainWindow
from drs.app.playback_worker import PlaybackWorker
from drs.config import load_config
from drs.engine import DRSEngine
from drs.services.advisory.models import AdvisoryResult
from drs.state import DRSState


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _config():
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.mode = "file"
    cfg.dual_camera_enabled = False
    cfg.ai_enabled = False
    return cfg


def _write_clip(path: Path) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (64, 48))
    assert writer.isOpened()
    for value in (20, 80, 140, 200):
        writer.write(np.full((48, 64, 3), value, dtype=np.uint8))
    writer.release()


class _StubEngine:
    def __init__(self) -> None:
        self.state = DRSState()

    def apply_advisory_result(self, result: AdvisoryResult) -> None:
        self.state.ai_verdict = result.recommended_verdict


class _StubWorker:
    def __init__(self) -> None:
        self.engine = _StubEngine()
        self.restarted = False
        self.seeked: int | None = None

    def restart(self) -> None:
        self.restarted = True

    def seek(self, pos: int) -> None:
        self.seeked = pos


def _ai_result() -> AdvisoryResult:
    return AdvisoryResult(
        recommended_verdict="OUT",
        confidence=0.81,
        summary="Pad contact looks in line",
        reasoning=("Pad contact",),
        caveats=(),
        provider="test",
        model="test",
        latency_ms=1.0,
        cv_verdict="OUT",
    )


def _show_review(window: MainWindow) -> None:
    window._on_verdict("OUT", "Pad contact inside stump corridor")
    window._advisory_epoch = window._review_epoch
    window._on_advisory_ready(_ai_result())
    assert window._video._verdict == "OUT"
    assert "OUT" in window._advisory_panel._ai_verdict.text()


def _assert_cleared(window: MainWindow) -> None:
    assert window._video._verdict == ""
    assert window._advisory_panel._ai_verdict.text() == "AI recommendation: —"
    assert window._advisory_panel._cv_verdict.text() == "CV verdict: —"
    assert window._advisory_panel._summary.text() == ""


def test_review_clears_on_restart_seek_new_video_and_empty_frame(tmp_path):
    _app()
    window = MainWindow(_config())
    stub = _StubWorker()
    window._worker = stub  # type: ignore[assignment]
    try:
        _show_review(window)
        window._restart()
        assert stub.restarted
        _assert_cleared(window)

        _show_review(window)
        window._seek(4)
        assert stub.seeked == 4
        _assert_cleared(window)

        _show_review(window)
        stub.engine.state.verdict = ""
        window._sync_review_to_frame()
        _assert_cleared(window)

        _show_review(window)
        window._on_verdict("", "")
        _assert_cleared(window)

        _show_review(window)
        stale_epoch = window._review_epoch
        window._advisory_epoch = stale_epoch
        window._clear_review_result()
        window._on_advisory_ready(_ai_result())
        _assert_cleared(window)

        clip = tmp_path / "review.mp4"
        _write_clip(clip)
        _show_review(window)
        window._worker = None
        window.config.video_path = str(clip)
        window._start_worker()
        _assert_cleared(window)
    finally:
        window._stop_worker()
        window.close()


def test_worker_resets_last_verdict_on_restart_and_seek():
    cfg = _config()
    engine = DRSEngine(cfg)
    worker = PlaybackWorker(engine)
    worker._last_verdict = "OUT"
    worker.restart()
    worker._apply_command()
    assert worker._last_verdict == ""

    worker._last_verdict = "OUT"
    worker.seek(3)
    worker._apply_command()
    assert worker._last_verdict == ""
