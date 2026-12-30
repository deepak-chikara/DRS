"""File-review AI waits for a pause on the contact frame, or Analyze."""

from pathlib import Path

from PySide6.QtWidgets import QApplication

from drs.app.playback_worker import PlaybackWorker
from drs.config import load_config
from drs.engine import DRSEngine
from drs.ui.playback import ViewMode


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _worker() -> PlaybackWorker:
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.mode = "file"
    cfg.dual_camera_enabled = False
    cfg.ai_enabled = True
    engine = DRSEngine(cfg)
    worker = PlaybackWorker(engine)
    worker.playback.frame_pos = 12
    return worker


def test_ai_waits_for_pause_or_analyze():
    _app()
    worker = _worker()
    seen: list[object] = []
    verdicts: list[str] = []
    worker.delivery_evidence_ready.connect(seen.append)
    worker.verdict_changed.connect(lambda verdict, _reason: verdicts.append(verdict))

    worker.playback.mode = ViewMode.PLAYING
    for verdict in ("OUT", "REVIEW", "OUT", ""):
        worker.engine.state.verdict = verdict
        worker.engine.state.verdict_reason = "Pad contact"
        worker._publish_verdict_if_changed()
        worker._maybe_start_paused_advisory()
    assert verdicts == ["OUT", "REVIEW", "OUT", ""]
    assert seen == []

    worker.engine.state.verdict = "OUT"
    worker.engine.state.verdict_reason = "Pad contact inside stump corridor"
    worker.pause()
    worker._apply_command()
    assert worker.playback.mode == ViewMode.PAUSED
    assert len(seen) == 1
    assert seen[0]["evidence"].cv_verdict == "OUT"
    # Pause steps back onto the frame that was just shown.
    assert seen[0]["evidence"].frame_pos == 11

    # Staying paused on the same contact frame must not start a second review.
    worker._maybe_start_paused_advisory()
    assert len(seen) == 1

    worker.playback.mode = ViewMode.PLAYING
    worker.engine.state.verdict = "NOT OUT"
    worker._publish_verdict_if_changed()
    worker._maybe_start_paused_advisory()
    assert len(seen) == 1

    assert worker.request_advisory() is True
    assert len(seen) == 2
    assert seen[1]["force"] is True
