"""AI panel title shows the active provider and Grok fallback to Ollama."""

from pathlib import Path

from PySide6.QtWidgets import QApplication

from drs.app.advisory_panel import advisory_panel_title
from drs.app.main_window import MainWindow
from drs.config import load_config
from drs.services.advisory.models import AdvisoryResult


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_ai_panel_title_shows_provider_and_fallback():
    _app()
    assert advisory_panel_title("none") == "AI Review — Disabled"
    assert advisory_panel_title("grok", "Connected") == "AI Review — Grok"
    assert advisory_panel_title("ollama", "Connected") == "AI Review — Ollama"
    assert (
        advisory_panel_title("ollama", "Grok key is missing — using Ollama")
        == "AI Review — Ollama (Grok fell back)"
    )
    assert (
        advisory_panel_title("grok", "Connected", result_provider="ollama")
        == "AI Review — Ollama (Grok fell back)"
    )

    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    window = MainWindow(cfg)
    try:
        assert window._advisory_dock.windowTitle() == "AI Review — Disabled"

        window.config.ai_enabled = True
        window._advisory_service = type("Service", (), {"provider_name": "grok"})()
        window._on_advisory_status(True, "Connected")
        assert window._advisory_dock.windowTitle() == "AI Review — Grok"

        window._advisory_service = type("Service", (), {"provider_name": "ollama"})()
        window._on_advisory_status(True, "Grok key is missing — using Ollama")
        assert window._advisory_dock.windowTitle() == "AI Review — Ollama (Grok fell back)"
        assert "Grok key is missing" in window._advisory_panel._status.text()

        window._advisory_service = type("Service", (), {"provider_name": "grok"})()
        window._advisory_status_label = "Connected"
        window._advisory_epoch = window._review_epoch
        window._on_advisory_ready(
            AdvisoryResult(
                recommended_verdict="OUT",
                confidence=0.8,
                summary="Fallback review",
                reasoning=("Pad",),
                caveats=(),
                provider="ollama",
                model="llama",
                latency_ms=1.0,
            )
        )
        assert window._advisory_dock.windowTitle() == "AI Review — Ollama (Grok fell back)"
    finally:
        window.close()
