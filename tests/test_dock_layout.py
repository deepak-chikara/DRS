"""Pitch diagram and AI Review keep separate default dock space."""

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from drs.app.main_window import MainWindow
from drs.config import load_config


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def test_diagram_and_ai_docks_do_not_stack_on_the_right():
    _app()
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    cfg.ai_enabled = False
    window = MainWindow(cfg)
    try:
        window.resize(1280, 720)
        window.show()
        QApplication.processEvents()

        assert window.dockWidgetArea(window._diagram_dock) == Qt.DockWidgetArea.RightDockWidgetArea
        assert window.dockWidgetArea(window._advisory_dock) == Qt.DockWidgetArea.BottomDockWidgetArea
        assert window._advisory_dock not in window.tabifiedDockWidgets(window._diagram_dock)
        assert window._diagram_dock.isVisible()
        assert window._advisory_dock.isVisible()
    finally:
        window.close()
