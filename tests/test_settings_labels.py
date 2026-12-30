"""Settings fields use plain labels, with units or hints for scale and area."""

from pathlib import Path

from PySide6.QtWidgets import QApplication, QFormLayout, QLabel

from drs.app.settings_dialog import SettingsDialog
from drs.config import load_config


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _form_labels(dialog: SettingsDialog) -> list[str]:
    labels: list[str] = []
    for form in dialog.findChildren(QFormLayout):
        for row in range(form.rowCount()):
            item = form.itemAt(row, QFormLayout.ItemRole.LabelRole)
            if item is not None and item.widget() is not None:
                labels.append(item.widget().text())
    return labels


def test_settings_fields_use_plain_labels_and_hints():
    _app()
    root = Path(__file__).resolve().parent.parent
    cfg = load_config(root / "config" / "default.yaml")
    dialog = SettingsDialog(cfg)
    try:
        labels = _form_labels(dialog)
        assert "Detection scale (fraction of frame)" in labels
        assert "Smallest pitch area (pixels)" in labels
        assert "Smallest batsman area (pixels)" in labels
        assert "Pitch area min" not in labels
        assert "Batsman area min" not in labels
        assert "Detection mode" not in labels

        assert "of frame" in dialog._scale.suffix()
        assert dialog._pitch_min.suffix().strip() == "px"
        assert dialog._batsman_min.suffix().strip() == "px"
        assert "behind" in dialog._scale.toolTip().lower()
        assert "pixel" in dialog._scale_hint.text().lower() or "fraction" in dialog._scale_hint.text().lower()
        assert "pixels" in dialog._area_hint.text().lower()

        hint_text = " ".join(label.text() for label in dialog.findChildren(QLabel))
        assert "Detection scale is a fraction of the frame" in hint_text
        assert "area thresholds are in pixels" in hint_text
    finally:
        dialog.close()
