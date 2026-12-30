"""AI panel names the frame, contact kind, and file or live source."""

from dataclasses import replace

from PySide6.QtWidgets import QApplication

from drs.app.advisory_panel import AdvisoryPanel, advisory_judging_text
from drs.services.advisory.models import ConfidenceReport, DeliveryEvidence


def _app() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _evidence(**overrides) -> DeliveryEvidence:
    report = ConfidenceReport(
        overall=0.7,
        ball_detection=0.7,
        tracking=0.7,
        calibration=1.0,
        batsman=1.0,
    )
    evidence = DeliveryEvidence(
        mode="file",
        frame_pos=47,
        delivery_id=1,
        cv_verdict="OUT",
        cv_reason="Pad contact inside stump corridor",
        ball_x=10,
        ball_y=20,
        ball_source="color",
        ball_confidence=0.7,
        impact_point=(10, 20),
        pitch_point=(10, 30),
        motion_class="Pad",
        pad_detected=True,
        trajectory_point_count=4,
        tracking_quality="good",
        stump_calibrated=True,
        corridor_relative=0.4,
        confidence_report=report,
        contact_kind="pad",
        frame_index=47,
    )
    if overrides:
        evidence = replace(evidence, **overrides)
    return evidence


def test_ai_panel_names_frame_contact_and_source():
    _app()
    file_pad = _evidence()
    assert advisory_judging_text(file_pad) == "Judging Frame 47 · Pad contact · File playback"

    live_bat = _evidence(
        mode="live",
        live_analysis=True,
        frame_pos=12,
        frame_index=12,
        contact_kind="bat",
        pad_detected=False,
    )
    assert advisory_judging_text(live_bat) == "Judging Frame 12 · Bat contact · Live"

    unclear = _evidence(contact_kind="review", frame_index=-1, frame_pos=8)
    assert advisory_judging_text(unclear) == (
        "Judging Frame 8 · Unclear bat or pad contact · File playback"
    )

    none = _evidence(contact_kind="")
    assert advisory_judging_text(none) == "Judging Frame 47 · No contact recorded · File playback"

    panel = AdvisoryPanel()
    assert panel._judging.text() == "Judging: —"
    panel.show_evidence(file_pad)
    assert panel._judging.text() == "Judging Frame 47 · Pad contact · File playback"
    assert "[live]" not in panel._cv_verdict.text()

    panel.show_evidence(live_bat)
    assert panel._judging.text() == "Judging Frame 12 · Bat contact · Live"

    panel.clear()
    assert panel._judging.text() == "Judging: —"
