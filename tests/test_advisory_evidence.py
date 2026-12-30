"""Evidence builder tests."""

from drs.fusion.calibration import StumpPoints
from drs.services.advisory.evidence import build_delivery_evidence, infer_cv_verdict
from drs.state import DRSState


def _stumps():
    return StumpPoints((615, 221), (640, 221), (611, 495), (643, 492))


def test_infer_cv_verdict_on_wicket_line():
    state = DRSState()
    state.ball.x = 627
    state.ball.y = 376
    state.ball.confidence = 0.72
    state.ball.source = "color"
    verdict, reason = infer_cv_verdict(state, _stumps(), live=True)
    assert verdict == "REVIEW"
    assert "wicket line" in reason.lower() or "center" in reason.lower()


def test_finished_clip_without_a_ball_says_so():
    verdict, reason = infer_cv_verdict(DRSState(), _stumps(), finished=True)
    assert verdict == "REVIEW"
    assert "no ball was found" in reason.lower()
    assert "not detected yet" not in reason.lower()


def test_finished_clip_reports_the_tracked_ball():
    state = DRSState()
    state.trajectory_pitch_points = [(0.46, 0.1), (0.46, 0.2)]
    state.trajectory_points = [(534.0, 1088.0), (592.0, 1232.0)]
    state.pitch_point = (592, 1232)
    verdict, reason = infer_cv_verdict(state, _stumps(), finished=True)
    assert verdict == "REVIEW"
    assert "not detected" not in reason.lower()
    assert "pitch" in reason.lower()


def test_file_playback_evidence_is_not_labelled_live():
    state = DRSState()
    state.ball.x = 627
    state.ball.y = 376
    state.ball.confidence = 0.72
    state.ball.source = "color"
    evidence = build_delivery_evidence(
        state,
        mode="file",
        frame_pos=50,
        delivery_id=1,
        stump_points=_stumps(),
        live=True,
        in_progress=True,
    )
    assert evidence is not None
    assert evidence.live_analysis is False
    payload = evidence.to_dict()
    assert payload["live_analysis"] is False
    assert "live analysis" not in evidence.cv_reason.lower()
    assert evidence.confidence_report.overall >= 0.55


def test_live_camera_evidence_is_labelled_live():
    state = DRSState()
    state.ball.x = 627
    state.ball.y = 376
    state.ball.confidence = 0.72
    state.ball.source = "color"
    evidence = build_delivery_evidence(
        state,
        mode="live",
        frame_pos=12,
        delivery_id=1,
        stump_points=_stumps(),
        live=True,
    )
    assert evidence is not None
    assert evidence.live_analysis is True


def test_evidence_payload_includes_current_detection_fields():
    state = DRSState()
    state.ball.x = 640
    state.ball.y = 390
    state.ball.confidence = 0.8
    state.ball.source = "color"
    state.trajectory_points = [(610.0, 300.0), (627.0, 350.0), (640.0, 390.0)]
    state.trajectory_pitch_points = [(0.45, 0.2), (0.46, 0.3), (0.47, 0.4)]
    state.pitch_point = (620, 340)
    state.impact_point = (627, 400)
    state.pad_sighted = True
    state.pad_detected = True
    state.pad_box = (600, 360, 70, 90)
    state.bat_box = (560, 300, 24, 100)
    state.contact_kind = "pad"
    state.corridor_fits_pad = True
    state.verdict = "OUT"
    state.verdict_reason = "Pad contact inside stump corridor"
    evidence = build_delivery_evidence(
        state,
        mode="file",
        frame_pos=218,
        frame_index=218,
        delivery_id=1,
        stump_points=_stumps(),
        ball_frame_index=218,
        pad_frame_index=218,
        pitch_frame_index=218,
    )
    assert evidence is not None
    payload = evidence.to_dict()
    assert payload["frame_index"] == 218
    assert payload["current_ball_position"] == {"x": 640, "y": 390}
    assert payload["ball"]["x"] == 640
    assert payload["ball"]["y"] == 390
    assert payload["impact_point"] == [627, 400]
    assert payload["pitch_point"] == [620, 340]
    assert payload["ball_path"] == [[610, 300], [627, 350], [640, 390]]
    assert payload["pad_box"] == [600, 360, 70, 90]
    assert payload["bat_box"] == [560, 300, 24, 100]
    assert payload["pad_sighted"] is True
    assert payload["pad_contact"] is True
    assert payload["contact_kind"] == "pad"
    assert payload["stump_points"]["striker_off"] == [615, 221]
    assert payload["stump_points"]["striker_leg"] == [640, 221]
    assert payload["stump_points"]["bowler_off"] == [611, 495]
    assert payload["stump_points"]["bowler_leg"] == [643, 492]
    assert payload["corridor_fits_pad"] is True
    assert payload["in_line"] is True
    assert payload["in_line_result"] == "in line"
    assert payload["cv_verdict"] == "OUT"
    assert payload["live_analysis"] is False
    assert payload["ball_frame_index"] == 218
    assert payload["pad_frame_index"] == 218
    assert payload["pitch_frame_index"] == 218


def test_pad_sighting_is_separate_from_pad_contact():
    state = DRSState()
    state.ball.x = 627
    state.ball.y = 376
    state.ball.confidence = 0.7
    state.ball.source = "color"
    state.pad_sighted = True
    state.pad_detected = False
    state.pad_box = (600, 360, 70, 90)
    state.bat_box = (560, 300, 24, 100)
    state.corridor_fits_pad = True
    evidence = build_delivery_evidence(
        state,
        mode="file",
        frame_pos=80,
        delivery_id=1,
        stump_points=_stumps(),
        in_progress=True,
    )
    assert evidence is not None
    payload = evidence.to_dict()
    assert payload["pad_sighted"] is True
    assert payload["pad_contact"] is False
    assert payload["pad_detected"] is False
    assert payload["contact_kind"] is None
    assert payload["cv_verdict"] == "REVIEW"


def test_bat_first_provisional_verdict_is_not_out():
    state = DRSState()
    state.ball.x = 627
    state.ball.y = 400
    state.contact_kind = "bat"
    state.pad_sighted = True
    verdict, reason = infer_cv_verdict(state, _stumps())
    assert verdict == "NOT OUT"
    assert "bat" in reason.lower()


def test_unclear_contact_stays_review():
    state = DRSState()
    state.ball.x = 627
    state.ball.y = 400
    state.contact_kind = "review"
    verdict, reason = infer_cv_verdict(state, _stumps())
    assert verdict == "REVIEW"
    assert "not clear" in reason.lower()
