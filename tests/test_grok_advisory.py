"""Grok advisory client, factory fallback, and policy tests."""

import json
from dataclasses import replace

import httpx

from drs.config import DRSConfig
from drs.services.advisory.confidence import ConfidenceReport
from drs.services.advisory.factory import create_advisory_service
from drs.services.advisory.grok_client import GROK_KEY_ENV, GrokClient, read_grok_api_key
from drs.services.advisory.grok_service import GrokAdvisoryService
from drs.services.advisory.models import AdvisoryResult, DeliveryEvidence
from drs.services.advisory.ollama_service import OllamaAdvisoryService
from drs.services.advisory.policy import apply_advisory_policy


def _sample_evidence(cv_verdict: str = "REVIEW", **overrides) -> DeliveryEvidence:
    report = ConfidenceReport(
        overall=0.55,
        ball_detection=0.6,
        tracking=0.5,
        calibration=1.0,
        batsman=1.0,
    )
    evidence = DeliveryEvidence(
        mode="file",
        frame_pos=99,
        delivery_id=1,
        cv_verdict=cv_verdict,
        cv_reason="test",
        ball_x=627,
        ball_y=376,
        ball_source="color",
        ball_confidence=0.6,
        impact_point=(627, 400),
        pitch_point=(627, 500),
        motion_class="Pad",
        pad_detected=True,
        trajectory_point_count=4,
        tracking_quality="review",
        stump_calibrated=True,
        corridor_relative=0.5,
        confidence_report=report,
        pad_contact=True,
        contact_kind="pad",
        pad_sighted=True,
        corridor_fits_pad=True,
    )
    if overrides:
        evidence = replace(evidence, **overrides)
    return evidence


def _ai_result(verdict: str, cv_verdict: str = "REVIEW") -> AdvisoryResult:
    return AdvisoryResult(
        recommended_verdict=verdict,
        confidence=0.8,
        summary="model reply",
        reasoning=("from model",),
        caveats=(),
        provider="grok",
        model="grok-4.7",
        latency_ms=10.0,
        delivery_id=1,
        cv_verdict=cv_verdict,
        valid=True,
    )


def test_grok_key_is_read_from_environment(monkeypatch):
    monkeypatch.delenv(GROK_KEY_ENV, raising=False)
    assert read_grok_api_key() == ""
    monkeypatch.setenv(GROK_KEY_ENV, "  test-key-not-a-secret  ")
    assert read_grok_api_key() == "test-key-not-a-secret"
    client = GrokClient()
    assert client.has_key()
    assert "test-key-not-a-secret" not in repr(client.model)


def test_factory_uses_ollama_when_grok_key_is_missing(monkeypatch):
    monkeypatch.delenv(GROK_KEY_ENV, raising=False)
    config = DRSConfig(ai_enabled=True, ai_provider="ollama")
    service = create_advisory_service(config)
    assert isinstance(service, OllamaAdvisoryService)
    assert service.provider_name == "ollama"
    assert "Grok key is missing" in service.status_label


def test_factory_uses_grok_when_key_is_present(monkeypatch):
    monkeypatch.setenv(GROK_KEY_ENV, "test-key-not-a-secret")
    config = DRSConfig(ai_enabled=True)
    service = create_advisory_service(config)
    assert isinstance(service, GrokAdvisoryService)
    assert service.provider_name == "grok"
    assert service.is_available()


def test_grok_client_posts_responses_without_logging_key(monkeypatch):
    monkeypatch.setenv(GROK_KEY_ENV, "test-key-not-a-secret")
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["path"] = request.url.path
        seen["auth"] = request.headers.get("Authorization", "")
        body = json.loads(request.content.decode("utf-8"))
        seen["model"] = body.get("model")
        seen["store"] = body.get("store")
        return httpx.Response(
            200,
            json={
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": json.dumps({
                                    "recommended_verdict": "REVIEW",
                                    "confidence": 0.6,
                                    "summary": "Keep REVIEW.",
                                    "reasoning": ["Contact unclear"],
                                    "caveats": ["Height not checked"],
                                }),
                            }
                        ],
                    }
                ]
            },
        )

    transport = httpx.MockTransport(handler)
    real_client = httpx.Client

    def client_factory(*args, **kwargs):
        kwargs["transport"] = transport
        return real_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "Client", client_factory)
    client = GrokClient(base_url="http://grok.test/v1", model="grok-4.7")
    raw = client.chat_json("system", "user")
    assert "REVIEW" in raw
    assert seen["path"].endswith("/responses")
    assert seen["model"] == "grok-4.7"
    assert seen["store"] is False
    assert seen["auth"].startswith("Bearer ")
    assert "test-key-not-a-secret" not in raw


def test_grok_service_analyze_mock_keeps_review_when_cv_is_review():
    ai_json = json.dumps({
        "recommended_verdict": "OUT",
        "confidence": 0.8,
        "summary": "Pad on line.",
        "reasoning": ["Good evidence"],
        "caveats": ["Height not checked"],
    })
    service = GrokAdvisoryService(
        GrokClient(base_url="http://test", model="grok-4.7", api_key="test-key-not-a-secret"),
    )
    service._client.chat_json = lambda _s, _u: ai_json  # type: ignore[method-assign]
    result = service.analyze(_sample_evidence("REVIEW"))
    assert result.recommended_verdict == "REVIEW"
    assert result.valid
    assert result.provider == "grok"


def test_policy_confirms_cv_out():
    result = apply_advisory_policy(_sample_evidence("OUT"), _ai_result("OUT", "OUT"))
    assert result.recommended_verdict == "OUT"


def test_policy_allows_review_instead_of_confirming_out():
    result = apply_advisory_policy(_sample_evidence("OUT"), _ai_result("REVIEW", "OUT"))
    assert result.recommended_verdict == "REVIEW"


def test_policy_does_not_invent_a_hit():
    evidence = _sample_evidence(
        "REVIEW",
        pad_detected=False,
        pad_contact=False,
        contact_kind="",
        impact_point=None,
    )
    result = apply_advisory_policy(evidence, _ai_result("OUT"))
    assert result.recommended_verdict == "REVIEW"


def test_policy_bat_first_cannot_become_out():
    evidence = _sample_evidence("NOT OUT", contact_kind="bat", pad_detected=False, pad_contact=False)
    result = apply_advisory_policy(evidence, _ai_result("OUT", "NOT OUT"))
    assert result.recommended_verdict == "REVIEW"


def test_grok_falls_back_to_ollama_when_request_fails():
    fallback_json = json.dumps({
        "recommended_verdict": "REVIEW",
        "confidence": 0.5,
        "summary": "Ollama fallback.",
        "reasoning": ["Fallback"],
        "caveats": [],
    })

    class FakeOllama:
        provider_name = "ollama"

        def analyze(self, evidence):
            return AdvisoryResult(
                recommended_verdict="REVIEW",
                confidence=0.5,
                summary="Ollama fallback.",
                reasoning=("Fallback",),
                caveats=(),
                provider="ollama",
                model="llama3.2",
                latency_ms=1.0,
                delivery_id=evidence.delivery_id,
                cv_verdict=evidence.cv_verdict,
                valid=True,
            )

    service = GrokAdvisoryService(
        GrokClient(api_key="test-key-not-a-secret"),
        fallback=FakeOllama(),
    )

    def boom(_s, _u):
        raise httpx.ConnectError("offline")

    service._client.chat_json = boom  # type: ignore[method-assign]
    result = service.analyze(_sample_evidence("REVIEW"))
    assert result.provider == "ollama"
    assert result.summary == "Ollama fallback."
    assert fallback_json
