"""Advisory policy: confirm the CV verdict or return REVIEW."""

from __future__ import annotations

from drs.services.advisory.models import AdvisoryResult, DeliveryEvidence


def _detectors_saw_contact(evidence: DeliveryEvidence) -> bool:
    if evidence.pad_contact or evidence.pad_detected:
        return True
    return evidence.contact_kind in ("pad", "bat", "review")


def _with_verdict(
    result: AdvisoryResult,
    *,
    verdict: str,
    summary: str,
    extra_reason: str,
) -> AdvisoryResult:
    return AdvisoryResult(
        recommended_verdict=verdict,
        confidence=result.confidence,
        summary=summary,
        reasoning=result.reasoning + (extra_reason,),
        caveats=result.caveats,
        provider=result.provider,
        model=result.model,
        latency_ms=result.latency_ms,
        delivery_id=result.delivery_id,
        cv_verdict=result.cv_verdict,
        valid=result.valid,
    )


def apply_advisory_policy(evidence: DeliveryEvidence, result: AdvisoryResult) -> AdvisoryResult:
    """AI may confirm the CV verdict or return REVIEW. It must not invent a hit."""
    if not result.valid:
        return result

    cv = evidence.cv_verdict
    ai = result.recommended_verdict

    if evidence.contact_kind == "review" and ai != "REVIEW":
        return _with_verdict(
            result,
            verdict="REVIEW",
            summary="Bat or pad contact is not clear enough to decide",
            extra_reason="Unclear bat-or-pad contact stays REVIEW.",
        )

    if evidence.contact_kind == "bat" and ai == "OUT":
        return _with_verdict(
            result,
            verdict="REVIEW",
            summary="Bat-first contact cannot be called OUT from this evidence",
            extra_reason="Detectors recorded bat contact. OUT was not confirmed.",
        )

    if ai in ("OUT", "NOT OUT") and not _detectors_saw_contact(evidence) and cv == "REVIEW":
        return _with_verdict(
            result,
            verdict="REVIEW",
            summary="No pad or bat hit was recorded, so the call stays REVIEW",
            extra_reason="The model must not invent a hit the detectors did not see.",
        )

    if cv == "REVIEW" and ai != "REVIEW":
        return _with_verdict(
            result,
            verdict="REVIEW",
            summary=result.summary or "CV verdict is REVIEW",
            extra_reason=f"CV says REVIEW; AI suggested {ai}. REVIEW is kept.",
        )

    if cv in ("OUT", "NOT OUT") and ai in ("OUT", "NOT OUT") and ai != cv:
        return _with_verdict(
            result,
            verdict="REVIEW",
            summary=f"AI disagrees with CV ({cv}) — manual review recommended",
            extra_reason=f"CV says {cv}; AI suggests {ai}.",
        )

    if cv in ("OUT", "NOT OUT") and ai not in (cv, "REVIEW"):
        return _with_verdict(
            result,
            verdict="REVIEW",
            summary=result.summary,
            extra_reason="AI may confirm the CV verdict or return REVIEW.",
        )

    return result
