"""Grok-backed AI advisory service."""

from __future__ import annotations

import json
import logging
import time

import httpx

from drs.services.advisory.grok_client import GrokClient
from drs.services.advisory.models import AdvisoryResult, DeliveryEvidence, parse_advisory_json
from drs.services.advisory.policy import apply_advisory_policy
from drs.services.advisory.prompts import SYSTEM_PROMPT, build_user_prompt
from drs.services.advisory.protocol import IAdvisoryService

logger = logging.getLogger("drs.advisory.grok")


class GrokAdvisoryService:
    def __init__(
        self,
        client: GrokClient,
        *,
        fallback: IAdvisoryService | None = None,
    ):
        self._client = client
        self._fallback = fallback

    @property
    def provider_name(self) -> str:
        return "grok"

    @property
    def model(self) -> str:
        return self._client.model

    @property
    def status_label(self) -> str:
        if self.is_available():
            return "Connected"
        return "Grok key is missing"

    def is_available(self) -> bool:
        return self._client.is_available()

    def analyze(self, evidence: DeliveryEvidence) -> AdvisoryResult:
        if not evidence.cv_verdict:
            return AdvisoryResult.fallback(
                delivery_id=evidence.delivery_id,
                cv_verdict="",
                reason="No CV verdict to analyze",
            )

        t0 = time.perf_counter()
        try:
            raw = self._client.chat_json(
                SYSTEM_PROMPT,
                build_user_prompt(json.dumps(evidence.to_dict(), indent=2)),
            )
            latency_ms = (time.perf_counter() - t0) * 1000
            result = parse_advisory_json(
                raw,
                delivery_id=evidence.delivery_id,
                cv_verdict=evidence.cv_verdict,
                provider=self.provider_name,
                model=self._client.model,
                latency_ms=latency_ms,
            )
            return apply_advisory_policy(evidence, result)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            logger.warning("Grok advisory failed: %s", type(exc).__name__)
            if self._fallback is not None and self._fallback.provider_name != "none":
                return self._fallback.analyze(evidence)
            return AdvisoryResult.fallback(
                delivery_id=evidence.delivery_id,
                cv_verdict=evidence.cv_verdict,
                reason="AI unavailable — Grok request failed",
            )
