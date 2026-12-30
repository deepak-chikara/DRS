"""Factory for advisory service instances."""

from __future__ import annotations

from drs.config import DRSConfig
from drs.services.advisory.grok_client import (
    DEFAULT_GROK_BASE_URL,
    DEFAULT_GROK_MODEL,
    GrokClient,
    grok_key_present,
)
from drs.services.advisory.grok_service import GrokAdvisoryService
from drs.services.advisory.null_service import NullAdvisoryService
from drs.services.advisory.ollama_client import OllamaClient
from drs.services.advisory.ollama_service import OllamaAdvisoryService
from drs.services.advisory.protocol import IAdvisoryService

GROK_KEY_MISSING = "Grok key is missing"


def _ollama_service(config: DRSConfig, *, missing_grok_key: bool = False) -> OllamaAdvisoryService:
    client = OllamaClient(
        base_url=config.ollama_base_url,
        model=config.ollama_model,
        timeout_seconds=config.ollama_timeout_seconds,
        temperature=config.ollama_temperature,
    )
    note = GROK_KEY_MISSING if missing_grok_key else ""
    return OllamaAdvisoryService(
        client,
        resolve_review=False,
        status_note=note,
    )


def create_advisory_service(config: DRSConfig) -> IAdvisoryService:
    if not config.ai_enabled:
        return NullAdvisoryService()

    ollama = _ollama_service(config, missing_grok_key=not grok_key_present())
    if grok_key_present():
        timeout = max(float(config.ollama_timeout_seconds), 60.0)
        client = GrokClient(
            base_url=config.grok_base_url or DEFAULT_GROK_BASE_URL,
            model=config.grok_model or DEFAULT_GROK_MODEL,
            timeout_seconds=timeout,
            temperature=config.ollama_temperature,
        )
        return GrokAdvisoryService(client, fallback=ollama)

    return ollama
