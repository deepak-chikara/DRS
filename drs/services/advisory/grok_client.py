"""HTTP client for the Grok API. The key is read from the environment only."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

logger = logging.getLogger("drs.advisory.grok")

GROK_KEY_ENV = "XAI_API_KEY"
DEFAULT_GROK_BASE_URL = "https://api.x.ai/v1"
DEFAULT_GROK_MODEL = "grok-4.7"


def read_grok_api_key() -> str:
    """Return the Grok key from the environment. Never log or return a placeholder secret."""
    return (os.environ.get(GROK_KEY_ENV) or "").strip()


def grok_key_present() -> bool:
    return bool(read_grok_api_key())


class GrokClient:
    def __init__(
        self,
        *,
        base_url: str = DEFAULT_GROK_BASE_URL,
        model: str = DEFAULT_GROK_MODEL,
        timeout_seconds: float = 60.0,
        temperature: float = 0.1,
        api_key: str | None = None,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.temperature = temperature
        self._api_key = (api_key if api_key is not None else read_grok_api_key()).strip()

    def has_key(self) -> bool:
        return bool(self._api_key)

    def is_available(self) -> bool:
        return self.has_key()

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

    def chat_json(self, system: str, user: str) -> str:
        if not self.has_key():
            raise ValueError("Grok key is missing")
        try:
            return self._responses_json(system, user)
        except (httpx.HTTPError, OSError, ValueError) as exc:
            logger.warning("Grok Responses call failed; trying chat completions")
            try:
                return self._chat_completions_json(system, user)
            except (httpx.HTTPError, OSError, ValueError):
                raise exc

    def _responses_json(self, system: str, user: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "store": False,
            "temperature": self.temperature,
            "input": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/responses",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        text = _extract_responses_text(data)
        if not text:
            raise ValueError("Empty Grok response")
        return text

    def _chat_completions_json(self, system: str, user: str) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "stream": False,
            "temperature": self.temperature,
        }
        with httpx.Client(timeout=self.timeout_seconds) as client:
            resp = client.post(
                f"{self.base_url}/chat/completions",
                headers=self._headers(),
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            raise ValueError("Empty Grok chat response")
        message = choices[0].get("message") or {}
        content = message.get("content", "")
        if not content:
            raise ValueError("Empty Grok chat response")
        return content


def _extract_responses_text(data: dict[str, Any]) -> str:
    output_text = data.get("output_text")
    if isinstance(output_text, str) and output_text.strip():
        return output_text
    chunks: list[str] = []
    for item in data.get("output") or []:
        if not isinstance(item, dict):
            continue
        if item.get("type") not in (None, "message"):
            continue
        for part in item.get("content") or []:
            if isinstance(part, dict) and part.get("type") in ("output_text", "text"):
                text = part.get("text") or ""
                if text:
                    chunks.append(str(text))
            elif isinstance(part, str) and part.strip():
                chunks.append(part)
    return "\n".join(chunks).strip()
