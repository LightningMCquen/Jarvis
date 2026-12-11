"""
MARK-3 OpenAI Provider
======================
Primary AI provider for Phase 1. Uses the official `openai` Python SDK.
The API key is supplied via environment variable (see config/settings.py).
"""

from __future__ import annotations

import json
from typing import Any, Optional

from providers.base import AIResponse, BaseProvider, ToolCall
from utils.errors import ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)


class OpenAIProvider(BaseProvider):
    """OpenAI GPT provider (Chat Completions API with function calling)."""

    name = "openai"

    def __init__(
        self,
        api_key: str,
        model: str = "gpt-4o-mini",
        base_url: Optional[str] = None,
        provider_label: str = "OpenAI",
        api_key_env_var: str = "OPENAI_API_KEY",
    ) -> None:
        if not api_key:
            raise ProviderError(
                f"{provider_label} API key is missing. Set {api_key_env_var} "
                "in your environment or .env file."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ProviderError(
                "The 'openai' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.model = model
        self.provider_label = provider_label
        self._client = OpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        logger.info("%s provider initialized (model=%s)", provider_label, model)

    def is_available(self) -> bool:
        return True

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AIResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        try:
            completion = self._client.chat.completions.create(**kwargs)
        except Exception as exc:
            raise ProviderError(f"{self.provider_label} API call failed: {exc}") from exc

        message = completion.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            try:
                arguments = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                arguments = {}
            tool_calls.append(
                ToolCall(id=tc.id, name=tc.function.name, arguments=arguments)
            )

        return AIResponse(
            content=message.content or "",
            tool_calls=tool_calls,
            model=completion.model,
            raw=completion,
        )
