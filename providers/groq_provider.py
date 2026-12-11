"""
MARK-3 Groq Provider
====================
Groq's API is OpenAI-compatible, so this provider reuses the OpenAI Chat
Completions protocol against Groq's endpoint. Supports function calling
(model-dependent) and accepts any Groq-hosted model.
"""

from __future__ import annotations

from typing import Any, Optional

from providers.base import AIResponse, BaseProvider, ToolCall
from utils.errors import ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)

GROQ_BASE_URL = "https://api.groq.com/openai/v1"


class GroqProvider(BaseProvider):
    """Groq LPU provider (OpenAI-compatible Chat Completions API)."""

    name = "groq"

    def __init__(
        self,
        api_key: str,
        model: str = "openai/gpt-oss-120b",
        base_url: Optional[str] = None,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "Groq API key is missing. Set GROQ_API_KEY in your "
                "environment or .env file."
            )
        try:
            from openai import OpenAI
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ProviderError(
                "The 'openai' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.model = model
        self._client = OpenAI(
            api_key=api_key, base_url=base_url or GROQ_BASE_URL, max_retries=0
        )
        logger.info("GroqProvider initialized (model=%s)", model)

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
            raise ProviderError(f"Groq API call failed: {exc}") from exc

        message = completion.choices[0].message
        tool_calls: list[ToolCall] = []
        for tc in message.tool_calls or []:
            import json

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
