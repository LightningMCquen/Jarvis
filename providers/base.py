"""
MARK-3 Provider Base Interface
==============================
Every AI provider (OpenAI, Grok, NVIDIA, local models, ...) implements this
interface. The Brain only ever talks to this abstraction, which is what makes
the system provider-independent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class ToolCall:
    """A single function/tool invocation requested by the AI."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class AIResponse:
    """Normalized response from any AI provider."""

    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    model: str = ""
    raw: Any = None


class BaseProvider(ABC):
    """Abstract AI provider interface."""

    name: str = "base"

    @abstractmethod
    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AIResponse:
        """
        Send a conversation to the model and return a normalized response.

        Args:
            messages: OpenAI-style message dicts (role/content, plus tool
                messages for function-calling loops).
            tools: Optional tool schemas in OpenAI function-calling format.
            temperature: Sampling temperature override.
            max_tokens: Max completion tokens override.
        """
        raise NotImplementedError

    def is_available(self) -> bool:
        """Return True if this provider can be used (e.g. credentials present)."""
        return True
