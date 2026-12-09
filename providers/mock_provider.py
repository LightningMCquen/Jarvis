"""
MARK-3 Mock Provider
====================
Deterministic, offline provider used for testing and demos without an API key.

Behaviour:
  * Tool-worthy requests (calculate / time / system info) -> emits a tool call.
  * After tool results are fed back -> summarizes them as a final answer.
  * Everything else -> a canned text response.
"""

from __future__ import annotations

import re
from typing import Any, Optional

from providers.base import AIResponse, BaseProvider, ToolCall

_MATH_RE = re.compile(r"[\d\.\s\+\-\*/\(\)%]+")
_CALC_HINTS = ("calculate", "compute", "how much is", "solve")


class MockProvider(BaseProvider):
    """Offline stand-in for a real LLM. Deterministic and dependency-free."""

    name = "mock"

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AIResponse:
        tool_results = [m for m in messages if m.get("role") == "tool"]
        last_user = next(
            (m for m in reversed(messages) if m.get("role") == "user"), {}
        )
        user_text = str(last_user.get("content", ""))
        lower = user_text.lower()

        # Second turn: summarize tool results as the final answer.
        if tool_results:
            summary = "; ".join(str(m.get("content", "")) for m in tool_results)
            return AIResponse(
                content=f"[Mock AI] Based on the tool result: {summary}",
                model="mock-1",
            )

        # Tool-worthy requests -> emit a structured tool call.
        if any(hint in lower for hint in _CALC_HINTS) or re.search(
            r"\d\s*[\+\-\*/]\s*\d", lower
        ):
            expression = self._extract_expression(user_text)
            if expression:
                return AIResponse(
                    content="",
                    tool_calls=[
                        ToolCall(
                            id="call_mock_1",
                            name="calculate",
                            arguments={"expression": expression},
                        )
                    ],
                    model="mock-1",
                )

        if "time" in lower or "date" in lower:
            return AIResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_mock_1",
                        name="get_current_datetime",
                        arguments={},
                    )
                ],
                model="mock-1",
            )

        if "system" in lower:
            return AIResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_mock_1",
                        name="get_system_info",
                        arguments={},
                    )
                ],
                model="mock-1",
            )

        return AIResponse(
            content=(
                f"[Mock AI] I received your request: \"{user_text}\". "
                "In production this would be answered by a real LLM "
                "(OpenAI / Grok / NVIDIA). Set MARK3_PROVIDER=openai and "
                "provide OPENAI_API_KEY to enable real reasoning."
            ),
            model="mock-1",
        )

    @staticmethod
    def _extract_expression(text: str) -> Optional[str]:
        """Extract the longest math-looking substring containing an operator."""
        candidates = [m.group(0).strip() for m in _MATH_RE.finditer(text)]
        candidates = [
            c for c in candidates if any(op in c for op in "+-*/") and any(ch.isdigit() for ch in c)
        ]
        if not candidates:
            return None
        return max(candidates, key=len)
