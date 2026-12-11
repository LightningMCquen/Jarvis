"""
MARK-3 Google Gemini Provider
=============================
Uses the official `google-genai` Python SDK.
The API key is supplied via environment variable (see config/settings.py).
"""

from __future__ import annotations

import json
import uuid
from typing import Any, Optional

from providers.base import AIResponse, BaseProvider, ToolCall
from utils.errors import ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)


class GeminiProvider(BaseProvider):
    """Google Gemini provider (generate_content API with function calling)."""

    name = "gemini"

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-2.5-flash",
    ) -> None:
        if not api_key:
            raise ProviderError(
                "Gemini API key is missing. Set GEMINI_API_KEY in your "
                "environment or .env file."
            )
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ProviderError(
                "The 'google-genai' package is not installed. "
                "Run: pip install -r requirements.txt"
            ) from exc

        self.model = model
        self._types = types
        self._client = genai.Client(api_key=api_key)
        logger.info("GeminiProvider initialized (model=%s)", model)

    def is_available(self) -> bool:
        return True

    def _convert_messages(
        self, messages: list[dict[str, Any]]
    ) -> tuple[Optional[str], list[Any]]:
        """Convert OpenAI-style messages into Gemini system_instruction and contents."""
        types = self._types
        system_parts: list[str] = []
        contents: list[Any] = []
        tool_call_names: dict[str, str] = {}

        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content") or ""

            if role == "system":
                if content:
                    system_parts.append(content)
                continue

            if role == "user":
                contents.append(
                    types.Content(role="user", parts=[types.Part.from_text(text=content)])
                )
                continue

            if role == "assistant":
                parts: list[Any] = []
                if content:
                    parts.append(types.Part.from_text(text=content))
                for tc in msg.get("tool_calls") or []:
                    fn = tc.get("function") or {}
                    name = fn.get("name", "")
                    raw_args = fn.get("arguments", "{}")
                    try:
                        args = (
                            json.loads(raw_args)
                            if isinstance(raw_args, str)
                            else (raw_args or {})
                        )
                    except json.JSONDecodeError:
                        args = {}
                    if tc.get("id"):
                        tool_call_names[tc["id"]] = name
                    parts.append(types.Part.from_function_call(name=name, args=args))
                if parts:
                    contents.append(types.Content(role="model", parts=parts))
                continue

            if role == "tool":
                name = msg.get("name") or tool_call_names.get(
                    msg.get("tool_call_id", ""), "tool"
                )
                try:
                    parsed = json.loads(content) if isinstance(content, str) else content
                except json.JSONDecodeError:
                    parsed = {"result": content}
                if not isinstance(parsed, dict):
                    parsed = {"result": parsed}
                contents.append(
                    types.Content(
                        role="user",
                        parts=[types.Part.from_function_response(name=name, response=parsed)],
                    )
                )

        system_instruction = "\n\n".join(system_parts) if system_parts else None
        return system_instruction, contents

    def _convert_tools(self, tools: Optional[list[dict[str, Any]]]) -> Optional[list[Any]]:
        """Convert OpenAI function-calling schemas into Gemini Tool declarations."""
        if not tools:
            return None
        types = self._types
        declarations: list[Any] = []
        for tool in tools:
            fn = tool.get("function") if tool.get("type") == "function" else tool
            if not fn:
                continue
            declarations.append(
                types.FunctionDeclaration(
                    name=fn["name"],
                    description=fn.get("description", ""),
                    parameters_json_schema=fn.get("parameters"),
                )
            )
        return [types.Tool(function_declarations=declarations)] if declarations else None

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: Optional[list[dict[str, Any]]] = None,
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> AIResponse:
        types = self._types
        system_instruction, contents = self._convert_messages(messages)
        gemini_tools = self._convert_tools(tools)

        config_kwargs: dict[str, Any] = {}
        if system_instruction:
            config_kwargs["system_instruction"] = system_instruction
        if gemini_tools:
            config_kwargs["tools"] = gemini_tools
        if temperature is not None:
            config_kwargs["temperature"] = temperature
        if max_tokens is not None:
            config_kwargs["max_output_tokens"] = max_tokens

        try:
            response = self._client.models.generate_content(
                model=self.model,
                contents=contents,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except Exception as exc:
            raise ProviderError(f"Gemini API error: {exc}") from exc

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []

        candidates = getattr(response, "candidates", None) or []
        if candidates and getattr(candidates[0], "content", None):
            for part in candidates[0].content.parts or []:
                if getattr(part, "text", None) and not getattr(part, "thought", False):
                    text_parts.append(part.text)
                fc = getattr(part, "function_call", None)
                if fc is not None:
                    tool_calls.append(
                        ToolCall(
                            id=getattr(fc, "id", None) or f"call_{uuid.uuid4().hex[:8]}",
                            name=fc.name,
                            arguments=dict(fc.args or {}),
                        )
                    )

        return AIResponse(
            content="".join(text_parts),
            tool_calls=tool_calls,
            model=self.model,
            raw=response,
        )
