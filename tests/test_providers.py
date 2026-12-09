"""Tests for AI providers (mock provider + OpenAI provider construction)."""

import pytest

from providers.mock_provider import MockProvider
from providers.openai_provider import OpenAIProvider
from utils.errors import ProviderError


def test_mock_provider_text_response():
    provider = MockProvider()
    resp = provider.chat([{"role": "user", "content": "Hello there"}])
    assert resp.content
    assert resp.tool_calls == []
    assert resp.model == "mock-1"


def test_mock_provider_emits_calculate_tool_call():
    provider = MockProvider()
    resp = provider.chat(
        [{"role": "user", "content": "Calculate 45 * 12 + 7"}],
        tools=[{"type": "function", "function": {"name": "calculate"}}],
    )
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].name == "calculate"
    assert resp.tool_calls[0].arguments["expression"] == "45 * 12 + 7"


def test_mock_provider_summarizes_tool_results():
    provider = MockProvider()
    resp = provider.chat(
        [
            {"role": "user", "content": "Calculate 6 * 7"},
            {"role": "tool", "tool_call_id": "call_mock_1", "content": '{"success": true, "result": {"result": 42}}'},
        ]
    )
    assert "42" in resp.content
    assert resp.tool_calls == []


def test_mock_provider_is_available():
    assert MockProvider().is_available() is True


def test_openai_provider_requires_api_key():
    with pytest.raises(ProviderError):
        OpenAIProvider(api_key="")


def test_openai_provider_missing_package():
    pytest.importorskip("openai")
    provider = OpenAIProvider(api_key="sk-test", model="gpt-4o-mini")
    assert provider.name == "openai"
    assert provider.is_available() is True


def test_groq_provider_requires_api_key():
    from providers.groq_provider import GroqProvider

    with pytest.raises(ProviderError):
        GroqProvider(api_key="")


def test_groq_provider_construction():
    pytest.importorskip("openai")
    from providers.groq_provider import GroqProvider

    provider = GroqProvider(
        api_key="gsk-test", model="llama-3.3-70b-versatile"
    )
    assert provider.name == "groq"
    assert provider.model == "llama-3.3-70b-versatile"
    assert provider.is_available() is True
