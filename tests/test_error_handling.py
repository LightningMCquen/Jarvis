"""Tests for error handling across the Brain."""

import pytest

from brain.conversation import ConversationContext
from brain.intent_classifier import IntentClassifier
from brain.orchestrator import Orchestrator
from providers.base import AIResponse, BaseProvider, ToolCall
from tools import build_default_registry
from utils.errors import ProviderError


class FailingProvider(BaseProvider):
    """Provider that always raises — used to test graceful degradation."""

    name = "failing"

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        raise ProviderError("Simulated provider outage")


class ToolThenFailProvider(BaseProvider):
    name = "tool-then-failing"

    def __init__(self):
        self.calls = 0

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        self.calls += 1
        if self.calls == 1:
            return AIResponse(
                content="",
                tool_calls=[
                    ToolCall(
                        id="call_datetime",
                        name="get_current_datetime",
                        arguments={"timezone": "Asia/Kolkata"},
                    )
                ],
            )
        raise ProviderError("Simulated rate limit after tool execution")


class BackupProvider(BaseProvider):
    name = "backup"

    def __init__(self):
        self.messages = []

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        self.messages = messages
        return AIResponse(content="Backup answered using the tool result.")


def test_orchestrator_survives_provider_failure():
    orchestrator = Orchestrator(
        provider=FailingProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(),
    )
    result = orchestrator.process("What is photosynthesis?")
    assert "AI provider error" in result.response
    # The Brain must not crash, and the turn is still recorded.
    assert orchestrator.conversation.turn_count == 1


def test_orchestrator_fails_over_after_primary_rate_limit_on_tool_followup():
    backup = BackupProvider()
    orchestrator = Orchestrator(
        provider=ToolThenFailProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(),
        fallback_provider=backup,
    )

    result = orchestrator.process("What time is it right now?")

    assert result.response == "Backup answered using the tool result."
    assert result.tool_calls[0]["success"] is True
    assert any(message["role"] == "tool" for message in backup.messages)


def test_orchestrator_uses_primary_if_arena_coding_provider_fails():
    from providers.mock_provider import MockProvider

    orchestrator = Orchestrator(
        provider=MockProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(),
        coding_provider=FailingProvider(),
    )

    result = orchestrator.process("Write a Python function to sort a list")

    assert result.intent.value == "CODING"
    assert "[Mock AI]" in result.response


def test_orchestrator_keeps_groq_answer_when_gemini_summary_fails():
    from providers.mock_provider import MockProvider

    orchestrator = Orchestrator(
        provider=MockProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(),
        summary_provider=FailingProvider(),
    )

    result = orchestrator.process("Who is Ada Lovelace?")

    assert "[Mock AI]" in result.response
    assert "summary unavailable" not in result.response.lower()


def test_orchestrator_uses_backup_when_primary_provider_fails():
    from providers.mock_provider import MockProvider

    backup = MockProvider()
    orchestrator = Orchestrator(
        provider=FailingProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(),
        fallback_provider=backup,
    )

    result = orchestrator.process("What is photosynthesis?")

    assert "[Mock AI]" in result.response


def test_orchestrator_survives_tool_failure():
    # The mock provider will request a calculation; a registry without the
    # calculator tool must produce a reported error, not a crash.
    from providers.mock_provider import MockProvider

    orchestrator = Orchestrator(
        provider=MockProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(),
    )
    result = orchestrator.process("Calculate 1 / 0")
    assert result.tool_calls[0]["success"] is False
    assert result.response  # final answer still produced


def test_settings_validation_rejects_unknown_provider():
    from config.settings import Settings

    settings = Settings()
    settings.provider = "telepathy"
    with pytest.raises(Exception):
        settings.validate()


def test_settings_validation_requires_openai_key():
    from config.settings import Settings

    settings = Settings()
    settings.provider = "openai"
    settings.openai_api_key = ""
    with pytest.raises(Exception):
        settings.validate()


def test_settings_validation_requires_groq_for_gemini_summary():
    from config.settings import Settings
    from utils.errors import ConfigurationError

    settings = Settings()
    settings.provider = "gemini"
    settings.gemini_summary_enabled = True
    settings.gemini_api_key = "configured"

    with pytest.raises(ConfigurationError, match="requires MARK3_PROVIDER=groq"):
        settings.validate()


def test_settings_validation_requires_gemini_key_for_summary():
    from config.settings import Settings
    from utils.errors import ConfigurationError

    settings = Settings()
    settings.provider = "groq"
    settings.groq_api_key = "configured"
    settings.gemini_summary_enabled = True
    settings.gemini_api_key = ""

    with pytest.raises(ConfigurationError, match="GEMINI_API_KEY is required"):
        settings.validate()
