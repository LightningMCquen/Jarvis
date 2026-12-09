"""Tests for error handling across the Brain."""

import pytest

from brain.conversation import ConversationContext
from brain.intent_classifier import IntentClassifier
from brain.orchestrator import Orchestrator
from providers.base import BaseProvider
from tools import build_default_registry
from utils.errors import ProviderError


class FailingProvider(BaseProvider):
    """Provider that always raises — used to test graceful degradation."""

    name = "failing"

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        raise ProviderError("Simulated provider outage")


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
