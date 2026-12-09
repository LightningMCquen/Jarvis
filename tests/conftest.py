"""Shared pytest fixtures for MARK-3 tests."""

import pytest

from brain.conversation import ConversationContext
from brain.intent_classifier import IntentClassifier
from brain.orchestrator import Orchestrator
from providers.mock_provider import MockProvider
from tools import build_default_registry


@pytest.fixture
def classifier() -> IntentClassifier:
    return IntentClassifier()


@pytest.fixture
def registry():
    return build_default_registry()


@pytest.fixture
def orchestrator() -> Orchestrator:
    return Orchestrator(
        provider=MockProvider(),
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(window=10),
    )
