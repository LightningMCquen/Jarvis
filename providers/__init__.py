"""
MARK-3 AI Providers Package
===========================
Provider-independent interface. New providers (Grok, NVIDIA, ...) are added
by implementing BaseProvider and registering them in create_provider() —
the Brain core never changes.
"""

from providers.base import AIResponse, BaseProvider, ToolCall
from providers.groq_provider import GroqProvider
from providers.mock_provider import MockProvider
from providers.openai_provider import OpenAIProvider
from utils.errors import ConfigurationError


def create_provider(settings) -> BaseProvider:
    """Factory: build the configured AI provider."""
    if settings.provider == "openai":
        return OpenAIProvider(
            api_key=settings.openai_api_key, model=settings.openai_model
        )
    if settings.provider == "groq":
        return GroqProvider(
            api_key=settings.groq_api_key, model=settings.groq_model
        )
    if settings.provider == "mock":
        return MockProvider()
    raise ConfigurationError(f"Unknown provider: '{settings.provider}'")


__all__ = [
    "AIResponse",
    "BaseProvider",
    "ToolCall",
    "OpenAIProvider",
    "GroqProvider",
    "MockProvider",
    "create_provider",
]
