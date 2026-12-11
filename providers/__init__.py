from providers.base import AIResponse, BaseProvider, ToolCall
from providers.arena_provider import ArenaProvider
from providers.gemini_provider import GeminiProvider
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
    if settings.provider == "gemini":
        return GeminiProvider(
            api_key=settings.gemini_api_key, model=settings.gemini_model
        )
    if settings.provider == "mock":
        return MockProvider()
    raise ConfigurationError(f"Unknown provider: '{settings.provider}'")


def create_coding_provider(settings) -> BaseProvider | None:
    """Create the optional Arena provider used only for coding requests."""
    if settings.provider == "mock" or not settings.arena_api_key:
        return None
    return ArenaProvider(
        api_key=settings.arena_api_key,
        model=settings.arena_model,
    )


__all__ = [
    "AIResponse",
    "BaseProvider",
    "ToolCall",
    "ArenaProvider",
    "OpenAIProvider",
    "GroqProvider",
    "GeminiProvider",
    "MockProvider",
    "create_provider",
    "create_coding_provider",
]
