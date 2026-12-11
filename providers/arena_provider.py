"""Arena API provider for OpenAI-compatible Chat Completions."""

from __future__ import annotations

from typing import Optional

from providers.openai_provider import OpenAIProvider
from utils.errors import ProviderError

ARENA_BASE_URL = "https://api.arena.ai/v1"
ARENA_CODING_MODEL = "coding-router-preview"


class ArenaProvider(OpenAIProvider):
    """Arena's coding router, using its OpenAI-compatible API."""

    name = "arena"

    def __init__(
        self,
        api_key: str,
        model: str = ARENA_CODING_MODEL,
        base_url: Optional[str] = None,
    ) -> None:
        if not api_key:
            raise ProviderError(
                "Arena API key is missing. Set ARENA_API_KEY in your "
                "environment or .env file."
            )
        super().__init__(
            api_key=api_key,
            model=model,
            base_url=base_url or ARENA_BASE_URL,
            provider_label="Arena",
            api_key_env_var="ARENA_API_KEY",
        )
