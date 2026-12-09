"""
MARK-3 Configuration Module
=============================
Centralized settings loaded from environment variables (with optional .env file).

All secrets (API keys) are read from the environment only — never hard-coded.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field

from utils.errors import ConfigurationError

try:  # python-dotenv is optional; env vars may be exported directly
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass


@dataclass
class Settings:
    """Application-wide configuration for MARK-3."""

    # --- AI provider -----------------------------------------------------
    provider: str = field(
        default_factory=lambda: os.getenv("MARK3_PROVIDER", "openai").lower()
    )
    openai_api_key: str = field(
        default_factory=lambda: os.getenv("OPENAI_API_KEY", "")
    )
    openai_model: str = field(
        default_factory=lambda: os.getenv("MARK3_MODEL", "gpt-4o-mini")
    )
    groq_api_key: str = field(
        default_factory=lambda: os.getenv("GROQ_API_KEY", "")
    )
    groq_model: str = field(
        default_factory=lambda: os.getenv("MARK3_GROQ_MODEL", "llama-3.3-70b-versatile")
    )

    # --- Generation ------------------------------------------------------
    temperature: float = field(
        default_factory=lambda: float(os.getenv("MARK3_TEMPERATURE", "0.7"))
    )
    max_tokens: int = field(
        default_factory=lambda: int(os.getenv("MARK3_MAX_TOKENS", "2048"))
    )

    # --- Conversation ----------------------------------------------------
    conversation_window: int = field(
        default_factory=lambda: int(os.getenv("MARK3_CONTEXT_WINDOW", "10"))
    )

    # --- Intent classification -------------------------------------------
    ai_classifier_enabled: bool = field(
        default_factory=lambda: os.getenv("MARK3_AI_CLASSIFIER", "false").lower()
        == "true"
    )
    classifier_confidence_threshold: float = field(
        default_factory=lambda: float(os.getenv("MARK3_CLASSIFIER_THRESHOLD", "0.35"))
    )

    # --- Function calling -------------------------------------------------
    max_tool_iterations: int = field(
        default_factory=lambda: int(os.getenv("MARK3_MAX_TOOL_ITERATIONS", "5"))
    )

    # --- Logging ----------------------------------------------------------
    log_level: str = field(
        default_factory=lambda: os.getenv("MARK3_LOG_LEVEL", "INFO").upper()
    )

    def validate(self) -> None:
        """Fail fast on invalid configuration."""
        if self.provider not in ("openai", "groq", "mock"):
            raise ConfigurationError(
                f"Unknown provider '{self.provider}'. "
                "Supported providers: 'openai', 'groq', 'mock'."
            )
        if self.provider == "openai" and not self.openai_api_key:
            raise ConfigurationError(
                "OPENAI_API_KEY is not set. Either set it in your environment "
                "or .env file, or use MARK3_PROVIDER=mock for offline mode."
            )
        if self.provider == "groq" and not self.groq_api_key:
            raise ConfigurationError(
                "GROQ_API_KEY is not set. Either set it in your environment "
                "or .env file, or use MARK3_PROVIDER=mock for offline mode."
            )
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigurationError("MARK3_TEMPERATURE must be between 0.0 and 2.0.")
        if self.max_tokens <= 0:
            raise ConfigurationError("MARK3_MAX_TOKENS must be positive.")


def load_settings() -> Settings:
    """Load and validate settings."""
    settings = Settings()
    settings.validate()
    return settings
