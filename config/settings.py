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
        default_factory=lambda: os.getenv("MARK3_GROQ_MODEL", "openai/gpt-oss-120b")
    )
    gemini_api_key: str = field(
        default_factory=lambda: os.getenv("GEMINI_API_KEY", "")
    )
    gemini_model: str = field(
        default_factory=lambda: os.getenv(
            "MARK3_GEMINI_MODEL", "gemini-3.5-flash-lite"
        )
    )
    gemini_summary_enabled: bool = field(
        default_factory=lambda: os.getenv("MARK3_GEMINI_SUMMARY", "false").lower()
        == "true"
    )
    arena_api_key: str = field(
        default_factory=lambda: os.getenv("ARENA_API_KEY", "")
    )
    arena_model: str = field(
        default_factory=lambda: os.getenv(
            "MARK3_ARENA_MODEL", "coding-router-preview"
        )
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

    # --- Voice / Wake Word ------------------------------------------------
    wake_word: str = field(
        default_factory=lambda: os.getenv("MARK3_WAKE_WORD", "jarvis").strip()
    )
    stt_language: str = field(
        default_factory=lambda: os.getenv("MARK3_STT_LANGUAGE", "auto").strip().lower()
    )
    tts_voice: str | None = field(
        default_factory=lambda: os.getenv("MARK3_TTS_VOICE", "").strip() or None
    )
    tts_hindi_voice: str | None = field(
        default_factory=lambda: os.getenv("MARK3_TTS_HINDI_VOICE", "").strip() or None
    )
    tts_rate: int | None = field(
        default_factory=lambda: int(os.getenv("MARK3_TTS_RATE", "0")) or None
    )

    def validate(self) -> None:
        """Fail fast on invalid configuration."""
        if self.provider not in ("openai", "groq", "gemini", "mock"):
            raise ConfigurationError(
                f"Unknown provider '{self.provider}'. "
                "Supported providers: 'openai', 'groq', 'gemini', 'mock'."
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
        if self.provider == "gemini" and not self.gemini_api_key:
            raise ConfigurationError(
                "GEMINI_API_KEY is not set. Either set it in your environment "
                "or .env file, or use MARK3_PROVIDER=mock for offline mode."
            )
        if self.gemini_summary_enabled:
            if self.provider != "groq":
                raise ConfigurationError(
                    "MARK3_GEMINI_SUMMARY=true requires MARK3_PROVIDER=groq."
                )
            if not self.gemini_api_key:
                raise ConfigurationError(
                    "GEMINI_API_KEY is required when MARK3_GEMINI_SUMMARY=true."
                )
        if not 0.0 <= self.temperature <= 2.0:
            raise ConfigurationError("MARK3_TEMPERATURE must be between 0.0 and 2.0.")
        if self.max_tokens <= 0:
            raise ConfigurationError("MARK3_MAX_TOKENS must be positive.")
        if self.stt_language not in ("auto", "english", "hindi", "hinglish"):
            raise ConfigurationError(
                "MARK3_STT_LANGUAGE must be one of: auto, english, hindi, hinglish."
            )
        if self.tts_rate is not None and self.tts_rate <= 0:
            raise ConfigurationError("MARK3_TTS_RATE must be a positive number.")


def load_settings() -> Settings:
    """Load and validate settings."""
    settings = Settings()
    settings.validate()
    return settings
