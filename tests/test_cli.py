"""Tests for CLI output formatting and log-level configuration."""

import logging
import sys
from unittest.mock import MagicMock

import main
from utils.logger import setup_logging


def test_main_starts_voice_mode_by_default(monkeypatch) -> None:
    orchestrator = object()
    monkeypatch.setattr(main, "build_orchestrator", lambda **kwargs: orchestrator)
    monkeypatch.setattr(main, "setup_logging", lambda level: None)
    monkeypatch.setattr(sys, "argv", ["main.py"])

    import voice

    stt = MagicMock()
    tts = MagicMock()
    detector = MagicMock()
    assistant = MagicMock()
    assistant_factory = MagicMock(return_value=assistant)
    monkeypatch.setattr(voice, "SpeechToText", lambda **kwargs: stt)
    monkeypatch.setattr(voice, "TextToSpeech", lambda **kwargs: tts)
    monkeypatch.setattr(voice, "WakeWordDetector", lambda **kwargs: detector)
    monkeypatch.setattr(voice, "VoiceAssistant", assistant_factory)

    assert main.main() == 0

    assert assistant.run.called
    assistant_factory.assert_called_once_with(
        orchestrator=orchestrator,
        stt=stt,
        tts=tts,
        wake_word_detector=detector,
    )


def test_main_text_flag_starts_typed_repl(monkeypatch) -> None:
    orchestrator = object()
    monkeypatch.setattr(main, "build_orchestrator", lambda **kwargs: orchestrator)
    monkeypatch.setattr(main, "setup_logging", lambda level: None)
    monkeypatch.setattr(main, "run_repl", MagicMock())
    monkeypatch.setattr(sys, "argv", ["main.py", "--text"])

    assert main.main() == 0

    main.run_repl.assert_called_once_with(orchestrator, verbose=False)


def test_run_once_default_shows_only_query_and_answer(orchestrator, capsys) -> None:
    main.run_once(orchestrator, "Calculate 45 * 12 + 7")
    out = capsys.readouterr().out

    assert "Query  : Calculate 45 * 12 + 7" in out
    assert "Answer : " in out
    assert "[MARK-3] Intent" not in out
    assert "[MARK-3] Workflow" not in out
    assert "[MARK-3] Tool" not in out


def test_run_once_verbose_shows_full_trace(orchestrator, capsys) -> None:
    main.run_once(orchestrator, "Calculate 45 * 12 + 7", verbose=True)
    out = capsys.readouterr().out

    assert "[MARK-3] Query    : Calculate 45 * 12 + 7" in out
    assert "[MARK-3] Intent   :" in out
    assert "[MARK-3] Workflow :" in out
    assert "[MARK-3] Tool     : calculate" in out
    assert "[MARK-3] Response :" in out


def test_setup_logging_updates_level_after_initial_config() -> None:
    setup_logging("INFO")
    assert logging.getLogger().level == logging.INFO
    for logger_name in ("httpx2", "openai", "google_genai"):
        assert logging.getLogger(logger_name).level == logging.WARNING

    setup_logging("WARNING")
    assert logging.getLogger().level == logging.WARNING
    for logger_name in ("httpx2", "openai", "google_genai"):
        assert logging.getLogger(logger_name).level == logging.WARNING

    setup_logging("INFO")


def test_build_orchestrator_mock_overrides_gemini_summary(monkeypatch) -> None:
    monkeypatch.setenv("MARK3_GEMINI_SUMMARY", "true")
    monkeypatch.setenv("MARK3_PROVIDER", "groq")
    orchestrator = main.build_orchestrator(provider="mock")
    assert orchestrator.provider.name == "mock"
    assert orchestrator.summary_provider is None


def test_main_handles_provider_error_cleanly(monkeypatch, capsys) -> None:
    from utils.errors import ProviderError

    def raise_provider_error(**kwargs):
        raise ProviderError("missing package")

    monkeypatch.setattr(main, "build_orchestrator", raise_provider_error)
    monkeypatch.setattr(main, "setup_logging", lambda level: None)
    monkeypatch.setattr(sys, "argv", ["main.py", "--text"])

    assert main.main() == 1
    assert "missing package" in capsys.readouterr().err
