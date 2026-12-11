from __future__ import annotations

import argparse
import sys

from brain.conversation import ConversationContext
from brain.intent_classifier import IntentClassifier
from brain.orchestrator import Orchestrator
from config.settings import Settings
from providers import create_coding_provider, create_provider
from providers.groq_provider import GroqProvider
from providers.gemini_provider import GeminiProvider
from tools import build_default_registry
from utils.errors import ConfigurationError, ProviderError
from utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

_BANNER = """
╔══════════════════════════════════════════════════════════╗
║   MARK-3 · Phase 1 Brain Foundation                      ║
║   Type a request, or /help  or /exit to quit             ║
╚══════════════════════════════════════════════════════════╝
"""


def _positive_int(value: str) -> int:
    try:
        result = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Speech rate must be a positive integer.") from exc
    if result <= 0:
        raise argparse.ArgumentTypeError("Speech rate must be a positive integer.")
    return result


def build_orchestrator(
    provider: str | None = None,
    model: str | None = None,
    confirm_research_or_summary: bool = True,
) -> Orchestrator:
    """Wire together all Brain components from configuration."""
    settings = Settings()
    if provider:
        settings.provider = provider.lower()
        if settings.provider != "groq":
            settings.gemini_summary_enabled = False
    if model:
        if settings.provider == "groq":
            settings.groq_model = model
        elif settings.provider == "gemini":
            settings.gemini_model = model
        else:
            settings.openai_model = model
    settings.validate()

    ai_provider = create_provider(settings)
    coding_provider = create_coding_provider(settings)
    if settings.provider != "mock" and coding_provider is None:
        logger.warning(
            "Arena coding routing is inactive; set ARENA_API_KEY to enable it."
        )
    gemini_provider = (
        GeminiProvider(
            api_key=settings.gemini_api_key,
            model=settings.gemini_model,
        )
        if settings.provider != "mock" and settings.gemini_api_key
        else None
    )
    summary_provider = (
        gemini_provider if settings.gemini_summary_enabled else None
    )
    fallback_provider = None
    if settings.provider != "mock":
        if ai_provider.name != "gemini" and gemini_provider:
            fallback_provider = gemini_provider
        elif ai_provider.name == "gemini" and settings.groq_api_key:
            fallback_provider = GroqProvider(
                api_key=settings.groq_api_key,
                model=settings.groq_model,
            )
    classifier = IntentClassifier(
        confidence_threshold=settings.classifier_confidence_threshold
    )
    registry = build_default_registry()
    conversation = ConversationContext(window=settings.conversation_window)

    logger.info(
        "MARK-3 Brain ready | provider=%s model=%s tools=%s",
        ai_provider.name,
        getattr(ai_provider, "model", "mock-1"),
        ", ".join(registry.list_tools()),
    )
    return Orchestrator(
        provider=ai_provider,
        classifier=classifier,
        registry=registry,
        conversation=conversation,
        max_tool_iterations=settings.max_tool_iterations,
        max_tokens=settings.max_tokens,
        ai_classifier_enabled=settings.ai_classifier_enabled,
        summary_provider=summary_provider,
        coding_provider=coding_provider,
        fallback_provider=fallback_provider,
        confirm_research_or_summary=confirm_research_or_summary,
    )


def run_once(
    orchestrator: Orchestrator,
    text: str,
    verbose: bool = False,
    show_query: bool = True,
) -> None:
    """Process a single command and print the query and answer (plus trace if verbose)."""
    result = orchestrator.process(text)

    if verbose:
        print(f"\n[MARK-3] Query    : {text}")
        print(f"[MARK-3] Intent   : {result.intent.value}  (confidence {result.confidence:.2f})")
        print(f"[MARK-3] Workflow : {result.workflow}")
        for call in result.tool_calls:
            status = "OK" if call["success"] else f"FAILED: {call['error']}"
            print(f"[MARK-3] Tool     : {call['tool']}({call['arguments']}) -> {status}")
            if call["success"]:
                print(f"           result: {call['result']}")
        print(f"[MARK-3] Response : {result.response}\n")
        return

    if show_query:
        print(f"\nQuery  : {text}")
    print(f"Answer : {result.response}\n")


def run_repl(orchestrator: Orchestrator, verbose: bool = False) -> None:
    """Interactive read-eval-print loop."""
    print(_BANNER)
    while True:
        try:
            text = input("You > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if not text:
            continue
        if text.lower() in ("/exit", "/quit"):
            print("Goodbye!")
            return
        if text.lower() == "/clear":
            orchestrator.reset()
            print("[MARK-3] Conversation context cleared.\n")
            continue
        if text.lower() == "/help":
            print(
                "[MARK-3] Commands:\n"
                "  /help   show this help\n"
                "  /clear  clear session context\n"
                "  /exit   quit\n"
                "Try: 'Calculate 45 * 12 + 7', 'What time is it?', "
                "'Write a Python function to sort a list'\n"
            )
            continue
        run_once(orchestrator, text, verbose=verbose, show_query=not sys.stdin.isatty())


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MARK-3 Phase 1 — Brain Foundation CLI"
    )
    parser.add_argument(
        "command", nargs="?", help="Single command to process (omit for REPL)"
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--voice",
        action="store_true",
        help="Start voice mode (the default when no command is provided)",
    )
    mode_group.add_argument(
        "--text",
        action="store_true",
        help="Start the typed REPL instead of voice mode",
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "groq", "gemini", "mock"],
        help="AI provider (overrides MARK3_PROVIDER)",
    )
    parser.add_argument("--model", help="Model name (overrides MARK3_MODEL)")
    parser.add_argument(
        "--verbose", action="store_true", help="Show logs, intent, workflow, and tool details"
    )
    parser.add_argument(
        "--tts-voice", help="macOS voice name for speech output (e.g. Samantha)"
    )
    parser.add_argument(
        "--tts-hindi-voice",
        help="Installed macOS Hindi voice name (auto-detected when available)",
    )
    parser.add_argument(
        "--tts-rate", type=_positive_int, help="Speech speed in words per minute"
    )
    parser.add_argument(
        "--stt-language",
        choices=["auto", "english", "hindi", "hinglish"],
        help="Speech recognition language mode (overrides MARK3_STT_LANGUAGE)",
    )
    parser.add_argument(
        "--wake-word", help="Wake word to activate voice mode (overrides MARK3_WAKE_WORD)"
    )
    parser.add_argument(
        "--no-wake-word",
        action="store_true",
        help="Disable wake word in voice mode and listen continuously",
    )
    args = parser.parse_args()

    setup_logging(Settings().log_level if args.verbose else "WARNING")
    try:
        orchestrator = build_orchestrator(
            provider=args.provider,
            model=args.model,
            confirm_research_or_summary=not bool(args.command),
        )
    except (ConfigurationError, ProviderError) as exc:
        print(f"[MARK-3] Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.voice or (not args.command and not args.text):
        from voice import SpeechToText, TextToSpeech, VoiceAssistant, WakeWordDetector

        voice_settings = Settings()
        stt_language = args.stt_language or voice_settings.stt_language
        stt = SpeechToText(language=stt_language)
        tts = TextToSpeech(
            voice=args.tts_voice or voice_settings.tts_voice,
            hindi_voice=args.tts_hindi_voice or voice_settings.tts_hindi_voice,
            rate=(
                args.tts_rate
                if args.tts_rate is not None
                else voice_settings.tts_rate
            ),
        )
        detector = None
        if not args.no_wake_word:
            wake_word = args.wake_word or voice_settings.wake_word
            detector = WakeWordDetector(
                wake_word=wake_word,
                language=stt_language,
                speech_to_text=stt,
            )
        VoiceAssistant(
            orchestrator=orchestrator,
            stt=stt,
            tts=tts,
            wake_word_detector=detector,
        ).run()
    elif args.command:
        run_once(orchestrator, args.command, verbose=args.verbose)
    else:
        run_repl(orchestrator, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
