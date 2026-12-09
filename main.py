#!/usr/bin/env python3
"""
MARK-3 — Phase 1: Brain Foundation
==================================
Command-line interface for the MARK-3 Brain.

Usage:
    # Single command
    python main.py "Calculate 45 * 12 + 7"

    # Interactive REPL
    python main.py

    # Offline demo mode (no API key needed)
    python main.py "What time is it?" --provider mock

    # Verbose output (intent scores, tool details)
    python main.py "Explain recursion" --verbose
"""

from __future__ import annotations

import argparse
import sys

from brain.conversation import ConversationContext
from brain.intent_classifier import IntentClassifier
from brain.orchestrator import Orchestrator
from config.settings import Settings
from providers import create_provider
from tools import build_default_registry
from utils.errors import ConfigurationError
from utils.logger import get_logger, setup_logging

logger = get_logger(__name__)

_BANNER = """
╔══════════════════════════════════════════════════════════╗
║   MARK-3 · Phase 1 Brain Foundation                      ║
║   Type a request, or /help for commands, /exit to quit   ║
╚══════════════════════════════════════════════════════════╝
"""


def build_orchestrator(provider: str | None = None, model: str | None = None) -> Orchestrator:
    """Wire together all Brain components from configuration."""
    settings = Settings()
    if provider:
        settings.provider = provider.lower()
    if model:
        if settings.provider == "groq":
            settings.groq_model = model
        else:
            settings.openai_model = model
    settings.validate()

    ai_provider = create_provider(settings)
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
    )


def run_once(orchestrator: Orchestrator, text: str, verbose: bool = False) -> None:
    """Process a single command and print the full trace."""
    result = orchestrator.process(text)

    print(f"\n[MARK-3] Intent   : {result.intent.value}  (confidence {result.confidence:.2f})")
    print(f"[MARK-3] Workflow : {result.workflow}")
    for call in result.tool_calls:
        status = "OK" if call["success"] else f"FAILED: {call['error']}"
        print(f"[MARK-3] Tool     : {call['tool']}({call['arguments']}) -> {status}")
        if verbose and call["success"]:
            print(f"           result: {call['result']}")
    print(f"[MARK-3] Response : {result.response}\n")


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
        run_once(orchestrator, text, verbose=verbose)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="MARK-3 Phase 1 — Brain Foundation CLI"
    )
    parser.add_argument(
        "command", nargs="?", help="Single command to process (omit for REPL)"
    )
    parser.add_argument(
        "--provider",
        choices=["openai", "groq", "mock"],
        help="AI provider (overrides MARK3_PROVIDER)",
    )
    parser.add_argument("--model", help="Model name (overrides MARK3_MODEL)")
    parser.add_argument(
        "--verbose", action="store_true", help="Show detailed tool results"
    )
    args = parser.parse_args()

    setup_logging(Settings().log_level)
    try:
        orchestrator = build_orchestrator(provider=args.provider, model=args.model)
    except ConfigurationError as exc:
        print(f"[MARK-3] Configuration error: {exc}", file=sys.stderr)
        return 1

    if args.command:
        run_once(orchestrator, args.command, verbose=args.verbose)
    else:
        run_repl(orchestrator, verbose=args.verbose)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
