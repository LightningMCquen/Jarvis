"""
MARK-3 Intent Classification Algorithm
======================================
Fully internal, automatic intent detection — the user never has to declare
what kind of request they are making.

Algorithm (weighted pattern scoring):
  1. Normalize the input (lowercase).
  2. For each of the five intents, scan its pattern table of weighted
     keywords/phrases. Every match adds its weight to that intent's score.
     Single words match on word boundaries; phrases match as substrings.
  3. The intent with the highest score wins. Ties are broken by number of
     matched patterns, then by a specificity priority
     (FUNCTION_CALLING > CODING > RESEARCH > TASK > INFORMATION).
  4. Confidence = winning score / total score across all intents.
  5. If nothing matches (or confidence is below threshold) the request
     defaults to INFORMATION — or, optionally, an AI-assisted fallback
     classifier is consulted (MARK3_AI_CLASSIFIER=true).

Intents:
  TASK             - commands that require an action
  CODING           - programming / debugging / software development
  INFORMATION      - general questions needing an answer
  RESEARCH         - complex topics needing deeper analysis
  FUNCTION_CALLING - requests that need external tools / functions
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Optional

from utils.logger import get_logger

logger = get_logger(__name__)


class Intent(Enum):
    TASK = "TASK"
    CODING = "CODING"
    INFORMATION = "INFORMATION"
    RESEARCH = "RESEARCH"
    FUNCTION_CALLING = "FUNCTION_CALLING"


# Weighted pattern tables: (pattern, weight). Higher weight = stronger signal.
INTENT_PATTERNS: dict[Intent, list[tuple[str, float]]] = {
    Intent.CODING: [
        ("debug", 3.0), ("debugging", 3.0), ("javascript", 3.0),
        ("typescript", 3.0), ("c++", 3.0), ("c#", 3.0),
        ("code", 2.0), ("coding", 2.5), ("program", 2.0), ("programming", 2.5),
        ("function", 1.5), ("script", 2.0), ("algorithm", 2.0), ("syntax", 3.0),
        ("compile", 2.0), ("error", 1.5), ("bug", 2.0), ("exception", 2.0),
        ("api", 1.5), ("database", 1.5), ("sql", 2.5), ("html", 2.0), ("css", 2.0),
        ("framework", 1.5), ("library", 1.0), ("regex", 3.5), ("git", 1.5),
        ("pattern", 2.0), ("python", 2.0), ("java", 1.5),
        ("deploy", 1.5), ("class", 1.0), ("variable", 1.5), ("loop", 1.5),
        ("refactor", 2.5), ("unit test", 2.0), ("how to code", 3.0),
        ("write a program", 3.0), ("write code", 3.0), ("fix my code", 3.0),
    ],
    Intent.TASK: [
        ("remind", 3.0), ("reminder", 3.0), ("schedule", 3.0), ("alarm", 3.0),
        ("timer", 3.0), ("todo", 3.0), ("to-do", 3.0), ("book", 2.5),
        ("open", 2.0), ("run", 1.5), ("launch", 2.5), ("start", 1.0),
        ("send", 2.0), ("create a", 1.5), ("create an", 1.5), ("add to", 2.0),
        ("delete", 2.0), ("remove", 1.5), ("turn on", 3.0), ("turn off", 3.0),
        ("play", 2.0), ("download", 2.0), ("install", 2.0), ("set a", 2.0),
        ("set an", 2.0), ("note", 1.5), ("save", 1.5), ("make a", 1.5),
        ("i want you to", 2.5), ("please", 0.5),
    ],
    Intent.INFORMATION: [
        ("what is", 3.0), ("what are", 3.0), ("who is", 3.0), ("who are", 3.0),
        ("how does", 2.0), ("how do", 2.0), ("how can", 1.5), ("explain", 3.0),
        ("define", 3.0), ("tell me about", 3.0), ("meaning of", 3.0),
        ("difference between", 2.5), ("what about", 2.0),
        ("why is", 2.0), ("why do", 2.0),
        ("when did", 2.0), ("when is", 2.0), ("where is", 2.0), ("where are", 2.0),
        ("what's", 2.5), ("who's", 2.5), ("describe", 2.0), ("which", 1.0),
        ("list", 1.0), ("?", 0.3),
    ],
    Intent.RESEARCH: [
        ("research", 3.0), ("analyze", 3.0), ("analyse", 3.0), ("analysis", 2.5),
        ("compare", 2.0), ("comparison", 2.5), ("pros and cons", 3.0),
        ("advantages and disadvantages", 3.0), ("deep dive", 3.0),
        ("in-depth", 3.0), ("comprehensive", 2.0), ("report", 2.0),
        ("study", 2.0), ("investigate", 3.0), ("evaluate", 2.0),
        ("evaluation", 2.0), ("overview", 2.0), ("detailed", 2.0),
        ("vs", 1.5),
        ("strategy", 1.0), ("trends", 1.5), ("future of", 2.0), ("impact of", 2.0),
        ("best way to", 1.5), ("market", 1.5),
    ],
    Intent.FUNCTION_CALLING: [
        ("calculate", 3.0), ("compute", 3.0), ("current time", 3.5),
        ("what time", 3.5), ("what's the time", 3.5), ("today's date", 3.5),
        ("todays date", 3.5), ("current date", 3.5), ("system info", 3.0),
        ("system information", 3.0), ("cpu", 2.0), ("memory usage", 3.0),
        ("how much is", 2.5), ("square root", 2.5), ("what is the time", 3.0),
        ("date and time", 3.0), ("time now", 2.5), ("convert", 1.5),
        ("weather", 2.0), ("temperature", 1.0),
    ],
}

# Specificity priority used only to break exact score ties.
_PRIORITY = {
    Intent.FUNCTION_CALLING: 5,
    Intent.CODING: 4,
    Intent.RESEARCH: 3,
    Intent.TASK: 2,
    Intent.INFORMATION: 1,
}


@dataclass
class IntentResult:
    """Result of classifying one user request."""

    intent: Intent
    confidence: float
    scores: dict[Intent, float] = field(default_factory=dict)
    matched_patterns: dict[Intent, list[str]] = field(default_factory=dict)
    reason: str = ""


class IntentClassifier:
    """Weighted pattern-scoring intent classifier (with optional AI fallback)."""

    def __init__(
        self,
        confidence_threshold: float = 0.35,
        min_score: float = 1.0,
    ) -> None:
        self.confidence_threshold = confidence_threshold
        self.min_score = min_score
        self._compiled = self._compile_patterns()

    # ------------------------------------------------------------------ #
    @staticmethod
    def _compile_patterns() -> dict[Intent, list[tuple[re.Pattern, float, str]]]:
        compiled: dict[Intent, list[tuple[re.Pattern, float, str]]] = {}
        for intent, patterns in INTENT_PATTERNS.items():
            entries = []
            for pattern, weight in patterns:
                if " " in pattern or any(c in pattern for c in "?!+*#"):
                    regex = re.compile(re.escape(pattern))
                else:
                    regex = re.compile(r"\b" + re.escape(pattern) + r"\b")
                entries.append((regex, weight, pattern))
            compiled[intent] = entries
        return compiled

    def _score(self, text: str) -> tuple[dict[Intent, float], dict[Intent, list[str]]]:
        scores = {intent: 0.0 for intent in Intent}
        matches: dict[Intent, list[str]] = {intent: [] for intent in Intent}
        for intent, patterns in self._compiled.items():
            for regex, weight, pattern in patterns:
                if regex.search(text):
                    scores[intent] += weight
                    matches[intent].append(pattern)
        return scores, matches

    # ------------------------------------------------------------------ #
    def classify(
        self,
        text: str,
        provider: Optional[Any] = None,
    ) -> IntentResult:
        """
        Classify a user request.

        Args:
            text: Raw user input.
            provider: Optional AI provider used for the low-confidence
                AI-assisted fallback.
        """
        normalized = (text or "").lower().strip()
        scores, matches = self._score(normalized)
        total = sum(scores.values())
        best_score = max(scores.values()) if scores else 0.0

        if total == 0 or best_score < self.min_score:
            result = IntentResult(
                intent=Intent.INFORMATION,
                confidence=0.0,
                scores=scores,
                matched_patterns=matches,
                reason="no pattern matched; defaulted to INFORMATION",
            )
            if provider is not None:
                return self._classify_with_ai(text, provider, result)
            return result

        ranked = sorted(
            scores.items(),
            key=lambda kv: (kv[1], len(matches[kv[0]]), _PRIORITY[kv[0]]),
            reverse=True,
        )
        top_intent, top_score = ranked[0]
        confidence = top_score / total

        result = IntentResult(
            intent=top_intent,
            confidence=confidence,
            scores=scores,
            matched_patterns=matches,
            reason=(
                f"score={top_score:.1f}, matched={matches[top_intent]}"
            ),
        )
        logger.debug(
            "Intent classified: %s (confidence=%.2f) for %r",
            top_intent.value, confidence, text[:60],
        )

        if confidence < self.confidence_threshold and provider is not None:
            return self._classify_with_ai(text, provider, result)
        return result

    # ------------------------------------------------------------------ #
    def _classify_with_ai(self, text: str, provider: Any, fallback: IntentResult) -> IntentResult:
        """Ask the AI to classify when the pattern algorithm is unsure."""
        prompt = (
            "Classify the user request into exactly one category: "
            "TASK, CODING, INFORMATION, RESEARCH, FUNCTION_CALLING. "
            "Reply with only the category name.\n\n"
            f"Request: {text}"
        )
        try:
            response = provider.chat(
                [{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=20,
            )
            answer = (response.content or "").strip().upper()
            for intent in Intent:
                if intent.name in answer:
                    logger.info("AI fallback classified %r as %s", text[:60], intent.value)
                    return IntentResult(
                        intent=intent,
                        confidence=fallback.confidence,
                        scores=fallback.scores,
                        matched_patterns=fallback.matched_patterns,
                        reason="AI-assisted fallback classification",
                    )
        except Exception as exc:  # never let classification crash the Brain
            logger.warning("AI fallback classification failed: %s", exc)
        return fallback
