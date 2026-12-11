"""
MARK-3 Central Orchestrator
===========================
The Brain's control center. Every request flows through here:

    user input
      -> intent classification
      -> workflow selection
      -> AI provider call (with tools, if the workflow allows)
      -> tool execution loop (AI -> tool -> result -> AI -> ...)
      -> final response + session context update

All modules communicate through the Orchestrator; none operate independently.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from brain.conversation import ConversationContext
from brain.intent_classifier import Intent, IntentClassifier, IntentResult
from brain.workflows import Workflow, get_workflow
from providers.base import BaseProvider
from tools.registry import ToolRegistry
from utils.browser import open_research_tabs
from utils.errors import ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)

_PERSON_QUESTION_PATTERN = re.compile(
    r"\b(?:who\s+(?:is|was|are|were)|biography|biographical|life story|profile of)\b",
    re.IGNORECASE,
)
_RESEARCH_YES_PATTERN = re.compile(
    r"\b(?:yes|yeah|yep|yup|sure|ok|okay|please|go ahead|do it|research|complete|deep|full|browser)\b",
    re.IGNORECASE,
)
_RESEARCH_NO_PATTERN = re.compile(
    r"^\s*(?:no|nope|nah|skip|not now|no thanks|cancel|continue|nevermind|never mind)\b",
    re.IGNORECASE,
)
_LONG_QUERY_WORD_COUNT = 40
_LONG_ANSWER_WORD_COUNT = 150
_CODE_SPAN_PATTERN = re.compile(r"(```[\s\S]*?```|`[^`\n]*`)")
_ASTERISK_EMPHASIS_PATTERN = re.compile(
    r"(?<!\*)\*\*([^*\n]+)\*\*(?!\*)|(?<!\*)\*([^*\n]+)\*(?!\*)"
)


def _remove_markdown_asterisk_emphasis(text: str) -> str:
    """Remove emphasis markers without changing code or literal multiplication."""
    parts = _CODE_SPAN_PATTERN.split(text)
    for index in range(0, len(parts), 2):
        parts[index] = _ASTERISK_EMPHASIS_PATTERN.sub(
            lambda match: match.group(1) or match.group(2), parts[index]
        )
    return "".join(parts)


@dataclass
class ProcessResult:
    """Everything the Orchestrator did for one user request."""

    response: str
    intent: Intent
    confidence: float
    workflow: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    steps: int = 0


class Orchestrator:
    """Central coordinator of the MARK-3 Brain."""

    def __init__(
        self,
        provider: BaseProvider,
        classifier: IntentClassifier,
        registry: ToolRegistry,
        conversation: ConversationContext,
        max_tool_iterations: int = 5,
        max_tokens: int = 2048,
        ai_classifier_enabled: bool = False,
        summary_provider: BaseProvider | None = None,
        coding_provider: BaseProvider | None = None,
        fallback_provider: BaseProvider | None = None,
        confirm_research_or_summary: bool = False,
    ) -> None:
        self.provider = provider
        self.summary_provider = summary_provider
        self.coding_provider = coding_provider
        self.fallback_provider = fallback_provider
        self.classifier = classifier
        self.registry = registry
        self.conversation = conversation
        self.max_tool_iterations = max_tool_iterations
        self.max_tokens = max_tokens
        self.ai_classifier_enabled = ai_classifier_enabled
        self.confirm_research_or_summary = confirm_research_or_summary
        self._pending_research_query: str | None = None

    # ------------------------------------------------------------------ #
    def process(self, user_input: str) -> ProcessResult:
        """Process one user request end-to-end and return the result."""
        if not user_input or not user_input.strip():
            return ProcessResult(
                response="Please provide a request.",
                intent=Intent.INFORMATION,
                confidence=0.0,
                workflow="None",
            )

        response_mode: str | None = None
        if self._pending_research_query is not None:
            pending = self._pending_research_query
            self._pending_research_query = None
            if _RESEARCH_NO_PATTERN.search(user_input):
                return ProcessResult(
                    response="Okay, continuing to listen.",
                    intent=Intent.INFORMATION,
                    confidence=1.0,
                    workflow="Research Declined",
                )
            if _RESEARCH_YES_PATTERN.search(user_input):
                response_mode = "research"
                user_input = pending

        # 1. Classify intent (fully automatic — no user involvement).
        intent_result = self.classifier.classify(
            user_input,
            provider=self.provider if self.ai_classifier_enabled else None,
        )
        offer_research = (
            response_mode is None
            and self.confirm_research_or_summary
            and intent_result.intent in (Intent.RESEARCH, Intent.INFORMATION)
        )
        if offer_research:
            response_mode = "summary"

        workflow = get_workflow(
            Intent.RESEARCH if response_mode == "research" else intent_result.intent
        )
        system_prompt = workflow.system_prompt
        if response_mode == "research":
            open_research_tabs(user_input)
            system_prompt = (
                f"{workflow.system_prompt} Provide a complete, thorough research answer "
                "covering key background, important facts, details, and context."
            )
        elif response_mode == "summary":
            system_prompt = (
                f"{workflow.system_prompt} Give a clear, concise summary in strictly 4-5 lines."
            )
        response_provider = (
            self.coding_provider
            if intent_result.intent == Intent.CODING and self.coding_provider
            else self.provider
        )
        response_providers = [response_provider]
        if intent_result.intent == Intent.CODING and all(
            self.provider is not candidate for candidate in response_providers
        ):
            response_providers.append(self.provider)
        if self.fallback_provider and all(
            self.fallback_provider is not candidate
            for candidate in response_providers
        ):
            response_providers.append(self.fallback_provider)
        if response_provider is not self.provider:
            logger.info("Coding request routed to %s", response_provider.name)
        logger.info(
            "Request -> intent=%s (%.2f) workflow=%s",
            intent_result.intent.value, intent_result.confidence, workflow.name,
        )

        # 2. Record the turn and build the message list.
        self.conversation.add_user(user_input)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt}
        ] + self.conversation.get_messages()
        tools = self.registry.get_schemas() if workflow.tools_enabled else None

        # 3. AI <-> tool loop.
        tool_log: list[dict[str, Any]] = []
        final_content = ""
        should_summarize = False
        provider_index = 0
        steps = 0
        try:
            for steps in range(1, self.max_tool_iterations + 1):
                while True:
                    response_provider = response_providers[provider_index]
                    try:
                        ai_response = response_provider.chat(
                            messages,
                            tools=tools,
                            temperature=workflow.temperature,
                            max_tokens=self.max_tokens,
                        )
                        break
                    except ProviderError as exc:
                        if provider_index + 1 >= len(response_providers):
                            raise
                        next_provider = response_providers[provider_index + 1]
                        logger.warning(
                            "%s failed; switching to backup %s.",
                            response_provider.name,
                            next_provider.name,
                        )
                        logger.debug("Provider failure detail: %s", exc)
                        provider_index += 1

                if ai_response.tool_calls and workflow.tools_enabled:
                    messages.append(
                        {
                            "role": "assistant",
                            "content": ai_response.content or None,
                            "tool_calls": [
                                {
                                    "id": tc.id,
                                    "type": "function",
                                    "function": {
                                        "name": tc.name,
                                        "arguments": json.dumps(tc.arguments),
                                    },
                                }
                                for tc in ai_response.tool_calls
                            ],
                        }
                    )
                    for tc in ai_response.tool_calls:
                        result = self.registry.execute(tc.name, tc.arguments)
                        tool_log.append(
                            {
                                "tool": tc.name,
                                "arguments": tc.arguments,
                                "success": result.get("success", False),
                                "result": result.get("result"),
                                "error": result.get("error"),
                            }
                        )
                        messages.append(
                            {
                                "role": "tool",
                                "tool_call_id": tc.id,
                                "content": json.dumps(result),
                            }
                        )
                    continue

                final_content = ai_response.content
                should_summarize = (
                    response_mode is None
                    and bool(final_content.strip())
                    and response_provider is not self.summary_provider
                )
                break
            else:
                final_content = (
                    "I reached the maximum number of tool steps without a "
                    "final answer. Please try rephrasing your request."
                )
        except ProviderError as exc:
            logger.error("Provider failure: %s", exc)
            final_content = f"AI provider error: {exc}"
        except Exception as exc:  # defensive: never crash the Brain on one request
            logger.exception("Unexpected orchestration error")
            final_content = f"Internal error while processing your request: {exc}"

        if (
            self.summary_provider
            and should_summarize
            and self._should_summarize_with_gemini(
                user_input, intent_result.intent, final_content
            )
        ):
            try:
                summary = self.summary_provider.chat(
                    [
                        {
                            "role": "system",
                            "content": (
                                "Write a complete, well-structured summary of the "
                                "supplied answer. Preserve all important points, "
                                "supporting details, names, dates, conclusions, and "
                                "caveats. Use as much detail as the source requires; "
                                "do not impose a fixed sentence or word limit. Do not "
                                "add information, and return only the summary."
                            ),
                        },
                        {"role": "user", "content": final_content},
                    ],
                    temperature=0.2,
                    max_tokens=self.max_tokens,
                )
                if summary.content.strip():
                    final_content = summary.content.strip()
                else:
                    logger.warning(
                        "Gemini returned an empty summary; keeping the original answer."
                    )
            except ProviderError as exc:
                logger.warning(
                    "Gemini summary unavailable; keeping the original answer."
                )
                logger.debug("Gemini summary failure detail: %s", exc)

        final_content = _remove_markdown_asterisk_emphasis(final_content)

        # 4. Save the assistant turn and return.
        self.conversation.add_assistant(final_content)
        if offer_research:
            self._pending_research_query = user_input.strip()
            final_content = (
                f"{final_content}\n\n"
                "Would you like me to do complete research on this "
                "(opening browser tabs & images if needed)?"
            )
        return ProcessResult(
            response=final_content,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            workflow=workflow.name,
            tool_calls=tool_log,
            steps=steps,
        )

    @staticmethod
    def _should_summarize_with_gemini(
        user_input: str, intent: Intent, answer: str
    ) -> bool:
        """Select research, person-focused, or long requests and answers."""
        if intent == Intent.CODING:
            return False
        return (
            intent == Intent.RESEARCH
            or bool(_PERSON_QUESTION_PATTERN.search(user_input))
            or len(user_input.split()) >= _LONG_QUERY_WORD_COUNT
            or len(answer.split()) >= _LONG_ANSWER_WORD_COUNT
        )

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Clear session conversation context."""
        self._pending_research_query = None
        self.conversation.clear()
