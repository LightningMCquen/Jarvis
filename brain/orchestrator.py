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
from dataclasses import dataclass, field
from typing import Any

from brain.conversation import ConversationContext
from brain.intent_classifier import Intent, IntentClassifier, IntentResult
from brain.workflows import Workflow, get_workflow
from providers.base import BaseProvider
from tools.registry import ToolRegistry
from utils.errors import ProviderError
from utils.logger import get_logger

logger = get_logger(__name__)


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
    ) -> None:
        self.provider = provider
        self.classifier = classifier
        self.registry = registry
        self.conversation = conversation
        self.max_tool_iterations = max_tool_iterations
        self.max_tokens = max_tokens
        self.ai_classifier_enabled = ai_classifier_enabled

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

        # 1. Classify intent (fully automatic — no user involvement).
        intent_result = self.classifier.classify(
            user_input,
            provider=self.provider if self.ai_classifier_enabled else None,
        )
        workflow = get_workflow(intent_result.intent)
        logger.info(
            "Request -> intent=%s (%.2f) workflow=%s",
            intent_result.intent.value, intent_result.confidence, workflow.name,
        )

        # 2. Record the turn and build the message list.
        self.conversation.add_user(user_input)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": workflow.system_prompt}
        ] + self.conversation.get_messages()
        tools = self.registry.get_schemas() if workflow.tools_enabled else None

        # 3. AI <-> tool loop.
        tool_log: list[dict[str, Any]] = []
        final_content = ""
        steps = 0
        try:
            for steps in range(1, self.max_tool_iterations + 1):
                ai_response = self.provider.chat(
                    messages,
                    tools=tools,
                    temperature=workflow.temperature,
                    max_tokens=self.max_tokens,
                )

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

        # 4. Save the assistant turn and return.
        self.conversation.add_assistant(final_content)
        return ProcessResult(
            response=final_content,
            intent=intent_result.intent,
            confidence=intent_result.confidence,
            workflow=workflow.name,
            tool_calls=tool_log,
            steps=steps,
        )

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        """Clear session conversation context."""
        self.conversation.clear()
