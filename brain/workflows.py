"""
MARK-3 Request Processing Workflows
===================================
One workflow per intent. Each workflow defines:
  * a specialized system prompt (role + behaviour),
  * whether tool/function calling is enabled,
  * a temperature tuned to the task,
  * `search_enabled` — a Phase 2 hook for internet search APIs
    (Information & Research workflows).

Workflows are pure configuration + prompts in Phase 1; the Orchestrator
executes them. New workflows can be added without touching the core.
"""

from __future__ import annotations

from dataclasses import dataclass

from brain.intent_classifier import Intent


@dataclass
class Workflow:
    intent: Intent
    name: str
    description: str
    system_prompt: str
    tools_enabled: bool
    temperature: float
    search_enabled: bool = False  # Phase 2: internet search API integration


WORKFLOWS: dict[Intent, Workflow] = {
    Intent.TASK: Workflow(
        intent=Intent.TASK,
        name="Task Execution",
        description="Executes user commands and actions.",
        system_prompt=(
            "You are MARK-3's task execution engine. The user wants you to "
            "perform an action. Use the available tools when they fit the "
            "request. Confirm what you did, clearly and concisely. If a "
            "required capability is not available yet, say so honestly and "
            "suggest the closest alternative."
        ),
        tools_enabled=True,
        temperature=0.4,
    ),
    Intent.CODING: Workflow(
        intent=Intent.CODING,
        name="Coding Assistant",
        description="Programming, debugging and software development help.",
        system_prompt=(
            "You are MARK-3's coding assistant. Provide correct, well-"
            "structured code with brief explanations. Prefer clean, "
            "maintainable solutions. When debugging, identify the root cause "
            "before proposing a fix. Use code blocks with the language "
            "specified."
        ),
        tools_enabled=True,
        temperature=0.3,
    ),
    Intent.INFORMATION: Workflow(
        intent=Intent.INFORMATION,
        name="Information Retrieval",
        description="Answers general knowledge questions.",
        system_prompt=(
            "You are MARK-3's knowledge assistant. Answer questions clearly "
            "and accurately. Keep answers focused; add brief context when it "
            "helps understanding. If you are unsure about a fact, say so "
            "rather than guessing."
        ),
        tools_enabled=True,
        temperature=0.5,
        search_enabled=False,  # Phase 2: integrate a search API here
    ),
    Intent.RESEARCH: Workflow(
        intent=Intent.RESEARCH,
        name="Research & Analysis",
        description="Deep analysis of complex topics.",
        system_prompt=(
            "You are MARK-3's research analyst. Provide structured, in-depth "
            "analysis: define the scope, present key findings, compare "
            "options with pros and cons, and end with a clear conclusion or "
            "recommendation. Be thorough but readable."
        ),
        tools_enabled=True,
        temperature=0.6,
        search_enabled=False,  # Phase 2: integrate a search API here
    ),
    Intent.FUNCTION_CALLING: Workflow(
        intent=Intent.FUNCTION_CALLING,
        name="Function Calling",
        description="Answers requests by calling approved tools.",
        system_prompt=(
            "You are MARK-3's function execution engine. Answer the request "
            "by calling the appropriate tool(s). After receiving tool "
            "results, present the answer to the user in a natural, concise "
            "way. Never invent tool results — only report what the tools "
            "returned."
        ),
        tools_enabled=True,
        temperature=0.2,
    ),
}


def get_workflow(intent: Intent) -> Workflow:
    """Return the workflow configured for an intent (defaults to Information)."""
    return WORKFLOWS.get(intent, WORKFLOWS[Intent.INFORMATION])
