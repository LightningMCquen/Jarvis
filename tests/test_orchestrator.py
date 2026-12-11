"""Tests for the central orchestrator (end-to-end, using the mock provider)."""

from brain.intent_classifier import Intent
from brain.orchestrator import Orchestrator
from providers.base import AIResponse, BaseProvider
from providers.mock_provider import MockProvider


class SummaryProvider(BaseProvider):
    name = "summary"

    def __init__(self):
        self.messages = None
        self.max_tokens = None

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        self.messages = messages
        self.max_tokens = max_tokens
        return AIResponse(content="A concise summary.")


class LongAnswerProvider(BaseProvider):
    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        return AIResponse(content="Detailed answer. " * 160)


class TrackingProvider(BaseProvider):
    def __init__(self, name):
        self.name = name
        self.calls = 0

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        self.calls += 1
        return AIResponse(content=f"Answered by {self.name}.")


class FormattedAnswerProvider(BaseProvider):
    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        return AIResponse(
            content="It is **06:00 UTC**. Multiplication: 2 * 3. Code: `**kwargs**`."
        )


def test_process_coding_request(orchestrator: Orchestrator):
    result = orchestrator.process("Write a Python function to sort a list")
    assert result.intent == Intent.CODING
    assert result.workflow == "Coding Assistant"
    assert result.response  # non-empty


def test_coding_requests_use_arena_provider(orchestrator: Orchestrator):
    primary = TrackingProvider("primary")
    arena = TrackingProvider("arena")
    orchestrator.provider = primary
    orchestrator.coding_provider = arena

    result = orchestrator.process("Write a Python function to sort a list")

    assert result.intent == Intent.CODING
    assert result.response == "Answered by arena."
    assert arena.calls == 1
    assert primary.calls == 0


def test_coding_response_is_not_summarized_by_gemini(orchestrator: Orchestrator):
    summary_provider = SummaryProvider()
    orchestrator.coding_provider = LongAnswerProvider()
    orchestrator.summary_provider = summary_provider

    result = orchestrator.process("Write a Python function to sort a list")

    assert len(result.response.split()) >= 150
    assert summary_provider.messages is None


def test_process_function_calling_calculation(orchestrator: Orchestrator):
    result = orchestrator.process("Calculate 45 * 12 + 7")
    assert result.intent == Intent.FUNCTION_CALLING
    assert len(result.tool_calls) == 1
    call = result.tool_calls[0]
    assert call["tool"] == "calculate"
    assert call["success"] is True
    assert call["result"]["result"] == 547
    assert "547" in result.response


def test_process_datetime_tool(orchestrator: Orchestrator):
    result = orchestrator.process("What time is it right now?")
    assert result.intent == Intent.FUNCTION_CALLING
    assert result.tool_calls[0]["tool"] == "get_current_datetime"
    assert result.tool_calls[0]["success"] is True


def test_process_system_info_tool(orchestrator: Orchestrator):
    result = orchestrator.process("Give me the system info")
    assert result.tool_calls[0]["tool"] == "get_system_info"
    assert result.tool_calls[0]["success"] is True


def test_process_information_request(orchestrator: Orchestrator):
    result = orchestrator.process("What is photosynthesis?")
    assert result.intent == Intent.INFORMATION
    assert result.workflow == "Information Retrieval"
    assert result.tool_calls == []


def test_response_removes_asterisk_emphasis_but_preserves_code_and_math(
    orchestrator: Orchestrator,
):
    orchestrator.provider = FormattedAnswerProvider()

    result = orchestrator.process("What time is it?")

    assert result.response == (
        "It is 06:00 UTC. Multiplication: 2 * 3. Code: `**kwargs**`."
    )


def test_short_general_information_uses_only_the_primary_provider(orchestrator: Orchestrator):
    summary_provider = SummaryProvider()
    orchestrator.provider = MockProvider()
    orchestrator.summary_provider = summary_provider

    result = orchestrator.process("What is photosynthesis?")

    assert "[Mock AI]" in result.response
    assert summary_provider.messages is None


def test_gemini_summarizes_research_answers(orchestrator: Orchestrator):
    summary_provider = SummaryProvider()
    orchestrator.summary_provider = summary_provider

    result = orchestrator.process("Research the impact of AI on healthcare")

    assert result.response == "A concise summary."
    assert summary_provider.messages[1]["content"]


def test_gemini_summarizes_person_questions(orchestrator: Orchestrator):
    summary_provider = SummaryProvider()
    orchestrator.summary_provider = summary_provider

    result = orchestrator.process("Who is Ada Lovelace?")

    assert result.response == "A concise summary."
    assert summary_provider.messages[1]["content"]


def test_gemini_summarizes_long_answers_without_a_short_word_cap(
    orchestrator: Orchestrator,
):
    summary_provider = SummaryProvider()
    orchestrator.provider = LongAnswerProvider()
    orchestrator.summary_provider = summary_provider

    result = orchestrator.process("Explain this topic")

    assert result.response == "A concise summary."
    assert len(summary_provider.messages[1]["content"].split()) >= 150
    assert "do not impose a fixed sentence or word limit" in summary_provider.messages[0]["content"]
    assert summary_provider.max_tokens == orchestrator.max_tokens


def test_gemini_summarizes_long_queries(orchestrator: Orchestrator):
    summary_provider = SummaryProvider()
    orchestrator.summary_provider = summary_provider
    query = " ".join(["explain"] * 40)

    result = orchestrator.process(query)

    assert result.response == "A concise summary."
    assert summary_provider.messages[1]["content"]


def test_process_research_request(orchestrator: Orchestrator):
    result = orchestrator.process("Research the impact of AI on healthcare")
    assert result.intent == Intent.RESEARCH
    assert result.workflow == "Research & Analysis"


def test_process_task_request(orchestrator: Orchestrator):
    result = orchestrator.process("Remind me to call John tomorrow")
    assert result.intent == Intent.TASK
    assert result.workflow == "Task Execution"


def test_empty_input(orchestrator: Orchestrator):
    result = orchestrator.process("   ")
    assert result.response
    assert result.tool_calls == []


def test_conversation_context_accumulates(orchestrator: Orchestrator):
    orchestrator.process("What is photosynthesis?")
    orchestrator.process("And what about respiration?")
    assert orchestrator.conversation.turn_count == 2
    messages = orchestrator.conversation.get_messages()
    assert messages[0]["role"] == "user"
    assert messages[-1]["role"] == "assistant"


def test_reset_clears_context(orchestrator: Orchestrator):
    orchestrator.process("What is photosynthesis?")
    orchestrator.reset()
    assert orchestrator.conversation.is_empty
    assert orchestrator.conversation.turn_count == 0


def test_conversation_window_trims(orchestrator: Orchestrator):
    for i in range(15):
        orchestrator.process(f"What is topic number {i}?")
    assert len(orchestrator.conversation.get_messages()) <= 10
