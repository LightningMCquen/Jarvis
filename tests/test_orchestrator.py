"""Tests for the central orchestrator (end-to-end, using the mock provider)."""

from brain.intent_classifier import Intent
from brain.orchestrator import Orchestrator


def test_process_coding_request(orchestrator: Orchestrator):
    result = orchestrator.process("Write a Python function to sort a list")
    assert result.intent == Intent.CODING
    assert result.workflow == "Coding Assistant"
    assert result.response  # non-empty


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
