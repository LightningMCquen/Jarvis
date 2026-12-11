"""Tests for two-part Short Summary first, then optional Research workflow."""

from unittest.mock import patch

from brain.conversation import ConversationContext
from brain.intent_classifier import IntentClassifier
from brain.orchestrator import Orchestrator
from providers.base import AIResponse, BaseProvider
from tools import build_default_registry
from utils.browser import open_research_tabs


class CapturingProvider(BaseProvider):
    name = "capturing"

    def __init__(self) -> None:
        self.messages = None

    def chat(self, messages, tools=None, temperature=None, max_tokens=None):
        self.messages = messages
        return AIResponse(content="Detailed or summary response.")


def _make_orchestrator(provider: BaseProvider) -> Orchestrator:
    return Orchestrator(
        provider=provider,
        classifier=IntentClassifier(),
        registry=build_default_registry(),
        conversation=ConversationContext(window=10),
        confirm_research_or_summary=True,
    )


def test_open_research_tabs_opens_google_wiki_and_images_for_person() -> None:
    with patch("utils.browser.webbrowser.open") as mock_open:
        urls = open_research_tabs("Who is Ada Lovelace")

    assert len(urls) == 3
    assert "google.com/search?q=" in urls[0]
    assert "wikipedia.org/wiki/Special:Search" in urls[1]
    assert "tbm=isch" in urls[2]
    assert mock_open.call_count == 3


def test_person_or_detail_query_gives_summary_first_then_asks_for_research() -> None:
    provider = CapturingProvider()
    orch = _make_orchestrator(provider)

    with patch("brain.orchestrator.open_research_tabs") as mock_tabs:
        res = orch.process("Who is Nikola Tesla?")

    mock_tabs.assert_not_called()
    assert "4-5 lines" in provider.messages[0]["content"]
    assert "Detailed or summary response." in res.response
    assert "complete research" in res.response.lower()


def test_answering_yes_opens_browser_and_runs_complete_research() -> None:
    provider = CapturingProvider()
    orch = _make_orchestrator(provider)

    orch.process("Who is Nikola Tesla?")
    with patch("brain.orchestrator.open_research_tabs") as mock_tabs:
        res = orch.process("yes")

    mock_tabs.assert_called_once_with("Who is Nikola Tesla?")
    assert "complete, thorough research answer" in provider.messages[0]["content"]
    assert res.response == "Detailed or summary response."


def test_answering_no_skips_research_and_continues_listening() -> None:
    provider = CapturingProvider()
    orch = _make_orchestrator(provider)

    orch.process("What is quantum computing?")
    with patch("brain.orchestrator.open_research_tabs") as mock_tabs:
        res = orch.process("no")

    mock_tabs.assert_not_called()
    assert "listen" in res.response.lower()


def test_coding_and_calculator_queries_skip_prompt() -> None:
    provider = CapturingProvider()
    orch = _make_orchestrator(provider)

    res = orch.process("Write a Python function to sort a list")
    assert provider.messages is not None
    assert res.response == "Detailed or summary response."
