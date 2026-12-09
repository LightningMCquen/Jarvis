"""Tests for the intent classification algorithm."""

import pytest

from brain.intent_classifier import Intent, IntentClassifier


@pytest.mark.parametrize(
    "text,expected",
    [
        # CODING
        ("Write a Python function to sort a list", Intent.CODING),
        ("Debug this code, it throws an error", Intent.CODING),
        ("How do I fix a syntax error in my script?", Intent.CODING),
        ("Explain this regex pattern", Intent.CODING),
        # TASK
        ("Remind me to call John tomorrow", Intent.TASK),
        ("Schedule a meeting for Friday", Intent.TASK),
        ("Open the settings app", Intent.TASK),
        ("Turn on the lights", Intent.TASK),
        # INFORMATION
        ("What is photosynthesis?", Intent.INFORMATION),
        ("Explain how quantum computing works", Intent.INFORMATION),
        ("Tell me about the history of Rome", Intent.INFORMATION),
        ("Who is Marie Curie?", Intent.INFORMATION),
        # RESEARCH
        ("Research the impact of AI on healthcare and compare pros and cons", Intent.RESEARCH),
        ("Analyze the future of electric vehicles in India", Intent.RESEARCH),
        ("Give me a detailed comparison of Python vs Java", Intent.RESEARCH),
        ("Investigate the advantages and disadvantages of remote work", Intent.RESEARCH),
        # FUNCTION_CALLING
        ("Calculate 45 * 12 + 7", Intent.FUNCTION_CALLING),
        ("What time is it right now?", Intent.FUNCTION_CALLING),
        ("What is the current date?", Intent.FUNCTION_CALLING),
        ("Give me the system info", Intent.FUNCTION_CALLING),
    ],
)
def test_classify_known_requests(classifier: IntentClassifier, text, expected):
    result = classifier.classify(text)
    assert result.intent == expected
    assert result.confidence > 0.0


def test_unmatched_defaults_to_information(classifier: IntentClassifier):
    result = classifier.classify("blorple flibberty gibbet")
    assert result.intent == Intent.INFORMATION
    assert result.confidence == 0.0


def test_empty_input_defaults_to_information(classifier: IntentClassifier):
    result = classifier.classify("")
    assert result.intent == Intent.INFORMATION


def test_scores_cover_all_intents(classifier: IntentClassifier):
    result = classifier.classify("Calculate 10 + 5")
    assert set(result.scores.keys()) == set(Intent)
    assert result.scores[Intent.FUNCTION_CALLING] > 0


def test_confidence_is_between_zero_and_one(classifier: IntentClassifier):
    for text in ["What is Python?", "Remind me later", "Calculate 2+2", "xyz"]:
        result = classifier.classify(text)
        assert 0.0 <= result.confidence <= 1.0


def test_case_insensitive(classifier: IntentClassifier):
    assert classifier.classify("CALCULATE 5 + 5").intent == Intent.FUNCTION_CALLING
    assert classifier.classify("what IS photosynthesis").intent == Intent.INFORMATION


def test_word_boundaries_avoid_false_positives(classifier: IntentClassifier):
    # "classic" contains "class" but must not trigger CODING via substring.
    result = classifier.classify("What is a classic car?")
    assert result.intent == Intent.INFORMATION
