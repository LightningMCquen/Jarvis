"""
MARK-3 Brain Package
====================
The central intelligence of MARK-3: intent classification, workflow
selection, conversation context and orchestration.
"""

from brain.conversation import ConversationContext
from brain.intent_classifier import Intent, IntentClassifier, IntentResult
from brain.orchestrator import Orchestrator, ProcessResult
from brain.workflows import Workflow, get_workflow

__all__ = [
    "Intent",
    "IntentClassifier",
    "IntentResult",
    "ConversationContext",
    "Workflow",
    "get_workflow",
    "Orchestrator",
    "ProcessResult",
]
