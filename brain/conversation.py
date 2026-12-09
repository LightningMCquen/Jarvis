"""
MARK-3 Conversation Context
===========================
Session-scoped conversational memory: keeps the recent user/assistant turns
so follow-up questions ("and what about X?") can be understood.

Phase 1 only — long-term memory (vector store, user profiles) arrives in a
later phase.
"""

from __future__ import annotations

from typing import Any


class ConversationContext:
    """Sliding-window store of conversation turns for the active session."""

    def __init__(self, window: int = 10) -> None:
        self.window = max(1, window)
        self._messages: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ #
    def add_user(self, text: str) -> None:
        self._messages.append({"role": "user", "content": text})
        self._trim()

    def add_assistant(self, text: str) -> None:
        self._messages.append({"role": "assistant", "content": text})
        self._trim()

    def get_messages(self) -> list[dict[str, Any]]:
        """Return the most recent `window` messages (oldest first)."""
        return list(self._messages[-self.window :])

    def clear(self) -> None:
        self._messages.clear()

    @property
    def turn_count(self) -> int:
        """Number of user turns so far in this session."""
        return sum(1 for m in self._messages if m["role"] == "user")

    @property
    def is_empty(self) -> bool:
        return not self._messages

    # ------------------------------------------------------------------ #
    def _trim(self) -> None:
        if len(self._messages) > self.window:
            self._messages = self._messages[-self.window :]
