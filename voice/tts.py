"""
MARK-3 Text-to-Speech (TTS)
===========================
Converts Brain responses to speech through a replaceable synthesis provider.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from collections.abc import Callable
from threading import Event, Thread
from typing import Protocol

from utils.logger import get_logger

logger = get_logger(__name__)
_DEVANAGARI = re.compile(r"[\u0900-\u097f]")
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?।])\s+|\n+")


class SpeechSynthesisProvider(Protocol):
    """Interface implemented by speech synthesis engines."""

    def is_available(self) -> bool: ...

    def speak(
        self,
        text: str,
        voice: str | None,
        hindi_voice: str | None,
        rate: int | None,
        interrupt_event: Event | None,
    ) -> None: ...


class MacOSSayProvider:
    """macOS `say` adapter with language-aware voice selection."""

    def __init__(
        self,
        say_path: str | None = None,
        hindi_voice: str | None = None,
    ) -> None:
        self._say_path = say_path if say_path is not None else shutil.which("say")
        self._hindi_voice = hindi_voice
        self._hindi_voice_checked = hindi_voice is not None
        self._warned_missing_hindi_voice = False

    def is_available(self) -> bool:
        return self._say_path is not None

    def speak(
        self,
        text: str,
        voice: str | None,
        hindi_voice: str | None,
        rate: int | None,
        interrupt_event: Event | None,
    ) -> None:
        cleaned = (text or "").strip()
        if not cleaned:
            return
        if not self._say_path:
            logger.warning("macOS 'say' command not found; skipping speech output.")
            return

        selected_hindi_voice = hindi_voice or self._hindi_voice
        for chunk in _split_text(cleaned):
            if interrupt_event and interrupt_event.is_set():
                return

            selected_voice = voice
            if _DEVANAGARI.search(chunk):
                if not self._hindi_voice_checked:
                    self._hindi_voice = self._find_hindi_voice()
                    self._hindi_voice_checked = True
                selected_hindi_voice = hindi_voice or self._hindi_voice
                selected_voice = selected_hindi_voice or voice
                if selected_hindi_voice is None and not self._warned_missing_hindi_voice:
                    logger.warning(
                        "No Hindi system voice found; configure MARK3_TTS_HINDI_VOICE "
                        "to select an installed Hindi voice."
                    )
                    self._warned_missing_hindi_voice = True

            command = [self._say_path]
            if selected_voice:
                command.extend(["-v", selected_voice])
            if rate is not None:
                command.extend(["-r", str(rate)])
            command.append(chunk)

            process = subprocess.Popen(command)
            if interrupt_event is None:
                process.wait()
                continue
            if _wait_for_process(process, interrupt_event):
                return

    def _find_hindi_voice(self) -> str | None:
        if not self._say_path:
            return None
        try:
            result = subprocess.run(
                [self._say_path, "-v", "?"],
                capture_output=True,
                check=False,
                text=True,
                timeout=2,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            logger.debug("Unable to list macOS speech voices: %s", exc)
            return None

        for line in result.stdout.splitlines():
            match = re.match(r"\s*(\S+)\s+hi[_-]IN(?:\s|$)", line, re.IGNORECASE)
            if match:
                return match.group(1)
        return None


class SpeechTask:
    """Handle a background speech task and surface provider errors on wait."""

    def __init__(self, target: Callable[[], None], stop_event: Event) -> None:
        self._stop_event = stop_event
        self._error: Exception | None = None

        def run() -> None:
            try:
                target()
            except Exception as exc:
                self._error = exc

        self._thread = Thread(target=run, daemon=True)
        self._thread.start()

    @property
    def done(self) -> bool:
        return not self._thread.is_alive()

    def stop(self) -> None:
        self._stop_event.set()

    def wait(self, timeout: float | None = None) -> bool:
        """Wait for completion; raise any provider error after the task finishes."""
        self._thread.join(timeout)
        if self._thread.is_alive():
            return False
        if self._error:
            raise self._error
        return True


class TextToSpeech:
    """Synthesize speech using a configurable, replaceable voice provider."""

    def __init__(
        self,
        voice: str | None = None,
        rate: int | None = None,
        hindi_voice: str | None = None,
        provider: SpeechSynthesisProvider | None = None,
    ) -> None:
        if rate is not None and rate <= 0:
            raise ValueError("Speech rate must be a positive number.")
        self.voice = voice
        self.rate = rate
        self.hindi_voice = hindi_voice
        self.provider = (
            provider
            if provider is not None
            else MacOSSayProvider(hindi_voice=hindi_voice)
        )

    def is_available(self) -> bool:
        """Return whether the configured speech engine is available."""
        return self.provider.is_available()

    def speak(self, text: str, interrupt_event: Event | None = None) -> None:
        """Speak text synchronously, preserving the existing voice-loop behavior."""
        self.provider.speak(
            text,
            self.voice,
            self.hindi_voice,
            self.rate,
            interrupt_event,
        )

    def speak_async(
        self, text: str, interrupt_event: Event | None = None
    ) -> SpeechTask:
        """Start speech in the background; use the returned task to wait or stop."""
        stop_event = interrupt_event or Event()
        task = SpeechTask(
            lambda: self.provider.speak(
                text,
                self.voice,
                self.hindi_voice,
                self.rate,
                stop_event,
            ),
            stop_event,
        )
        return task


def _wait_for_process(process: subprocess.Popen, interrupt_event: Event) -> bool:
    while process.poll() is None:
        if interrupt_event.wait(0.05):
            try:
                process.terminate()
            except ProcessLookupError:
                return True
            try:
                process.wait(timeout=1)
            except subprocess.TimeoutExpired:
                try:
                    process.kill()
                except ProcessLookupError:
                    return True
                process.wait()
            return True
    return False


def _split_text(text: str, max_chunk_length: int = 700) -> list[str]:
    chunks: list[str] = []
    current = ""
    current_is_hindi: bool | None = None
    for sentence in _SENTENCE_BOUNDARY.split(text):
        sentence = sentence.strip()
        sentence_is_hindi = bool(_DEVANAGARI.search(sentence))
        if current and current_is_hindi != sentence_is_hindi:
            chunks.append(current)
            current = ""
        while len(sentence) > max_chunk_length:
            split_at = sentence.rfind(" ", 0, max_chunk_length)
            if split_at <= 0:
                split_at = max_chunk_length
            piece, sentence = sentence[:split_at].strip(), sentence[split_at:].strip()
            if current:
                chunks.append(current)
                current = ""
            if piece:
                chunks.append(piece)
        if not sentence:
            continue
        current_is_hindi = sentence_is_hindi
        if current and len(current) + len(sentence) + 1 > max_chunk_length:
            chunks.append(current)
            current = sentence
            current_is_hindi = sentence_is_hindi
        else:
            current = f"{current} {sentence}".strip()
    if current:
        chunks.append(current)
    return chunks
