"""
MARK-3 Wake Word Detector
=========================
Lightweight, energy-gated wake word detection.
Monitors the microphone with minimal CPU usage by only running speech
recognition when audio energy exceeds the configured threshold.
"""

from __future__ import annotations

from collections import deque
import re
from threading import Event
from typing import Callable, Optional

from utils.logger import get_logger
from voice.stt import SpeechRecognitionError, SpeechToText

logger = get_logger(__name__)


def normalize_phrase(text: str) -> str:
    """Lowercase and strip punctuation for reliable wake-word matching."""
    return re.sub(r"[^\w\s]", "", (text or "").lower()).strip()


class WakeWordDetector:
    """Continuously monitor for a configurable wake word."""

    def __init__(
        self,
        wake_word: str = "jarvis",
        sample_rate: int = 16000,
        energy_threshold: float = 0.015,
        silence_duration: float = 0.6,
        max_utterance_seconds: float = 3.0,
        language: str = "en-US",
        transcribe_fn: Optional[Callable[[bytes], Optional[str]]] = None,
        speech_to_text: SpeechToText | None = None,
    ) -> None:
        self.wake_word = normalize_phrase(wake_word) or "jarvis"
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.silence_duration = silence_duration
        self.max_utterance_seconds = max_utterance_seconds
        self.language = language
        self._transcribe_fn = transcribe_fn
        self._speech_to_text = speech_to_text or SpeechToText(language=language)

    def matches(self, transcript: Optional[str]) -> tuple[bool, str]:
        """
        Check if *transcript* contains the wake word.

        Returns:
            (detected, remainder): *remainder* is any command text spoken
            immediately after the wake word.
        """
        norm = normalize_phrase(transcript or "")
        if not norm:
            return False, ""

        idx = norm.find(self.wake_word)
        if idx == -1:
            return False, ""

        remainder = norm[idx + len(self.wake_word) :].strip()
        return True, remainder

    def _transcribe(self, pcm_bytes: bytes) -> Optional[str]:
        if self._transcribe_fn is not None:
            return self._transcribe_fn(pcm_bytes)
        try:
            return self._speech_to_text.transcribe(pcm_bytes)
        except SpeechRecognitionError as exc:
            logger.warning("Wake-word recognition error: %s", exc)
            return None

    def listen_for_wake_word(
        self, stop_event: Event | None = None
    ) -> Optional[str]:
        """
        Block until the wake word is heard (or KeyboardInterrupt).

        Uses energy gating so recognition is only invoked when speech is
        detected, keeping idle CPU usage minimal.

        Returns:
            Any trailing command spoken after the wake word (empty string if
            only the wake word was spoken), or None on interrupt.
        """
        if stop_event and stop_event.is_set():
            return None

        import numpy as np
        import sounddevice as sd

        block_duration = 0.1  # 100ms chunks
        block_size = int(self.sample_rate * block_duration)
        max_blocks = int(self.max_utterance_seconds / block_duration)
        silence_blocks_needed = int(self.silence_duration / block_duration)

        with sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16", blocksize=block_size
        ) as stream:
            while True:
                if stop_event and stop_event.is_set():
                    return None
                pre_roll: deque[np.ndarray] = deque(maxlen=2)
                chunks: list[np.ndarray] = []
                started = False
                silent_blocks = 0

                while not started:
                    if stop_event and stop_event.is_set():
                        return None
                    data, _ = stream.read(block_size)
                    rms = float(
                        np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2))
                    )
                    if rms >= self.energy_threshold:
                        started = True
                        chunks.extend(pre_roll)
                        chunks.append(data.copy())
                    else:
                        pre_roll.append(data.copy())

                for _ in range(max_blocks):
                    if stop_event and stop_event.is_set():
                        return None
                    data, _ = stream.read(block_size)
                    rms = float(
                        np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2))
                    )
                    chunks.append(data.copy())
                    if rms >= self.energy_threshold:
                        silent_blocks = 0
                    else:
                        silent_blocks += 1
                        if silent_blocks >= silence_blocks_needed:
                            break

                pcm_bytes = np.concatenate(chunks, axis=0).tobytes()
                transcript = self._transcribe(pcm_bytes)
                detected, remainder = self.matches(transcript)
                if detected:
                    return remainder
