"""
MARK-3 Speech-to-Text (STT)
===========================
Modular speech recognition with microphone capture, ambient noise adaptation,
natural pause handling, and English / Hindi / Hinglish support.
"""

from __future__ import annotations

from collections import deque
from threading import Event
from typing import Optional, Protocol

from utils.logger import get_logger

logger = get_logger(__name__)


class SpeechRecognitionError(Exception):
    """Base error raised when speech recognition cannot complete."""


class SpeechNotUnderstoodError(SpeechRecognitionError):
    """Raised when captured speech could not be transcribed."""

    def __init__(
        self,
        message: str = "I couldn't understand that. Please try speaking again.",
    ) -> None:
        super().__init__(message)


class SpeechRecognitionServiceError(SpeechRecognitionError):
    """Raised when the underlying STT service fails or is unreachable."""


class SpeechInputError(SpeechRecognitionError):
    """Raised when microphone audio cannot be captured."""


class SpeechRecognitionProvider(Protocol):
    """Interface implemented by pluggable speech-to-text providers."""

    def transcribe(
        self, pcm_bytes: bytes, sample_rate: int, language: str
    ) -> Optional[str]: ...


class GoogleSpeechRecognitionProvider:
    """Default STT backend using Google Web Speech via `SpeechRecognition`."""

    def transcribe(
        self, pcm_bytes: bytes, sample_rate: int, language: str
    ) -> Optional[str]:
        import speech_recognition as sr

        audio = sr.AudioData(pcm_bytes, sample_rate, 2)
        recognizer = sr.Recognizer()
        try:
            text = recognizer.recognize_google(audio, language=language)
            return text.strip() or None
        except sr.UnknownValueError:
            return None
        except sr.RequestError as exc:
            raise SpeechRecognitionServiceError(
                f"Speech recognition service error: {exc}"
            ) from exc


def _resolve_languages(language: str) -> list[str]:
    norm = (language or "auto").strip().lower()
    if norm in ("auto", "hinglish", "en+hi", "hi+en"):
        return ["en-IN", "hi-IN"]
    if norm in ("en", "english"):
        return ["en-IN", "en-US"]
    if norm in ("hi", "hindi"):
        return ["hi-IN"]
    return [language.strip()]


class SpeechToText:
    """Record microphone audio with noise calibration and transcribe it to text."""

    def __init__(
        self,
        sample_rate: int = 16000,
        silence_threshold: float = 0.015,
        silence_duration: float = 1.2,
        max_duration: float = 15.0,
        language: str = "auto",
        noise_calibration_seconds: float = 0.2,
        provider: Optional[SpeechRecognitionProvider] = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.silence_threshold = silence_threshold
        self.silence_duration = silence_duration
        self.max_duration = max_duration
        self.language = language
        self.languages = _resolve_languages(language)
        self.noise_calibration_seconds = noise_calibration_seconds
        self.provider: SpeechRecognitionProvider = (
            provider or GoogleSpeechRecognitionProvider()
        )

    def record_audio(self, stop_event: Event | None = None) -> bytes:
        """Record speech from the default microphone with ambient-noise calibration."""
        import numpy as np
        import sounddevice as sd

        block_duration = 0.1  # 100ms chunks
        block_size = round(self.sample_rate * block_duration)
        max_blocks = round(self.max_duration / block_duration)
        silence_blocks_needed = round(self.silence_duration / block_duration)
        calibration_blocks = max(1, round(self.noise_calibration_seconds / block_duration))

        chunks: list[np.ndarray] = []
        started = False
        silent_blocks = 0

        with sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16", blocksize=block_size
        ) as stream:
            noise_samples: list[float] = []
            for _ in range(calibration_blocks):
                if stop_event and stop_event.is_set():
                    return b""
                data, _ = stream.read(block_size)
                rms = float(
                    np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2))
                )
                noise_samples.append(rms)

            noise_floor = float(np.median(noise_samples)) if noise_samples else 0.0
            dynamic_threshold = max(self.silence_threshold, noise_floor * 2.2)

            for _ in range(max_blocks):
                if stop_event and stop_event.is_set():
                    break
                data, _ = stream.read(block_size)
                rms = float(
                    np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2))
                )
                if rms >= dynamic_threshold:
                    started = True
                    chunks.append(data.copy())
                    silent_blocks = 0
                elif started:
                    chunks.append(np.zeros_like(data))
                    silent_blocks += 1
                    if silent_blocks >= silence_blocks_needed:
                        break

        if not started or not chunks:
            return b""
        return np.concatenate(chunks, axis=0).tobytes()

    def transcribe(self, pcm_bytes: bytes) -> Optional[str]:
        """Transcribe raw PCM audio across configured languages."""
        if not pcm_bytes:
            return None

        for lang in self.languages:
            text = self.provider.transcribe(pcm_bytes, self.sample_rate, lang)
            if text:
                return text

        raise SpeechNotUnderstoodError()

    def listen(self, stop_event: Event | None = None) -> Optional[str]:
        """Listen for a spoken command and return the transcribed text, or None."""
        pcm_bytes = self.record_audio(stop_event=stop_event)
        return self.transcribe(pcm_bytes)

    def listen_during_playback(
        self,
        playback_started: Event,
        playback_finished: Event,
        interrupt_event: Event,
        voice_interrupt_event: Event,
        ready_event: Event | None = None,
    ) -> Optional[str]:
        """Monitor the microphone during TTS playback and interrupt on user speech."""
        import numpy as np
        import sounddevice as sd

        block_duration = 0.1
        block_size = int(self.sample_rate * block_duration)
        max_blocks = int(self.max_duration / block_duration)
        silence_blocks_needed = int(self.silence_duration / block_duration)

        pre_roll: deque[np.ndarray] = deque(maxlen=2)
        chunks: list[np.ndarray] = []
        started = False
        silent_blocks = 0

        with sd.InputStream(
            samplerate=self.sample_rate, channels=1, dtype="int16", blocksize=block_size
        ) as stream:
            if ready_event is not None:
                ready_event.set()

            while not playback_started.is_set():
                if playback_finished.is_set() or interrupt_event.is_set():
                    return None
                playback_started.wait(0.02)

            noise_samples: list[float] = []
            for _ in range(3):
                if playback_finished.is_set() or interrupt_event.is_set():
                    return None
                data, _ = stream.read(block_size)
                rms = float(
                    np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2))
                )
                noise_samples.append(rms)

            noise_floor = float(np.median(noise_samples)) if noise_samples else 0.0
            dynamic_threshold = max(self.silence_threshold, noise_floor * 2.2)

            for _ in range(max_blocks):
                if not started and (
                    playback_finished.is_set() or interrupt_event.is_set()
                ):
                    return None
                data, _ = stream.read(block_size)
                rms = float(
                    np.sqrt(np.mean((data.astype(np.float32) / 32768.0) ** 2))
                )
                if rms >= dynamic_threshold:
                    if not started:
                        started = True
                        voice_interrupt_event.set()
                        interrupt_event.set()
                        chunks.extend(pre_roll)
                    chunks.append(data.copy())
                    silent_blocks = 0
                elif started:
                    chunks.append(np.zeros_like(data))
                    silent_blocks += 1
                    if silent_blocks >= silence_blocks_needed:
                        break
                else:
                    pre_roll.append(np.zeros_like(data))

        if not started or not chunks:
            return None
        return self.transcribe(np.concatenate(chunks, axis=0).tobytes())
