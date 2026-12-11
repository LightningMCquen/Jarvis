"""
MARK-3 Voice Assistant Loop
===========================
Connects Speech-to-Text, the MARK-3 Brain (Orchestrator), and Text-to-Speech.
"""

from __future__ import annotations

import select
import sys
from queue import Empty, Queue
from threading import Event, Thread

from brain.orchestrator import Orchestrator
from voice.stt import SpeechRecognitionError, SpeechToText
from voice.tts import TextToSpeech
from voice.wake_word import WakeWordDetector, normalize_phrase

_EXIT_PHRASES = {"exit", "quit", "goodbye", "bye", "stop listening", "shut down"}
_INTERRUPT_PHRASES = {"stop", "stop speaking", "stop talking", "be quiet", "cancel"}


class VoiceAssistant:
    """Interactive voice loop for MARK-3."""

    def __init__(
        self,
        orchestrator: Orchestrator,
        stt: SpeechToText | None = None,
        tts: TextToSpeech | None = None,
        wake_word_detector: WakeWordDetector | None = None,
    ) -> None:
        self.orchestrator = orchestrator
        self.stt = stt or SpeechToText()
        self.tts = tts or TextToSpeech()
        self.wake_word_detector = wake_word_detector
        self._pending_utterance: str | None = None

    def process_turn(self, spoken_text: str) -> bool:
        """Process one transcribed utterance. Returns False if the user asked to exit."""
        cleaned = (spoken_text or "").strip()
        if not cleaned:
            return True
        if cleaned.lower() in _EXIT_PHRASES:
            self.tts.speak("Goodbye!")
            print("Goodbye!")
            return False

        print(f"\nQuery  : {cleaned}")
        result = self.orchestrator.process(cleaned)
        print(f"Answer : {result.response}\n")
        self._speak_response(result.response)
        return True

    def _speak_response(self, text: str) -> None:
        if not isinstance(self.tts, TextToSpeech):
            self.tts.speak(text)
            return

        stop_event = Event()
        interrupted_event = Event()
        voice_interrupt_event = Event()
        playback_started = Event()
        playback_finished = Event()
        listener_ready = Event()
        captured_utterance: Queue[str] = Queue(maxsize=1)
        listener_errors: Queue[SpeechRecognitionError] = Queue(maxsize=1)
        listeners: list[Thread] = []

        if isinstance(self.stt, SpeechToText):
            def watch_for_speech() -> None:
                try:
                    phrase = self.stt.listen_during_playback(
                        playback_started=playback_started,
                        playback_finished=playback_finished,
                        interrupt_event=stop_event,
                        voice_interrupt_event=voice_interrupt_event,
                        ready_event=listener_ready,
                    )
                    if phrase:
                        captured_utterance.put(phrase)
                except SpeechRecognitionError as exc:
                    listener_errors.put(exc)

            listeners.append(Thread(target=watch_for_speech, daemon=True))

        if sys.stdin.isatty():
            def watch_keyboard() -> None:
                while not stop_event.wait(0.05):
                    readable, _, _ = select.select([sys.stdin], [], [], 0)
                    if readable:
                        sys.stdin.readline()
                        interrupted_event.set()
                        stop_event.set()
                        return

            listeners.append(Thread(target=watch_keyboard, daemon=True))

        for listener in listeners:
            listener.start()
        try:
            if isinstance(self.stt, SpeechToText):
                listener_ready.wait(timeout=2)
            playback_started.set()
            self.tts.speak(text, interrupt_event=stop_event)
        finally:
            playback_finished.set()
            stop_event.set()
            for listener in listeners:
                listener.join(timeout=1 if not voice_interrupt_event.is_set() else None)

        if interrupted_event.is_set() or voice_interrupt_event.is_set():
            print("[MARK-3] Speech interrupted. Listening...")
        try:
            listener_error = listener_errors.get_nowait()
        except Empty:
            listener_error = None
        if listener_error:
            print(f"[MARK-3] {listener_error}")
        if voice_interrupt_event.is_set():
            try:
                phrase = captured_utterance.get_nowait()
            except Empty:
                return
            if normalize_phrase(phrase) not in _INTERRUPT_PHRASES:
                self._pending_utterance = phrase

    def run(self) -> None:
        """Start the continuous voice interaction loop."""
        activated = self.wake_word_detector is None
        if self.wake_word_detector:
            print(
                f"MARK-3 Voice Mode active. Say '{self.wake_word_detector.wake_word}' "
                "once to activate (press Ctrl+C to quit)."
            )
        else:
            print(
                "MARK-3 Voice Mode active. Speak a command "
                "(say 'exit' or press Ctrl+C to quit)."
            )
        self.tts.speak("MARK-3 online. How can I help?")
        if self.wake_word_detector:
            print(
                "While MARK-3 is speaking, interrupt naturally by starting "
                "to speak; it will listen and answer your request."
            )
        else:
            print(
                "While MARK-3 is speaking, interrupt naturally by starting "
                "to speak; it will listen and answer your request."
            )

        while True:
            try:
                if self._pending_utterance is not None:
                    text = self._pending_utterance
                    self._pending_utterance = None
                    if normalize_phrase(text) in _INTERRUPT_PHRASES:
                        continue
                elif self.wake_word_detector and not activated:
                    print(f"\nWaiting for wake word ('{self.wake_word_detector.wake_word}')...")
                    remainder = self.wake_word_detector.listen_for_wake_word()
                    if remainder is None:
                        return
                    activated = True
                    if remainder:
                        text = remainder
                    else:
                        self.tts.speak("Yes?")
                        print("Listening...")
                        text = self.stt.listen()
                else:
                    print("\nListening...")
                    text = self.stt.listen()

                if not text:
                    continue
                if not self.process_turn(text):
                    return
            except SpeechRecognitionError as exc:
                print(f"[MARK-3] {exc}")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                self.tts.speak("Goodbye!")
                return
