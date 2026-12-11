"""Tests for MARK-3 voice interface (TTS and VoiceAssistant)."""

import sys
from threading import Event
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from voice.assistant import VoiceAssistant
from voice.stt import (
    SpeechNotUnderstoodError,
    SpeechRecognitionServiceError,
    SpeechToText,
)
from voice.tts import MacOSSayProvider, TextToSpeech
from voice.wake_word import WakeWordDetector


def test_tts_speak_invokes_say(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/say")
    tts = TextToSpeech(voice="Samantha", rate=180)
    process = MagicMock()
    with patch("voice.tts.subprocess.Popen", return_value=process) as mock_popen:
        tts.speak("Hello, MARK-3.")
    mock_popen.assert_called_once_with(
        ["/usr/bin/say", "-v", "Samantha", "-r", "180", "Hello, MARK-3."]
    )
    process.wait.assert_called_once_with()


def test_tts_speak_ignores_empty_text(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/say")
    tts = TextToSpeech()
    with patch("voice.tts.subprocess.Popen") as mock_popen:
        tts.speak("   ")
    mock_popen.assert_not_called()


def test_tts_stops_say_process_when_interrupted(monkeypatch) -> None:
    monkeypatch.setattr("shutil.which", lambda cmd: "/usr/bin/say")
    tts = TextToSpeech()

    class InterruptOnWait(Event):
        def wait(self, timeout: float | None = None) -> bool:
            return True

    process = MagicMock()
    process.poll.return_value = None

    with patch("voice.tts.subprocess.Popen", return_value=process):
        tts.speak("A long answer", interrupt_event=InterruptOnWait())

    process.terminate.assert_called_once_with()
    process.wait.assert_called_once_with(timeout=1)


def test_tts_uses_hindi_voice_for_hindi_script(monkeypatch) -> None:
    provider = MacOSSayProvider(say_path="/usr/bin/say", hindi_voice="Lekha")
    tts = TextToSpeech(
        voice="Samantha",
        hindi_voice="Lekha",
        rate=165,
        provider=provider,
    )
    process = MagicMock()
    process.poll.return_value = 0
    with patch("voice.tts.subprocess.Popen", return_value=process) as mock_popen:
        tts.speak("Hello. नमस्ते।")

    commands = [call.args[0] for call in mock_popen.call_args_list]
    assert commands == [
        ["/usr/bin/say", "-v", "Samantha", "-r", "165", "Hello."],
        ["/usr/bin/say", "-v", "Lekha", "-r", "165", "नमस्ते।"],
    ]


def test_tts_speak_async_does_not_block_caller() -> None:
    started = Event()
    release = Event()

    class BlockingProvider:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def speak(text, voice, hindi_voice, rate, interrupt_event) -> None:
            started.set()
            release.wait(timeout=1)

    task = TextToSpeech(provider=BlockingProvider()).speak_async("A long response")

    assert started.wait(timeout=1)
    assert task.done is False
    release.set()
    assert task.wait(timeout=1) is True


def test_stt_auto_mode_tries_english_then_hindi() -> None:
    class FakeProvider:
        def __init__(self) -> None:
            self.languages: list[str] = []

        def transcribe(self, pcm_bytes: bytes, sample_rate: int, language: str):
            self.languages.append(language)
            return "नमस्ते" if language == "hi-IN" else None

    provider = FakeProvider()
    stt = SpeechToText(provider=provider)

    assert stt.transcribe(b"audio") == "नमस्ते"
    assert provider.languages == ["en-IN", "hi-IN"]


def test_stt_raises_clear_error_when_no_language_matches() -> None:
    class NoMatchProvider:
        @staticmethod
        def transcribe(pcm_bytes: bytes, sample_rate: int, language: str):
            return None

    with pytest.raises(SpeechNotUnderstoodError, match="couldn't understand"):
        SpeechToText(language="hinglish", provider=NoMatchProvider()).transcribe(
            b"audio"
        )


def test_stt_propagates_provider_service_errors() -> None:
    class FailedProvider:
        @staticmethod
        def transcribe(pcm_bytes: bytes, sample_rate: int, language: str):
            raise SpeechRecognitionServiceError("service offline")

    with pytest.raises(SpeechRecognitionServiceError, match="service offline"):
        SpeechToText(provider=FailedProvider()).transcribe(b"audio")


def test_stt_adapts_to_background_level_and_gates_quiet_audio(monkeypatch) -> None:
    class FakeStream:
        def __init__(self) -> None:
            self.levels = iter(
                [500] * 2 + [5000] * 3 + [500] * 4 + [5000] * 5 + [500] * 12
            )

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def read(self, block_size: int):
            amplitude = next(self.levels, 0)
            return np.full((block_size, 1), amplitude, dtype=np.int16), False

    stream = FakeStream()
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(InputStream=lambda **kwargs: stream),
    )

    audio = SpeechToText().record_audio()
    samples = np.frombuffer(audio, dtype=np.int16)

    assert audio
    assert np.count_nonzero(samples[-12 * 1600 :]) == 0


def test_voice_assistant_process_turn_speaks_response(orchestrator, capsys) -> None:
    mock_tts = MagicMock()
    assistant = VoiceAssistant(orchestrator=orchestrator, tts=mock_tts)

    keep_running = assistant.process_turn("Calculate 2 + 2")
    out = capsys.readouterr().out

    assert keep_running is True
    assert "Query  : Calculate 2 + 2" in out
    assert "Answer : " in out
    mock_tts.speak.assert_called_once()


def test_voice_assistant_exit_phrase_stops_loop(orchestrator) -> None:
    mock_tts = MagicMock()
    assistant = VoiceAssistant(orchestrator=orchestrator, tts=mock_tts)

    keep_running = assistant.process_turn("goodbye")
    assert keep_running is False
    mock_tts.speak.assert_called_once_with("Goodbye!")


def test_voice_assistant_displays_unrecognized_speech_feedback(
    orchestrator, capsys
) -> None:
    mock_stt = MagicMock()
    mock_stt.listen.side_effect = [
        SpeechNotUnderstoodError(),
        "exit",
    ]
    assistant = VoiceAssistant(
        orchestrator=orchestrator,
        stt=mock_stt,
        tts=MagicMock(),
    )

    assistant.run()

    assert "I couldn't understand that. Please try speaking again." in capsys.readouterr().out


def test_wake_word_matches_exact_and_with_remainder() -> None:
    detector = WakeWordDetector(wake_word="Hey Jarvis!")
    assert detector.wake_word == "hey jarvis"

    matched, remainder = detector.matches("Hey Jarvis")
    assert matched is True
    assert remainder == ""

    matched, remainder = detector.matches("Hey Jarvis, what time is it?")
    assert matched is True
    assert remainder == "what time is it"

    matched, remainder = detector.matches("Hello computer")
    assert matched is False
    assert remainder == ""


def test_wake_word_listener_stops_immediately_when_requested() -> None:
    detector = WakeWordDetector()
    stop_event = Event()
    stop_event.set()

    assert detector.listen_for_wake_word(stop_event=stop_event) is None


class EventWaitingTTS(TextToSpeech):
    def __init__(self) -> None:
        self.interrupted = False

    def speak(self, text: str, interrupt_event: Event | None = None) -> None:
        if interrupt_event:
            self.interrupted = interrupt_event.wait(timeout=1)


class InterruptingSTT(SpeechToText):
    def __init__(self) -> None:
        self.utterances = iter(["What is photosynthesis?", "exit"])
        self.interruption_sent = False
        self.listen_calls = 0

    def listen(self) -> str | None:
        self.listen_calls += 1
        return next(self.utterances)

    def listen_during_playback(
        self,
        playback_started: Event,
        playback_finished: Event,
        interrupt_event: Event,
        voice_interrupt_event: Event,
        ready_event: Event,
    ) -> str | None:
        ready_event.set()
        playback_started.wait(timeout=1)
        if self.interruption_sent:
            return None
        self.interruption_sent = True
        voice_interrupt_event.set()
        interrupt_event.set()
        return "Actually, what is respiration?"


class BargeInTTS(TextToSpeech):
    def __init__(self) -> None:
        self.spoken: list[str] = []
        self.interrupted = False

    def speak(self, text: str, interrupt_event: Event | None = None) -> None:
        self.spoken.append(text)
        if interrupt_event is not None and len(self.spoken) == 2:
            self.interrupted = interrupt_event.wait(timeout=1)


def test_voice_assistant_answers_barge_in_before_listening_again(
    orchestrator, capsys
) -> None:
    orchestrator.process = MagicMock(
        side_effect=[
            SimpleNamespace(response="First answer"),
            SimpleNamespace(response="Answer to the interruption"),
        ]
    )
    stt = InterruptingSTT()
    tts = BargeInTTS()
    assistant = VoiceAssistant(orchestrator=orchestrator, stt=stt, tts=tts)

    assistant.run()

    assert [call.args[0] for call in orchestrator.process.call_args_list] == [
        "What is photosynthesis?",
        "Actually, what is respiration?",
    ]
    assert stt.listen_calls == 2
    assert tts.interrupted is True
    assert "Answer : Answer to the interruption" in capsys.readouterr().out


def test_stt_interrupts_and_transcribes_speech_during_playback(monkeypatch) -> None:
    class FakeStream:
        def __init__(self) -> None:
            self.blocks = iter(
                [
                    *([0] * 9),
                    *([3000] * 3),
                    *([0] * 12),
                ]
            )

        def __enter__(self):
            return self

        def __exit__(self, *args) -> None:
            return None

        def read(self, block_size: int):
            amplitude = next(self.blocks, 0)
            return np.full((block_size, 1), amplitude, dtype=np.int16), False

    stream = FakeStream()
    monkeypatch.setitem(
        sys.modules,
        "sounddevice",
        SimpleNamespace(InputStream=lambda **kwargs: stream),
    )
    transcribed_audio: list[bytes] = []

    def transcribe(_self, pcm_bytes: bytes) -> str:
        transcribed_audio.append(pcm_bytes)
        return "What is the next topic?"

    monkeypatch.setattr(SpeechToText, "transcribe", transcribe)
    playback_started = Event()
    playback_started.set()
    playback_finished = Event()
    interrupt_event = Event()
    voice_interrupt_event = Event()
    ready_event = Event()

    result = SpeechToText().listen_during_playback(
        playback_started,
        playback_finished,
        interrupt_event,
        voice_interrupt_event,
        ready_event,
    )

    assert result == "What is the next topic?"
    assert ready_event.is_set()
    assert interrupt_event.is_set()
    assert voice_interrupt_event.is_set()
    assert transcribed_audio


def test_voice_assistant_stops_speech_when_enter_is_pressed(
    orchestrator, monkeypatch, capsys
) -> None:
    class TerminalInput:
        @staticmethod
        def isatty() -> bool:
            return True

        @staticmethod
        def readline() -> str:
            return "\n"

    monkeypatch.setattr("voice.assistant.sys.stdin", TerminalInput())
    monkeypatch.setattr(
        "voice.assistant.select.select",
        lambda readers, writers, errors, timeout: (readers, [], []),
    )
    tts = EventWaitingTTS()
    assistant = VoiceAssistant(orchestrator=orchestrator, tts=tts)

    assistant.process_turn("What is photosynthesis?")

    assert tts.interrupted is True
    assert "Speech interrupted. Listening..." in capsys.readouterr().out


def test_voice_assistant_wake_word_activates_and_processes_command(orchestrator) -> None:
    mock_tts = MagicMock()
    mock_stt = MagicMock()
    mock_stt.listen.side_effect = ["Calculate 2 + 2", "exit"]

    mock_detector = MagicMock()
    mock_detector.wake_word = "jarvis"
    mock_detector.listen_for_wake_word.return_value = ""

    assistant = VoiceAssistant(
        orchestrator=orchestrator,
        stt=mock_stt,
        tts=mock_tts,
        wake_word_detector=mock_detector,
    )
    assistant.run()

    assert mock_stt.listen.call_count == 2
    mock_detector.listen_for_wake_word.assert_called_once()
    assert mock_tts.speak.call_args_list[0].args[0] == "MARK-3 online. How can I help?"
    assert mock_tts.speak.call_args_list[1].args[0] == "Yes?"
    assert mock_tts.speak.call_args_list[-1].args[0] == "Goodbye!"


def test_voice_assistant_processes_wake_word_remainder_then_stays_active(
    orchestrator, capsys
) -> None:
    mock_tts = MagicMock()
    mock_stt = MagicMock()
    mock_stt.listen.return_value = "exit"

    mock_detector = MagicMock()
    mock_detector.wake_word = "jarvis"
    mock_detector.listen_for_wake_word.return_value = "What time is it?"

    assistant = VoiceAssistant(
        orchestrator=orchestrator,
        stt=mock_stt,
        tts=mock_tts,
        wake_word_detector=mock_detector,
    )
    assistant.run()

    mock_detector.listen_for_wake_word.assert_called_once()
    mock_stt.listen.assert_called_once()
    assert "Query  : What time is it?" in capsys.readouterr().out
