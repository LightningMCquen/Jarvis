"""MARK-3 Voice Interface (Speech-to-Text + Text-to-Speech)."""

from voice.assistant import VoiceAssistant
from voice.stt import (
    GoogleSpeechRecognitionProvider,
    SpeechInputError,
    SpeechNotUnderstoodError,
    SpeechRecognitionError,
    SpeechRecognitionProvider,
    SpeechRecognitionServiceError,
    SpeechToText,
)
from voice.tts import (
    MacOSSayProvider,
    SpeechSynthesisProvider,
    SpeechTask,
    TextToSpeech,
)
from voice.wake_word import WakeWordDetector

__all__ = [
    "GoogleSpeechRecognitionProvider",
    "MacOSSayProvider",
    "SpeechInputError",
    "SpeechNotUnderstoodError",
    "SpeechRecognitionError",
    "SpeechRecognitionProvider",
    "SpeechRecognitionServiceError",
    "SpeechSynthesisProvider",
    "SpeechTask",
    "SpeechToText",
    "TextToSpeech",
    "VoiceAssistant",
    "WakeWordDetector",
]
