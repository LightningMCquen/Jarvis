# MARK-3

MARK-3 is a modular personal AI assistant with text and voice interfaces. It
classifies requests, routes them through configurable AI providers, safely
executes supported tools, and keeps conversation context during a session.

## What it can do

- Answer requests using OpenAI, Groq, or Gemini; use the mock provider for an
  offline text-mode demo.
- Route coding requests through Arena when `ARENA_API_KEY` is configured.
- Fall back to a configured backup provider when the primary provider fails.
- Optionally have Gemini summarize qualifying Groq research and long answers.
- Use tools for arithmetic, date and time, and system information.
- Run as a voice assistant with English, Hindi, or Hinglish recognition, plus
  interruptible spoken responses.

## Quick start

**Requirements:** Python 3.10 or later. Voice output uses the macOS `say`
command.

```bash
git clone https://github.com/LightningMCquen/Jarvis.git
cd Jarvis

python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

cp .env.example .env
```

Edit `.env` and choose a provider. For example, to use Groq:

```dotenv
MARK3_PROVIDER=groq
GROQ_API_KEY=your-groq-api-key
```

Keep API keys private. The local `.env` file is ignored by Git; do not commit
it.

## Run MARK-3

```bash
# Start voice mode (wake-word activated by default)
python main.py

# Start the typed interactive REPL
python main.py --text

# Send a single request
python main.py "What is photosynthesis?" --provider groq

# Try the text pipeline without an AI API key
python main.py "What is photosynthesis?" --provider mock

# Select a voice recognition mode and speech speed
python main.py --stt-language hinglish --tts-rate 180
```

In the typed REPL, use `/help`, `/clear`, and `/exit`. During voice mode,
start speaking while MARK-3 is talking to interrupt it and have it answer the
new request first. Press Enter to stop playback without sending a spoken
request. Headphones can help prevent the microphone from picking up MARK-3's
speaker output.

## AI providers and routing

| Setting | Purpose |
|---|---|
| `MARK3_PROVIDER` | Primary provider: `openai`, `groq`, `gemini`, or `mock` |
| `OPENAI_API_KEY` / `MARK3_MODEL` | OpenAI credentials and model |
| `GROQ_API_KEY` / `MARK3_GROQ_MODEL` | Groq credentials and model |
| `GEMINI_API_KEY` / `MARK3_GEMINI_MODEL` | Gemini credentials and model |
| `MARK3_GEMINI_SUMMARY` | Set to `true` to summarize qualifying Groq responses with Gemini |
| `ARENA_API_KEY` / `MARK3_ARENA_MODEL` | Optional Arena coding route and model |

When Gemini summaries are enabled, research and person-focused requests,
queries of at least 40 words, and answers of at least 150 words are sent to
Gemini for summarization. Shorter general answers stay with Groq. This option
requires `MARK3_PROVIDER=groq` and a Gemini API key.

With an Arena key configured, coding requests try Arena before the primary
and backup providers. Other requests use the primary provider, then the
configured backup when available. External provider requests send the relevant
prompt to that service and may incur charges.

## Voice settings

| Setting | Purpose |
|---|---|
| `MARK3_WAKE_WORD` | Wake word; defaults to `jarvis` |
| `MARK3_STT_LANGUAGE` | `auto`, `english`, `hindi`, or `hinglish` |
| `MARK3_TTS_VOICE` | Optional installed macOS voice |
| `MARK3_TTS_HINDI_VOICE` | Optional Hindi voice; detected automatically when available |
| `MARK3_TTS_RATE` | Optional speech rate in words per minute |

The default speech recognizer uses Google Web Speech, so recognition requires
an internet connection and sends microphone audio to Google's service.
Adaptive voice detection helps filter quiet background sound and supports
natural pauses, but it is not studio-grade noise cancellation.

Speech output uses installed macOS voices. Hindi-script text uses an installed
Hindi voice when one is available. The TTS provider also exposes
`TextToSpeech.speak_async()` for background playback of longer responses.
Alternative recognition and synthesis engines can be integrated through the
provider interfaces in `voice/stt.py` and `voice/tts.py`.

## Project layout

```text
brain/       Intent classification, workflows, orchestration, and context
config/      Environment-based settings and validation
providers/   AI provider adapters and provider factories
tools/       Validated tool registry and built-in tools
voice/       Speech recognition, speech synthesis, wake word, and voice loop
tests/       Automated tests
main.py      Command-line entry point
```

## Safety and privacy

- Tool calls are restricted to registered tools with validated arguments.
- The calculator parses an allowlisted set of arithmetic expressions; it
  does not use `eval` or execute arbitrary code.
- Store credentials in `.env` or environment variables, never in source code.
- Voice recognition is an online service by default. Avoid speaking secrets
  or sensitive information to it.

## Tests

Run the automated test suite from the project root:

```bash
python -m pytest
```
