# MARK-3 — Phase 1: Brain Foundation

A modular Python backend that acts as the **central Brain** of MARK-3, a
personal AI assistant. It accepts text input, automatically classifies the
user's intent, routes the request through a central orchestrator, selects the
appropriate workflow, invokes approved tools, maintains session context, and
returns a reliable response via a command-line interface.

## Features (Phase 1)

- **Internal intent classification** — a weighted pattern-scoring algorithm
  (no user involvement) covering five intents:
  `TASK`, `CODING`, `INFORMATION`, `RESEARCH`, `FUNCTION_CALLING`.
- **Provider-independent AI layer** — OpenAI, Groq, and Gemini providers
  behind a shared `BaseProvider` abstraction.
- **Selective Groq → Gemini summaries** — generate answers with Groq, then
  have Gemini summarize research/person questions and long queries or answers.
  Short general questions stay with Groq.
- **Central orchestrator** — every module communicates through the
  Orchestrator; nothing operates independently.
- **Safe function-calling system** — a predefined tool registry with
  argument validation, error handling, and structured results. Demonstration
  tools included:
  - `calculate` — safe AST-based arithmetic (no `eval`, no code execution)
  - `get_current_datetime` — current date/time (optional IANA timezone)
  - `get_system_info` — OS / Python / CPU / memory information
- **Per-intent workflows** — separate processing paths for Task, Coding,
  Information, and Research, with `search_enabled` hooks reserved for future
  internet-search integration.
- **Session conversation context** — understands follow-up questions within
  the active session (full long-term memory is a later phase).
- **CLI** — shows detected intent, selected workflow, tool execution status,
  and the final AI response.

## Project Structure

```
mark3/
├── main.py                  # CLI entry point (single command + REPL)
├── requirements.txt         # Dependencies
├── .env.example             # Environment configuration template
├── README.md
├── config/
│   └── settings.py          # Environment-based settings + validation
├── providers/               # AI provider layer
│   ├── base.py              #   BaseProvider abstraction (provider-independent)
│   ├── openai_provider.py   #   OpenAI Chat Completions + function calling
│   └── mock_provider.py     #   Offline deterministic provider (demo/tests)
├── brain/                   # Brain core
│   ├── intent_classifier.py #   Weighted pattern-scoring classifier
│   ├── conversation.py      #   Session conversation context
│   ├── workflows.py         #   Per-intent workflow definitions
│   └── orchestrator.py      #   Central orchestrator
├── tools/                   # Function-calling tool layer
│   ├── registry.py          #   Registry, schema export, validation, execution
│   ├── calculator.py        #   Safe AST calculator
│   ├── datetime_tool.py     #   Date/time tool
│   └── system_info.py       #   System information tool
├── utils/
│   ├── errors.py            #   Typed exception hierarchy
│   └── logger.py            #   Logging utilities
└── tests/                   # Unit tests (pytest)
    ├── test_intent_classifier.py
    ├── test_orchestrator.py
    ├── test_tools.py
    ├── test_registry.py
    ├── test_providers.py
    └── test_error_handling.py
```

## Setup

**Requirements:** Python 3.10+

```bash
cd mark3

# Install dependencies
pip install -r requirements.txt

# Configure environment (copy the template and fill in your API key)
cp .env.example .env
#   -> set MARK3_PROVIDER=groq
#   -> set GROQ_API_KEY=...
#   -> set GEMINI_API_KEY=... (for Gemini summaries)
#   -> set MARK3_GEMINI_SUMMARY=true
```

All configuration is read from environment variables (a `.env` file works if
`python-dotenv` is installed):

| Variable | Default | Description |
|---|---|---|
| `MARK3_PROVIDER` | `openai` | AI provider: `openai`, `groq`, or `mock` |
| `OPENAI_API_KEY` | — | OpenAI API key (required when provider is `openai`) |
| `MARK3_MODEL` | `gpt-4o-mini` | OpenAI model name |
| `GROQ_API_KEY` | — | Groq API key (required when provider is `groq`) |
| `MARK3_GROQ_MODEL` | `openai/gpt-oss-120b` | Groq model name |
| `GEMINI_API_KEY` | — | Gemini API key (required for Gemini provider or summaries) |
| `MARK3_GEMINI_MODEL` | `gemini-3.5-flash-lite` | Gemini model name |
| `MARK3_GEMINI_SUMMARY` | `false` | Summarize Groq's completed answer with Gemini; requires `MARK3_PROVIDER=groq` |
| `ARENA_API_KEY` | — | Optional Arena API key; when set, coding requests use Arena |
| `MARK3_ARENA_MODEL` | `coding-router-preview` | Arena model/router for coding requests |
| `MARK3_TEMPERATURE` | `0.5` | Default generation temperature |
| `MARK3_MAX_TOKENS` | `2048` | Max tokens per response |
| `MARK3_CLASSIFIER_THRESHOLD` | `0.35` | Confidence threshold for the AI classifier fallback |
| `MARK3_MAX_TOOL_ITERATIONS` | `5` | Max AI↔tool iterations per request |
| `MARK3_AI_CLASSIFIER` | `false` | Enable AI-assisted intent classification fallback |
| `MARK3_LOG_LEVEL` | `INFO` | Log level |
| `MARK3_STT_LANGUAGE` | `auto` | Speech language: `auto`, `english`, `hindi`, or `hinglish` |
| `MARK3_TTS_VOICE` | system default | Optional installed macOS voice for English speech |
| `MARK3_TTS_HINDI_VOICE` | auto-detected | Optional installed macOS Hindi voice |
| `MARK3_TTS_RATE` | system default | Optional speech speed in words per minute |

When Gemini summaries are enabled, Gemini is used for research requests,
person-focused questions, queries of at least 40 words, or Groq answers of at
least 150 words. The summary keeps the source's important details without a
fixed sentence or word limit; shorter general answers are returned directly
from Groq.

When `ARENA_API_KEY` is configured, coding requests use Arena's OpenAI-compatible
API and `coding-router-preview`; other requests continue using `MARK3_PROVIDER`.
If no Arena key is configured, coding requests use the primary provider. Arena
API requests may incur charges and prompts are sent to Arena and its routed
model providers; do not include passwords, API keys, or other sensitive code.
See the [Arena API documentation](https://platform.arena.ai/docs/api).

When the primary provider fails, MARK-3 switches to its configured backup
provider (Gemini when available, or Groq when Gemini is primary). In coding
requests, Arena is tried first, then the primary and backup providers. Provider
SDK retries are disabled so failover is immediate; rerun the request if every
configured provider is unavailable.

**No API key?** The `mock` provider runs fully offline and exercises
the full pipeline (including tool calls), so you can try everything without
an API key.

## Running

```bash
# Start voice mode (wake-word activated by default; uses .env config)
python main.py

# Choose Hinglish recognition and a faster speech rate
python main.py --stt-language hinglish --tts-rate 180

# Start the typed REPL instead
python main.py --text

# Process a single typed command
python main.py "Calculate 45 * 12 + 7"

# Use a specific provider
python main.py "Explain recursion" --provider groq
python main.py "What time is it?" --provider openai

# Groq answers; Gemini summarizes qualifying research/person/long responses
python main.py "Explain recursion"

# Force offline demo mode
python main.py "What time is it?" --provider mock

# Verbose output (tool results)
python main.py "Give me the system info" --verbose

# Override the model
python main.py "Explain recursion" --model gpt-4o
```

REPL commands: `/help`, `/clear` (reset session context), `/exit`.

During voice mode, start speaking while MARK-3 is talking to interrupt it.
MARK-3 will capture and answer that utterance before returning to normal
listening. Press Enter to stop playback without sending a spoken request.
Headphones can help prevent MARK-3's speaker output from triggering the
microphone.

Voice recognition supports English, Hindi, and Hinglish. Set
`MARK3_STT_LANGUAGE` or use `--stt-language` to select a mode; `auto` tries
Indian English and Hindi locales, then US English. Adaptive voice-activity
detection filters quiet background sound and respects pauses, but it is not
studio-grade noise cancellation. Google Web Speech performs transcription
online, so microphone audio is sent to Google's recognition service.

Speech output uses the installed macOS voices. Hindi-script responses use an
installed Hindi voice automatically when one is available; configure
`MARK3_TTS_HINDI_VOICE` or `--tts-hindi-voice` to choose another. Set a voice
speed with `MARK3_TTS_RATE` or `--tts-rate`. The `TextToSpeech.speak_async()`
API plays long responses in the background and returns a task that can be
waited on or stopped.

### Example session

```
You > Calculate 45 * 12 + 7
[MARK-3] Intent   : FUNCTION_CALLING  (confidence 1.00)
[MARK-3] Workflow : Function Calling
[MARK-3] Tool     : calculate({'expression': '45 * 12 + 7'}) -> OK
[MARK-3] Response : The result of 45 * 12 + 7 is 547.

You > What time is it right now?
[MARK-3] Intent   : FUNCTION_CALLING  (confidence 1.00)
[MARK-3] Tool     : get_current_datetime({}) -> OK
[MARK-3] Response : The current date and time are ...
```

## How It Works

```
User input
   │
   ▼
IntentClassifier ── (weighted pattern scoring; AI fallback if enabled)
   │
   ▼
Orchestrator ── selects Workflow (system prompt + temperature + tool policy)
   │
   ▼
BaseProvider.chat(messages, tools=...)   ← OpenAI or Mock
   │
   ├── if AI requests tool calls → ToolRegistry.execute()
   │       (argument validation → safe execution → structured result)
   │       → tool results sent back to AI → loop until final answer
   │
   ▼
Final response → ConversationContext updated → returned to CLI
```

### Intent classification algorithm

1. Input is normalized (lowercased, trimmed).
2. Each intent has a weighted pattern table (keywords and phrases with
   importance scores; word-boundary matching for single words).
3. Scores are summed per intent; the highest-scoring intent wins.
4. Confidence = winning score ÷ total score. Ties are broken by number of
   matched patterns, then by specificity priority.
5. If nothing matches, the request defaults to `INFORMATION`. With
   `MARK3_AI_CLASSIFIER=true`, low-confidence cases optionally fall back to
   an AI-assisted classification (still fully automatic).

### Safety

- **No unrestricted code execution.** The calculator parses expressions with
  Python's `ast` module against an allowlist of operators/functions — no
  `eval`, no arbitrary names, no attribute access.
- Tools are predefined, their arguments are validated against JSON-schema
  definitions before execution, and any runtime error is captured as a
  structured error result and fed back to the AI — it never crashes the
  Brain.
- The API key is only read from the environment; no secrets are hardcoded.

## Testing

```bash
python -m pytest tests/ -v
```

75 unit tests cover intent classification, orchestration, tool registry,
demonstration tools, provider integration, and error handling.

## Adding a New Provider (NVIDIA / other OpenAI-compatible APIs)

1. Create `providers/<name>_provider.py` implementing `BaseProvider`.
2. Register it in the `create_provider()` factory in `providers/__init__.py`.
3. Nothing in `brain/`, `tools/`, or the CLI needs to change.

`providers/groq_provider.py` is a ready example: any OpenAI-compatible API
can be supported the same way by passing a custom `base_url`.

## Phase 2 (future, not implemented)

Voice input/output, long-term memory, computer automation, productivity
modules, and internet-search integration (the `search_enabled` hooks in the
Information and Research workflows are already reserved for this).
