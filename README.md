# Rise & Shine

A smart family alarm and reminder AI agent for kids, running locally on a laptop.

**Track:** Track 2 — Local-First Desktop / Ambient AI Companion

## The Problem

Getting kids up and through their daily routines is a struggle, and plain alarms get ignored or snoozed. Rise & Shine wakes and reminds kids on a schedule using friendly, personalized, AI-generated phrases instead of a beep.

Example: instead of a buzzer at 7:00, Sam hears: "Good morning, Sam! Did you know T-Rex had teeth as big as bananas? Time to get up — pancakes are waiting!"

## Features

- **Scheduled smart wake-ups and reminders:** spoken motivational phrases and sounds. Example: "Lunch time! Let's pick something healthy today."
- **Telegram chat:** parents text the agent to manage it. Example: "Wake Mia at 6:45 tomorrow" → alarm created.
- **Link-to-facts:** paste a URL (YouTube, articles; Instagram as a stretch goal), the agent summarizes it and saves facts for later. Example: "On this day in 1969, people first walked on the Moon!"
- **Weather and calendar briefs:** Example: "It's raining and you have PE — bring a jacket and sneakers."
- **Chore and routine streaks:** kids confirm tasks, the agent praises streaks. Example: "5 days in a row of brushing teeth — awesome!"
- **Bedtime wind-down:** calm stories, facts and gentle nudges. Example: "Screens off in 10 minutes."
- **Per-kid personalization:** voice, tone and interests per child. Example: dinosaur facts for Sam, football facts for Mia.
- **Weekly parent digest:** summary via Telegram. Example: "Sam was on time 4/5 days; Mia skipped brushing twice — try waking her 10 minutes earlier."
- **Admin dashboard:** activity log, upcoming alarms, knowledge base, system status and settings. Example log line: "07:02 — woke Sam with a dinosaur fact."

## Tech Stack

- **Backend / agent:** Python (FastAPI), runs directly on the laptop (needs speaker access)
- **UI:** React admin dashboard
- **Database:** SQLite (with sqlite-vec for vector search) now; Postgres (pgvector, in Docker) possible later
- **Database access:** always through an abstraction layer (SQLAlchemy + repository layer) so the database can be swapped
- **Messaging:** Telegram bot (python-telegram-bot), restricted to family chat IDs
- **AI:** local model via Ollama, with optional switch to a cloud LLM API
- **Quality:** ruff (lint), mypy (types), pytest (tests)

## Main Modules

- **Scheduler** — stores and fires alarms and reminders
- **Phrase generator** — builds personalized reminder phrases with the LLM
- **Voice & sound** — text-to-speech and audio playback
- **Repository layer** — the only place that talks to the database
- **Knowledge base** — ingests links, summarizes, stores embeddings, retrieves facts (RAG)
- **Telegram bot** — chat interface for parents
- **Agent core** — understands requests and calls tools
- **Admin dashboard** — React UI over the backend API

## 5-Week Roadmap

- **Week 1 — Skeleton & setup:** repo, README, AGENTS.md, minimal FastAPI app + React page, SQLite via repository layer, one check command (ruff + mypy + pytest smoke test).
- **Week 2 — Engineering quality:** first core module (scheduler) with spec and tests; error handling and safe local file access.
- **Week 3 — LLM & RAG:** AI-generated phrases with structured output; link-to-facts with embeddings and vector search.
- **Week 4 — Agents, MCP & evals:** agent loop with tools (alarms, speech, calendar, weather), Telegram chat, MCP servers, 15–20 eval scenarios (e.g. phrases are kind, short and on-topic).
- **Week 5 — Production readiness:** privacy (no kids' personal data sent to cloud models), logging and tracing in the dashboard, offline fallback, packaging.

## Quick Start

```bash
uv sync                      # backend dependencies
cp .env.example .env         # then edit .env (never commit it)
uv run alembic upgrade head  # create the SQLite database
make check                   # lint, security lint, types, import boundaries, tests
```

### Run with a local model (Ollama, default)

Kids' data only ever goes to the local model.

```bash
ollama pull qwen2.5:7b
ollama serve                                  # if it isn't already running
uv run python -m backend.scripts.demo_phrase  # one phrase for a sample kid
```

Defaults: `LLM_BASE_URL=http://localhost:11434/v1`, `LLM_MODEL=qwen2.5:7b`, no API key.

### Ask questions about saved facts (hybrid RAG)

Facts live in the same SQLite file: keyword search (FTS5) and vector search
(sqlite-vec) are fused with Reciprocal Rank Fusion, and the local model answers
only from the retrieved chunks, citing chunk ids. Design: `docs/adr/0002-hybrid-rag-in-one-sqlite-file.md`.

```bash
ollama pull nomic-embed-text                  # embeddings (768 dimensions)
ollama pull qwen2.5:7b                        # answers
uv run alembic upgrade head

# index a local file or a YouTube link (same content twice = no new rows)
uv run python -m backend.scripts.index data/samples/dinosaurs.md --topic dinosaurs
uv run python -m backend.scripts.index data/samples/space.md --topic space
uv run python -m backend.scripts.index "https://www.youtube.com/watch?v=VIDEO_ID" --topic dinosaurs --title "T-Rex facts"

# ask: prints the keyword, vector and fused lists, then the grounded answer
uv run python -m backend.scripts.ask "what did T-Rex eat?" --topic dinosaurs

# remove a source and all its chunks
uv run python -m backend.scripts.index --delete data/samples/space.md
```

RAG uses only a local model: with a cloud `LLM_BASE_URL` the index and ask
commands refuse to run. Changing `EMBEDDING_MODEL` requires a re-index (see ADR 0002).

### Switch to a cloud model (optional backup)

Set these in `.env` (any OpenAI-compatible API):

```
LLM_BASE_URL=https://api.openai.com/v1
LLM_MODEL=gpt-4o-mini
LLM_API_KEY=your-key
```

With a non-local URL the app logs a warning and redacts secrets from everything it sends.

### Tests without an API key

`make check` runs fully offline: LLM tests use a fake OpenAI-compatible server (a mock HTTP transport), so no Ollama, network or key is needed, locally or in CI.

## Future

- **Telegram:** a parent pastes a YouTube link or a note to the bot; the bot
  calls the same `index_source` function the CLI uses, and kids' questions go
  through the same hybrid search and grounded answer.
- **Tracing:** run Langfuse or Arize Phoenix locally (no cloud) and trace each
  question: the query, the keyword / vector / fused lists, the prompt sent, the
  answer received and the timing of every step.
