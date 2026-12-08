# ADR 0001: Layered architecture and the AI boundary

**Status:** Accepted · **Date:** 2026-12-08

## Context

Rise & Shine runs on a family laptop and handles kids' names, schedules and,
later, a Telegram token and optional cloud LLM keys. The scheduler (HW2/HW3)
is pure logic with strong tests. Week 3 adds an LLM (local Ollama first), TTS
and Telegram. Without clear boundaries, LLM SDK calls, SQL and HTTP code would
leak into business logic, making it untestable and making it hard to guarantee
that kids' data only goes to the local model.

## Decision

Four layers, dependencies pointing inward only:

| Layer | Package | May import | Holds |
|---|---|---|---|
| api | `backend/app/api/` | services, repository, core | FastAPI routes, HTTP only |
| services | `backend/app/services/` | repository, core | adapters: Ollama, TTS, Telegram |
| repository | `backend/app/repository/` (+ `models/`) | core | the only DB access (SQLAlchemy) |
| core | `backend/app/core/` | standard library only | scheduler, phrases, redaction |

- **AI port:** core defines `PhraseGeneratorPort` (a `typing.Protocol`) in
  `core/phrases.py`. Core calls `phrase_for_event(event, generator)`; an adapter
  in `services/` (e.g. `OllamaPhraseGenerator`, week 3) implements the port.
  Tests use `FakePhraseGenerator` (`backend/tests/fakes.py`).
- **Guardrail at the boundary:** `phrase_for_event` passes every message through
  `redact_secrets` before it reaches any generator.
- **Enforced, not just documented:** import-linter contracts in `pyproject.toml`
  (`lint-imports` in `make check`) fail the build if core imports the DB,
  services, api, FastAPI, SQLAlchemy or pydantic, or if a layer imports upward.

## Consequences

- Core stays deterministic and fast to test (no network, DB or model needed).
- Swapping Ollama for a cloud model, or SQLite for Postgres, touches only an
  adapter or the repository, never core.
- The privacy rule (kids' data only to local Ollama) has one place to enforce:
  the adapter wiring in `services/`.
- Cost: a little more code (ports, fakes, wiring) than calling libraries directly.

## Rejected alternatives

1. **Call Ollama directly from the scheduler.** Simple at first, but couples
   timing logic to a network service: tests would need a running model or heavy
   mocks, failures in the LLM would break alarms, and there would be no single
   place to redact secrets or block cloud calls.
2. **One flat module with no layers.** Fast to start, but nothing stops SQL, HTTP
   and LLM code mixing with business rules; boundaries could not be checked
   automatically and every change would risk the privacy guarantees.
