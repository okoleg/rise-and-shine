# HW1 Session Note — Week 1 Skeleton

## Prompt used

```
Read README.md and AGENTS.md first. Follow AGENTS.md strictly.

Goal: build the minimal Week 1 skeleton for Rise & Shine — nothing more.

Use the Explore → Plan → Execute → Verify cycle:

1. EXPLORE: read the repo and summarize what exists.
2. PLAN: propose a short numbered plan and the exact list of dependencies you want to add. WAIT for my approval before writing code.
3. EXECUTE (after approval), only this:
   - Backend with uv: FastAPI app with GET /health returning {"status": "ok"}
   - SQLAlchemy + SQLite connection, one Kid model, one repository with get_all_kids(), Alembic initialized with the first migration
   - Frontend: Vite + React + TypeScript app with an empty Dashboard page
   - Dev tools: ruff, mypy, pytest
   - Makefile with `make check` running ruff, mypy and pytest (stop on first failure)
   - One smoke test: GET /health returns 200 and {"status": "ok"}
   - .gitignore including .env
4. VERIFY: run `make check` yourself, fix anything failing, and show me the final green output.

Rules: no features beyond this list, no extra dependencies without asking, surgical changes only. Do not touch README.md or AGENTS.md unless I approve.
```

## Explore summary

The repo had a single commit with only `README.md`; there was no `AGENTS.md`. The user then supplied the README and AGENTS.md content, which were committed as part of this work (approved).

## Plan agreed with the agent

1. Create branch `claude/hw1-skeleton`.
2. Backend (uv, `pyproject.toml` at repo root) following the AGENTS.md folder map:
   - `backend/app/main.py` — FastAPI app; `backend/app/api/health.py` — `GET /health` → `{"status": "ok"}`
   - `backend/app/db.py` — SQLAlchemy engine/session for SQLite (`sqlite:///./rise_and_shine.db`, overridable via `DATABASE_URL`)
   - `backend/app/models/kid.py` — `Kid` model (`id`, `name`)
   - `backend/app/repository/kids.py` — `get_all_kids(session) -> list[Kid]`
3. Alembic initialized in `backend/migrations/`, wired to the models' metadata, first migration creates the `kids` table.
4. Smoke test `backend/tests/test_health.py`.
5. Frontend `frontend/` from the Vite `react-ts` template, demo content stripped to an empty `src/pages/Dashboard.tsx`.
6. `Makefile` — `make check` runs ruff → mypy → pytest, stopping on first failure.
7. `.gitignore` incl. `.env`, venv/caches, `*.db`, `node_modules/`, `frontend/dist/`.
8. Run `make check`, fix failures.
9. Write this note, commit, push, open a PR.

Dependencies:
- Backend runtime: `fastapi[standard]` (includes uvicorn and the `fastapi dev` CLI used in AGENTS.md), `sqlalchemy`, `alembic`
- Backend dev: `ruff`, `mypy`, `pytest`, `httpx` (needed by FastAPI's `TestClient`)
- Frontend: only what the Vite `react-ts` template ships (`react`, `react-dom`, `vite`, `typescript`, `@vitejs/plugin-react`, `@types/*`, and `oxlint` — the current template's linter, in place of ESLint)

## Verification

The first run failed on ruff import-style rules in Alembic's generated files; fixed with `ruff check --fix`, then:

```
$ make check
uv run ruff check .
All checks passed!
uv run mypy backend
Success: no issues found in 17 source files
uv run pytest
============================= test session starts ==============================
platform linux -- Python 3.13.18, pytest-9.2.0, pluggy-1.7.0
rootdir: /home/user/rise-and-shine
configfile: pyproject.toml
testpaths: backend/tests
plugins: anyio-4.16.0
collected 1 item

backend/tests/test_health.py .                                           [100%]

============================== 1 passed in 0.71s ===============================
```
