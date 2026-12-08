.PHONY: check

check:
	uv run ruff check .
	uv run ruff check --select S .
	uv run mypy backend
	uv run lint-imports
	uv run pytest
