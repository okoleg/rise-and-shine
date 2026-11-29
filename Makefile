.PHONY: check

check:
	uv run ruff check .
	uv run mypy backend
	uv run pytest
