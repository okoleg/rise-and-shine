"""Shared fixtures: a real SQLite file with sqlite-vec, migrated by Alembic."""

from collections.abc import Iterator
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy.orm import Session

from backend.app.db import make_engine

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def rag_session(tmp_path: Path) -> Iterator[Session]:
    engine = make_engine(f"sqlite:///{tmp_path / 'rag.db'}")
    config = Config(str(ROOT / "alembic.ini"))
    with engine.begin() as connection:
        config.attributes["connection"] = connection
        command.upgrade(config, "head")
    with Session(engine) as session:
        yield session
    engine.dispose()
