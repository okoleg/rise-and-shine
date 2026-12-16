import os
import sqlite3
from typing import Any

import sqlite_vec
from sqlalchemy import Engine, create_engine, event
from sqlalchemy.orm import sessionmaker

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./rise_and_shine.db")


def configure_sqlite(engine: Engine) -> Engine:
    """Every SQLite connection: enforce foreign keys and load sqlite-vec."""
    if engine.dialect.name != "sqlite":
        return engine

    @event.listens_for(engine, "connect")
    def _on_connect(dbapi_connection: Any, _record: Any) -> None:
        connection: sqlite3.Connection = dbapi_connection
        connection.execute("PRAGMA foreign_keys = ON")
        connection.enable_load_extension(True)
        sqlite_vec.load(connection)
        connection.enable_load_extension(False)

    return engine


def make_engine(url: str = DATABASE_URL) -> Engine:
    return configure_sqlite(create_engine(url))


engine = make_engine()
SessionLocal = sessionmaker(bind=engine)
