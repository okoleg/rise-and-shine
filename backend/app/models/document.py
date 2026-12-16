from datetime import datetime

from sqlalchemy import DateTime, ForeignKey, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.base import Base

# The FTS5 (chunks_fts) and sqlite-vec (chunks_vec) virtual tables are created
# in the Alembic migration and accessed only from backend/app/repository/rag.py.


class Document(Base):
    __tablename__ = "documents"

    id: Mapped[int] = mapped_column(primary_key=True)
    source_uri: Mapped[str] = mapped_column(String(1000), unique=True)
    source_type: Mapped[str] = mapped_column(String(20))  # "file" | "youtube"
    topic: Mapped[str] = mapped_column(String(100), index=True)
    title: Mapped[str] = mapped_column(String(300))
    content_hash: Mapped[str] = mapped_column(String(64))  # SHA-256 hex
    embedding_model: Mapped[str] = mapped_column(String(100))
    indexed_at: Mapped[datetime] = mapped_column(DateTime)
    # NULL = shared facts for every kid; otherwise facts for one kid only.
    kid_id: Mapped[int | None] = mapped_column(ForeignKey("kids.id"), nullable=True)


class Chunk(Base):
    __tablename__ = "chunks"
    __table_args__ = (UniqueConstraint("doc_id", "chunk_index"),)

    id: Mapped[int] = mapped_column(primary_key=True)
    doc_id: Mapped[int] = mapped_column(
        ForeignKey("documents.id", ondelete="CASCADE"), index=True
    )
    chunk_index: Mapped[int] = mapped_column(Integer)
    content: Mapped[str] = mapped_column(Text)
    header: Mapped[str] = mapped_column(String(500))
