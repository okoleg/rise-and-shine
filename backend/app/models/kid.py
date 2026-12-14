from sqlalchemy import String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.base import Base


class Kid(Base):
    __tablename__ = "kids"

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    # Comma-separated interests, e.g. "dinosaurs,space"; empty if unknown.
    interests: Mapped[str] = mapped_column(String(500), default="", server_default="")
