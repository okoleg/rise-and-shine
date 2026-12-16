from sqlalchemy import Boolean, ForeignKey, String
from sqlalchemy.orm import Mapped, mapped_column

from backend.app.models.base import Base


class Alarm(Base):
    __tablename__ = "alarms"

    id: Mapped[int] = mapped_column(primary_key=True)
    kid_id: Mapped[int] = mapped_column(ForeignKey("kids.id"), index=True)
    time: Mapped[str] = mapped_column(String(5))  # "HH:MM"
    message: Mapped[str] = mapped_column(String(500), default="")
    # Comma-separated weekdays, 0=Mon..6=Sun; empty = every day.
    repeat_days: Mapped[str] = mapped_column(String(20), default="")
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
