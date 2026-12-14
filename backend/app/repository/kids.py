from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import Kid


def get_all_kids(session: Session) -> list[Kid]:
    return list(session.scalars(select(Kid).order_by(Kid.id)))


def get_kid(session: Session, kid_id: int) -> Kid | None:
    return session.get(Kid, kid_id)
