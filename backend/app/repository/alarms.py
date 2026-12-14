from sqlalchemy import select
from sqlalchemy.orm import Session

from backend.app.models import Alarm


def get_alarms_for_kid(session: Session, kid_id: int) -> list[Alarm]:
    query = select(Alarm).where(Alarm.kid_id == kid_id).order_by(Alarm.time, Alarm.id)
    return list(session.scalars(query))
