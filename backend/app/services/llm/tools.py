"""Read-only tools the model may call. Allowlist only; data via the repository."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date
from typing import Any

from pydantic import BaseModel, ValidationError
from sqlalchemy.orm import Session

from backend.app.core.scheduler import Alarm as AlarmDTO
from backend.app.repository.alarms import get_alarms_for_kid
from backend.app.repository.kids import get_kid

MAX_TOOL_OUTPUT_CHARS = 2000


class KidIdArgs(BaseModel):
    kid_id: int


def truncate(text: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return f"{text[:limit]}...[truncated {len(text) - limit} chars]"


def _error(message: str) -> str:
    return json.dumps({"error": message})


@dataclass(frozen=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    run: Callable[[Session, Any], dict[str, Any]]

    def spec(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.args_model.model_json_schema(),
            },
        }


def _kid_profile(session: Session, args: KidIdArgs) -> dict[str, Any]:
    kid = get_kid(session, args.kid_id)
    if kid is None:
        return {"error": f"kid {args.kid_id} not found"}
    interests = [i.strip() for i in kid.interests.split(",") if i.strip()]
    return {"name": kid.name, "interests": interests}


def _today_schedule(session: Session, args: KidIdArgs, today: date) -> dict[str, Any]:
    kid = get_kid(session, args.kid_id)
    if kid is None:
        return {"error": f"kid {args.kid_id} not found"}
    items = []
    for row in get_alarms_for_kid(session, args.kid_id):
        days = frozenset(int(d) for d in row.repeat_days.split(",") if d.strip())
        alarm = AlarmDTO(row.id, kid.name, row.time, row.message, days, row.enabled)
        if alarm.enabled and alarm.runs_on(today):
            items.append({"time": alarm.time, "message": alarm.message})
    return {"date": today.isoformat(), "items": items}


class ToolRegistry:
    """Allowlist of read-only tools; every failure becomes a structured error."""

    def __init__(self, session: Session, today: date) -> None:
        self._session = session
        self._tools = {
            tool.name: tool
            for tool in (
                Tool(
                    "get_kid_profile",
                    "Get a kid's name and interests.",
                    KidIdArgs,
                    _kid_profile,
                ),
                Tool(
                    "get_today_schedule",
                    "Get today's alarms and reminders for a kid.",
                    KidIdArgs,
                    lambda s, a: _today_schedule(s, a, today),
                ),
            )
        }

    def specs(self) -> list[dict[str, Any]]:
        return [tool.spec() for tool in self._tools.values()]

    def call(self, name: str, raw_arguments: str) -> str:
        tool = self._tools.get(name)
        if tool is None:
            return _error(f"unknown tool {name!r}; allowed: {sorted(self._tools)}")
        try:
            args = tool.args_model.model_validate_json(raw_arguments or "{}")
        except ValidationError as error:
            fields = sorted({str(e["loc"][0]) for e in error.errors() if e["loc"]})
            return _error(f"invalid arguments for {name}: check {fields or 'JSON'}")
        result = json.dumps(tool.run(self._session, args), ensure_ascii=False)
        return truncate(result)
