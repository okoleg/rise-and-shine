"""Generate one wake-up phrase for a sample kid against the configured LLM.

Run:  uv run python -m backend.scripts.demo_phrase
Uses local Ollama by default (LLM_BASE_URL=http://localhost:11434/v1).
Sample data lives in an in-memory SQLite DB; nothing is written to disk.
"""

import json
import logging
from dataclasses import asdict
from datetime import datetime

from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from backend.app.config import Settings
from backend.app.core.phrases import phrase_for_event
from backend.app.core.scheduler import AlarmEvent
from backend.app.models import Alarm, Base, Kid
from backend.app.services.llm.client import OpenAICompatiblePhraseGenerator
from backend.app.services.llm.tools import ToolRegistry


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("httpx2").setLevel(logging.WARNING)

    engine = create_engine("sqlite://")
    Base.metadata.create_all(engine)
    now = datetime.now().replace(second=0, microsecond=0)
    with Session(engine) as session:
        session.add_all(
            [
                Kid(id=1, name="Sam", interests="dinosaurs, space"),
                Kid(id=2, name="Mia", interests="football"),
                Alarm(kid_id=1, time=f"{now:%H:%M}", message="Time to get up, pancakes!"),
                Alarm(kid_id=1, time="12:30", message="Lunch time"),
            ]
        )
        session.commit()

        settings = Settings()
        generator = OpenAICompatiblePhraseGenerator(
            settings, tools=ToolRegistry(session, now.date())
        )
        event = AlarmEvent(1, "Sam", "Time to get up, pancakes!", now)
        result = phrase_for_event(
            event, generator, kid_id=1, other_kid_names=frozenset({"Mia"})
        )

    print(json.dumps(asdict(result), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
