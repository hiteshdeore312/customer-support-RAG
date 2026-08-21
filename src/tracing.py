import json
import time
from pathlib import Path
from . import config


class Tracer:
    """Appends one JSON object per event to a .jsonl log file.
    Never logs secrets (API keys are never passed into any event dict)."""

    def __init__(self, path: str = config.LOG_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, event_type: str, **fields):
        record = {"ts": time.time(), "event": event_type, **fields}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str) + "\n")
        return record
