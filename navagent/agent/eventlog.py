"""Structured run events: passed to a listener and, if wanted, one JSON object per line in a file."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable


class EventLog:
    def __init__(
        self, log_dir: Path | None = None, run_id: str = "run", listener: Callable[[dict], None] | None = None
    ) -> None:
        self.run_id = run_id
        self.listener = listener
        self.seq = 0
        self.path: Path | None = None
        self._fh = None
        if log_dir is not None:
            try:
                log_dir.mkdir(parents=True, exist_ok=True)
                self.path = log_dir / f"{run_id}.jsonl"
                self._fh = open(self.path, "a", encoding="utf-8")
            except OSError:
                self.path, self._fh = None, None  # logging must never break a run

    def __call__(self, event: str, **data: Any) -> None:
        self.seq += 1
        record = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "run_id": self.run_id,
            "seq": self.seq,
            "event": event,
            **data,
        }
        if self._fh is not None:
            try:
                self._fh.write(json.dumps(record, default=str) + "\n")
                self._fh.flush()
            except OSError:
                pass
        if self.listener is not None:
            self.listener(record)

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None


def trim(value: Any, limit: int = 600) -> Any:
    """Shorten long strings/lists for the log without losing their shape."""
    if isinstance(value, str):
        return value if len(value) <= limit else value[:limit] + "..."
    if isinstance(value, list) and len(value) > 12:
        return [trim(v, limit) for v in value[:12]] + [f"... {len(value) - 12} more"]
    if isinstance(value, list):
        return [trim(v, limit) for v in value]
    if isinstance(value, dict):
        return {k: trim(v, limit) for k, v in value.items()}
    return value
