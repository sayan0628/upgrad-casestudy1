"""JSONL query log (logs/queries.jsonl) and escalation tickets.

The API key is never written. Two layers protect that:
  1. the pipeline never puts the key into a record;
  2. `redact()` removes the key value and any OpenRouter-style key pattern before writing.
"""
from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.config import ROOT

LOG_PATH = ROOT / "logs" / "queries.jsonl"
ESCALATION_DIR = ROOT / "data" / "escalations"
KEY_PATTERNS = [re.compile(r"sk-or-[A-Za-z0-9_-]{8,}"), re.compile(r"Bearer\s+[A-Za-z0-9._-]{8,}")]
REDACTED = "[REDACTED]"


def redact(obj: Any, secret: str | None = None) -> Any:
    if isinstance(obj, dict):
        return {k: redact(v, secret) for k, v in obj.items()}
    if isinstance(obj, list):
        return [redact(v, secret) for v in obj]
    if isinstance(obj, str):
        out = obj
        if secret:
            out = out.replace(secret, REDACTED)
        for pat in KEY_PATTERNS:
            out = pat.sub(REDACTED, out)
        return out
    return obj


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:8]}"


def log_record(record: dict, *, secret: str | None = None, path: Path = LOG_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = redact(record, secret)
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(safe, ensure_ascii=False, default=str) + "\n")


def write_escalation(payload: dict, *, secret: str | None = None,
                     directory: Path = ESCALATION_DIR) -> str:
    """Create a mock human-agent ticket with the transcript, sources and confidence."""
    directory.mkdir(parents=True, exist_ok=True)
    ticket_id = new_id("ESC")
    body = redact({"ticket_id": ticket_id, "created": now_iso(), **payload}, secret)
    (directory / f"{ticket_id}.json").write_text(json.dumps(body, indent=2, ensure_ascii=False, default=str),
                                                 encoding="utf-8")
    return ticket_id
