"""The user's settings file: the chosen connection, its agent model and where registration runs
(``~/.langslice/settings.json``)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from langslice.providers.table import PROVIDERS, provider

logger = logging.getLogger(__name__)

SETTINGS_ENV = "LANGSLICE_SETTINGS"
SETTINGS_FILE = "settings.json"
VERSION = 1
_OFF = frozenset({"", "0", "off", "false", "no", "none"})
CONNECTIONS: tuple[str, ...] = tuple(item.name for item in PROVIDERS)
REASONING: tuple[str, ...] = ("low", "medium", "high", "xhigh", "max")


def settings_file() -> Path | None:
    """The settings file, or None when settings are off."""
    value = os.environ.get(SETTINGS_ENV)
    if value is None:
        return Path.home() / ".langslice" / SETTINGS_FILE
    if value.strip().lower() in _OFF:
        return None
    return Path(value).expanduser()


def empty() -> dict[str, Any]:
    return {"version": VERSION, "connection": None, "agent": {}}


def read() -> dict[str, Any]:
    """The settings, cleaned: an unknown connection or effort, or an unreadable file, reads as
    unset."""
    out = empty()
    path = settings_file()
    if path is None or not path.exists():
        return out
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError("not a JSON object")
    except (OSError, ValueError) as exc:
        logger.warning("The settings file %s could not be read (%s); using none.", path, exc)
        return out
    if doc.get("connection") in CONNECTIONS:
        out["connection"] = doc["connection"]
    agent = doc.get("agent")
    for connection, entry in agent.items() if isinstance(agent, dict) else ():
        if connection not in CONNECTIONS or not isinstance(entry, dict):
            continue
        model = entry.get("model")
        reasoning = entry.get("reasoning")
        out["agent"][connection] = {
            "model": model.strip() if isinstance(model, str) and model.strip() else None,
            "reasoning": reasoning if reasoning in REASONING else None,
        }
    return out


def model_string(connection: str, name: str) -> str:
    """*name* (a model id or a ``--model`` string) as ``linear run --model`` takes it for
    *connection*."""
    return provider(connection).model_string(name)


def agent_choice(settings: dict[str, Any] | None = None) -> tuple[str, str | None] | None:
    """``(model, reasoning)`` for ``langslice linear run`` from the chosen connection's saved entry,
    or None."""
    settings = read() if settings is None else settings
    connection = settings.get("connection")
    if connection not in CONNECTIONS:
        return None
    entry = settings.get("agent", {}).get(connection) or {}
    if not entry.get("model"):
        return None
    return model_string(connection, entry["model"]), entry.get("reasoning")
