"""The user's settings file: the chosen connection, its agent model and where registration runs
(``~/.langslice/settings.json``)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

from langslice.providers.table import PROVIDERS, provider
from langslice.runtime.files import write_json_atomic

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


def write(settings: dict[str, Any]) -> dict[str, Any]:
    """Save *settings* (cleaned as :func:`read` does) whole, by a temporary file and a rename;
    returns them."""
    path = settings_file()
    if path is None:
        raise ValueError(f"Settings are off ({SETTINGS_ENV}).")
    clean = empty()
    if settings.get("connection") in CONNECTIONS:
        clean["connection"] = settings["connection"]
    for connection, entry in (settings.get("agent") or {}).items():
        if connection in CONNECTIONS and isinstance(entry, dict):
            model = entry.get("model")
            clean["agent"][connection] = {
                "model": model.strip() if isinstance(model, str) and model.strip() else None,
                "reasoning": entry.get("reasoning")
                if entry.get("reasoning") in REASONING
                else None,
            }
    write_json_atomic(path, clean, indent=1, permissions=0o600)
    return clean


def model_string(connection: str, name: str) -> str:
    """*name* (a model id or a ``--model`` string) as ``linear run --model`` takes it for
    *connection*."""
    return provider(connection).model_string(name)


def model_name(connection: str, model: str) -> str:
    """A ``--model`` string of *connection* as its bare model id."""
    return provider(connection).model_name(model)


def agent_models() -> dict[str, dict[str, Any]]:
    """Per connection, the agent models to offer (bare ids) and LangSlice's default (None for
    none)."""
    return {
        item.name: {"models": list(item.agent_models), "default": item.agent_default}
        for item in PROVIDERS
    }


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
