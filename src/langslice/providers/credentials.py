"""The built-in agent's model keys, loaded only where a model runs (:func:`load_credentials`)."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any

import dotenv

from langslice.providers.table import KEY_PROVIDERS

logger = logging.getLogger(__name__)

_KEY_ENV = {p.name: p.key_env for p in KEY_PROVIDERS}


def _credentials_path() -> Path:
    return Path.home() / ".langslice" / "provider_credentials.json"


def _read_saved() -> dict[str, Any]:
    """The saved-key file as written; ``ValueError`` when it cannot be read as a JSON object."""
    path = _credentials_path()
    if not path.exists():
        return {}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(doc, dict):
            raise ValueError
        return doc
    except (OSError, ValueError) as exc:
        raise ValueError(
            "Saved API-key settings could not be read. Check the settings file."
        ) from exc


def _read_keys() -> dict[str, str]:
    """The saved keys of the providers this version knows; others are skipped with a warning."""
    keys: dict[str, str] = {}
    for provider, key in _read_saved().items():
        if provider in _KEY_ENV and isinstance(key, str) and key.strip():
            keys[provider] = key
        else:
            logger.warning(
                "Skipping the saved API-key entry %r: not a provider key this version uses.",
                provider,
            )
    return keys


def apply_saved_credentials() -> None:
    """Load saved keys into this worker, respecting explicit environment settings."""
    try:
        keys = _read_keys()
    except ValueError as exc:
        logger.warning("%s", exc)
        return
    for provider, key in keys.items():
        names = _KEY_ENV[provider]
        if not any(os.getenv(name, "").strip() for name in names):
            os.environ[names[0]] = key


def load_credentials() -> None:
    """The one place the model keys are loaded: a ``.env`` file's keys, then the keys saved in
    ``~/.langslice/provider_credentials.json``.

    An explicit environment setting wins. ``langslice linear run`` calls it; opening a job loads no
    key."""
    dotenv.load_dotenv()
    apply_saved_credentials()
