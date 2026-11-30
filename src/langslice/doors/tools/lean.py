"""The reply a registration agent reads: the tool's answer without its provenance.

A tool's full answer serves scripts and the job's records: every row carries
the files, digests, settings and engine settings it was made with, and a write
repeats the whole order of the stack. An agent re-reads every reply on every
turn, so in a long run those copies fill most of its context while it needs
none of them to judge the next step. :func:`lean_reply` keeps what the agent
acts on (what was written, where, by how much, flags, refusals, pictures) and
drops the rest; the full answer is saved in the job folder and the lean one
names that file.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

FULL_REPLY_KEY = "full_reply"


@dataclass(frozen=True)
class LeanRules:
    """What a lean reply leaves out.

    ``provenance_keys`` are dropped wherever they appear: how a result was
    made (its input files and digests, engine settings, calibration, run
    time, cache use) and the agent's own damage notes, which the job keeps in
    its records. ``stack_keys`` are dropped from the top of a reply: the
    whole stack's order and the full status rows of the sections a write
    changed, which every write repeats and ``status`` gives on request. A
    row's mapping that only repeats part of the reply's own mapping under the
    same key (a fit's ``settings``) is said once, at the top. Empty values
    (None, an empty list or mapping) below the top say nothing and are
    dropped; a top-level empty value can be an answer and stays.
    """

    provenance_keys: frozenset[str] = frozenset(
        {
            "inputs",
            "engine_settings",
            "calibration",
            "runtime_s",
            "cached",
            "digest",
            "pivot",
            "steps",
            "damage_note",
        }
    )
    stack_keys: frozenset[str] = frozenset({"order", "changed"})


RULES = LeanRules()


def _empty(value: object) -> bool:
    return value is None or (isinstance(value, (list, dict)) and not value)


def _repeats(item: object, said: object) -> bool:
    return (
        isinstance(item, dict)
        and isinstance(said, dict)
        and all(key in said and said[key] == value for key, value in item.items())
    )


def _lean(value: Any, top: dict[str, Any], rules: LeanRules) -> Any:
    if isinstance(value, dict):
        kept: dict[str, Any] = {}
        for key, item in value.items():
            if key in rules.provenance_keys:
                continue
            if _repeats(item, top.get(key)):
                continue
            leaned = _lean(item, top, rules)
            if not _empty(leaned):
                kept[key] = leaned
        return kept
    if isinstance(value, list):
        return [_lean(item, top, rules) for item in value]
    return value


def lean_reply(body: Any, rules: LeanRules = RULES) -> Any:
    """Return *body* as an agent reads it (:class:`LeanRules`); a body that
    is not a mapping is returned as it is."""
    if not isinstance(body, dict):
        return body
    top = {key: item for key, item in body.items() if key not in rules.stack_keys}
    lean: dict[str, Any] = {}
    for key, item in top.items():
        if key in rules.provenance_keys:
            continue
        leaned = _lean(item, top, rules)
        lean[key] = leaned if not _empty(leaned) or _empty(item) else item
    return lean


def save_full_reply(folder: Path, tool: str, body: Any) -> Path:
    """Save *body*, the tool's full answer, as the next numbered file in
    *folder* (``logs/replies`` of a job); return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    number = sum(1 for _ in folder.glob("*.json")) + 1
    path = folder / f"{number:05d}_{tool}.json"
    path.write_text(json.dumps(body, default=str, indent=1), encoding="utf-8")
    return path
