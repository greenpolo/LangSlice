"""The reply a registration agent reads: the tool's answer without its provenance.

A tool's full answer serves scripts and the job's records: every row carries
the files, digests, settings and engine settings it was made with, every
picture its caption, and a write repeats the whole order of the stack. An
agent re-reads every reply on every turn, so in a long run those copies fill
most of its context while it needs none of them to judge the next step.
:func:`lean_reply` keeps what the agent acts on (what was written, where, by
how much, flags, refusals, picture numbers) and drops the rest; the full
answer is saved in the job folder and the lean one names that file.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

FULL_REPLY_KEY = "full_reply"


@dataclass(frozen=True)
class LeanRules:
    """What a lean reply leaves out.

    ``provenance_keys`` are dropped wherever they appear: how a result was
    made (its input files and digests, engine settings, calibration, run
    time, cache use) and the agent's own damage notes, which the job keeps in
    its records. ``picture_text_keys`` are dropped too: a picture's caption is
    written into the picture itself. ``stack_keys`` are dropped from the top
    of a reply: the whole stack's order and the full status rows of the
    sections a write changed, which ``status`` gives on request;
    ``tool_keys`` name what else one tool's reply leaves out (``submit``'s
    copy of the status table). A row's mapping that only repeats part of the
    reply's own mapping under the same key (a fit's ``settings``) is said
    once, at the top. Empty values (None, an empty list or mapping) below the
    top say nothing and are dropped; a top-level empty value can be an answer
    and stays. Numbers keep ``decimals`` places: a thousandth of a millimetre
    or a degree is below anything a picture can show.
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
    picture_text_keys: frozenset[str] = frozenset({"caption"})
    stack_keys: frozenset[str] = frozenset({"order", "changed"})
    tool_keys: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: {"submit": frozenset({"rows"})}
    )
    decimals: int = 3


RULES = LeanRules()


def _empty(value: object) -> bool:
    return value is None or (isinstance(value, (list, dict)) and not value)


def _repeats(item: object, said: object) -> bool:
    return (
        isinstance(item, dict)
        and isinstance(said, dict)
        and all(key in said and said[key] == value for key, value in item.items())
    )


@dataclass(frozen=True)
class _Leaning:
    """One reply's leaning: its top level, the rules and the section names."""

    top: dict[str, Any]
    rules: LeanRules
    names: Mapping[str, str]

    def dropped(self, key: str) -> bool:
        return key in self.rules.provenance_keys or key in self.rules.picture_text_keys

    def lean(self, value: Any) -> Any:
        if isinstance(value, dict):
            kept: dict[str, Any] = {}
            for key, item in value.items():
                if self.dropped(key) or _repeats(item, self.top.get(key)):
                    continue
                leaned = self.lean(item)
                if not _empty(leaned):
                    kept[self.names.get(key, key)] = leaned
            return kept
        if isinstance(value, list):
            return [self.lean(item) for item in value]
        if isinstance(value, str):
            return self.names.get(value, value)
        if isinstance(value, float):
            return round(value, self.rules.decimals)
        return value


def lean_reply(
    body: Any,
    *,
    tool: str = "",
    names: Mapping[str, str] | None = None,
    rules: LeanRules = RULES,
) -> Any:
    """Return *body*, *tool*'s answer, as an agent reads it (:class:`LeanRules`).

    *names* maps each section's filename to the short name the agent reads
    and the tools accept (:meth:`langslice.core.stack.stack.Stack.short_names`).
    A body that is not a mapping is returned as it is.
    """
    if not isinstance(body, dict):
        return body
    left_out = rules.stack_keys | rules.tool_keys.get(tool, frozenset())
    top = {key: item for key, item in body.items() if key not in left_out}
    leaning = _Leaning(top, rules, names or {})
    lean: dict[str, Any] = {}
    for key, item in top.items():
        if leaning.dropped(key):
            continue
        leaned = leaning.lean(item)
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
