"""The reply a registration agent reads: the tool's answer without its provenance.

A tool's full answer serves scripts and the job's records: every row carries
the files, digests, settings and engine settings it was made with, every
picture its caption, and a write repeats the whole order of the stack. An
agent re-reads every reply on every turn, so in a long run those copies fill
most of its context while it needs none of them to judge the next step.
:func:`lean_reply` keeps what the agent acts on (what was written, where, by
how much, flags, refusals, picture numbers) and drops the rest; the full
answer is saved in the job folder for scripts and people.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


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
    copy of the status table, ``mark_damage``'s copy of the note the agent
    just wrote). ``images_attached`` counts pictures the agent can see. A
    ``shared_row_keys`` text every row of a list repeats word for word (the
    orientation message of each section flipped) is said once, at the top.
    A row's mapping that only repeats part of the reply's own mapping under
    the same key (a fit's ``settings``) is said
    once, at the top. Empty values (None, an empty list or mapping) below the
    top say nothing and are dropped; a top-level empty value can be an answer
    and stays. Numbers keep ``decimals`` places: a thousandth of a millimetre
    or a degree is below anything a picture can show. ``defaults`` are
    left out where a value equals them (a section not flipped, not mirrored,
    not damaged, not turned): what is not said is the default. An in-plane
    transform is one line of text (:func:`transform_line`), a displacement
    another (:func:`displacement_line`), not a mapping of named numbers; and
    a row whose section is drawn in the reply's pictures leaves its transform
    out, since the picture's caption shows it.

    A fit (``fit_tools``) answered without pictures says what it wrote and
    that nobody has looked at it (``unseen``), and none of its numbers
    (``result_keys``): a transform or a displacement cannot tell a fit that
    landed from one millimetres off, and numbers to reason about stand in
    for the look that can. A reply's ``settings`` keep only what LangSlice
    chose for the call (``resolved_suffix``: ``nissl`` resolved to
    ``template``), not the arguments the agent passed.

    A stack table (``table_tools``: ``status``) names each section's
    transform and warp by their kind only (``elastix``, ``fireants_syn``):
    how a warp was configured does not help judge it, and the overlay, not a
    transform's numbers, says whether a section sits right. ``damaged``
    goes where ``damaged_regions`` already says it.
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
    picture_text_keys: frozenset[str] = frozenset({"caption", "images_attached"})
    shared_row_keys: frozenset[str] = frozenset({"message"})
    stack_keys: frozenset[str] = frozenset({"order", "changed"})
    tool_keys: Mapping[str, frozenset[str]] = field(
        default_factory=lambda: {
            "submit": frozenset({"rows"}),
            "mark_damage": frozenset({"note"}),
        }
    )
    fit_tools: frozenset[str] = frozenset(
        {
            "elastix_affine",
            "fireants_syn",
            "stalign_lddmm",
            "spomialign",
            "emlddmm_stack",
            "interactive_transform",
            "landmark_triangulation",
        }
    )
    result_keys: frozenset[str] = frozenset(
        {"transform", "displacement_mm", "step_displacement_mm", "fold_fraction"}
    )
    table_tools: frozenset[str] = frozenset({"status"})
    unseen: str = "written, not yet looked at: look at these sections before relying on the fit"
    resolved_suffix: str = "_resolved"
    decimals: int = 3
    defaults: Mapping[str, object] = field(
        default_factory=lambda: {
            "flip": False,
            "mirrored": False,
            "damaged": False,
            "rotation_deg": 0,
            "position_source": "written",
        }
    )


RULES = LeanRules()


TRANSFORM_KEYS = frozenset(
    {"rotation_deg", "scale_x", "scale_y", "translate_x_mm", "translate_y_mm"}
)


def transform_line(transform: Mapping[str, Any]) -> str:
    """An in-plane transform as one line: its kind, rotation, scales, shifts
    and shear, and "mirrored" when it is."""
    kind = transform.get("kind")
    line = (
        (f"{kind}: " if kind else "")
        + f"rot {transform['rotation_deg']:.1f}, "
        + f"scale {transform['scale_x']:.3f}/{transform['scale_y']:.3f}, "
        + f"shift {transform['translate_x_mm']:+.2f}/{transform['translate_y_mm']:+.2f} mm"
    )
    shear = transform.get("shear")
    if shear:
        line += f", shear {shear:+.3f}"
    if transform.get("mirrored"):
        line += ", mirrored"
    return line


def displacement_line(displacement: Mapping[str, Any]) -> str:
    """A warp's displacement summary as one line, in mm."""
    return f"median {displacement['median']:.2f}, max {displacement['max']:.2f} mm"


def _shown(body: Mapping[str, Any]) -> frozenset[str]:
    pictures = body.get("pictures")
    if not isinstance(pictures, list):
        return frozenset()
    captions = [str(p.get("caption", "")) for p in pictures if isinstance(p, dict)]
    return frozenset(caption.split(" ", 1)[0] for caption in captions if caption)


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
    shown: frozenset[str]
    blind: bool
    table: bool

    def dropped(self, key: str) -> bool:
        return key in self.rules.provenance_keys or key in self.rules.picture_text_keys

    def defaulted(self, key: str, item: object) -> bool:
        return key in self.rules.defaults and item == self.rules.defaults[key]

    def lean(self, value: Any) -> Any:
        if isinstance(value, dict):
            if TRANSFORM_KEYS <= value.keys():
                return transform_line(value)
            if value.keys() == {"median", "max"}:
                return displacement_line(value)
            drawn = value.get("id") in self.shown
            kept: dict[str, Any] = {}
            for key, item in value.items():
                if self.dropped(key) or _repeats(item, self.top.get(key)):
                    continue
                if self.defaulted(key, item) or (drawn and key == "transform"):
                    continue
                if self.blind and key in self.rules.result_keys:
                    continue
                if key == "damaged" and value.get("damaged_regions"):
                    continue
                if self.table and isinstance(item, dict) and key in ("transform", "deformation"):
                    kind = item.get("kind") or item.get("method")
                    if kind:
                        kept[key] = kind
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
    blind = tool in rules.fit_tools and not body.get("pictures")
    table = tool in rules.table_tools
    leaning = _Leaning(top, rules, names or {}, _shown(body), blind, table)
    lean: dict[str, Any] = {}
    for key, item in top.items():
        if leaning.dropped(key):
            continue
        leaned = leaning.lean(item)
        lean[key] = leaned if not _empty(leaned) or _empty(item) else item
    settings = lean.pop("settings", None)
    if isinstance(settings, dict):
        chosen = {k: v for k, v in settings.items() if k.endswith(rules.resolved_suffix)}
        if chosen:
            lean["settings"] = chosen
    for item in list(lean.values()):
        if isinstance(item, list):
            lean.update(_said_once(item, rules.shared_row_keys))
    if blind:
        lean["seen"] = rules.unseen
    return lean


def _said_once(rows: list[Any], keys: frozenset[str]) -> dict[str, Any]:
    """Take out of *rows* each of *keys* whose text every row repeats; return
    those texts, to be said once."""
    said: dict[str, Any] = {}
    mappings = [row for row in rows if isinstance(row, dict)]
    if len(mappings) < 2 or len(mappings) != len(rows):
        return said
    for key in keys:
        values = {row.get(key) for row in mappings}
        if len(values) == 1 and isinstance(text := next(iter(values)), str):
            for row in mappings:
                row.pop(key)
            said[key] = text
    return said


def save_full_reply(folder: Path, tool: str, body: Any) -> Path:
    """Save *body*, the tool's full answer, as the next numbered file in
    *folder* (``logs/replies`` of a job); return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    number = sum(1 for _ in folder.glob("*.json")) + 1
    path = folder / f"{number:05d}_{tool}.json"
    path.write_text(json.dumps(body, default=str, indent=1), encoding="utf-8")
    return path
