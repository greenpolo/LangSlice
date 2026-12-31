"""What the agent's words point at, so the viewer can show it."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from langslice.core.atlas.ontology import structure_table

if TYPE_CHECKING:
    from langslice.core.atlas.atlas import BrainAtlas

COMMON_WORDS: dict[str, tuple[str, ...]] = {
    "hippocampus": ("HIP",),
    "hippocampal": ("HIP",),
    "dentate gyrus": ("DG",),
    "cortex": ("Isocortex",),
    "cortical": ("Isocortex",),
    "neocortex": ("Isocortex",),
    "ventricle": ("VS",),
    "ventricles": ("VS",),
    "lateral ventricle": ("VL",),
    "third ventricle": ("V3",),
    "fourth ventricle": ("V4",),
    "aqueduct": ("AQ",),
    "cerebellum": ("CB",),
    "cerebellar": ("CB",),
    "striatum": ("STR",),
    "caudoputamen": ("CP",),
    "thalamus": ("TH",),
    "hypothalamus": ("HY",),
    "midbrain": ("MB",),
    "pons": ("P",),
    "pontine": ("P",),
    "medulla": ("MY",),
    "olfactory bulb": ("MOB",),
    "olfactory bulbs": ("MOB",),
    "corpus callosum": ("ccb", "ccg", "ccs"),
    "callosum": ("ccb", "ccg", "ccs"),
    "fornix": ("fx",),
    "fimbria": ("fi",),
    "septum": ("LS",),
    "habenula": ("MH", "LH"),
    "amygdala": ("CTXsp",),
    "superior colliculus": ("SCs", "SCm"),
    "inferior colliculus": ("IC",),
    "white matter": ("fiber tracts",),
}

STOP_ACRONYMS = frozenset(
    {
        "A",
        "I",
        "AN",
        "AS",
        "AT",
        "BE",
        "DO",
        "GO",
        "IN",
        "IS",
        "IT",
        "NO",
        "OF",
        "ON",
        "OR",
        "SO",
        "TO",
        "UP",
        "US",
        "ME",
        "MY",
        "OK",
        "VS",
    }
)
MIN_NAME = 5
MIN_KEY = 3
MAX_REGIONS = 6
MAX_SECTIONS = 24
SEPARATORS = re.compile(r"[_\-.]")
PARAGRAPHS = re.compile(r"\n\s*\n")
NUMBER_RUN = r"\d{1,3}(?:\s*(?:-|–|to)\s*\d{1,3})?"
ORDER_WORDS = re.compile(
    rf"\b(?:slices?|sections?)\s+({NUMBER_RUN}(?:\s*(?:,|and|&)\s*{NUMBER_RUN})*)",
    re.IGNORECASE,
)
NUMBERED_NAME = re.compile(r"(?:slice|section|sec)[_\-]?0*(\d+)", re.IGNORECASE)
RANGE = re.compile(r"(\d{1,3})(?:\s*(?:-|–|to)\s*(\d{1,3}))?")
MILLIMETRES = re.compile(r"(?<![\w.])(-?\d{1,2}(?:\.\d{1,3})?)\s?mm\b")
PITCH = re.compile(r"\bpitch\D{0,12}?(-?\d{1,2}(?:\.\d{1,2})?)\s?°?", re.IGNORECASE)
YAW = re.compile(r"\byaw\D{0,12}?(-?\d{1,2}(?:\.\d{1,2})?)\s?°?", re.IGNORECASE)
ANGLE_WORDS = re.compile(
    r"\b(?:pitch|yaw|oblique|obliquely|tilt|tilted|cutting angles?|cutting plane)\b", re.IGNORECASE
)


@dataclass(frozen=True)
class Pointed:
    """What one text points at: sections (ids, stack order), region acronyms, places in mm and the
    cutting angles it names (None for an angle it does not); *angled* when it names any angle.
    *region_words* are the words of the text that named the regions, as written, and
    *region_names* the regions' names in the atlas, both in the order of *regions*."""

    sections: list[str]
    regions: list[str]
    positions_mm: list[float]
    pitch: float | None
    yaw: float | None
    angled: bool
    region_words: list[str]
    region_names: list[str]


def first_paragraph(text: str) -> str:
    """The words the viewer's bubble shows of a message: its first paragraph."""
    return next((block for block in PARAGRAPHS.split(text) if block.strip()), "")


def pointed(text: str, section_ids: Sequence[str], atlas: BrainAtlas | None) -> Pointed:
    """Read what *text* points at among a job's sections and its atlas (None reads no regions)."""
    sections = _sections(text, tuple(section_ids))
    named = _regions(text, _lexicon(id(atlas), atlas)) if atlas is not None else {}
    names = _names(id(atlas), atlas) if atlas is not None else {}
    regions = list(named)
    places = [float(v) for v in MILLIMETRES.findall(text)]
    angled = ANGLE_WORDS.search(text) is not None
    return Pointed(
        sections,
        regions,
        places,
        _angle(PITCH, text),
        _angle(YAW, text),
        angled,
        [named[acronym] for acronym in regions],
        [names.get(acronym, acronym) for acronym in regions],
    )


def _angle(pattern: re.Pattern[str], text: str) -> float | None:
    found = pattern.search(text)
    return float(found.group(1)) if found else None


def _sections(text: str, ids: tuple[str, ...]) -> list[str]:
    """The sections *text* names, in stack order."""
    named: set[str] = set()
    for key, section in _section_keys(ids).items():
        if re.search(rf"(?<![A-Za-z0-9]){re.escape(key)}(?![A-Za-z0-9])", text, re.IGNORECASE):
            named.add(section)
    numbered = _numbered(ids)
    for listed in ORDER_WORDS.findall(text):
        for first, last in RANGE.findall(listed):
            low = int(first)
            high = int(last) if last else low
            for number in range(low, min(high, low + MAX_SECTIONS) + 1):
                if numbered:
                    named.update(numbered.get(number, ()))
                elif 1 <= number <= len(ids):
                    named.add(ids[number - 1])
    return [section for section in ids if section in named][:MAX_SECTIONS]


@lru_cache(maxsize=8)
def _numbered(ids: tuple[str, ...]) -> dict[int, tuple[str, ...]]:
    """The sections whose file names number them ("slice12"), by that number; empty otherwise."""
    out: dict[int, list[str]] = {}
    for section in ids:
        found = NUMBERED_NAME.search(PurePosixPath(section).stem)
        if found:
            out.setdefault(int(found.group(1)), []).append(section)
    return {number: tuple(sections) for number, sections in out.items()}


@lru_cache(maxsize=8)
def _section_keys(ids: tuple[str, ...]) -> dict[str, str]:
    """Every name a section is called by: its stem, and each run of its parts with a digit."""
    owners: dict[str, set[str]] = {}
    for section in ids:
        stem = PurePosixPath(section).stem
        parts = [part for part in SEPARATORS.split(stem) if part]
        keys = {stem.lower()}
        for size in (1, 2, 3):
            for start in range(len(parts) - size + 1):
                run = parts[start : start + size]
                key = "_".join(run)
                if any(ch.isdigit() for ch in key) and len(key) >= MIN_KEY:
                    keys.add(key.lower())
        for key in keys:
            owners.setdefault(key, set()).add(section)
    return {key: next(iter(found)) for key, found in owners.items() if len(found) == 1}


@lru_cache(maxsize=4)
def _lexicon(_key: int, atlas: BrainAtlas) -> tuple[tuple[str, str, bool], ...]:
    """``(phrase, acronym, by acronym)`` for every name the atlas's regions go by, longest first."""
    table = structure_table(atlas)
    acronyms = {str(record["acronym"]) for record in table.values()}
    entries: list[tuple[str, str, bool]] = []
    for record in table.values():
        acronym, name = str(record["acronym"]), str(record["name"])
        if len(name) >= MIN_NAME:
            entries.append((name.lower(), acronym, False))
        if acronym not in STOP_ACRONYMS and len(acronym) >= 2 and any(c.isupper() for c in acronym):
            entries.append((acronym, acronym, True))
    for word, wanted in COMMON_WORDS.items():
        for acronym in wanted:
            if acronym in acronyms:
                entries.append((word, acronym, False))
    entries.sort(key=lambda entry: -len(entry[0]))
    return tuple(entries)


@lru_cache(maxsize=4)
def _names(_key: int, atlas: BrainAtlas) -> dict[str, str]:
    """Every region's name in the atlas, by its acronym."""
    return {str(r["acronym"]): str(r["name"]) for r in structure_table(atlas).values()}


def _regions(text: str, lexicon: Iterable[tuple[str, str, bool]]) -> dict[str, str]:
    """The regions *text* names, in order, each with the words that named it first; a phrase
    inside a longer one found does not count."""
    lowered = text.lower()
    taken: list[tuple[int, int]] = []
    found: list[tuple[int, str, str]] = []
    for phrase, acronym, exact in lexicon:
        haystack = text if exact else lowered
        for match in re.finditer(rf"(?<![A-Za-z0-9]){re.escape(phrase)}(?![A-Za-z0-9])", haystack):
            span = match.span()
            if any(a <= span[0] and span[1] <= b for a, b in taken):
                continue
            taken.append(span)
            found.append((span[0], acronym, text[span[0] : span[1]]))
    words: dict[str, str] = {}
    for _at, acronym, said in sorted(found):
        words.setdefault(acronym, said)
    return dict(list(words.items())[:MAX_REGIONS])
