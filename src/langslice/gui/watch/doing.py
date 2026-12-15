"""What the agent is doing, in the window's words.

Two sources say it. The agent's own calls come from its transcript
(:mod:`.transcripts`): a script it writes or runs, a wait, a picture or file it
opens, each with the one-line description the agent gave a shell command. The
work LangSlice's engines and searches do, in a script or a tool, comes from the
brain's event log (``work_start``, ``work_step``, ``work_end``:
:mod:`langslice.library.activity`). Both become the viewer's calls, so its
quiet line and its pictures show them as they show LangSlice's tools: an
``activity`` the page animates, a ``title`` in plain words, the sections in play
and, for engine work, how many candidates are done.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import PurePosixPath

PICTURE_SUFFIXES = (".jpg", ".jpeg", ".png", ".webp", ".tif", ".tiff")
SCRIPT_RUN = re.compile(
    r"(?:python(?:\d[\d.]*)?(?:\.exe)?[\"']?\s+(?:-u\s+)?(?:-c\b|-\s|\S+\.py)|\bjob\s+\S+\s+python\b)"
)
SCRIPT_WRITE = re.compile(r"(?:cat|tee)\s+(?:-a\s+)?>?\s*\S+\.py|>\s*\S+\.py\s*<<")
WAITING = re.compile(r"(?:^|[;&|\s])(?:until|sleep|while)\b|\btail\s+-f\b|\bwait\b")
READING = re.compile(
    r"^\s*(?:cd\s+\S+\s*(?:;|&&)\s*)?(?:cat|head|tail|grep|ls|type|more|less|wc)\b"
)

ENGINE_TITLES = {
    "ElastixAffineRegistration": ("fit", "Fitting sections in plane with Elastix"),
    "ElastixBSplineRegistration": ("warp", "Warping sections with Elastix"),
    "FireantsSyNRegistration": ("warp", "Warping sections with FireANTs"),
    "FireantsGreedyRegistration": ("warp", "Warping sections with FireANTs"),
    "FireantsAffineRegistration": ("fit", "Fitting sections in plane with FireANTs"),
    "LDDMMRegistration": ("warp", "Warping sections with LDDMM"),
    "stalign": ("warp", "Warping sections with STalign"),
    "stalign_plane": ("search", "Finding each section's plane with STalign"),
    "spomialign": ("fit", "Fitting sections with SPOmiAlign"),
    "emlddmm": ("warp", "Fitting the whole stack with emlddmm"),
    "deepslice": ("search", "Placing sections with DeepSlice"),
    "stackfit.search_depths": ("search", "Searching each section's depth"),
    "stackfit.search_angles": ("search", "Comparing cutting angles"),
    "stackfit.refine_stack": ("search", "Refining the stack's angles and depths"),
    "stackfit.fit_at_planes": ("fit", "Fitting sections at candidate planes"),
}


@dataclass(frozen=True)
class Doing:
    """One thing the agent does, as the viewer shows it: ``activity`` is one of
    ``script`` (running one), ``writing`` (a script), ``waiting``, ``looking``
    (at a picture), ``reading``, ``stopping``, ``web``, ``shell``, ``fit``,
    ``warp`` and ``search``."""

    activity: str
    title: str


def gerund(words: str) -> str:
    """*words*, a command's description (``Run the depth search``), as what is
    going on (``Running the depth search``)."""
    first, _, rest = words.strip().partition(" ")
    if not first.isalpha() or not first[:1].isupper() or first.lower().endswith("ing"):
        return words.strip()
    verb = first.lower()
    stem = verb[2:] if verb.startswith("re") and len(verb) > 4 else verb
    doubled = len(stem) >= 3 and stem[-1] not in "aeiouwxy" and stem[-2] in "aeiou"
    doubled = doubled and stem[-3] not in "aeiou" and len(stem) <= 4
    if verb.endswith("ie"):
        done = verb[:-2] + "ying"
    elif verb.endswith("e") and not verb.endswith(("ee", "ye", "oe")):
        done = verb[:-1] + "ing"
    elif doubled:
        done = verb + verb[-1] + "ing"
    else:
        done = verb + "ing"
    return " ".join(part for part in (done.capitalize(), rest) if part)


def agent_doing(tool: str, words: str, path: str, command: str) -> Doing:
    """What one of the agent's own calls is (see the module text)."""
    said = gerund(words) if words else ""
    if tool == "Read":
        if PurePosixPath(path.replace("\\", "/")).suffix.lower() in PICTURE_SUFFIXES:
            return Doing("looking", said or "Looking at a picture")
        return Doing("reading", said or f"Reading {PurePosixPath(path.replace(chr(92), '/')).name}")
    if tool in ("Write", "Edit", "MultiEdit", "NotebookEdit"):
        if path.endswith(".py"):
            return Doing("writing", said or "Writing a script")
        return Doing("writing", said or "Writing a file")
    if tool in ("TaskOutput", "BashOutput"):
        return Doing("waiting", said or "Waiting for a script")
    if tool in ("TaskStop", "KillShell"):
        return Doing("stopping", said or "Stopping a script")
    if tool in ("WebSearch", "WebFetch"):
        return Doing("web", said or "Searching the web")
    if tool in ("Grep", "Glob"):
        return Doing("reading", said or "Searching files")
    if SCRIPT_RUN.search(command):
        return Doing("script", said or "Running a script")
    if WAITING.search(command):
        return Doing("waiting", said or "Waiting")
    if SCRIPT_WRITE.search(command):
        return Doing("writing", said or "Writing a script")
    if READING.search(command):
        return Doing("reading", said or "Reading files")
    return Doing("shell", said or "Running a command")


def engine_doing(engine: str) -> Doing:
    """What an engine or a search call is (:data:`ENGINE_TITLES`)."""
    activity, title = ENGINE_TITLES.get(engine, ("fit", f"Fitting sections with {engine}"))
    return Doing(activity, title)
