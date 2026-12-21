"""The models the Agents step offers: each agent program's, asked of the program when it is
installed (``GET projects/models``)."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from functools import cache
from typing import Any

from langslice.job.project import AGENT_PROGRAMS, AgentProgram

LIST_TIMEOUT_S = 30.0
REVIEW_MODEL = "sonnet"
EFFORTS = ("low", "medium", "high", "xhigh", "max")


@dataclass(frozen=True)
class Model:
    """One model an agent can be given: ``name`` as its program takes it, ``label`` for
    people, and the efforts it takes (none: its name carries one)."""

    name: str
    label: str
    efforts: tuple[str, ...] = ()


@dataclass(frozen=True)
class Program:
    """An agent program: ``command`` is what finds it installed, ``efforts`` those it takes
    with its own default model, and ``models`` those it offers. ``listed`` says the models
    came from the installed program; otherwise they are the ones it offered when LangSlice
    was released."""

    name: AgentProgram
    label: str
    command: str
    found: bool
    listed: bool
    efforts: tuple[str, ...]
    models: tuple[Model, ...]


Runner = Callable[..., subprocess.CompletedProcess[str]]

CLAUDE_MODELS = (
    Model("opus", "Opus", EFFORTS),
    Model("sonnet", "Sonnet", EFFORTS),
    Model("fable", "Fable", EFFORTS),
    Model("haiku", "Haiku", EFFORTS),
)
CODEX_EFFORTS = (*EFFORTS, "ultra")
CODEX_MODELS = (
    Model("gpt-6.3-astra", "GPT-6.3-Astra", (*CODEX_EFFORTS, "persistent")),
    Model("gpt-6.2-astra", "GPT-6.2-Astra", CODEX_EFFORTS),
    Model("gpt-6.2-sol", "GPT-6.2-Sol", CODEX_EFFORTS),
    Model("gpt-6.1-terra", "GPT-6.1 Terra", CODEX_EFFORTS),
    Model("gpt-6.1-sol", "GPT-6.1-Sol", CODEX_EFFORTS),
    Model("gpt-6-astra", "GPT-6-Astra", CODEX_EFFORTS),
    Model("gpt-6-sol", "GPT-6-Sol", CODEX_EFFORTS),
    Model("gpt-6-luna", "GPT-6-Luna", EFFORTS),
    Model("gpt-5.6-luna", "GPT-5.6-Luna", EFFORTS),
)
EFFORT_NAMES = {"low": "Low", "medium": "Medium", "high": "High", "xhigh": "XHigh"}
ANTIGRAVITY_MODELS = tuple(
    Model(f"{family}-{effort}", f"{label} ({EFFORT_NAMES[effort]})")
    for family, label, efforts in (
        ("gemini-4-neon", "Gemini 4 Neon", ("low", "medium", "high", "xhigh")),
        ("gemini-4-carbon", "Gemini 4 Carbon", ("low", "medium", "high")),
        ("gemini-4-hydrogen", "Gemini 4 Hydrogen", ("low", "medium", "high", "xhigh")),
        ("claude-opus-5-5", "Claude Opus 5.5", ("low", "medium", "high")),
        ("claude-sonnet-5-5", "Claude Sonnet 5.5", ("low", "medium", "high")),
    )
    for effort in efforts
)


def _codex_models(output: str) -> tuple[Model, ...]:
    """The models ``codex debug models`` lists for its picker."""
    listed: list[Model] = []
    for entry in json.loads(output).get("models", []):
        if entry.get("visibility") != "list":
            continue
        levels = entry.get("supported_reasoning_levels", [])
        efforts = tuple(str(level["effort"]) for level in levels if "effort" in level)
        listed.append(Model(str(entry["slug"]), str(entry.get("display_name", "")), efforts))
    return tuple(listed)


def _antigravity_models(output: str) -> tuple[Model, ...]:
    """The models ``agy models`` lists: one ``name<TAB>label`` line each."""
    rows = (line.split("\t", 1) for line in output.splitlines() if "\t" in line)
    return tuple(Model(name.strip(), label.strip()) for name, label in rows)


@dataclass(frozen=True)
class Source:
    """Where a program's models come from: the ``arguments`` after its command that list
    them, read by ``read``, and the ``fallback`` offered when it is not installed or
    cannot list them."""

    name: AgentProgram
    label: str
    command: str
    efforts: tuple[str, ...]
    fallback: tuple[Model, ...]
    arguments: tuple[str, ...] = ()
    read: Callable[[str], tuple[Model, ...]] | None = None


SOURCES = (
    Source("claude-code", "Claude Code", "claude", EFFORTS, CLAUDE_MODELS),
    Source(
        "codex",
        "Codex",
        "codex",
        CODEX_EFFORTS,
        CODEX_MODELS,
        ("debug", "models"),
        _codex_models,
    ),
    Source(
        "antigravity",
        "Antigravity",
        "agy",
        ("none", *EFFORTS),
        ANTIGRAVITY_MODELS,
        ("models",),
        _antigravity_models,
    ),
)


def _program(source: Source, which: Callable[[str], str | None], run: Runner) -> Program:
    path = which(source.command)
    models: tuple[Model, ...] = ()
    if path is not None and source.read is not None:
        flags = subprocess.CREATE_NO_WINDOW if sys.platform == "win32" else 0
        try:
            done = run(
                [path, *source.arguments],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                stdin=subprocess.DEVNULL,
                timeout=LIST_TIMEOUT_S,
                check=False,
                creationflags=flags,
            )
            if done.returncode == 0:
                models = source.read(done.stdout)
        except (OSError, subprocess.TimeoutExpired, ValueError, KeyError, AttributeError):
            models = ()
    return Program(
        name=source.name,
        label=source.label,
        command=source.command,
        found=path is not None,
        listed=bool(models),
        efforts=source.efforts,
        models=models or source.fallback,
    )


def programs(
    which: Callable[[str], str | None] = shutil.which, run: Runner = subprocess.run
) -> tuple[Program, ...]:
    """Every agent program LangSlice knows, whether it is installed and its models, each
    installed one asked in parallel."""
    with ThreadPoolExecutor(max_workers=len(SOURCES)) as pool:
        found = pool.map(lambda source: _program(source, which, run), SOURCES)
        return tuple(found)


@cache
def model_menu() -> dict[str, Any]:
    """``GET projects/models``: each program in :data:`AGENT_PROGRAMS` order, asked once per
    window, and the model the fresh-eyes review starts with when turned on
    (:data:`REVIEW_MODEL`, where a program offers it)."""
    listed = {program.name: program for program in programs()}
    return {
        "programs": [asdict(listed[name]) for name in AGENT_PROGRAMS],
        "review_model": REVIEW_MODEL,
    }
