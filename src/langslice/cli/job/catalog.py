"""``langslice job FOLDER schema [VERB ...]``: what the job commands and tools offer.

It reads the registry (:data:`langslice.toolbox.catalog.VERBS`) and the
tools' declarations (:mod:`langslice.tools.descriptions.render`), the same
ones the agent and MCP tools are built from. ``schema`` gives per tool what a
model reads of it: the whole declared description, the one-line summary, the
argument schema and ``long`` (it computes outside the job lock and may take
minutes);
one verb's entry as the result, several verbs' (separate arguments or
comma-separated) or every verb's under ``verbs``; declared as the folder's job
settings declare it, or, where the folder holds no job, every argument
(``hint`` says so, and a job's plugin verbs are unknown). ``schema`` is
versioned (:data:`SCHEMA_VERSION`). ``schema`` of a job command (``init``,
``launch``, ``runs``, ``wait``, ``env``, ``python``: :data:`JOB_COMMANDS`)
gives its summary, usage and flags (:func:`langslice.cli.job.parsers.flag_rows_of`);
``langslice job FOLDER NAME --help`` answers as ``schema NAME`` does
(:func:`describe`). Both return the envelope; :func:`langslice.cli.job.calls.run`
prints it.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from langslice.cli.job.envelope import (
    EXIT_INTERNAL,
    EXIT_REFUSED,
    Envelope,
)
from langslice.cli.job.parsers import FLAG_GROUPS, flag_rows_of, usage, verb_parser
from langslice.core.refusal import RefusalCode
from langslice.job.settings.spec import JobSpec
from langslice.job.settings.tools_on import ToolsOn
from langslice.tools.descriptions.description import DescriptionFacts
from langslice.tools.descriptions.render import (
    arguments_schema,
    declaration,
)

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 3

CLI_VERBS = frozenset({"status", "machine", "export_maps", "review_comments"})


JOB_COMMANDS: dict[str, str] = {
    "init": "Create the job for a folder of section images (the job flags of "
    "`langslice linear run`, plus --notes TEXT and --viewer claude|codex|openai; "
    "a job already in the folder is continued).",
    "launch": "The exact prompt that launches the registering subagent "
    "(`result.prompt`, `result.role` is `register`): pass the prompt unchanged as its "
    "whole prompt. The subagent has the MCP tools and a shell for scripts of its own "
    "(the launch makes the job's Python environment); the prompt is also saved in "
    "logs/launches/. Run it again for each launch: it reflects the job as it stands.",
    "runs [ID]": "The background runs (newest first), or one run: running, finished "
    "(with its answer) or lost.",
    "wait [ID]": "Wait for a background run (the latest without ID): its answer, or "
    "after 540 s its state `running` (wait again); --timeout SECONDS.",
    "schema [VERB ...]": "This job's verbs as `langslice job FOLDER schema` gives them, its tool "
    "plugins' included: several at once, every verb without one.",
    "env [install PACKAGE ...|remove]": "The job's own Python environment (made when "
    "missing; it also imports LangSlice's packages): its python, and `install` puts "
    "pip packages in it, listed in scripts/requirements.txt; `remove` deletes it and "
    "keeps that list, from which `env` rebuilds it.",
    "python SCRIPT [ARGS ...]": "Run your own Python script with the job's environment's "
    "python (`env`, made when missing): its output and exit code are the script's.",
}


def command_names() -> list[str]:
    """The job commands by name (``init``, ``launch``, ``runs``, ``wait``,
    ``schema``, ``env``, ``python``)."""
    return [key.split()[0] for key in JOB_COMMANDS]


def command_entry(name: str) -> dict[str, Any]:
    """A job command as ``schema`` gives it: its summary, usage and flags."""
    key = next(key for key in JOB_COMMANDS if key.split()[0] == name)
    entry: dict[str, Any] = {
        "summary": JOB_COMMANDS[key],
        "kind": "command",
        "usage": f"langslice job FOLDER {key}",
    }
    if name == "init":
        entry["usage"] = "langslice job IMAGE_FOLDER init [--flag value ...]"
    entry["flags"] = flag_rows_of(name) if name in FLAG_GROUPS else []
    return entry


def canonical_verb(name: str) -> str:
    """A verb's name from what a caller typed (kebab-case accepted)."""
    return name.strip().replace("-", "_")


class Declared:
    """How the verbs are declared for one ``schema`` call: the job's run (an
    open job: its settings, channels and viewer) or every argument."""

    def __init__(self, job: str | None) -> None:
        self.folder: str | None = None
        self.spec: JobSpec | None = None
        self.variant = DescriptionFacts(auto=True, door="cli", uncapped=True)
        self.on = ToolsOn()
        self.verbs: tuple[str, ...] | None = None
        if job:
            self._open(job)

    def _open(self, folder: str) -> None:
        from langslice.toolbox.jobs import open_folder

        opened = open_folder(folder, persist=False, door="cli")
        try:
            self.folder = str(opened.job.folder)
            self.spec = opened.spec
            self.variant = DescriptionFacts.from_spec(
                opened.spec,
                auto=True,
                door="cli",
                brain_scale=opened.ctx.brain_scale,
            )
            self.on = opened.spec.tools_on
            self.verbs = tuple(opened.listed_verbs())
        finally:
            opened.close()

    def has(self, name: str) -> bool:
        """The verb is the job's (every verb without a job)."""
        return self.verbs is None or name in self.verbs

    def entry(self, name: str) -> dict[str, Any]:
        """One verb as this call declares it."""
        from langslice.toolbox.catalog import verbs_for

        declared = declaration(name, self.variant)
        verb = verbs_for(self.spec)[name]
        return {
            "summary": declared.summary,
            "description": declared.doc,
            "kind": verb.kind,
            "group": verb.group,
            "long": verb.long,
            "arguments": arguments_schema(name, self.variant),
        }

    def facts(self) -> dict[str, Any]:
        """Which job the verbs are declared for, or how to declare them for one."""
        if self.folder:
            return {"job": self.folder}
        return {
            "job": None,
            "hint": "Declared without a job: every argument. Give the job's folder "
            "for a job's own declarations.",
        }


def _job_of(folder: str) -> str | None:
    """The job *folder* names, or None when it holds none."""
    from langslice.toolbox.jobs import NoJob, find

    try:
        return str(find(folder))
    except (NoJob, OSError):
        return None


def _type_words(schema: dict[str, Any], defs: dict[str, Any]) -> str:
    """A JSON schema's type in words: ``string``, ``list of numbers``, one of
    the enum's values, an object's keys."""
    if "$ref" in schema:
        return _type_words(defs.get(schema["$ref"].rsplit("/", 1)[-1], {}), defs)
    if "enum" in schema:
        return "one of " + ", ".join(json.dumps(value) for value in schema["enum"])
    if "const" in schema:
        return json.dumps(schema["const"])
    for key in ("anyOf", "oneOf"):
        if key in schema:
            return " or ".join(_type_words(part, defs) for part in schema[key])
    kind = schema.get("type")
    if kind == "array":
        return "list of " + _type_words(schema.get("items") or {}, defs)
    if kind == "object":
        keys = list((schema.get("properties") or {}).keys())
        if keys:
            need = set(schema.get("required") or [])
            return "{" + ", ".join(key + ("" if key in need else "?") for key in keys) + "}"
        return "object"
    return {
        "string": "string",
        "integer": "whole number",
        "number": "number",
        "boolean": "true or false",
        "null": "null",
    }.get(str(kind), str(kind or "any"))


def argument_lines(name: str, variant: Any) -> list[str]:
    """Verb *name*'s arguments as declared in *variant*, one line each: its
    name, type in words, and default (or ``required``)."""
    schema = arguments_schema(name, variant)
    defs = schema.get("$defs") or {}
    need = set(schema.get("required") or [])
    lines = []
    for argument, entry in (schema.get("properties") or {}).items():
        default = "required" if argument in need else f"default {json.dumps(entry.get('default'))}"
        lines.append(f"- `{argument}`: {_type_words(entry, defs)}; {default}")
    return lines


def tools_text(folder: str, names: list[str], variant: Any, spec: Any) -> str:
    """``TOOLS.md``: every verb of *names* (the job's, in order) as declared
    in *variant*, the run's declarations: its summary line, kind and group,
    its description and its arguments, the same words ``langslice job FOLDER
    schema`` gives as JSON."""
    from langslice.toolbox.catalog import verbs_for

    verbs = verbs_for(spec)
    lines = [
        "# LangSlice tools",
        "",
        f"Every tool of this job as `langslice job {folder} schema TOOL` declares it, "
        "written by `init`; the same words, as text. A script calls one as "
        f'`langslice.open_job(r"{folder}").TOOL(...)`; a registration agent also '
        "has look, zoom, set_landmarks, status and submit as MCP tools, with the "
        "same arguments.",
        "",
    ]
    for name in names:
        if name not in verbs:
            continue
        declared = declaration(name, variant)
        verb = verbs[name]
        lines += [
            f"## {name}",
            "",
            f"{declared.summary} ({verb.kind}, {verb.group}"
            + (", long" if verb.long else "")
            + ")",
            "",
        ]
        if declared.text:
            lines += [declared.text, ""]
        arguments = argument_lines(name, variant)
        if arguments:
            lines += ["Arguments:", *arguments, ""]
    return "\n".join(lines).rstrip() + "\n"


def _names(given: list[str]) -> list[str]:
    """The verbs ``schema`` was given (one argument each, or comma-separated)."""
    return [canonical_verb(part) for item in given for part in item.split(",") if part.strip()]


def schema(folder: str, given: list[str]) -> Envelope:
    """``langslice job FOLDER schema [VERB ...]``: one verb's entry, several
    verbs' under ``verbs``, or every verb's; declared for the folder's job,
    or with every argument when it holds none."""
    from langslice.toolbox.catalog import verbs_for
    from langslice.toolbox.jobs import NoJob

    names = _names(given)
    commands = command_names()
    if len(names) == 1 and names[0] in commands:
        name = names[0]
        entry = command_entry(name)
        return Envelope(
            result={"schema_version": SCHEMA_VERSION, "verb": name, **entry}, next=[entry["usage"]]
        )
    try:
        declared = Declared(_job_of(folder))
        verbs = verbs_for(declared.spec)
        unknown = [name for name in names if name not in verbs and name not in commands]
        if unknown:
            message = f"No verb {', '.join(repr(name) for name in unknown)}."
            if declared.folder is None:
                message += (
                    " This folder holds no job, and a job's tool plugins add verbs of their own."
                )
            return Envelope.failure(
                RefusalCode.BAD_ARGUMENT,
                f"{message} `langslice job FOLDER schema` lists them.",
            )
        off = [name for name in names if name in verbs and not declared.has(name)]
        if off:
            return Envelope.failure(
                RefusalCode.TOOL_OFF,
                f"This job's settings have no {', '.join(off)}. "
                f"`langslice job {declared.folder or '<folder>'} status` lists the job's verbs "
                "under `verbs`.",
            )
        nexts: list[str] = []
        if len(names) == 1:
            name = names[0]
            result: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "verb": name,
                **declared.facts(),
                **declared.entry(name),
            }
            folder = declared.folder or "FOLDER"
            nexts = [f'langslice.open_job(r"{folder}").{name}(...)']
            if name in CLI_VERBS:
                nexts = [usage(verb_parser(name))]
        else:
            chosen = names or [name for name in verbs if declared.has(name)]
            result = {
                "schema_version": SCHEMA_VERSION,
                **declared.facts(),
                "verbs": {
                    name: command_entry(name) if name in commands else declared.entry(name)
                    for name in chosen
                },
            }
    except NoJob as exc:
        return Envelope.failure(RefusalCode.NOT_FOUND, str(exc))
    except (FileNotFoundError, ValueError) as exc:
        return Envelope.failure(RefusalCode.IO_ERROR, str(exc), exit=EXIT_REFUSED)
    except Exception as exc:
        logger.exception("langslice job schema failed")
        return Envelope.failure(
            RefusalCode.INTERNAL, f"{type(exc).__name__}: {exc}", exit=EXIT_INTERNAL
        )
    return Envelope(result=result, next=nexts)


def describe(name: str, folder: str) -> Envelope:
    """What ``langslice job FOLDER NAME --help`` answers: ``schema NAME``."""
    return schema(folder, [name])
