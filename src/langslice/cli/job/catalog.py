"""``langslice job FOLDER schema [VERB ...]``: what the job commands and tools offer."""

from __future__ import annotations

from typing import Any

from langslice.cli.job.envelope import Envelope
from langslice.cli.job.parsers import FLAG_GROUPS, flag_rows_of, usage, verb_parser
from langslice.core.refusal import RefusalCode
from langslice.verbs.descriptions.description import DescriptionFacts
from langslice.verbs.descriptions.render import (
    arguments_schema,
    declaration,
)

SCHEMA_VERSION = 4

CLI_VERBS = frozenset({"status", "machine", "export_maps", "review_comments"})


JOB_COMMANDS: dict[str, str] = {
    "init": "Create the job for a folder of section images (the job flags of "
    "`langslice linear run`, plus --notes TEXT; "
    "a job already in the folder is continued).",
    "launch": "The exact prompt that launches the registering subagent "
    "(`result.prompt`, `result.role` is `register`): pass the prompt unchanged as its "
    "whole prompt. The subagent has the MCP tools and a shell for scripts of its own "
    "(the launch makes the job's Python environment); the prompt is also saved in "
    "logs/launches/. Run it again for each launch: it reflects the job as it stands.",
    "schema [VERB ...]": "What this job's verbs declare: the description, summary and "
    "arguments of one verb, of several (separate arguments or comma-separated), or of "
    "every verb when none is named.",
    "env [install PACKAGE ...|remove]": "The job's own Python environment (made when "
    "missing; it also imports LangSlice's packages): its python, and `install` puts "
    "pip packages in it, listed in scripts/requirements.txt; `remove` deletes it and "
    "keeps that list, from which `env` rebuilds it.",
    "python SCRIPT [ARGS ...]": "Run your own Python script with the job's environment's "
    "python (`env`, made when missing): its output and exit code are the script's.",
    "snapshot": "Save the brain as it stands (every section's position, cutting angles, "
    "orientation, transform and deformation) to a file in scratch/review/, before a fix the "
    "fresh-eyes review asks for (`result.snapshot`).",
    "compare SNAPSHOT": "Draw each section that changed since SNAPSHOT twice, as it stands "
    "and as the snapshot held it, as A and B in a random order (`result.pairs`, picture "
    "files beside the snapshot), and print the prompt of the reviewer that judges them "
    "(`result.judge`) and which letter is the section as it stands (`result.key`, for you "
    "alone). Writes nothing to the job.",
    "put_back SNAPSHOT SECTION [SECTION ...]": "Put those sections back as SNAPSHOT held "
    "them, as one write that each section's history lists.",
}


def command_names() -> list[str]:
    """The job commands by name (``init``, ``launch``, ``schema``, ``env``, ``python`` and the
    review's ``snapshot``, ``compare`` and ``put_back``)."""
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
    """How the verbs are declared for one ``schema`` call: the job's run, or every argument."""

    def __init__(self, job: str | None) -> None:
        self.folder: str | None = None
        self.variant = DescriptionFacts(auto=True, uncapped=True)
        if job:
            self._open(job)

    def _open(self, folder: str) -> None:
        from langslice.verbs.jobs import open_folder

        opened = open_folder(folder, persist=False, door="cli")
        try:
            self.folder = str(opened.job.folder)
            self.variant = DescriptionFacts.from_spec(
                opened.spec,
                auto=True,
                door="cli",
            )
        finally:
            opened.close()

    def entry(self, name: str) -> dict[str, Any]:
        """One verb as this call declares it."""
        from langslice.job.settings.tool_table import TOOLS

        declared = declaration(name, self.variant)
        verb = TOOLS[name]
        return {
            "summary": declared.summary,
            "description": declared.doc,
            "kind": verb.kind,
            "group": verb.group,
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
    from langslice.job.folder.opening import NoJob, find

    try:
        return str(find(folder))
    except (NoJob, OSError):
        return None


def _names(given: list[str]) -> list[str]:
    """The verbs ``schema`` was given (one argument each, or comma-separated)."""
    return [canonical_verb(part) for item in given for part in item.split(",") if part.strip()]


def schema(folder: str, given: list[str]) -> Envelope:
    """``langslice job FOLDER schema [VERB ...]``: one verb's entry, several, or every verb's."""
    from langslice.job.folder.opening import NoJob
    from langslice.job.settings.tool_table import TOOLS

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
        unknown = [name for name in names if name not in TOOLS and name not in commands]
        if unknown:
            message = f"No verb {', '.join(repr(name) for name in unknown)}."
            return Envelope.failure(
                RefusalCode.BAD_ARGUMENT,
                f"{message} `langslice job FOLDER schema` lists them.",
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
            chosen = names or list(TOOLS)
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
        return Envelope.failure(RefusalCode.IO_ERROR, str(exc))
    return Envelope(result=result, next=nexts)
