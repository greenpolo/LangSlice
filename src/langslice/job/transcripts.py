"""What a coding agent's own transcript says, in each app's format.

Claude Code, Codex and Antigravity each write a session as JSON lines, one
record per line, appended while it runs:

- Claude Code: ``~/.claude/projects/<project>/<session>.jsonl``, a
  subagent's under ``<session>/subagents/``; an assistant record holds
  ``message.content`` blocks (``text``, ``thinking``, ``tool_use``).
- Codex: ``$CODEX_HOME/sessions/YYYY/MM/DD/rollout-*.jsonl`` (a subagent
  has its own file); ``response_item`` records hold assistant ``message``
  and ``reasoning`` items, ``turn_context`` names the model, and an MCP call
  is an ``McpToolCall`` item (``server``, ``tool``, ``arguments``).
- Antigravity: ``<app data>/brain/<conversation>/.system_generated/logs/
  transcript_full.jsonl`` under ``~/.gemini/antigravity-cli`` (the CLI) or
  ``~/.gemini/antigravity`` (the app); a ``PLANNER_RESPONSE`` step holds
  ``content``, ``thinking``, ``model`` and ``tool_calls`` (an MCP call is
  ``call_mcp_tool`` with ``ToolName`` and ``Arguments``).

:func:`read_turn` reads any of them into one :class:`Turn`;
:func:`started_jobs` finds the folders an MCP ``start_job`` call opened,
under any app's name for the tool; :func:`first_user_message` finds the
message that started the session. Read-only.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import cast

from langslice.core.jsonable import JsonObject, empty_object

START_JOB = re.compile(r"(?:^|__)start_job$")
START_JOB_KEYS = ("image_folder",)
TRANSCRIPTS_ENV = "LANGSLICE_TRANSCRIPTS"
OFF = "off"
CLAUDE = "claude"
VERSION_DIGITS = 2
_USER_REQUEST = re.compile(r"<USER_REQUEST>\n?(.*?)\n?</USER_REQUEST>", re.S)
_SENT_MESSAGE = re.compile(r"\[Message\][^\n]*? content=(.*?)\n?</SYSTEM_MESSAGE>", re.S)


class App(StrEnum):
    """The coding agent apps whose transcripts LangSlice reads."""

    CLAUDE_CODE = "Claude Code"
    CODEX = "Codex"
    ANTIGRAVITY = "Antigravity"

    @property
    def slug(self) -> str:
        """The app's name in commands and file names (``claude-code``)."""
        return self.value.lower().replace(" ", "-")


def copy_name(app: App, session: str) -> str:
    """Name the copy of a session's transcript in a job's ``trace/``.

    Parameters
    ----------
    app
        The app that wrote the transcript.
    session
        The session's id.

    Returns
    -------
    str
        ``<app slug>_<session>.jsonl``, the session id cut to safe characters.
    """
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", session)[:120] or "session"
    return f"{app.slug}_{safe}.jsonl"


def copied_by(path: Path) -> App | None:
    """Tell which app's transcript a file in a job's ``trace/`` is a copy of.

    Parameters
    ----------
    path
        A file in ``trace/``.

    Returns
    -------
    App or None
        The app :func:`copy_name` named it after; None for LangSlice's own
        trace.
    """
    return next((app for app in App if path.name.startswith(f"{app.slug}_")), None)


@dataclass(frozen=True)
class TranscriptFolder:
    """Where one app keeps its transcripts.

    Parameters
    ----------
    app
        The app.
    root
        The folder the patterns are matched under.
    patterns
        Glob patterns of its transcript files, relative to *root*.
    """

    app: App
    root: Path
    patterns: tuple[str, ...]


@dataclass(frozen=True)
class Turn:
    """What one transcript record says that the agent viewer shows.

    Parameters
    ----------
    at
        When it was written, as the trace writes times (:func:`local_time`).
    model
        The model's id, or empty when the record does not name one.
    summaries
        The reasoning summaries that are not empty.
    messages
        The messages the agent wrote, in order.
    opened
        The folders its ``start_job`` calls name (:func:`folder_key`).
    """

    at: str
    model: str
    summaries: tuple[str, ...]
    messages: tuple[str, ...]
    opened: frozenset[str]


def transcript_folders() -> tuple[TranscriptFolder, ...]:
    """List the transcript folders of the apps on this computer.

    Returns
    -------
    tuple of TranscriptFolder
        Claude Code's projects, Codex's sessions (under ``CODEX_HOME`` when it
        is set) and Antigravity's conversations, those that exist; none when
        ``LANGSLICE_TRANSCRIPTS`` is ``off``.
    """
    if os.environ.get(TRANSCRIPTS_ENV, "").strip().lower() == OFF:
        return ()
    home = Path.home()
    codex_home = os.environ.get("CODEX_HOME", "").strip()
    folders = (
        TranscriptFolder(
            App.CLAUDE_CODE,
            home / ".claude" / "projects",
            ("*/*.jsonl", "*/*/subagents/*.jsonl"),
        ),
        TranscriptFolder(
            App.CODEX,
            Path(codex_home or home / ".codex") / "sessions",
            ("*/*/*/rollout-*.jsonl",),
        ),
        *(
            TranscriptFolder(
                App.ANTIGRAVITY,
                home / ".gemini" / app / "brain",
                ("*/.system_generated/logs/transcript_full.jsonl",),
            )
            for app in ("antigravity-cli", "antigravity")
        ),
    )
    return tuple(folder for folder in folders if folder.root.is_dir())


def folder_key(path: str) -> str:
    """Write a folder path the way two spellings of it compare equal.

    Parameters
    ----------
    path
        A folder path, with either slash and in any case.

    Returns
    -------
    str
        The path in lower case with forward slashes and no trailing slash.
    """
    return path.replace("\\", "/").rstrip("/").lower()


def model_name(model_id: str) -> str:
    """Write a model id as the model's name.

    Parameters
    ----------
    model_id
        The id a transcript holds, such as ``claude-opus-4-1-20250805``.

    Returns
    -------
    str
        ``Claude Opus 4.1``; an id that is not Claude's as it is.
    """
    parts = model_id.split("-")
    if parts[0] != CLAUDE:
        return model_id
    words = [part.capitalize() for part in parts if not part.isdigit()]
    digits = [part for part in parts if part.isdigit() and len(part) <= VERSION_DIGITS]
    return " ".join([*words, ".".join(digits)]).strip()


def local_time(stamp: str) -> str:
    """Write a transcript's UTC time as the trace writes times: local.

    Parameters
    ----------
    stamp
        An ISO time with its offset (``2026-01-02T03:04:05.678Z``).

    Returns
    -------
    str
        The same moment as a local ISO time without an offset, to the
        second; *stamp* as it is when it cannot be read.
    """
    try:
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return stamp
    local = moment.astimezone().replace(tzinfo=None)
    return local.isoformat(timespec="seconds")


def objects(value: object) -> list[JsonObject]:
    """List the objects among a JSON array's items; none for another value.

    Parameters
    ----------
    value
        A parsed JSON value.

    Returns
    -------
    list of JsonObject
        The items of *value* that are objects, when it is an array.
    """
    items = cast("list[object]", value) if isinstance(value, list) else []
    return [cast("JsonObject", one) for one in items if isinstance(one, dict)]


def parse_line(line: bytes | str) -> JsonObject | None:
    """Parse one transcript line as a JSON object.

    Parameters
    ----------
    line
        One line of a JSON-lines file.

    Returns
    -------
    JsonObject or None
        The object; None for a line that is not one.
    """
    try:
        parsed = cast("object", json.loads(line))
    except ValueError:
        return None
    return next(iter(objects([parsed])), None)


def _texts(blocks: object, kind: str, key: str) -> tuple[str, ...]:
    """Collect the texts under *key* of the blocks of one kind, not empty."""
    chosen = (block for block in objects(blocks) if block.get("type") == kind)
    texts = (str(block.get(key) or "").strip() for block in chosen)
    return tuple(text for text in texts if text)


def _one(value: object) -> tuple[str, ...]:
    """A text that is not empty, as a tuple of one; else an empty tuple."""
    text = str(value or "").strip() if isinstance(value, str) else ""
    return (text,) if text else ()


def started_folders(value: object) -> frozenset[str]:
    """Find the folders the ``start_job`` calls inside a JSON value name.

    Parameters
    ----------
    value
        A parsed record, or any part of one.

    Returns
    -------
    frozenset of str
        Each call's ``image_folder`` (:func:`folder_key`). A call is an object
        one of whose strings is the tool's name under any app's naming
        (:data:`START_JOB`, also as a JSON string); its arguments are found anywhere inside that
        object, also inside a string that holds them as JSON.
    """
    return frozenset(folder_key(name) for name in started_names(value))


def started_names(value: object) -> Iterator[str]:
    """Yield the ``image_folder`` of each ``start_job`` call inside *value*,
    as written (:func:`started_folders` says what a call is).

    Parameters
    ----------
    value
        A parsed record, or any part of one.

    Yields
    ------
    str
        Each folder name, in the order found.
    """
    if isinstance(value, dict):
        record = cast("JsonObject", value)
        if any(isinstance(v, str) and START_JOB.search(v.strip('"')) for v in record.values()):
            yield from _arguments(record)
            return
        for item in record.values():
            yield from started_names(item)
    elif isinstance(value, list):
        for item in cast("list[object]", value):
            yield from started_names(item)


def _arguments(value: object) -> Iterator[str]:
    """Yield every ``image_folder`` inside a call's object."""
    if isinstance(value, str) and value.lstrip().startswith("{"):
        value = parse_line(value)
    if isinstance(value, dict):
        record = cast("JsonObject", value)
        for key in START_JOB_KEYS:
            named = record.get(key)
            if isinstance(named, str) and named:
                yield named
        for item in record.values():
            yield from _arguments(item)
    elif isinstance(value, list):
        for item in cast("list[object]", value):
            yield from _arguments(item)


def read_turn(record: JsonObject) -> Turn | None:
    """Read one transcript record of any app.

    Parameters
    ----------
    record
        One parsed line.

    Returns
    -------
    Turn or None
        What the record says (a Codex ``turn_context`` gives a turn with only
        its model; a Codex ``McpToolCall`` one with only what it opened);
        None for a record the viewer has no use for.
    """
    kind = record.get("type")
    at = local_time(str(record.get("timestamp") or record.get("created_at") or ""))
    if kind == "assistant":
        message = next(iter(objects([record.get("message")])), empty_object())
        content = message.get("content")
        return Turn(
            at=at,
            model=str(message.get("model") or ""),
            summaries=_texts(content, "thinking", "thinking"),
            messages=_texts(content, "text", "text"),
            opened=started_folders(content),
        )
    if kind == "PLANNER_RESPONSE":
        return Turn(
            at=at,
            model=str(record.get("model") or ""),
            summaries=_one(record.get("thinking")),
            messages=_one(record.get("content")),
            opened=started_folders(record.get("tool_calls")),
        )
    payload = next(iter(objects([record.get("payload")])), empty_object())
    if kind == "turn_context":
        return Turn(at, str(payload.get("model") or ""), (), (), frozenset())
    item = payload.get("type")
    if kind == "response_item" and item == "message" and payload.get("role") == "assistant":
        return Turn(at, "", (), _texts(payload.get("content"), "output_text", "text"), frozenset())
    if kind == "response_item" and item == "reasoning":
        return Turn(at, "", _texts(payload.get("summary"), "summary_text", "text"), (), frozenset())
    if kind == "response_item" and item == "function_call":
        return Turn(at, "", (), (), started_folders(payload))
    if kind == "event_msg" and item == "item_completed":
        return Turn(at, "", (), (), started_folders(payload.get("item")))
    return None


def first_user_message(text: str) -> str | None:
    """Find the message that started a session, in any app's transcript.

    Parameters
    ----------
    text
        A whole JSON-lines transcript.

    Returns
    -------
    str or None
        A Claude Code record whose ``message.role`` is ``user`` (``content``
        a string or text blocks); a Codex user ``message`` that is not the
        environment's context, or, in a Codex subagent's transcript (its
        first ``session_meta`` says so; a forked one holds its parent's
        records too), the task its parent sent (None when Codex kept it
        encrypted); an Antigravity
        ``USER_INPUT`` step (inside ``<USER_REQUEST>``), or the first message
        a parent agent sent a subagent (a ``SYSTEM_MESSAGE`` step). None when
        there is none.
    """
    subagent: bool | None = None
    for line in text.splitlines():
        record = parse_line(line)
        if record is None:
            continue
        payload = next(iter(objects([record.get("payload")])), empty_object())
        if record.get("type") == "session_meta":
            subagent = payload.get("thread_source") == "subagent" if subagent is None else subagent
        elif subagent:
            if payload.get("type") == "agent_message":
                return _sent_task(payload.get("content"))
        else:
            said = _user_said(record)
            if said is not None:
                return said
    return None


def _sent_task(content: object) -> str | None:
    """The task a Codex parent sent its subagent; None when it is encrypted."""
    blocks = objects(content)
    if any(block.get("type") == "encrypted_content" for block in blocks):
        return None
    sent = "".join(_texts(blocks, "input_text", "text"))
    _, marker, task = sent.partition("Payload:\n")
    return task if marker else sent or None


def _user_said(record: JsonObject) -> str | None:
    """What one record says the user asked; None for another record."""
    message = next(iter(objects([record.get("message")])), None)
    if message is not None and message.get("role") == "user":
        content = message.get("content")
        if isinstance(content, str):
            return content
        parts = _texts(content, "text", "text")
        return "\n".join(parts) if parts else None
    payload = next(iter(objects([record.get("payload")])), empty_object())
    if payload.get("type") == "message" and payload.get("role") == "user":
        parts = _texts(payload.get("content"), "input_text", "text")
        asked = [part for part in parts if not part.startswith("<environment_context>")]
        return "\n".join(asked) if asked else None
    content = record.get("content")
    if not isinstance(content, str):
        return None
    if record.get("type") == "USER_INPUT":
        found = _USER_REQUEST.search(content)
        return found.group(1) if found else content
    if record.get("type") == "SYSTEM_MESSAGE":
        found = _SENT_MESSAGE.search(content)
        return found.group(1) if found else None
    return None
