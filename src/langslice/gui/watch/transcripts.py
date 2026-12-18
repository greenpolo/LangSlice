"""A coding agent's own words, read from Claude Code's transcript of the run."""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from pathlib import Path
from typing import cast

from langslice.core.jsonable import JsonObject, empty_object
from langslice.gui.watch.seen import Seen, SeenPictures, from_base64
from langslice.job.folder.layout import (
    EVENTS_FILE,
    JOB_DIRNAME,
    LOGS_DIR,
    held_image_folder,
)
from langslice.job.project import safe_name

ENV = "LANGSLICE_CLAUDE_TRANSCRIPTS"
OFF = "off"
SEARCH_S = 3.0
EARLY_S = 120.0
LATE_S = 6 * 3600.0
MAX_CANDIDATES = 40
PATTERNS = ("*/*.jsonl", "*/*/subagents/*.jsonl")
ASSISTANT_LINE = b'"type":"assistant"'
RESULT_LINE = b'"tool_result"'
NOTICE_LINE = b"task-notification"
NOTICE = re.compile(r"<tool-use-id>([^<]+)</tool-use-id>.*?<status>([^<]+)</status>", re.DOTALL)
OPENED = re.compile(r"Brain (.+?) opened: ")
OWN_TOOLS = frozenset(
    {
        "Bash",
        "Read",
        "Write",
        "Edit",
        "MultiEdit",
        "NotebookEdit",
        "TaskOutput",
        "BashOutput",
        "TaskStop",
        "KillShell",
        "WebSearch",
        "WebFetch",
        "Grep",
        "Glob",
    }
)
BACKGROUND_STARTED = ("running in background", "Command running in background")
START_JOB = "start_job"
WRITES = frozenset({"Write", "Edit", "MultiEdit"})
CODE_MAX = 32_000
AGENT = "Claude Code"
VERSION_DIGITS = 2
CLAUDE = "claude"


class Line(StrEnum):
    """The transcript's words this module reads."""

    TURN = "assistant"
    SUMMARY = "thinking"
    MESSAGE = "text"
    CALL = "tool_use"


@dataclass(frozen=True)
class Turn:
    """One assistant turn of a transcript: ``at`` when written, non-empty ``summaries``, the folders
    its ``start_job`` calls name as ``opened``, the ``brain`` its other calls name, lower case, as
    ``brains``, and the ids of all its calls as ``ids``, so their results go where they went."""

    at: str
    model: str
    summaries: tuple[str, ...]
    messages: tuple[str, ...]
    opened: frozenset[str]
    calls: tuple[JsonObject, ...] = ()
    brains: frozenset[str] = frozenset()
    ids: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Ended:
    """Results of the agent's own calls: each ended call holds ``id``, ``failed`` and
    ``background``, and a ``start_job``'s the name the server gave the brain as ``opened_as``
    (a name two brains share gets a number there)."""

    at: str
    calls: tuple[JsonObject, ...]
    seen: tuple[tuple[str, Seen], ...] = ()


def projects_root() -> Path | None:
    """The folder of Claude Code's projects, or None when ``LANGSLICE_CLAUDE_TRANSCRIPTS`` is
    ``off`` or it is absent."""
    named = os.environ.get(ENV, "").strip()
    if named.lower() == OFF:
        return None
    root = Path(named) if named else Path.home() / ".claude" / "projects"
    return root if root.is_dir() else None


def folder_key(path: str) -> str:
    """Write a folder path the way two spellings of it compare equal."""
    return path.replace("\\", "/").rstrip("/").lower()


def brain_names(job_folder: Path) -> frozenset[str]:
    """The names a LangSlice tool's ``brain`` may give the job: its folder's, or the images
    folder's above a ``langslice`` folder, as written and as made safe."""
    folder = job_folder.parent if job_folder.name == JOB_DIRNAME else job_folder
    return frozenset({job_folder.name.lower(), folder.name.lower(), safe_name(folder.name).lower()})


def job_folders(folder: Path, job_file: object) -> frozenset[str]:
    """The folders a ``start_job`` call for a job may give, each as :func:`folder_key` writes it."""
    named = {folder}
    if folder.name == JOB_DIRNAME:
        named.add(folder.parent)
    for record in _objects([job_file]):
        images = held_image_folder(folder, dict(record))
        if images is not None:
            named.add(images)
    return frozenset(folder_key(str(one)) for one in named)


def model_name(model_id: str) -> str:
    """Write a Claude model id as the model's name: ``Claude Opus 4.1``; another id as it is."""
    parts = model_id.split("-")
    if parts[0] != CLAUDE:
        return model_id
    words = [part.capitalize() for part in parts if not part.isdigit()]
    digits = [part for part in parts if part.isdigit() and len(part) <= VERSION_DIGITS]
    return " ".join([*words, ".".join(digits)]).strip()


def local_time(stamp: str) -> str:
    """Write a transcript's UTC time as the trace writes times: local."""
    try:
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except ValueError:
        return stamp
    local = moment.astimezone().replace(tzinfo=None)
    return local.isoformat(timespec="seconds")


def _objects(value: object) -> list[JsonObject]:
    """List the objects among a JSON array's items; none for another value."""
    items = cast("list[object]", value) if isinstance(value, list) else []
    return [cast("JsonObject", one) for one in items if isinstance(one, dict)]


def _said(content: object, kind: Line) -> tuple[str, ...]:
    """Collect the texts of one kind of block that are not empty."""
    blocks = (b for b in _objects(content) if b.get("type") == kind)
    texts = (str(block.get(kind) or "").strip() for block in blocks)
    return tuple(text for text in texts if text)


def _opened(content: object) -> frozenset[str]:
    """Collect the folders the turn's ``start_job`` calls name."""
    opened: set[str] = set()
    for block in _objects(content):
        name = str(block.get("name") or "")
        if block.get("type") != Line.CALL or not name.endswith(START_JOB):
            continue
        given = _objects([block.get("input")])
        values = list(given[0].values()) if given else []
        opened.update(folder_key(v) for v in values if isinstance(v, str))
    return frozenset(opened)


def _brains(content: object) -> frozenset[str]:
    """The brains the turn's calls name in their ``brain`` argument, lower case."""
    named: set[str] = set()
    for block in _objects(content):
        if block.get("type") != Line.CALL:
            continue
        given = _objects([block.get("input")])
        brain = given[0].get("brain") if given else None
        if isinstance(brain, str) and brain:
            named.add(brain.lower())
    return frozenset(named)


def _own_calls(content: object) -> tuple[JsonObject, ...]:
    """The agent's own tool calls in a turn (:data:`OWN_TOOLS`), as ``agent_call`` fields."""
    calls: list[JsonObject] = []
    for block in _objects(content):
        name = str(block.get("name") or "")
        if block.get("type") != Line.CALL or name not in OWN_TOOLS:
            continue
        given = next(iter(_objects([block.get("input")])), empty_object())
        calls.append(
            {
                "id": str(block.get("id") or ""),
                "tool": name,
                "words": str(given.get("description") or "").strip(),
                "background": bool(given.get("run_in_background")),
                "path": str(given.get("file_path") or given.get("notebook_path") or ""),
                "command": _ends(str(given.get("command") or "")),
                **_written(name, given),
            }
        )
    return tuple(calls)


def _written(tool: str, given: JsonObject) -> JsonObject:
    """What a write of a file puts in it, for the window's editor: the file's ``code`` (a
    ``Write``), or its change as ``-`` and ``+`` lines (an ``Edit``, ``diff`` true)."""
    if tool not in WRITES:
        return {}
    if tool == "Write":
        return {"code": str(given.get("content") or "")[:CODE_MAX], "diff": False}
    edits = _objects(given.get("edits")) or [given]
    lines: list[str] = []
    for edit in edits:
        lines += ["-" + line for line in str(edit.get("old_string") or "").splitlines()]
        lines += ["+" + line for line in str(edit.get("new_string") or "").splitlines()]
    return {"code": "\n".join(lines)[:CODE_MAX], "diff": True}


def _ends(command: str, keep: int = 400) -> str:
    """A shell command's start and end, each *keep* characters at most."""
    return command if len(command) <= 2 * keep else command[:keep] + "\n...\n" + command[-keep:]


def _pictures(said: object) -> list[Seen]:
    """The pictures a call's result gave back to the model."""
    found: list[Seen] = []
    for part in _objects(said):
        source = next(iter(_objects([part.get("source")])), empty_object())
        if part.get("type") == "image" and source.get("type") == "base64":
            picture = from_base64(str(source.get("data") or ""), str(source.get("media_type")))
            if picture is not None:
                found.append(picture)
    return found


def _results(content: object) -> tuple[tuple[JsonObject, ...], tuple[tuple[str, Seen], ...]]:
    """The results a user line carries: each call's id, whether it failed, or went to
    background; and the pictures each gave back, by call id."""
    ended: list[JsonObject] = []
    seen: list[tuple[str, Seen]] = []
    for block in _objects(content):
        if block.get("type") != "tool_result":
            continue
        said = block.get("content")
        seen += [(str(block.get("tool_use_id") or ""), one) for one in _pictures(said)]
        text = said if isinstance(said, str) else json.dumps(said)[:2000]
        call: JsonObject = {
            "id": str(block.get("tool_use_id") or ""),
            "failed": bool(block.get("is_error")),
            "background": any(phrase in text for phrase in BACKGROUND_STARTED),
        }
        opened = OPENED.search(text)
        ended.append(call | {"opened_as": opened.group(1).lower()} if opened else call)
    return tuple(ended), tuple(seen)


def _ended(record: JsonObject) -> Ended | None:
    """The ended calls of a user line or a background notice; None for anything else."""
    at = local_time(str(record.get("timestamp") or ""))
    if record.get("type") == "user":
        message = next(iter(_objects([record.get("message")])), empty_object())
        calls, seen = _results(message.get("content"))
        return Ended(at, calls, seen) if calls else None
    attachment = next(iter(_objects([record.get("attachment")])), empty_object())
    found = NOTICE.search(str(attachment.get("prompt") or ""))
    if found is None:
        return None
    status = found.group(2).strip()
    call: JsonObject = {
        "id": found.group(1).strip(),
        "failed": status != "completed",
        "background": False,
    }
    return Ended(at, (call,))


def _record(line: bytes) -> JsonObject | None:
    """Parse one line as a JSON object; None for anything else."""
    try:
        parsed = cast("object", json.loads(line))
    except ValueError:
        return None
    return next(iter(_objects([parsed])), None)


def _turn(line: bytes) -> Turn | Ended | None:
    """Parse one line: an assistant turn, the results of the agent's own calls, or None."""
    if ASSISTANT_LINE not in line and RESULT_LINE not in line and NOTICE_LINE not in line:
        return None
    record = _record(line)
    if record is None:
        return None
    if record.get("type") != Line.TURN:
        return _ended(record)
    message = next(iter(_objects([record.get("message")])), empty_object())
    content = message.get("content")
    return Turn(
        at=local_time(str(record.get("timestamp") or "")),
        model=str(message.get("model") or ""),
        summaries=_said(content, Line.SUMMARY),
        messages=_said(content, Line.MESSAGE),
        opened=_opened(content),
        calls=_own_calls(content),
        brains=_brains(content),
        ids=frozenset(
            str(block.get("id") or "")
            for block in _objects(content)
            if block.get("type") == Line.CALL
        ),
    )


@dataclass
class _Reader:
    """One transcript, read by byte offset; only complete lines are taken."""

    path: Path
    offset: int = 0
    partial: bytes = b""

    def read(self) -> list[Turn | Ended]:
        """Read the assistant turns and call results appended since the last read."""
        try:
            size = self.path.stat().st_size
            if size <= self.offset:
                return []
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                data = handle.read(size - self.offset)
        except OSError:
            return []
        self.offset += len(data)
        whole, _, self.partial = (self.partial + data).rpartition(b"\n")
        turns = (_turn(line) for line in whole.split(b"\n"))
        return [turn for turn in turns if turn is not None]


def _candidates(root: Path, since: float, until: float) -> list[Path]:
    """List the transcripts that may be a job's, the likeliest first."""
    near: list[tuple[float, Path]] = []
    paths: list[Path] = []
    for pattern in PATTERNS:
        paths += root.glob(pattern)
    for path in paths:
        try:
            changed = path.stat().st_mtime
        except OSError:
            continue
        if since - EARLY_S <= changed <= until + LATE_S:
            near.append((abs(changed - until), path))
    near.sort()
    return [path for _, path in near[:MAX_CANDIDATES]]


def first_call_at(job_folder: Path) -> float | None:
    """Read when a job's first tool call was made."""
    try:
        with (job_folder / LOGS_DIR / EVENTS_FILE).open("rb") as handle:
            first = _record(handle.readline()) or {}
        stamp = str(first.get("at") or "")
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except (OSError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.astimezone()
    return moment.timestamp()


class TranscriptWords:
    """The words of the Claude Code session that runs one job; *root* None reads nothing."""

    def __init__(self, root: Path | None, *, clock: Callable[[], float] = time.monotonic) -> None:
        self.root = root
        self.clock = clock
        self._job: _Reader | None = None
        self._started = False
        self._since: float | None = None
        self._searched_at = float("-inf")
        self._readers: dict[Path, _Reader] = {}
        self._folders: frozenset[str] = frozenset()
        self._names: frozenset[str] = frozenset()
        self._mine = True
        self._own: set[str] = set()
        self.seen = SeenPictures()

    @property
    def found(self) -> bool:
        """Whether the job's transcript has been found."""
        return self._job is not None

    def read(self, job_folder: Path, job_file: object, until: float) -> list[JsonObject]:
        """Read the records written since the last call, in order; empty until the job has made a
        tool call."""
        if self.root is None:
            return []
        if self._job is not None:
            return self._records(self._job.read())
        now = self.clock()
        if now - self._searched_at < SEARCH_S:
            return []
        self._since = self._since or first_call_at(job_folder)
        if self._since is None:
            return []
        self._searched_at = now
        folders = job_folders(job_folder, job_file)
        for path in _candidates(self.root, self._since, until):
            reader = self._readers.setdefault(path, _Reader(path))
            turns = reader.read()
            opening = [
                n
                for n, turn in enumerate(turns)
                if isinstance(turn, Turn) and turn.opened & folders
            ]
            if opening:
                self._job, self._readers = reader, {}
                self._folders, self._names = folders, brain_names(job_folder)
                return self._records(turns[opening[0] :])
        return []

    def _records(self, turns: list[Turn | Ended]) -> list[JsonObject]:
        """The job's records among *turns*: those from a turn that opens this job's folder or
        names its brain, until a turn opens or names another brain; a result goes with its
        call. The brain's name is the one the server gave it when it opened."""
        records: list[JsonObject] = []
        for turn in turns:
            if isinstance(turn, Ended):
                records += self._ended(turn)
                continue
            if turn.opened:
                self._mine = bool(turn.opened & self._folders)
            elif turn.brains:
                self._mine = bool(turn.brains & self._names)
            if not self._mine:
                continue
            self._own |= turn.ids
            if not self._started:
                self._started = True
                name = model_name(turn.model) or None
                session = {"kind": "session", "agent": AGENT, "model": name}
                records.append({**session, "at": turn.at})
            records += [
                {"kind": "model", "thought": text, "at": turn.at} for text in turn.summaries
            ]
            records += [{"kind": "model", "text": text, "at": turn.at} for text in turn.messages]
            records += [{"kind": "agent_call", **call, "at": turn.at} for call in turn.calls]
        return records

    def _ended(self, turn: Ended) -> list[JsonObject]:
        """The job's results among *turn*'s: those of calls its own turns made."""
        records: list[JsonObject] = []
        for call in dict.fromkeys(call for call, _ in turn.seen if call in self._own):
            numbers = [self.seen.add(one) for named, one in turn.seen if named == call]
            records.append({"kind": "agent_seen", "call": call, "numbers": numbers, "at": turn.at})
        for call in turn.calls:
            if str(call.get("id") or "") not in self._own:
                continue
            opened_as = call.get("opened_as")
            if isinstance(opened_as, str):
                self._names = frozenset({opened_as})
            fields = {key: value for key, value in call.items() if key != "opened_as"}
            records.append({"kind": "agent_call_end", **fields, "at": turn.at})
        return records
