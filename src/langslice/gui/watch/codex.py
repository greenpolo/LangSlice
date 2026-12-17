"""A Codex agent's own words, calls and pictures, read from Codex's record of its session.

Codex keeps each session as a rollout, ``sessions/<yyyy>/<mm>/<dd>/rollout-*.jsonl`` under its
home (``CODEX_HOME``, else ``~/.codex``; a run may give each agent a home of its own beside
its jobs, ``codex_home``). One session may register several brains: what it says and does
belongs to the brain it last opened (``start_job``) or named (a LangSlice tool's ``brain``),
and what it did before it opened any brain belongs to the first one it opens.
"""

from __future__ import annotations

import json
import os
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

from langslice.core.jsonable import JsonObject, empty_object
from langslice.gui.watch.seen import SeenPictures, from_data_url
from langslice.gui.watch.transcripts import (
    EARLY_S,
    LATE_S,
    MAX_CANDIDATES,
    SEARCH_S,
    first_call_at,
    folder_key,
    job_folders,
    local_time,
)
from langslice.job.folder.layout import JOB_DIRNAME

ENV = "LANGSLICE_CODEX_SESSIONS"
OFF = "off"
HOME_ENV = "CODEX_HOME"
RUN_HOME = "codex_home"
SESSIONS = "sessions"
PATTERN = "*/*/*/rollout-*.jsonl"
ABOVE = 4
AGENT = "Codex"
START_JOB = "start_job"
OPENING = (b'"McpToolCall"', b"start_job")
CALLS = frozenset({"custom_tool_call", "function_call"})
OUTPUTS = frozenset({"custom_tool_call_output", "function_call_output"})
FAILED_WORDS = ("Script failed", "Error:", "error:")
COMMAND_MAX = 4000


def session_roots(job_folder: Path) -> list[Path]:
    """The folders of Codex sessions that may hold a job's: ``LANGSLICE_CODEX_SESSIONS`` when
    set (``off`` reads none), else ``$CODEX_HOME/sessions``, ``~/.codex/sessions`` and a
    ``codex_home/sessions`` beside the job or a few folders above it."""
    named = os.environ.get(ENV, "").strip()
    if named.lower() == OFF:
        return []
    if named:
        return [Path(named)] if Path(named).is_dir() else []
    homes = [Path(os.environ[HOME_ENV])] if os.environ.get(HOME_ENV) else []
    homes.append(Path.home() / ".codex")
    homes += [above / RUN_HOME for above in list(job_folder.parents)[:ABOVE]]
    found: list[Path] = []
    for home in homes:
        sessions = home / SESSIONS
        if sessions.is_dir() and sessions not in found:
            found.append(sessions)
    return found


def _object(value: object) -> JsonObject:
    return cast("JsonObject", value) if isinstance(value, dict) else empty_object()


def _objects(value: object) -> list[JsonObject]:
    items = cast("list[object]", value) if isinstance(value, list) else []
    return [cast("JsonObject", one) for one in items if isinstance(one, dict)]


def _parse(line: bytes) -> JsonObject | None:
    try:
        parsed = cast("object", json.loads(line))
    except ValueError:
        return None
    return cast("JsonObject", parsed) if isinstance(parsed, dict) else None


@dataclass
class _Lines:
    """One rollout, read by byte offset; only complete lines are taken."""

    path: Path
    offset: int = 0
    partial: bytes = b""

    def read(self) -> list[bytes]:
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
        return [line for line in whole.split(b"\n") if line.strip()]


def _opens(line: bytes, folders: frozenset[str]) -> bool:
    """Whether *line* is a ``start_job`` call that opens one of *folders*."""
    if not all(mark in line for mark in OPENING):
        return False
    item = _object(_object(_object(_parse(line)).get("payload")).get("item"))
    if item.get("tool") != START_JOB:
        return False
    given = _object(item.get("arguments"))
    return any(isinstance(v, str) and folder_key(v) in folders for v in given.values())


def _texts(output: object) -> list[str]:
    if isinstance(output, str):
        return [output]
    return [str(part.get("text") or "") for part in _objects(output) if part.get("text")]


@dataclass
class _Session:
    """What one rollout says, sorted into this job's records."""

    folders: frozenset[str]
    names: frozenset[str]
    seen: SeenPictures
    mine: bool | None = None
    model: str = ""
    started: bool = False
    held: list[JsonObject] = field(default_factory=list)
    calls: dict[str, bool] = field(default_factory=dict)

    def take(self, lines: list[bytes]) -> list[JsonObject]:
        out: list[JsonObject] = []
        for line in lines:
            record = _parse(line)
            if record is not None:
                out += self._record(record)
        return out

    def _record(self, record: JsonObject) -> list[JsonObject]:
        kind = record.get("type")
        payload = _object(record.get("payload"))
        at = local_time(str(record.get("timestamp") or ""))
        if kind == "turn_context":
            self.model = str(payload.get("model") or self.model)
            return []
        if kind == "response_item":
            return self._item(payload, at)
        if kind == "event_msg" and payload.get("type") == "item_completed":
            return self._completed(_object(payload.get("item")), at)
        return []

    def _item(self, payload: JsonObject, at: str) -> list[JsonObject]:
        kind = str(payload.get("type") or "")
        call = str(payload.get("call_id") or "")
        if kind in CALLS:
            self.calls[call] = self.mine is not False
            given = payload.get("input") if kind == "custom_tool_call" else payload.get("arguments")
            command = given if isinstance(given, str) else json.dumps(given)
            return self._mine_all(
                [
                    {
                        "kind": "agent_call",
                        "id": call,
                        "tool": str(payload.get("name") or ""),
                        "words": "",
                        "background": False,
                        "path": "",
                        "command": command[:COMMAND_MAX],
                        "at": at,
                    }
                ],
                call,
            )
        if kind in OUTPUTS:
            output = payload.get("output")
            texts = _texts(output)
            failed = bool(texts) and texts[0].startswith(FAILED_WORDS)
            numbers = [
                self.seen.add(picture)
                for part in _objects(output)
                if self.mine is not False
                and part.get("type") == "input_image"
                and (picture := from_data_url(str(part.get("image_url") or ""))) is not None
            ]
            seen: list[JsonObject] = (
                [{"kind": "agent_seen", "call": call, "numbers": numbers, "at": at}]
                if numbers
                else []
            )
            end: JsonObject = {
                "kind": "agent_call_end",
                "id": call,
                "failed": failed,
                "background": False,
                "at": at,
            }
            return self._mine_all(seen, None) + self._mine_all([end], call)
        return []

    def _completed(self, item: JsonObject, at: str) -> list[JsonObject]:
        kind = item.get("type")
        if kind == "McpToolCall":
            self._switch(_object(item.get("arguments")), str(item.get("tool") or ""))
            return []
        if kind == "AgentMessage":
            texts = [str(part.get("text") or "").strip() for part in _objects(item.get("content"))]
            return self._mine_all(
                [{"kind": "model", "text": text, "at": at} for text in texts if text], None
            )
        if kind == "FileChange":
            changes = _object(item.get("changes"))
            patches: list[JsonObject] = [
                {
                    "kind": "agent_patch",
                    "id": f"{item.get('id') or ''}:{path}",
                    "path": path,
                    "diff": str(_object(change).get("unified_diff") or ""),
                    "at": at,
                }
                for path, change in changes.items()
            ]
            return self._mine_all(patches, None)
        return []

    def _switch(self, given: JsonObject, tool: str) -> None:
        """Follow the brain a LangSlice tool opens or names."""
        if tool == START_JOB:
            folders = {folder_key(v) for v in given.values() if isinstance(v, str)}
            opened = bool(folders & self.folders)
            if self.mine is None and not opened:
                self.held = []
                self.calls = dict.fromkeys(self.calls, False)
            self.mine = opened
            return
        brain = given.get("brain")
        if isinstance(brain, str) and brain:
            self.mine = brain.lower() in self.names

    def _mine_all(self, records: list[JsonObject], call: str | None) -> list[JsonObject]:
        """*records* when they are this job's (a call's results go with the call)."""
        ours = self.mine is not False if call is None else self.calls.get(call, False)
        if not ours:
            return []
        if self.mine is None:
            self.held += records
            return []
        out = self._opening() + self.held + records
        self.held = []
        return out

    def _opening(self) -> list[JsonObject]:
        if self.started:
            return []
        self.started = True
        stamp = next((str(r.get("at")) for r in self.held if r.get("at")), "")
        return [{"kind": "session", "agent": AGENT, "model": self.model or None, "at": stamp}]


class CodexWords:
    """The Codex session that runs one job, read as the Claude transcripts are
    (:class:`~langslice.gui.watch.transcripts.TranscriptWords`); *roots* empty reads nothing."""

    def __init__(self, roots: list[Path], *, clock: Callable[[], float] = time.monotonic) -> None:
        self.roots = roots
        self.clock = clock
        self.seen = SeenPictures()
        self._rollout: _Lines | None = None
        self._session: _Session | None = None
        self._since: float | None = None
        self._searched_at = float("-inf")
        self._read: dict[Path, _Lines] = {}
        self._lines: dict[Path, list[bytes]] = {}

    @property
    def found(self) -> bool:
        """Whether the job's session has been found."""
        return self._rollout is not None

    def read(self, job_folder: Path, job_file: object, until: float) -> list[JsonObject]:
        """Read the records written since the last call, in order; empty until the job has made a
        tool call and its session is found."""
        if not self.roots:
            return []
        if self._rollout is not None and self._session is not None:
            return self._session.take(self._rollout.read())
        now = self.clock()
        if now - self._searched_at < SEARCH_S:
            return []
        self._since = self._since or first_call_at(job_folder)
        if self._since is None:
            return []
        self._searched_at = now
        folders = job_folders(job_folder, job_file)
        for path in self._candidates(until):
            reader = self._read.setdefault(path, _Lines(path))
            lines = self._lines.setdefault(path, [])
            lines += reader.read()
            if any(_opens(line, folders) for line in lines):
                self._rollout, self._session = (
                    reader,
                    _Session(folders, _names(job_folder), self.seen),
                )
                taken = self._session.take(lines)
                self._read, self._lines = {}, {}
                return taken
        return []

    def _candidates(self, until: float) -> list[Path]:
        """The rollouts that may be the job's, the likeliest first."""
        since = self._since or until
        near: list[tuple[float, Path]] = []
        for root in self.roots:
            for path in root.glob(PATTERN):
                try:
                    changed = path.stat().st_mtime
                except OSError:
                    continue
                if since - EARLY_S <= changed <= until + LATE_S:
                    near.append((abs(changed - until), path))
        near.sort()
        return [path for _, path in near[:MAX_CANDIDATES]]


def _names(job_folder: Path) -> frozenset[str]:
    """The names a LangSlice tool's ``brain`` may give the job: its folder's, or the images
    folder's above a ``langslice`` folder."""
    named = {job_folder.name.lower()}
    if job_folder.name == JOB_DIRNAME:
        named.add(job_folder.parent.name.lower())
    return frozenset(named)
