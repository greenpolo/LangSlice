"""A coding agent's own words, read from its app's transcript of the run.

A registration run by a coding agent leaves only its tool calls in the job
folder: the agent's messages and reasoning summaries stay in its app.
Claude Code, Codex and Antigravity each write a session as JSON lines,
appended while it runs (:mod:`langslice.job.transcripts` reads all three).
:class:`TranscriptWords` finds the transcript whose ``start_job`` call names
a job's folder and tails it, giving the viewer the records LangSlice's own
agent trace would hold: one ``session`` record, then a ``model`` record per
message (``text``) and per reasoning summary (``thought``), from that call
on. Once the run has ended and the app's hook has copied the transcript into
the job's ``trace/``, the copy is read the same way, so the words stay after
the app's own file is gone.

Read-only, and only on this computer.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from langslice.core.jsonable import JsonObject
from langslice.job.folder.layout import (
    EVENTS_FILE,
    JOB_DIRNAME,
    LOGS_DIR,
    TRACE_DIR,
    held_image_folder,
)
from langslice.job.transcripts import (
    App,
    TranscriptFolder,
    Turn,
    copied_by,
    folder_key,
    model_name,
    objects,
    parse_line,
    read_turn,
)

SEARCH_S = 3.0
EARLY_S = 120.0
LATE_S = 6 * 3600.0
MAX_CANDIDATES = 40


def job_folders(folder: Path, job_file: object) -> frozenset[str]:
    """Name the folders a ``start_job`` call for a job may give.

    Parameters
    ----------
    folder
        The job folder.
    job_file
        What its ``job.json`` holds, or None before it is read.

    Returns
    -------
    frozenset of str
        The job folder, the images folder it sits in and the one its
        ``job.json`` names, each as :func:`folder_key` writes it.
    """
    named = {folder}
    if folder.name == JOB_DIRNAME:
        named.add(folder.parent)
    for record in objects([job_file]):
        images = held_image_folder(folder, dict(record))
        if images is not None:
            named.add(images)
    return frozenset(folder_key(str(one)) for one in named)


def first_call_at(job_folder: Path) -> float | None:
    """Read when a job's first tool call was made.

    Parameters
    ----------
    job_folder
        The job folder, whose ``logs/events.jsonl`` holds the calls.

    Returns
    -------
    float or None
        The first event's time in seconds since the epoch; None while the
        file holds no event with a time.
    """
    try:
        with (job_folder / LOGS_DIR / EVENTS_FILE).open("rb") as handle:
            first = parse_line(handle.readline()) or {}
        stamp = str(first.get("at") or "")
        moment = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
    except (OSError, ValueError):
        return None
    if moment.tzinfo is None:
        moment = moment.astimezone()
    return moment.timestamp()


def copies(job_folder: Path) -> list[tuple[App, Path]]:
    """List the app transcripts copied into a job's ``trace/``, newest first.

    Parameters
    ----------
    job_folder
        The job folder.

    Returns
    -------
    list of (App, Path)
        Each copy with the app that wrote it.
    """
    try:
        files = [p for p in (job_folder / TRACE_DIR).glob("*.jsonl") if p.is_file()]
        files.sort(key=lambda p: p.stat().st_mtime_ns, reverse=True)
    except OSError:
        return []
    return [(app, path) for path in files if (app := copied_by(path)) is not None]


@dataclass
class _Reader:
    """One transcript, read by byte offset; only complete lines are taken."""

    app: App
    path: Path
    offset: int = 0
    partial: bytes = b""
    model: str = ""

    def read(self) -> list[Turn]:
        """Read the turns appended since the last read, each with its model."""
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
        turns: list[Turn] = []
        for line in whole.split(b"\n"):
            record = parse_line(line)
            turn = read_turn(record) if record is not None else None
            if turn is None:
                continue
            self.model = turn.model or self.model
            turns.append(Turn(turn.at, self.model, turn.summaries, turn.messages, turn.opened))
        return turns


def _candidates(
    folders: Sequence[TranscriptFolder], since: float, until: float
) -> list[tuple[App, Path]]:
    """List the transcripts that may be a job's, the likeliest first."""
    near: list[tuple[float, App, Path]] = []
    for folder in folders:
        for pattern in folder.patterns:
            for path in folder.root.glob(pattern):
                try:
                    changed = path.stat().st_mtime
                except OSError:
                    continue
                if since - EARLY_S <= changed <= until + LATE_S:
                    near.append((abs(changed - until), folder.app, path))
    near.sort(key=lambda one: one[0])
    return [(app, path) for _, app, path in near[:MAX_CANDIDATES]]


@dataclass
class TranscriptWords:
    """The words of the coding agent session that runs one job.

    Parameters
    ----------
    folders
        The apps' transcript folders (:func:`~langslice.job.transcripts.transcript_folders`).
    clock
        The seconds that pace the search.
    """

    folders: Sequence[TranscriptFolder]
    clock: Callable[[], float] = time.monotonic
    _job: _Reader | None = None
    _started: bool = False
    _since: float | None = None
    _searched_at: float = float("-inf")
    _readers: dict[Path, _Reader] = field(default_factory=dict[Path, _Reader])

    def read(self, job_folder: Path, job_file: object, until: float) -> list[JsonObject]:
        """Read the records written since the last call.

        Parameters
        ----------
        job_folder
            The folder the job's files are in (``<images>/langslice``).
        job_file
            What its ``job.json`` holds, or None before it is read.
        until
            When the job's files last changed (seconds since the epoch).

        Returns
        -------
        list of JsonObject
            Trace records (``session``, ``model``) in the order written;
            empty until the job has made a tool call and its transcript is
            known.
        """
        if self._job is not None:
            return self._records(self._job.read())
        now = self.clock()
        if now - self._searched_at < SEARCH_S:
            return []
        self._searched_at = now
        self._since = self._since or first_call_at(job_folder)
        found = copies(job_folder)
        if self._since is not None:
            found += _candidates(self.folders, self._since, until)
        folders = job_folders(job_folder, job_file)
        for app, path in found:
            reader = self._readers.setdefault(path, _Reader(app, path))
            turns = reader.read()
            opening = [n for n, turn in enumerate(turns) if turn.opened & folders]
            if opening:
                self._job, self._readers = reader, {}
                return self._records(turns[opening[0] :])
        return []

    def _records(self, turns: list[Turn]) -> list[JsonObject]:
        assert self._job is not None
        records: list[JsonObject] = []
        for turn in turns:
            if not self._started:
                self._started = True
                name = model_name(turn.model) or None
                session = {"kind": "session", "agent": self._job.app.value, "model": name}
                records.append({**session, "at": turn.at})
            records += [
                {"kind": "model", "thought": text, "at": turn.at} for text in turn.summaries
            ]
            records += [{"kind": "model", "text": text, "at": turn.at} for text in turn.messages]
        return records
