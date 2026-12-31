"""Watching job folders by polling their files: what the agent viewer shows."""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path, PurePosixPath
from typing import Any

from pydantic import ValidationError

from langslice.core.jsonable import to_jsonable
from langslice.core.stack.stack import Stack
from langslice.core.stack.status import status_rows
from langslice.gui.labels import label as tool_title
from langslice.gui.pictures.render import render_key
from langslice.gui.watch.codex import CodexWords, session_roots
from langslice.gui.watch.doing import agent_doing, engine_doing
from langslice.gui.watch.focus import (
    FOLLOWED_READS,
    Focus,
    joined,
    shown_focus,
    started_focus,
    written_focus,
)
from langslice.gui.watch.seen import Seen
from langslice.gui.watch.transcripts import TranscriptWords, projects_root
from langslice.job.folder.events import (
    EVENT,
    CliCall,
    Event,
    JobOpen,
    ScriptEnd,
    ScriptStart,
    ScriptWrite,
    ToolEnd,
    ToolStart,
    WorkEnd,
    WorkStart,
    WorkStep,
)
from langslice.job.folder.layout import (
    EVENTS_FILE,
    JOB_DIRNAME,
    JOB_FILE,
    LOGS_DIR,
    VIEWS_DIR,
    VIEWS_INDEX,
    held_image_folder,
)
from langslice.job.stack_files import StackReader
from langslice.runtime.processes import process_alive

POLL_S = 0.25
RECENT_S = 30.0
IDLE_S = 600.0
MAX_RECENT = 40
PICTURE = "view.jpg"
MAX_TEXT = 60_000
MAX_ARGS = 2048
_SAID_KINDS = {
    "session",
    "model",
    "agent_call",
    "agent_call_end",
    "agent_seen",
    "agent_patch",
}
AGENT_DOOR = "agent_own"
SCRIPT_KEY = "script:"
ALIVE_CHECK_S = 2.0


class _Tail:
    """New complete lines of an append-only file, by byte offset."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.offset = 0
        self.partial = b""

    def read(self) -> tuple[list[dict[str, Any]], bool]:
        """``(records, truncated)``: the complete lines appended since the last read, parsed;
        *truncated* if the file shrank."""
        try:
            size = self.path.stat().st_size
        except OSError:
            return [], False
        if size < self.offset:
            return [], True
        if size == self.offset:
            return [], False
        try:
            with self.path.open("rb") as handle:
                handle.seek(self.offset)
                data = handle.read(size - self.offset)
        except OSError:
            return [], False
        self.offset += len(data)
        data = self.partial + data
        *lines, self.partial = data.split(b"\n")
        records = []
        for line in lines:
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict):
                records.append(record)
        return records, False


class _Whole:
    """A file replaced whole (temp file and rename): reread when it changes."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.stamp: tuple[int, int] | None = None
        self.value: Any = None

    def read(self) -> bool:
        """Reread when the size or time changed; whether the value changed."""
        for attempt in (0, 1):
            try:
                info = self.path.stat()
                stamp = (info.st_size, info.st_mtime_ns)
                if stamp == self.stamp:
                    return False
                value = json.loads(self.path.read_text(encoding="utf-8"))
            except FileNotFoundError:
                if attempt == 0:
                    continue
                if self.stamp is None:
                    return False
                self.stamp, self.value = None, None
                return True
            except (OSError, ValueError):
                if attempt == 0:
                    continue
                return False
            self.stamp, self.value = stamp, value
            return True
        return False


def _when(at: object) -> float | None:
    """A record's ``at`` in seconds (an event's is UTC, a transcript's local time)."""
    try:
        moment = datetime.fromisoformat(str(at))
    except ValueError:
        return None
    return (moment if moment.tzinfo else moment.astimezone()).timestamp()


def _events(records: list[dict[str, Any]]) -> list[Event]:
    """The event lines LangSlice writes; a line of another kind is skipped."""
    events: list[Event] = []
    for record in records:
        try:
            events.append(EVENT.validate_python(record))
        except ValidationError:
            continue
    return events


def _in_time_order(
    said: list[dict[str, Any]], events: list[Event]
) -> list[tuple[float, int, dict[str, Any] | Event]]:
    """A transcript's records and the events in one order: by time, a model turn first."""
    out: list[tuple[float, int, dict[str, Any] | Event]] = []
    last = float("-inf")
    for record in said:
        when = _when(record.get("at"))
        last = last if when is None else when
        out.append((last, 0, record))
    last = float("-inf")
    for event in events:
        when = _when(event.at)
        last = last if when is None else when
        out.append((last, 1, event))
    out.sort(key=lambda entry: (entry[0], entry[1]))
    return out


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _list(value: Any) -> list[Any]:
    return value if isinstance(value, list) else []


def _short(value: Any, limit: int = MAX_TEXT) -> str:
    text = value if isinstance(value, str) else ""
    return text if len(text) <= limit else text[:limit] + " …"


def _capped_args(args: Any) -> Any:
    """A tool call's arguments as the events file holds them, kept within ``MAX_ARGS``."""
    if args is None:
        return None
    text = args if isinstance(args, str) else json.dumps(args, default=str)
    if len(text) <= MAX_ARGS:
        return args
    return text[:MAX_ARGS] + " …"


def _view_folder(path: str) -> str:
    """A view's folder as ``views.jsonl`` names it, from a picture path."""
    path = path.replace("\\", "/")
    return path[: -len(PICTURE) - 1] if path.endswith("/" + PICTURE) else path.rstrip("/")


def _sections_words(ids: list[Any], limit: int = 3) -> str:
    names = [str(i) for i in ids if i not in (None, "")]
    if len(names) <= limit:
        return ", ".join(names)
    return ", ".join(names[:limit]) + f" and {len(names) - limit} more"


@dataclass
class Picture:
    """One saved picture: its number (``views.jsonl`` ``seq``) and folder."""

    number: int
    folder: Path


def shown_model(model: object) -> object:
    """A model id as people write it: ``gpt-6.3-astra`` as ``GPT-6.3 Astra``; another value
    as it is."""
    if not isinstance(model, str) or not model.lower().startswith("gpt-"):
        return model
    head, *rest = model.split("-")[1:]
    return " ".join(["GPT-" + head, *(word.capitalize() for word in rest)])


def _job_name(folder: Path) -> str:
    """Name a job by its images folder and the folder above it, ``M01/images``."""
    named = folder.parent if folder.name == JOB_DIRNAME else folder
    above = named.parent.name
    return f"{above}/{named.name}" if above else named.name


def _duration(seconds: float) -> str:
    """*seconds* in the largest whole unit: ``12 min``, ``3 h``, ``4 days``."""
    minutes = seconds / 60.0
    if minutes < 60:
        return f"{max(1, int(minutes))} min"
    hours = minutes / 60.0
    if hours < 48:
        return f"{int(hours)} h"
    return f"{int(hours / 24)} days"


@dataclass
class JobWatcher:
    """One job folder, watched."""

    folder: Path
    clock: Callable[[], float] = time.time
    generation: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.folder = Path(self.folder)
        self._reset()

    def _reset(self) -> None:
        f = self.folder
        self.generation += 1
        self.events = _Tail(f / LOGS_DIR / EVENTS_FILE)
        self.views = _Tail(f / VIEWS_INDEX)
        self.words = TranscriptWords(projects_root())
        self.codex = CodexWords(session_roots(f))
        self.scripts: dict[str, dict[str, Any]] = {}
        self.alive_checked = 0.0
        self.state = StackReader(f)
        self.job = _Whole(f / JOB_FILE)
        self.items: list[dict[str, Any]] = []
        self.pictures: dict[int, Picture] = {}
        self.open_tools: dict[str, dict[str, Any]] = {}
        self.session: dict[str, Any] = {}
        self.door: str | None = None
        self.state_version = 0
        self.rows: list[dict[str, Any]] = []
        self.rows_stale = False
        self.stack: Stack | None = None
        self.followed: Focus | None = None
        self.read_ended: float | None = None
        self.wrote_at: float | None = None
        self.polled_at = 0.0
        self.calls_ended = 0

    def poll(self, *, force: bool = False) -> None:
        """Read what changed since the last round (at most every ``POLL_S``)."""
        with self._lock:
            now = self.clock()
            if not force and now - self.polled_at < POLL_S:
                return
            self.polled_at = now
            self._poll()

    def _poll(self) -> None:
        events, cut_events = self.events.read()
        views, cut_views = self.views.read()
        if cut_events or cut_views:
            self._reset()
            self._poll()
            return
        said = self._said()
        for _, _, record in _in_time_order(said, _events(events)):
            if isinstance(record, dict):
                self._add_said(record)
            else:
                self._add_event(record)
        for record in views:
            self._add_view(record)
        ended = self._gone_scripts()
        changed = bool(events or views or said or ended)
        if self.job.read():
            changed = True
        state_changed = self.state.read() or self.rows_stale
        if state_changed:
            self.rows_stale = False
            self._rows()
        if state_changed or changed:
            self.state_version += 1

    def _said(self) -> list[dict[str, Any]]:
        """New records of the agent's transcript: Claude Code's or Codex's, whichever names the
        job first."""
        until = self.last_change()
        said: list[dict[str, Any]] = []
        if not self.codex.found:
            said += [dict(r) for r in self.words.read(self.folder, self.job.value, until)]
        if not self.words.found:
            said += [dict(r) for r in self.codex.read(self.folder, self.job.value, until)]
        return said

    def seen_picture(self, number: int) -> Seen | None:
        """Picture *number* of those the agent saw, None when there is none."""
        reader = self.codex if self.codex.found else self.words
        return reader.seen.get(number)

    def _gone_scripts(self) -> bool:
        """End the scripts whose process is gone without logging its end; whether any ended."""
        now = self.clock()
        if not self.scripts or now - self.alive_checked < ALIVE_CHECK_S:
            return False
        self.alive_checked = now
        gone = [key for key, item in self.scripts.items() if not process_alive(item.get("pid"))]
        for key in gone:
            self._end_script(key, failed=False, at=datetime.now().astimezone().isoformat())
        return bool(gone)

    def _start_script(self, event: ScriptStart) -> None:
        """A script's run, from its ``script_start``: a call of the viewer's with its code."""
        pid = event.pid
        key = f"{SCRIPT_KEY}{pid}"
        name = PurePosixPath(event.script.replace("\\", "/")).name or "a script"
        item = {
            "kind": "tool",
            "phase": "start",
            "key": key,
            "name": "script",
            "label": "script",
            "title": f"Running {name}",
            "activity": "script",
            "sections": [],
            "failed": False,
            "door": "library",
            "at": event.at,
            "file": name,
            "code": _short(event.source),
            "pid": pid,
            "done": 0,
            "views": [],
            "args": {},
        }
        self.scripts[key] = item
        self.open_tools[key] = item
        self._append(item)

    def _script_wrote(self, event: ScriptWrite) -> None:
        """A script's write: the sections it has written so far, as its progress."""
        call = event.call
        pid = call.split("-")[1] if call.startswith("script-") and call.count("-") >= 2 else ""
        item = self.scripts.get(f"{SCRIPT_KEY}{pid}")
        if item is None:
            return
        written = set(item.get("written") or ()) | set(event.sections)
        item["written"] = sorted(written)
        item["done"] = len(written)
        item["sections"] = item["written"]
        self._append(
            {"kind": "progress", "key": item["key"], "done": item["done"], "total": None}
            | {"at": event.at}
        )

    def _end_script(self, key: str, *, failed: bool, at: object) -> None:
        item = self.scripts.pop(key, None)
        if item is None:
            return
        self.open_tools.pop(key, None)
        title = f"Ran {item['file']}"
        self._append({**item, "phase": "end", "failed": failed, "at": at, "title": title})

    def _append(self, item: dict[str, Any]) -> None:
        item["seq"] = len(self.items) + 1
        self.items.append(item)

    def _add_event(self, event: Event) -> None:
        at = event.at
        door = event.door if isinstance(event, (ToolStart, ToolEnd, CliCall)) else None
        if door:
            self.door = door
        match event:
            case ToolStart() | ToolEnd():
                self._add_tool(event)
            case JobOpen(resumed=resumed):
                self._append(
                    {"kind": "note", "text": "Job reopened" if resumed else "Job opened", "at": at}
                )
            case ScriptWrite():
                self._script_wrote(event)
                self._follow_write(event)
                what = ", ".join(event.property)
                words = _sections_words(list(event.sections))
                self._append(
                    {
                        "kind": "note",
                        "at": at,
                        "text": "A script changed "
                        + (what or "the registration")
                        + (f" ({words})" if words else ""),
                    }
                )
            case CliCall():
                self._add_script_call(event)
            case ScriptStart():
                self._start_script(event)
            case ScriptEnd():
                self._end_script(f"{SCRIPT_KEY}{event.pid}", failed=event.failed, at=at)
            case WorkStart() | WorkEnd():
                self._add_work(event)
                if isinstance(event, WorkStart):
                    self._follow_write(event)
            case WorkStep():
                key = event.call
                if key in self.open_tools:
                    self.open_tools[key]["done"] = event.done
                self._append(
                    {
                        "kind": "progress",
                        "key": key,
                        "section": event.section,
                        "outcome": event.outcome,
                        "done": event.done,
                        "total": event.total,
                        "at": at,
                    }
                )

    def _add_tool(self, event: ToolStart | ToolEnd) -> None:
        """A tool call's start or end, as a call of the viewer's."""
        ending = isinstance(event, ToolEnd)
        if ending:
            self.calls_ended += 1
        key = event.execution_id or str(len(self.items))
        name = event.name or "tool"
        item = {
            "kind": "tool",
            "phase": "end" if ending else "start",
            "key": key,
            "name": name,
            "label": name,
            "title": tool_title(name),
            "sections": list(event.target_ids),
            "failed": event.failed if isinstance(event, ToolEnd) else False,
            "status": event.status if isinstance(event, ToolEnd) else None,
            "step": self.calls_ended if ending else None,
            "door": event.door,
            "at": event.at,
            "views": [_view_folder(view) for view in event.views]
            if isinstance(event, ToolEnd)
            else [],
            "args": _capped_args(event.args),
        }
        if isinstance(event, ToolEnd):
            started = self.open_tools.pop(key, None)
            self._follow(self._shown_focus(event), _when((started or {}).get("at", event.at)))
            if name in FOLLOWED_READS:
                self.read_ended = _when(event.at)
        else:
            self.open_tools[key] = item
            self._follow(started_focus(event), _when(event.at))
        self._append(item)

    def _add_script_call(self, event: CliCall) -> None:
        """A script run an agent made, as a note with its exit code and duration."""
        if event.tool != "python" and event.door != "agent":
            return
        code = event.outcome.get("exit")
        failed = code not in (0, None)
        seconds = event.outcome.get("seconds")
        took = f", {float(seconds):.1f} s" if isinstance(seconds, (int, float)) else ""
        self._append(
            {
                "kind": "note",
                "at": event.at,
                "error": failed,
                "text": f"A script failed (exit {code}{took})"
                if failed
                else f"A script finished{took.replace(',', ' in', 1) if took else ''}",
            }
        )

    def _add_work(self, event: WorkStart | WorkEnd) -> None:
        """An engine or search call's start or end, as a call of the viewer's."""
        key = event.call
        starting = isinstance(event, WorkStart)
        engine = event.engine or "engine"
        doing = engine_doing(engine)
        started = self.open_tools.get(key)
        item = {
            "kind": "tool",
            "phase": "start" if starting else "end",
            "key": key,
            "name": engine,
            "label": engine,
            "title": doing.title,
            "activity": doing.activity,
            "sections": list(event.sections)
            if isinstance(event, WorkStart)
            else list((started or {}).get("sections") or []),
            "failed": isinstance(event, WorkEnd)
            and bool(event.failed)
            and event.failed == event.total,
            "door": "library",
            "at": event.at,
            "total": event.total,
            "done": None if isinstance(event, WorkStart) else event.done,
            "script": event.argv0 if isinstance(event, WorkStart) else "",
            "views": [],
            "args": {},
        }
        if isinstance(event, WorkStart):
            self.open_tools[key] = item
            if item["sections"]:
                self._follow(Focus(tuple(event.sections), engine, key, event.at), _when(event.at))
        else:
            self.open_tools.pop(key, None)
        self._append(item)

    def _add_agent_call(self, record: dict[str, Any]) -> None:
        """One of the agent's own calls from its transcript, as a call of the viewer's."""
        key = str(record.get("id") or "")
        doing = agent_doing(
            str(record.get("tool") or ""),
            str(record.get("words") or ""),
            str(record.get("path") or ""),
            str(record.get("command") or ""),
        )
        picture = self._own_picture(str(record.get("path") or ""))
        sections = self._picture_sections(picture) if picture else []
        item = {
            "kind": "tool",
            "phase": "start",
            "key": key,
            "name": doing.activity,
            "label": doing.activity,
            "title": doing.title,
            "activity": doing.activity,
            "sections": sections,
            "failed": False,
            "door": AGENT_DOOR,
            "background": bool(record.get("background")),
            "at": record.get("at"),
            "views": [picture] if picture else [],
            "args": {},
        }
        if record.get("code"):
            item |= {
                "code": _short(str(record["code"])),
                "diff": bool(record.get("diff")),
                "file": PurePosixPath(str(record.get("path") or "").replace("\\", "/")).name,
            }
        self.open_tools[key] = item
        self._append(item)
        if sections:
            self._follow(
                Focus(tuple(sections), "look", key, record.get("at")), _when(record.get("at"))
            )

    def _end_agent_call(self, record: dict[str, Any]) -> None:
        """The end of one of the agent's own calls."""
        key = str(record.get("id") or "")
        started = self.open_tools.get(key)
        if started is None or (record.get("background") and started.get("background")):
            return
        self.open_tools.pop(key, None)
        self._append(
            {
                **started,
                "phase": "end",
                "failed": bool(record.get("failed")),
                "at": record.get("at"),
            }
        )

    def _add_patch(self, record: dict[str, Any]) -> None:
        """A change the agent made to a file with a patch, as a call that starts and ends at
        once, with the change as its code."""
        name = PurePosixPath(str(record.get("path") or "").replace("\\", "/")).name
        item = {
            "kind": "tool",
            "phase": "start",
            "key": str(record.get("id") or len(self.items)),
            "name": "writing",
            "label": "writing",
            "title": f"Changing {name}",
            "activity": "writing",
            "sections": [],
            "failed": False,
            "door": AGENT_DOOR,
            "at": record.get("at"),
            "file": name,
            "code": _short(str(record.get("diff") or "")),
            "diff": True,
            "views": [],
            "args": {},
        }
        self._append(item)
        self._append({**item, "phase": "end"})

    def _own_picture(self, path: str) -> str | None:
        """*path* as a picture folder of this brain, relative, None when it is not one."""
        if not path:
            return None
        try:
            relative = Path(path).resolve().relative_to(self.folder.resolve())
        except (OSError, ValueError):
            return None
        parts = relative.parts
        if VIEWS_DIR not in parts or relative.name != PICTURE:
            return None
        return _view_folder(relative.as_posix())

    def _picture_sections(self, picture: str) -> list[str]:
        """The sections a picture of this brain shows."""
        parts = PurePosixPath(picture).parts
        ids = [section.id for section in self.stack.in_order()] if self.stack else []
        if len(parts) > 2 and parts[0] == "sections":
            return [sid for sid in ids if Path(sid).stem == parts[1]]
        try:
            held = json.loads((self.folder / picture / "view.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        named = held.get("sections") if isinstance(held, dict) else None
        return [str(name) for name in named] if isinstance(named, list) else []

    def _add_said(self, record: dict[str, Any]) -> None:
        """What an agent said in its transcript, or that its session started."""
        kind = record.get("kind")
        if kind not in _SAID_KINDS:
            return
        if kind == "agent_call":
            self._add_agent_call(record)
            return
        if kind == "agent_call_end":
            self._end_agent_call(record)
            return
        if kind == "agent_seen":
            for number in _list(record.get("numbers")):
                self._append(
                    {
                        "kind": "seen",
                        "number": number,
                        "call": str(record.get("call") or ""),
                        "at": record.get("at"),
                    }
                )
            return
        if kind == "agent_patch":
            self._add_patch(record)
            return
        at = record.get("at")
        if kind == "session":
            self.session = {"model": shown_model(record.get("model")), "agent": record.get("agent")}
            self._append(
                {
                    "kind": "note",
                    "at": at,
                    "text": "Registration started"
                    + (f" ({record['model']})" if record.get("model") else ""),
                }
            )
        elif kind == "model":
            if record.get("thought"):
                self._append({"kind": "reasoning", "at": at, "text": _short(record["thought"])})
            if record.get("text"):
                self._append({"kind": "agent", "at": at, "text": _short(record["text"])})

    def _follow(self, focus: Focus | None, started: float | None) -> None:
        """Take *focus* as the agent's, joined to its batch of reads; None keeps it as it was."""
        if focus is None:
            return
        gap = None if started is None or self.read_ended is None else started - self.read_ended
        self.followed = joined(self.followed, focus, gap)

    def _follow_write(self, event: ScriptWrite | WorkStart) -> None:
        """Take the sections a script wrote or an engine starts on as the agent's focus."""
        at = _when(event.at)
        gap = None if at is None or self.wrote_at is None else at - self.wrote_at
        focus = written_focus(event, self.followed, gap)
        if focus is None:
            return
        self.followed = focus
        self.wrote_at = at

    def _shown_focus(self, event: ToolEnd) -> Focus | None:
        """The focus a followed read that named no section sets when it ends."""
        if self.stack is None:
            return None
        return shown_focus(event, [section.id for section in self.stack.in_order()])

    def _add_view(self, record: dict[str, Any]) -> None:
        number, path = record.get("seq"), record.get("path")
        if not isinstance(number, int) or not isinstance(path, str):
            return
        folder = (self.folder / path).resolve()
        try:
            folder.relative_to(self.folder.resolve())
        except ValueError:
            return
        self.pictures[number] = Picture(number, folder)
        caption, zoom = "", None
        try:
            view = json.loads((folder / "view.json").read_text(encoding="utf-8"))
            caption = str(view.get("caption") or "")
            zoom = _zoom_window(view)
        except (OSError, ValueError, AttributeError):
            pass
        self._append(
            {
                "kind": "picture",
                "number": number,
                "path": _view_folder(path),
                "tool": str(record.get("tool") or ""),
                "label": str(record.get("tool") or "picture"),
                "title": tool_title(str(record.get("tool") or "")),
                "call": record.get("call"),
                "sections": [str(s) for s in record.get("sections") or []],
                "mode": record.get("mode"),
                "caption": _short(caption, 4000),
                "zoom": zoom,
            }
        )

    def _rows(self) -> None:
        """The sections table from the job's state files."""
        state = self.state.value
        self.rows, self.stack = [], None
        if state is None:
            return
        try:
            for row in status_rows(state):
                transform, deformation = row["transform"], row["deformation"]
                self.rows.append(
                    {
                        "id": row["id"],
                        "position_mm": row["position_mm"],
                        "position_source": row["position_source"],
                        "transform": None if transform is None else transform.get("kind"),
                        "deformation": None if deformation is None else deformation["method"],
                        "damaged": row["damaged"],
                        "render_key": render_key(state, row["id"]),
                    }
                )
            self.stack = state
        except (AttributeError, LookupError, OSError, TypeError, ValueError):
            self.rows, self.stack = [], None

    def peek(self) -> None:
        """Read only ``job.json`` and the state files, without tailing the logs."""
        with self._lock:
            self.job.read()
            if self.state.read():
                self.rows_stale = True

    def picture(self, number: int) -> Path | None:
        """The saved ``view.jpg`` of picture *number*, or None."""
        with self._lock:
            found = self.pictures.get(number)
        if found is None:
            return None
        path = found.folder / PICTURE
        return path if path.is_file() else None

    def last_change(self) -> float:
        """When any of the job's files last changed (seconds since the epoch)."""
        latest = self.state.changed_at()
        for path in (
            self.events.path,
            self.views.path,
            self.job.path,
        ):
            try:
                latest = max(latest, path.stat().st_mtime)
            except OSError:
                continue
        return latest

    def current_stack(self) -> Stack | None:
        """The job's stack as the sections table shows it, read now; None without a readable
        state."""
        self.poll()
        with self._lock:
            return self.stack

    def progress(self) -> dict[str, int]:
        """How far the registration is, in sections: ``sections``, ``placed``, ``aligned``,
        ``warped`` and ``checked`` (shown in a picture the agent looked at). It reads
        the state files only, never the agent's logs or transcript, so listing every job stays
        cheap; what the agent looked at counts as of the job's last poll."""
        with self._lock:
            if self.rows_stale:
                self.rows_stale = False
                self._rows()
                self.state_version += 1
            stack = self.stack
        if stack is None:
            return {"sections": 0, "placed": 0, "aligned": 0, "warped": 0, "checked": 0}
        sections = stack.in_order()
        with self._lock:
            seen = {
                section
                for item in self.items
                if item["kind"] == "picture" or item.get("activity") == "looking"
                for section in item.get("sections") or []
            }
        return {
            "sections": len(sections),
            "placed": sum(s.position_source != "initial" for s in sections),
            "aligned": sum(s.transform is not None for s in sections),
            "warped": sum(bool(s.deformation) for s in sections),
            "checked": sum(s.id in seen for s in sections),
        }

    def doing(self) -> dict[str, Any] | None:
        """What the agent is doing now, None between calls: the newest open call's ``title``,
        ``activity``, ``sections``, ``background`` and the candidates ``done`` of ``total``."""
        with self._lock:
            if not self.open_tools:
                return None
            item = list(self.open_tools.values())[-1]
            return {
                "title": item.get("title") or item.get("label") or "",
                "activity": item.get("activity") or "",
                "sections": list(item.get("sections") or []),
                "background": bool(item.get("background")),
                "done": item.get("done"),
                "total": item.get("total"),
                "at": item.get("at"),
            }

    def _focus(self) -> Focus:
        """Return the sections the agent works on (call with the lock held)."""
        if self.followed is not None:
            return self.followed
        if self.stack is None:
            return Focus(())
        return Focus(tuple(section.id for section in self.stack.in_order()))

    def header(self) -> dict[str, Any]:
        job = _dict(self.job.value)
        spec = _dict(job.get("spec"))
        images = held_image_folder(self.folder, job)
        if images is None and self.folder.name == JOB_DIRNAME:
            images = self.folder.parent
        path = None if images is None else str(images)
        return {
            "name": _job_name(self.folder),
            "path": path,
            "folder": str(self.folder),
            "atlas": spec.get("atlas"),
            "plane": spec.get("plane"),
            "tasks": spec.get("tasks"),
            "model": self.session.get("model") or spec.get("model"),
            "door": self.door,
            "exists": self.folder.is_dir(),
        }

    def status(self) -> dict[str, str]:
        state = self.state.value
        latest = self.last_change()
        quiet_s = self.clock() - latest
        if state is not None and state.submitted:
            word = "Submitted"
        elif self.open_tools or quiet_s < RECENT_S:
            word = "Running"
        elif latest and quiet_s >= IDLE_S:
            word = "Idle"
        else:
            word = "Waiting"
        if word == "Submitted":
            sentence = "Registration complete."
        elif word == "Idle":
            sentence = f"No activity for {_duration(quiet_s)}."
        elif self.open_tools:
            item = list(self.open_tools.values())[-1]
            sentence = str(item.get("title") or item["label"])
        else:
            last = next((i for i in reversed(self.items) if i["kind"] == "tool"), None) or next(
                (i for i in reversed(self.items) if i["kind"] == "picture"), None
            )
            if last is None:
                sentence = (
                    "Waiting for the agent to start."
                    if self.folder.is_dir()
                    else "Waiting for this brain to start."
                )
            else:
                sentence = "Last activity · " + str(last.get("title") or last["label"])
        return {"word": word, "sentence": sentence}

    def snapshot(
        self, since: int = 0, generation: int = 0, state_version: int = -1
    ) -> dict[str, Any]:
        """The page's view of the job: the activity items after *since*, and changed tables."""
        self.poll()
        with self._lock:
            reset = generation != self.generation
            start = 0 if reset else max(0, since)
            out: dict[str, Any] = {
                "generation": self.generation,
                "reset": reset,
                "cursor": len(self.items),
                "items": self.items[start:],
                "header": self.header(),
                "status": self.status(),
                "focus": to_jsonable(asdict(self._focus())),
                "state_version": self.state_version,
            }
            if reset or state_version != self.state_version:
                out["sections"] = self.rows
            return out


def _folder_of(record: dict[str, Any]) -> str | None:
    for key in ("folder", "job_folder", "path"):
        if isinstance(record.get(key), str) and record[key]:
            return record[key]
    return None


class JobList:
    """The jobs one GUI serves, newest first: its given folders and the recent jobs file's."""

    def __init__(self, folders: list[Path] | None = None, *, recent: Path | None = None) -> None:
        self.given = [Path(os.path.abspath(f)) for f in folders or []]
        self.recent = recent
        self.lock = threading.Lock()
        self.watchers: list[JobWatcher] = []
        self._index: dict[Path, int] = {}
        self._recent_stamp: tuple[int, int] | None = None
        for folder in self.given:
            self._add(folder)

    def _add(self, folder: Path) -> JobWatcher:
        known = self._index.get(folder)
        if known is not None:
            return self.watchers[known]
        watcher = JobWatcher(folder)
        self._index[folder] = len(self.watchers)
        self.watchers.append(watcher)
        return watcher

    def add(self, folder: Path) -> tuple[int, JobWatcher]:
        """List the job in *folder* when it is not yet."""
        path = Path(os.path.abspath(folder))
        with self.lock:
            watcher = self._add(path)
            return self._index[path], watcher

    def refresh(self) -> None:
        """Add the jobs the recent-jobs file names that are not listed yet."""
        if self.recent is None:
            return
        try:
            info = self.recent.stat()
            stamp = (info.st_size, info.st_mtime_ns)
            if stamp == self._recent_stamp:
                return
            lines = self.recent.read_text(encoding="utf-8").splitlines()
        except OSError:
            return
        self._recent_stamp = stamp
        seen: list[Path] = []
        for line in reversed(lines):
            try:
                record = json.loads(line)
            except ValueError:
                continue
            folder = _folder_of(record) if isinstance(record, dict) else None
            if folder is None:
                continue
            path = Path(os.path.abspath(folder))
            if path not in seen and path.is_dir():
                seen.append(path)
            if len(seen) >= MAX_RECENT:
                break
        with self.lock:
            for path in reversed(seen):
                self._add(path)

    def get(self, index: int) -> JobWatcher | None:
        with self.lock:
            return self.watchers[index] if 0 <= index < len(self.watchers) else None

    def listing(self) -> list[dict[str, Any]]:
        self.refresh()
        with self.lock:
            watchers = list(self.watchers)
        out = []
        for n, watcher in enumerate(watchers):
            watcher.peek()
            header = watcher.header()
            changed = watcher.last_change()
            out.append(
                {
                    "index": n,
                    "name": header["name"],
                    "path": header["path"],
                    "folder": header["folder"],
                    "atlas": header["atlas"],
                    "changed_at": changed,
                    "status": watcher.status()["word"],
                    "given": watcher.folder in self.given,
                    "review": review_handoff(watcher.folder),
                    "progress": watcher.progress(),
                }
            )
        return out


def review_handoff(folder: Path) -> str:
    """The line a person pastes into their agent app once they have left review comments."""
    return f'Address my review comments in "{folder}".'


def _zoom_window(view: dict[str, Any]) -> list[float] | None:
    """The part of its section's overlay a picture shows, as ``[x0, y0, x1, y1]`` fractions."""
    recipe = view.get("recipe")
    args = recipe.get("args") if isinstance(recipe, dict) else None
    window = args.get("zoom") if isinstance(args, dict) else None
    if not isinstance(window, list) or len(window) != 4:
        return None
    return [float(v) for v in window]
