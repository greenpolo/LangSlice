"""The tools by name, and the one context manager every tool call runs in."""

from __future__ import annotations

import contextlib
import json
import uuid
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal, get_args

from langslice.core.pictures.picture import Picture
from langslice.core.refusal import RefusedError
from langslice.job.folder.events import Door, ToolEnd, ToolStart
from langslice.job.job import Job

ToolName = Literal[
    "look",
    "status",
    "review_comments",
    "mark_damage",
    "set_landmarks",
    "landmark_triangulation",
    "submit",
    "export_maps",
]
TOOL_NAMES: tuple[ToolName, ...] = get_args(ToolName)
WRITING_TOOLS: frozenset[str] = frozenset(
    {"mark_damage", "set_landmarks", "landmark_triangulation", "submit"}
)
"""The tools that write the job, each inside one write block."""
LONG_TOOLS: frozenset[str] = frozenset({"export_maps"})
"""The tools that hold no block: each enters one only to apply."""
SERVED: tuple[ToolName, ...] = ("look", "status")
"""The tools the MCP door serves besides ``start_job`` and ``show_stack``: every write is a
script's."""
MCP_TOOLS: tuple[str, ...] = ("start_job", "show_stack", *SERVED)
"""Every tool the MCP door lists, in order."""
EVENT_ARGS_BYTES = 2048


@dataclass
class ToolCall:
    """One tool call in progress: the pictures its ``tool_end`` line lists."""

    job: Job
    views: list[str] = field(default_factory=list[str])

    def shown(self, pictures: Sequence[Picture]) -> None:
        """List *pictures*, saved, on the call's ``tool_end``."""
        layout = self.job.layout
        self.views += [layout.relative(str(p.path)) for p in pictures if p.path is not None]


@contextlib.contextmanager
def tool_call(
    job: Job,
    door: Door,
    name: str,
    targets: Sequence[str],
    arguments: Mapping[str, object],
) -> Iterator[ToolCall]:
    """Run one call of tool *name* between its ``tool_start`` and ``tool_end`` lines, *targets*
    the sections it names: a writing tool in a write block, another of :data:`TOOL_NAMES` in a
    read block, a long tool or the MCP door's own in none. A refusal or a crash ends it failed
    and is raised."""
    encoded = json.dumps(arguments, default=str, ensure_ascii=False).encode("utf-8")
    cut = len(encoded) > EVENT_ARGS_BYTES
    line: dict[str, object] = {
        "name": name,
        "execution_id": uuid.uuid4().hex,
        "door": door,
        "target_ids": list(dict.fromkeys(targets)),
        "args": encoded[:EVENT_ARGS_BYTES].decode("utf-8", "ignore")
        if cut
        else json.loads(encoded),
        "args_truncated": cut,
    }
    _log(job, ToolStart.model_validate(line))
    held = (
        job.writing()
        if name in WRITING_TOOLS
        else job.reading()
        if name in TOOL_NAMES and name not in LONG_TOOLS
        else contextlib.nullcontext()
    )
    call = ToolCall(job)
    try:
        with held:
            yield call
    except RefusedError as refused:
        _log(job, ToolEnd.model_validate({**line, "failed": True, "status": refused.status.value}))
        raise
    except Exception:
        _log(job, ToolEnd.model_validate({**line, "failed": True, "status": "error"}))
        raise
    _log(job, ToolEnd.model_validate({**line, "views": list(call.views)}))


def _log(job: Job, line: ToolStart | ToolEnd) -> None:
    if job.persist:
        job.layout.log(line)
