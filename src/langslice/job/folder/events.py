"""The lines of ``logs/events.jsonl``: one model per ``kind``, written by every door and engine
call and read by the window's Run tab (``gui/watch/jobs.py``).

Every field has a default, so a line an older version wrote reads the same way; a line of a
kind not listed here fails :data:`EVENT` and is skipped by a reader.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, JsonValue, TypeAdapter

Door = Literal["mcp", "library", "cli", "agent"]
ReplyStatus = Literal["ok", "error", "refused"]


class _Line(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore")

    at: str = ""


class _Tool(_Line):
    name: str = "tool"
    execution_id: str = Field(default="", validation_alias=AliasChoices("execution_id", "id"))
    door: Door | None = None
    target_ids: tuple[str, ...] = ()
    args: JsonValue = None
    args_truncated: bool = False


class ToolStart(_Tool):
    """A tool call began: its tool, the sections it names and its arguments (cut to 2 KB as
    JSON text, ``args_truncated``)."""

    kind: Literal["tool_start"] = "tool_start"


class ToolEnd(_Tool):
    """A tool call ended: the pictures it saved (``views``, relative to the job folder)."""

    kind: Literal["tool_end"] = "tool_end"
    views: tuple[str, ...] = ()
    failed: bool = False
    status: ReplyStatus = "ok"


class JobOpen(_Line):
    kind: Literal["open"] = "open"
    resumed: bool = False


class CliCall(_Line):
    """A ``langslice job`` command, or a script run through ``langslice job FOLDER python``."""

    kind: Literal["call"] = "call"
    door: Door | None = None
    tool: str = ""
    args: tuple[str, ...] = ()
    outcome: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])


class ScriptStart(_Line):
    kind: Literal["script_start"] = "script_start"
    script: str = ""
    pid: int | None = None
    source: str = ""
    cut: bool = False


class ScriptEnd(_Line):
    kind: Literal["script_end"] = "script_end"
    pid: int | None = None
    failed: bool = False


class ScriptWrite(_Line):
    """A script's write that landed: what it set, on which sections, under which call."""

    kind: Literal["script_write"] = "script_write"
    property: tuple[str, ...] = ()
    sections: tuple[str, ...] = ()
    notes: dict[str, JsonValue] = Field(default_factory=dict[str, JsonValue])
    argv0: str = ""
    call: str = ""


class WorkStart(_Line):
    """An engine or search call began on its sections (``total`` candidates), with the
    estimate of its time and memory when one was made."""

    kind: Literal["work_start"] = "work_start"
    call: str = ""
    engine: str = "engine"
    work: str = ""
    sections: tuple[str, ...] = ()
    total: int | None = None
    argv0: str = ""
    estimate_s: float | None = None
    estimate_fit_s: float | None = None
    estimate_side: int | None = None
    estimate_ram_gib: float | None = None
    estimate_gpu_gib: float | None = None


class WorkStep(_Line):
    kind: Literal["work_step"] = "work_step"
    call: str = ""
    engine: str = "engine"
    section: str = ""
    outcome: str = ""
    done: int | None = None
    total: int | None = None


class WorkEnd(_Line):
    """An engine call ended, *failed* of its candidates refused."""

    kind: Literal["work_end"] = "work_end"
    call: str = ""
    engine: str = "engine"
    done: int | None = None
    total: int | None = None
    failed: int = 0


Event = Annotated[
    ToolStart
    | ToolEnd
    | JobOpen
    | CliCall
    | ScriptStart
    | ScriptEnd
    | ScriptWrite
    | WorkStart
    | WorkStep
    | WorkEnd,
    Field(discriminator="kind"),
]
EVENT: TypeAdapter[Event] = TypeAdapter(Event)
