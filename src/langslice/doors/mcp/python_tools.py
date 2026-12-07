"""The MCP door's code-mode tools: ``python``, ``python_wait`` and ``python_restart``.

They exist when the job's ``agent_mode`` is ``code`` and work one
:class:`~langslice.doors.mcp.kernel.Kernel` per open job. Each answers as the
toolbox's tools do (:func:`langslice.doors.mcp.pages.result_blocks`): a short
JSON body, then the pictures the code drew, the newest
:attr:`~langslice.doors.mcp.kernel.KernelLimits.inline_pictures` of them,
shrunk together when the reply would pass the host's budget.
"""

from __future__ import annotations

from collections.abc import Callable, Coroutine
from pathlib import Path
from typing import Any

from anyio import to_thread
from mcp.types import ContentBlock
from PIL import Image

from langslice.core.pictures.media_keys import TOOL_MEDIA_PARTS_KEY
from langslice.doors.mcp.kernel import LIMITS, Kernel, Outcome
from langslice.doors.mcp.pages import result_blocks

PYTHON_TOOLS = ("python", "python_wait", "python_restart")

RUNNING = (
    "Your code is still running after {waited} s. Call python_wait to wait for it, or "
    "python_restart to stop it (its variables are lost)."
)
BUSY = (
    "Code you sent earlier is still running: call python_wait for its result, or "
    "python_restart to stop it."
)
IDLE = "No code is running."
FRESH = "A fresh kernel is running, with `job` open; earlier variables are gone."


def _wait(wait_s: float) -> float:
    return min(max(float(wait_s), 0.0), LIMITS.max_wait_s)


def _picture(path: str) -> Image.Image | None:
    try:
        with Image.open(path) as opened:
            return opened.convert("RGB")
    except OSError:
        return None


def outcome_reply(outcome: Outcome, *, restarted: bool = False) -> dict[str, Any]:
    """The JSON body and pictures of one code-mode tool's answer."""
    body: dict[str, Any] = {"status": outcome.status}
    if outcome.status == "running":
        body["message"] = RUNNING.format(waited=outcome.waited_s)
    elif outcome.status == "busy":
        body["message"] = BUSY
    elif outcome.status == "idle":
        body["message"] = FRESH if restarted else IDLE
    elif outcome.status == "stopped":
        body["message"] = outcome.detail
    result = outcome.result
    if result is None:
        return body
    body["seconds"] = result.seconds
    if result.printed:
        body["printed"] = result.printed
    if result.value is not None:
        body["value"] = result.value
    if result.error is not None:
        body["error"] = result.error
    inline = list(result.pictures[-LIMITS.inline_pictures :])
    earlier = list(result.pictures[: -LIMITS.inline_pictures])
    if earlier:
        body["pictures_not_shown"] = earlier
    pictures = [picture for picture in map(_picture, inline) if picture is not None]
    if pictures:
        body["pictures_shown"] = inline
        body[TOOL_MEDIA_PARTS_KEY] = pictures
    return body


def code_tools(
    kernel: Kernel, traced: Callable[[str, dict[str, Any], list[ContentBlock]], None]
) -> list[Callable[..., Coroutine[Any, Any, list[ContentBlock]]]]:
    """The three tools over *kernel*; *traced* records each call and its answer."""

    async def python(code: str, wait_s: float = LIMITS.default_wait_s) -> list[ContentBlock]:
        """Run Python code in this job's kernel: a Python process of its own,
        started with the job's Python, where the variable `job` is this job
        opened with LangSlice's library (`help(job)` lists its methods; every
        tool is one) and variables last from one call to the next. The reply has
        what the code printed, the value of its last line when that line is an
        expression, the error and its traceback, and the pictures the code drew:
        those of `job` methods (look, overlays, fits) and any image passed to
        `job.pictures.show(image)` (a picture, a PIL image or an array). Code that runs
        longer than wait_s seconds (at most 600) keeps running: call
        python_wait for its result."""
        outcome = await to_thread.run_sync(kernel.run, code, _wait(wait_s))
        blocks = result_blocks(outcome_reply(outcome))
        traced("python", {"code": code, "wait_s": wait_s}, blocks)
        return blocks

    async def python_wait(wait_s: float = LIMITS.default_wait_s) -> list[ContentBlock]:
        """Wait up to wait_s more seconds (at most 600) for code still running
        in the kernel, and return its result as python does."""
        outcome = await to_thread.run_sync(kernel.wait, _wait(wait_s))
        blocks = result_blocks(outcome_reply(outcome))
        traced("python_wait", {"wait_s": wait_s}, blocks)
        return blocks

    async def python_restart() -> list[ContentBlock]:
        """Stop the kernel, and any code running in it, and start a fresh one
        with `job` opened again. Every variable is lost; what the code wrote to
        the job stays."""
        outcome = await to_thread.run_sync(kernel.restart)
        blocks = result_blocks(outcome_reply(outcome, restarted=True))
        traced("python_restart", {}, blocks)
        return blocks

    return [python, python_wait, python_restart]


def job_kernel(folder: Path, *, python: str = "", atlas_loader: str = "") -> Kernel:
    """The kernel of the job in *folder*, not started yet: it starts on the first
    ``python`` call (*python* and *atlas_loader* as :class:`Kernel` takes them)."""
    return Kernel(folder, python=python, atlas_loader=atlas_loader)
