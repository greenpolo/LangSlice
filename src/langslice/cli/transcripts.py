"""``langslice session-end``: a coding agent's transcript copied into its job.

The app plugins (``connectors/claude-code``, ``connectors/codex``,
``connectors/antigravity``) run this when a registration agent's session
ends, with the app's hook input (JSON) on stdin: Claude Code's and Codex's
``SubagentStop`` for the ``register`` agent (``agent_transcript_path``, else
Claude Code's ``<session>/subagents/agent-<agent_id>.jsonl`` beside
``transcript_path``), or Antigravity's ``Stop`` (``transcriptPath``,
``conversationId``), which ends any conversation: there the transcripts read
are the one that stopped and those of the subagents it started
(:func:`subagent_transcripts`), and only an agent that opened a job with
``start_job`` is copied. Otherwise the job folders a transcript worked on are
the ones its ``langslice job FOLDER ...`` commands and ``open_job(...)`` calls
name, and the ones its MCP ``start_job`` calls open (:func:`started_jobs`).
Each gets the transcript in ``trace/<app>_<session id>.jsonl``
(:func:`langslice.job.transcripts.copy_name`; rewritten at each end of the
session, so the copy is the latest), beside LangSlice's own agent's traces,
with inline image data replaced by its size (:func:`slim`). The LangSlice
window reads the copy as it read the live transcript. When the transcript
submitted a job (:data:`SUBMIT_PATTERN`), or the job's own checkpoint says it
is submitted (:func:`job_submitted`), that job's own Python environment is
then removed, its package list kept
(:func:`langslice.cli.job.environment.remove`).

Each copy gets a launch check beside it, ``trace/<app>_<session id>.launch.json``
(:func:`launch_check`): whether the agent's first user message is, character
for character, one of the job's saved launch prompts (``logs/launches/``,
``langslice job FOLDER launch``), which the main session must pass on
unchanged. Codex keeps the message a parent sends its subagent encrypted, so
there the check says it found none.

Never fails a session: anything that goes wrong is said on stderr, and
stdout is ``{}`` (what an Antigravity ``Stop`` hook answers to let the agent
stop).
"""

from __future__ import annotations

import difflib
import json
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from urllib.parse import unquote, urlparse

from langslice.job.transcripts import (
    App,
    copy_name,
    first_user_message,
    parse_line,
    started_names,
)

if TYPE_CHECKING:
    from langslice.job.folder.layout import JobLayout

_UNQUOTED = r"[^\s\"';|&]+" if sys.platform == "win32" else r"[^\s\"'\\;|&]+"
FOLDER_PATTERNS = (
    re.compile(r"""langslice\s+job\s+(?:"([^"]+)"|'([^']+)'|(""" + _UNQUOTED + "))"),
    re.compile(r"""open_job\(\s*(?:r?"([^"]+)"|r?'([^']+)')"""),
    re.compile(r"Register the brain in job folder (.+?)\. Call start_job"),
)
SUBMIT_PATTERN = re.compile(r"langslice\s+job\s+\S+\s+submit\b|\.submit\(")
MCP_SUBMIT = re.compile(r"(?:^|__)submit$")
NOT_FOLDERS = frozenset({"-h", "--help"})
INLINE_DATA_CHARS = 4096
_BASE64 = re.compile(r"[A-Za-z0-9+/=\s]+")
SUBAGENT_LOG = re.compile(r'"logAbsoluteUri":\s*"(file:[^"]+)"')
FULL_TRANSCRIPT = "transcript_full.jsonl"

HOOK_FAILURES = (AttributeError, LookupError, OSError, TypeError, ValueError)


def add_parser(subparsers: Any) -> None:
    p = subparsers.add_parser(
        "session-end",
        help="Copy a coding agent's transcript into the job folders it worked on "
        "(the hook the app plugins run; reads the hook's JSON on stdin)",
    )
    p.add_argument(
        "--harness",
        required=True,
        choices=tuple(app.slug for app in App),
        help="The app whose hook calls this",
    )


def run(args: Any) -> None:
    try:
        hook = json.loads(sys.stdin.read() or "{}")
        for folder in session_end(hook, args.harness):
            print(f"langslice: transcript copied to {folder}", file=sys.stderr)
    except HOOK_FAILURES as exc:
        print(f"langslice session-end: {type(exc).__name__}: {exc}", file=sys.stderr)
    print("{}")


def session_end(hook: dict[str, Any], harness: str) -> list[Path]:
    """Copy the hook's transcripts into each job folder they name; the copies."""
    app = next(one for one in App if one.slug == harness)
    transcript = transcript_path(hook)
    if transcript is None or not transcript.is_file():
        return []
    session = str(
        hook.get("agent_id")
        or hook.get("conversationId")
        or hook.get("session_id")
        or transcript.stem
    )
    text = transcript.read_text(encoding="utf-8", errors="replace")
    cwd = Path(str(hook.get("cwd") or "."))
    if app is not App.ANTIGRAVITY:
        return copy_transcript(
            app, session, text, job_folders(_said(text), cwd, started_jobs(text))
        )
    copies: list[Path] = []
    for conversation, path in [(session, transcript), *subagent_transcripts(text)]:
        said = text if path == transcript else path.read_text(encoding="utf-8", errors="replace")
        folders = job_folders("", cwd, started_jobs(said))
        copies += copy_transcript(app, conversation, said, folders)
    return copies


def copy_transcript(app: App, session: str, text: str, folders: list[Path]) -> list[Path]:
    """Copy one transcript into each of *folders* with its launch check, and
    remove a submitted job's environment; the copies."""
    from langslice.cli.job import environment as jobenv
    from langslice.job.folder.layout import JobLayout

    submitted = SUBMIT_PATTERN.search(_said(text)) is not None or called(text, MCP_SUBMIT)
    copies: list[Path] = []
    for folder in folders:
        layout = JobLayout(folder)
        target = layout.trace_dir / copy_name(app, session)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(slim_lines(text), encoding="utf-8", newline="\n")
        copies.append(target)
        write_launch_check(layout, text, target.with_suffix(".launch.json"))
        if submitted or job_submitted(layout):
            jobenv.remove(layout)
    return copies


def subagent_transcripts(text: str) -> list[tuple[str, Path]]:
    """The subagents an Antigravity transcript started: each one's
    conversation id and its full transcript (``transcript_full.jsonl`` beside
    the ``logAbsoluteUri`` that ``invoke_subagent`` answers with), those that
    exist."""
    found: list[tuple[str, Path]] = []
    for match in SUBAGENT_LOG.finditer(_said(text)):
        log = Path(unquote(urlparse(match.group(1)).path).lstrip("/"))
        log = log if log.is_absolute() else Path("/") / log
        full = log.with_name(FULL_TRANSCRIPT)
        path = full if full.is_file() else log
        conversation = path.parents[2].name
        if path.is_file() and all(conversation != one for one, _ in found):
            found.append((conversation, path))
    return found


def job_submitted(layout: JobLayout) -> bool:
    """Tell whether the job's checkpoint (``state.json``) says it is submitted.

    It finds a submit the transcript's text does not show: a command run
    through a shell variable, a wrapper script, or a script's ``job.submit``
    under another name.

    Parameters
    ----------
    layout
        The job folder.

    Returns
    -------
    bool
        True when it does; False also when the file is missing or does not
        read.
    """
    try:
        text = layout.state_file.read_text(encoding="utf-8")
        state = cast("object", json.loads(text))
    except (OSError, ValueError):
        return False
    if not isinstance(state, dict):
        return False
    return cast("dict[str, object]", state).get("submitted") is True


def transcript_path(hook: dict[str, Any]) -> Path | None:
    """The transcript of the agent whose session ended."""
    named = hook.get("agent_transcript_path") or hook.get("transcriptPath")
    if named:
        return Path(str(named)).expanduser()
    main, agent = hook.get("transcript_path"), hook.get("agent_id")
    if main and agent:
        main_path = Path(str(main)).expanduser()
        return main_path.with_suffix("") / "subagents" / f"agent-{agent}.jsonl"
    return Path(str(main)).expanduser() if main else None


def job_folders(text: str, cwd: Path, also: list[str] | tuple[str, ...] = ()) -> list[Path]:
    """The job folders *text* (a transcript's strings, :func:`_said`) names,
    then those of *also* (folder names found otherwise, :func:`started_jobs`),
    each a job folder or the image folder beside one, in the order first named."""
    from langslice.toolbox.jobs import NoJob, find

    names = [
        next(group for group in match.groups() if group is not None)
        for pattern in FOLDER_PATTERNS
        for match in pattern.finditer(text)
    ]
    found: list[Path] = []
    seen: set[str] = set()
    for name in [*names, *also]:
        if name in NOT_FOLDERS or name in seen or name.startswith("-"):
            continue
        seen.add(name)
        path = Path(name).expanduser()
        try:
            folder = Path(find(path if path.is_absolute() else cwd / path))
        except (NoJob, OSError, ValueError):
            continue
        if folder not in found:
            found.append(folder)
    return found


def started_jobs(text: str) -> list[str]:
    """The folders the MCP ``start_job`` calls of a JSON-lines transcript
    opened (:func:`langslice.job.transcripts.started_names`), as written."""
    found: list[str] = []
    for line in text.splitlines():
        record = parse_line(line)
        for folder in started_names(record) if record is not None else ():
            if folder not in found:
                found.append(folder)
    return found


def called(text: str, name: re.Pattern[str]) -> bool:
    """Whether a JSON-lines transcript holds an object one of whose strings
    is a tool name *name* matches: an MCP call, under any harness's name."""

    def walk(value: Any) -> bool:
        if isinstance(value, dict):
            return any(
                isinstance(item, str) and name.search(item) for item in value.values()
            ) or any(walk(item) for item in value.values())
        if isinstance(value, list):
            return any(walk(item) for item in value)
        return False

    for line in text.splitlines():
        try:
            if walk(json.loads(line)):
                return True
        except ValueError:
            continue
    return False


def slim_lines(text: str) -> str:
    """The transcript, one JSON record per line, inline image data replaced by
    its size (a line that is not JSON is kept as it is)."""
    out = []
    for line in text.splitlines():
        try:
            out.append(json.dumps(slim(json.loads(line)), ensure_ascii=False))
        except ValueError:
            out.append(line)
    return "\n".join(out) + "\n"


def slim(value: Any) -> Any:
    """*value* with every long base64 string replaced by ``<N bytes of inline data>``."""
    if isinstance(value, dict):
        return {key: slim(item) for key, item in value.items()}
    if isinstance(value, list):
        return [slim(item) for item in value]
    if (
        isinstance(value, str)
        and len(value) > INLINE_DATA_CHARS
        and _BASE64.fullmatch(value[:INLINE_DATA_CHARS])
    ):
        return f"<{len(value) * 3 // 4} bytes of inline data>"
    return value


def _said(text: str) -> str:
    """Every string of a JSON-lines transcript as it was typed, one per line
    (a line that is not JSON as it is)."""
    out: list[str] = []

    def walk(value: Any) -> None:
        if isinstance(value, str):
            out.append(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for line in text.splitlines():
        try:
            walk(json.loads(line))
        except ValueError:
            out.append(line)
    return "\n".join(out)


def launch_check(layout: Any, text: str) -> dict[str, Any]:
    """Compare the transcript's first user message with the job's saved launch
    prompts: ``verbatim`` (equal to one, trailing whitespace aside), ``launch``
    (that file, or the closest by ``similarity``: difflib's ratio over the
    words), ``first_difference`` (a character index; None when verbatim) and
    the two lengths. ``{"checked": false, "reason": ...}`` when there is no
    launch file or no first user message."""
    files = sorted(layout.launches_dir.glob("*.md")) if layout.launches_dir.is_dir() else []
    if not files:
        return {
            "checked": False,
            "reason": "the job has no saved launch prompt "
            f"({layout.launches_dir.name}/ is empty or missing)",
        }
    got = first_user_message(text)
    if got is None:
        return {"checked": False, "reason": "no first user message found in the transcript"}
    got = got.rstrip()
    best: tuple[float, str, str] | None = None
    words = got.split()
    for path in files:
        expected = path.read_text(encoding="utf-8").rstrip()
        if expected == got:
            ratio = 1.0
        else:
            ratio = difflib.SequenceMatcher(None, expected.split(), words, autojunk=False).ratio()
        if best is None or ratio > best[0]:
            best = (ratio, path.name, expected)
    assert best is not None
    ratio, name, expected = best
    verbatim = expected == got
    first = None
    if not verbatim:
        first = next(
            (i for i, (a, b) in enumerate(zip(expected, got, strict=False)) if a != b),
            min(len(expected), len(got)),
        )
    return {
        "checked": True,
        "verbatim": verbatim,
        "launch": name,
        "similarity": round(ratio, 4),
        "first_difference": first,
        "expected_chars": len(expected),
        "got_chars": len(got),
    }


def write_launch_check(layout: Any, text: str, target: Path) -> None:
    """Write :func:`launch_check` to *target*; never raises."""
    try:
        target.write_text(
            json.dumps(launch_check(layout, text), indent=1) + "\n", encoding="utf-8", newline="\n"
        )
    except HOOK_FAILURES as exc:
        print(f"langslice session-end: launch check: {type(exc).__name__}: {exc}", file=sys.stderr)
