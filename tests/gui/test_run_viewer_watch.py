"""What the Run tab's stage shows, as the window reads it: a Codex agent's words, calls and
the pictures it saw from its session; a script's run with its code and the sections it has
written; a patch with its change; the pictures a Claude Code agent saw."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from langslice.gui.watch.jobs import JobWatcher, shown_model
from langslice.gui.watch.transcripts import TranscriptWords

PIXEL = base64.b64encode(
    bytes.fromhex(
        "89504e470d0a1a0a0000000d4948445200000001000000010806000000"
        "1f15c4890000000d49444154789c6360000002000154a24f5d0000000049454e44ae426082"
    )
).decode()
STAMP = "2026-12-13T10:00:{:02d}.000Z"


def _line(record: dict[str, object]) -> str:
    return json.dumps(record, separators=(",", ":")) + "\n"


def _job(tmp_path: Path, name: str) -> Path:
    job = tmp_path / "jobs" / name
    (job / "logs").mkdir(parents=True)
    (job / "logs" / "events.jsonl").write_text(
        _line({"kind": "open", "at": "2026-12-13T10:00:00+00:00"}), encoding="utf-8"
    )
    return job


def _event(n: int, item: dict[str, object]) -> str:
    return _line(
        {
            "timestamp": STAMP.format(n),
            "type": "event_msg",
            "payload": {"type": "item_completed", "item": item},
        }
    )


def _response(n: int, payload: dict[str, object]) -> str:
    return _line({"timestamp": STAMP.format(n), "type": "response_item", "payload": payload})


def _rollout(sessions: Path, lines: list[str]) -> None:
    day = sessions / "2026" / "12" / "13"
    day.mkdir(parents=True)
    (day / "rollout-2026-12-13T10-00-00-x.jsonl").write_text("".join(lines), encoding="utf-8")


def _opens(n: int, call: str, job: Path) -> list[str]:
    return [
        _response(n, {"type": "custom_tool_call", "call_id": call, "name": "exec", "input": "go"}),
        _event(
            n,
            {"type": "McpToolCall", "tool": "start_job", "arguments": {"image_folder": str(job)}},
        ),
        _response(
            n,
            {
                "type": "custom_tool_call_output",
                "call_id": call,
                "output": [
                    {"type": "input_text", "text": "Script completed"},
                    {"type": "input_image", "image_url": f"data:image/png;base64,{PIXEL}"},
                ],
            },
        ),
    ]


def _said(n: int, text: str) -> str:
    return _event(n, {"type": "AgentMessage", "content": [{"type": "Text", "text": text}]})


def words(watcher: JobWatcher) -> list[str]:
    return [i["text"] for i in watcher.items if i["kind"] == "agent"]


def test_a_codex_session_is_read_for_each_brain_it_opens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _job(tmp_path, "F25"), _job(tmp_path, "M02")
    sessions = tmp_path / "codex_home" / "sessions"
    patch = {
        "type": "FileChange",
        "id": "p1",
        "changes": {"C:/w/library/langslice/job/atlas.py": {"unified_diff": "-a\n+b\n"}},
    }
    _rollout(
        sessions,
        [
            _line(
                {
                    "timestamp": STAMP.format(0),
                    "type": "turn_context",
                    "payload": {"model": "gpt-6.3-astra"},
                }
            ),
            _said(1, "I'll open F25 first."),
            *_opens(2, "c1", first),
            _event(3, patch),
            _said(4, "F25 is done; now M02."),
            *_opens(5, "c2", second),
            _said(6, "M02 is sagittal."),
        ],
    )
    monkeypatch.setenv("LANGSLICE_CODEX_SESSIONS", str(sessions))
    one, two = JobWatcher(first), JobWatcher(second)
    one.poll(force=True)
    two.poll(force=True)
    assert words(one) == ["I'll open F25 first.", "F25 is done; now M02."]
    assert words(two) == ["M02 is sagittal."]
    assert one.header()["model"] == "GPT-6.3 Astra"
    assert [i["number"] for i in one.items if i["kind"] == "seen"] == [1]
    assert [i["number"] for i in two.items if i["kind"] == "seen"] == [1]
    seen = one.seen_picture(1)
    assert seen is not None and seen.media_type == "image/png" and seen.data.startswith(b"\x89PNG")
    changed = [i for i in one.items if i["kind"] == "tool" and i["activity"] == "writing"]
    assert [(i["phase"], i["file"], i["code"], i["diff"]) for i in changed] == [
        ("start", "atlas.py", "-a\n+b\n", True),
        ("end", "atlas.py", "-a\n+b\n", True),
    ]
    assert not [i for i in two.items if i["kind"] == "tool" and i["activity"] == "writing"]


def _named_opening(n: int, job: Path, name: str) -> str:
    reply = {"content": [{"type": "text", "text": f"Brain {name} opened: {job}. 3 sections."}]}
    item = {
        "type": "McpToolCall",
        "tool": "start_job",
        "arguments": {"image_folder": str(job)},
        "result": reply,
    }
    return _event(n, item)


def _on_brain(n: int, brain: str) -> str:
    item = {"type": "McpToolCall", "tool": "show_stack", "arguments": {"brain": brain}}
    return _event(n, item)


def test_a_codex_brain_goes_by_the_name_start_job_gave_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first, second = _job(tmp_path, "M01/images"), _job(tmp_path, "M02/images")
    sessions = tmp_path / "codex_home" / "sessions"
    _rollout(
        sessions,
        [
            _named_opening(1, first, "images"),
            _named_opening(2, second, "images-2"),
            _on_brain(3, "images"),
            _said(4, "A again"),
            _on_brain(5, "images-2"),
            _said(6, "B again"),
        ],
    )
    monkeypatch.setenv("LANGSLICE_CODEX_SESSIONS", str(sessions))
    one, two = JobWatcher(first), JobWatcher(second)
    one.poll(force=True)
    two.poll(force=True)
    assert words(one) == ["A again"]
    assert words(two) == ["B again"]


def test_a_scripts_run_shows_its_code_and_the_sections_it_wrote(tmp_path: Path) -> None:
    job = _job(tmp_path, "F25")
    pid = os.getpid()
    lines = [
        {
            "kind": "script_start",
            "script": "C:/w/scripts/warp.py",
            "pid": pid,
            "source": "import x",
        },
        {"kind": "script_write", "call": f"script-{pid}-1", "sections": ["s1"], "property": []},
        {"kind": "script_write", "call": f"script-{pid}-2", "sections": ["s2"], "property": []},
    ]
    with (job / "logs" / "events.jsonl").open("a", encoding="utf-8") as handle:
        for n, record in enumerate(lines):
            handle.write(_line({**record, "at": f"2026-12-13T10:00:0{n + 1}+00:00"}))
    watcher = JobWatcher(job)
    watcher.poll(force=True)
    started = next(i for i in watcher.items if i["kind"] == "tool")
    assert (started["title"], started["file"], started["code"]) == (
        "Running warp.py",
        "warp.py",
        "import x",
    )
    assert [i["done"] for i in watcher.items if i["kind"] == "progress"] == [1, 2]
    assert watcher.doing() is not None
    with (job / "logs" / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_line({"kind": "script_end", "pid": pid, "failed": True, "at": "x"}))
    watcher.poll(force=True)
    ended = [i for i in watcher.items if i["kind"] == "tool" and i["phase"] == "end"]
    assert [(i["key"], i["failed"], i["title"]) for i in ended] == [
        (f"script:{pid}", True, "Ran warp.py")
    ]
    assert watcher.doing() is None


def test_a_script_whose_process_is_gone_is_ended(tmp_path: Path) -> None:
    job = _job(tmp_path, "F25")
    gone = subprocess.run(
        [sys.executable, "-c", "import os; print(os.getpid())"],
        check=True,
        capture_output=True,
        text=True,
    )
    pid = int(gone.stdout)
    with (job / "logs" / "events.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(_line({"kind": "script_start", "script": "a.py", "pid": pid, "at": "x"}))
    now = [100.0]
    watcher = JobWatcher(job, clock=lambda: now[0])
    watcher.poll(force=True)
    now[0] += 10
    watcher.poll(force=True)
    assert [i["phase"] for i in watcher.items if i["kind"] == "tool"] == ["start", "end"]


def test_a_script_logs_its_start_with_its_source_and_its_failed_end(tmp_path: Path) -> None:
    script = tmp_path / "fit.py"
    script.write_text(
        "from pathlib import Path\n"
        "from langslice.job.folder.layout import JobLayout\n"
        "from langslice.job.script_run import log_script_start\n"
        f"log_script_start(JobLayout(Path(r'{tmp_path / 'job'}'), Path(r'{tmp_path}')))\n"
        "raise SystemError('stop')\n",
        encoding="utf-8",
    )
    subprocess.run([sys.executable, str(script)], capture_output=True, check=False)
    events = (tmp_path / "job" / "logs" / "events.jsonl").read_text(encoding="utf-8")
    start, end = (json.loads(line) for line in events.splitlines())
    assert start["kind"] == "script_start" and start["source"] == script.read_text("utf-8")
    assert (end["kind"], end["pid"], end["failed"]) == ("script_end", start["pid"], True)


def test_the_pictures_a_claude_agent_saw_are_kept(tmp_path: Path) -> None:
    job = _job(tmp_path, "brain")
    projects = tmp_path / "projects" / "p"
    projects.mkdir(parents=True)
    stamp = "2026-12-13T10:00:05.000Z"
    turn = {
        "type": "assistant",
        "timestamp": stamp,
        "message": {
            "model": "claude-opus-5-5",
            "content": [
                {
                    "type": "tool_use",
                    "id": "t0",
                    "name": "mcp__langslice__start_job",
                    "input": {"image_folder": str(job)},
                },
                {
                    "type": "tool_use",
                    "id": "t1",
                    "name": "Write",
                    "input": {"file_path": "C:/w/scripts/fit.py", "content": "print(1)"},
                },
            ],
        },
    }
    image = {
        "type": "image",
        "source": {"type": "base64", "media_type": "image/png", "data": PIXEL},
    }
    result = {
        "type": "user",
        "timestamp": stamp,
        "message": {"content": [{"type": "tool_result", "tool_use_id": "t0", "content": [image]}]},
    }
    (projects / "session.jsonl").write_text(_line(turn) + _line(result), encoding="utf-8")
    words = TranscriptWords(tmp_path / "projects", clock=lambda: 100.0)
    records = words.read(job, None, until=2e9)
    assert [r["numbers"] for r in records if r["kind"] == "agent_seen"] == [[1]]
    written = next(r for r in records if r["kind"] == "agent_call")
    assert (written["code"], written["diff"]) == ("print(1)", False)
    assert words.seen.get(1) is not None


def _claude_turn(call: str, given: dict[str, object], text: str = "") -> str:
    content: list[dict[str, object]] = [{"type": "text", "text": text}] if text else []
    tool = "start_job" if "image_folder" in given else "place"
    content.append(
        {"type": "tool_use", "id": call, "name": f"mcp__langslice__{tool}", "input": given}
    )
    stamp = "2026-12-13T10:00:05.000Z"
    message = {"model": "claude-opus-5-5", "content": content}
    return _line({"type": "assistant", "timestamp": stamp, "message": message})


def _claude_result(call: str, text: str) -> str:
    block = {"type": "tool_result", "tool_use_id": call, "content": text}
    stamp = "2026-12-13T10:00:05.000Z"
    return _line({"type": "user", "timestamp": stamp, "message": {"content": [block]}})


def test_a_claude_brain_goes_by_the_name_start_job_gave_it(tmp_path: Path) -> None:
    one, two = _job(tmp_path / "a", "mouse1"), _job(tmp_path / "b", "mouse1")
    projects = tmp_path / "projects" / "p"
    projects.mkdir(parents=True)
    lines = [
        _claude_turn("t0", {"image_folder": str(one)}),
        _claude_result("t0", "Brain mouse1 opened: 3 sections"),
        _claude_turn("t1", {"image_folder": str(two)}),
        _claude_result("t1", "Brain mouse1-2 opened: 3 sections"),
        _claude_turn("t2", {"brain": "mouse1-2"}, "On the second brain."),
        _claude_result("t2", "placed"),
        _claude_turn("t3", {"brain": "mouse1"}, "Back on the first."),
        _claude_result("t3", "placed"),
    ]
    (projects / "session.jsonl").write_text("".join(lines), encoding="utf-8")
    for job, said, ended in (
        (one, "Back on the first.", "t3"),
        (two, "On the second brain.", "t2"),
    ):
        records = TranscriptWords(tmp_path / "projects", clock=lambda: 100.0).read(
            job, None, until=2e9
        )
        assert [r["text"] for r in records if r["kind"] == "model" and "text" in r] == [said]
        ends = [r["id"] for r in records if r["kind"] == "agent_call_end"]
        assert ended in ends and ({"t2", "t3"} - {ended}).isdisjoint(ends)


def test_a_gpt_model_id_reads_as_its_name() -> None:
    assert shown_model("gpt-6.3-astra") == "GPT-6.3 Astra"
    assert shown_model("Claude Opus 5.5") == "Claude Opus 5.5"


def test_a_scripts_writes_move_the_focus_and_a_warp_loop_joins_its_latest() -> None:
    from langslice.gui.watch.focus import WRITES, Focus, written_focus

    first = {"kind": "script_write", "sections": ["a", "b", "c"], "call": "script-1-1"}
    focus = written_focus(first, None, None)
    assert focus == Focus(("a", "b", "c"), "script_write", "script-1-1", None)
    loop = Focus(("s1",), "script_write", "script-2-1", None)
    for n in range(2, WRITES.kept + 3):
        record = {"kind": "script_write", "sections": [f"s{n}"], "call": f"script-2-{n}"}
        loop = written_focus(record, loop, 1.0) or loop
    assert len(loop.sections) == WRITES.kept
    assert loop.sections[-1] == f"s{WRITES.kept + 2}"
    later = {"kind": "script_write", "sections": ["z"], "call": "script-2-1"}
    assert written_focus(later, loop, WRITES.gap_s + 1) == Focus(
        ("z",), "script_write", "script-2-1", None
    )
    other = {"kind": "script_write", "sections": ["q"], "call": "script-3-1"}
    assert written_focus(other, loop, 0.5) == Focus(("q",), "script_write", "script-3-1", None)
    engine = {"kind": "work_start", "sections": ["x", "y"], "call": "w1"}
    assert written_focus(engine, loop, 0.5) == Focus(("x", "y"), "work_start", "w1", None)
    assert written_focus({"kind": "script_write", "sections": []}, loop, 0.5) is None
