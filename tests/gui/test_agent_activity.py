"""The window learns what the agent does from its transcript: each of its own
calls (a script run, a wait, a picture opened) with the words the agent gave
it, and when it ends; a background command ends with its notice."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from langslice.gui.watch.doing import agent_doing, engine_doing, gerund
from langslice.gui.watch.transcripts import TranscriptWords


def test_a_command_description_reads_as_what_is_going_on() -> None:
    assert gerund("Run batched angle search in background") == (
        "Running batched angle search in background"
    )
    assert gerund("Rerun depth search") == "Rerunning depth search"
    assert gerund("Wait for Elastix pictures") == "Waiting for Elastix pictures"
    assert gerund("Per-hemisphere fits") == "Per-hemisphere fits"
    assert gerund("Open the job") == "Opening the job"
    assert gerund("Edit the script") == "Editing the script"
    assert gerund("Stop the search") == "Stopping the search"


def test_calls_are_sorted_into_what_the_window_animates() -> None:
    script = (
        "cat > scripts/a.py <<'EOF'\nwhile True: pass\nEOF\n./env/Scripts/python.exe scripts/a.py"
    )
    assert agent_doing("Bash", "", "", script).activity == "script"
    assert agent_doing("Bash", "", "", "until grep -q done log; do sleep 30; done").activity == (
        "waiting"
    )
    assert agent_doing("Read", "", "C:/b/views/000037_look_sheet/view.jpg", "").activity == (
        "looking"
    )
    assert agent_doing("Write", "", "C:/a/scripts/fit.py", "").title == "Writing a script"
    assert engine_doing("FireantsSyNRegistration").activity == "warp"
    assert engine_doing("stackfit.search_depths").title == "Searching each section's depth"


def _line(record: dict[str, object]) -> str:
    return json.dumps(record, separators=(",", ":")) + "\n"


def test_the_agents_own_calls_and_their_ends_are_read(tmp_path: Path) -> None:
    job = tmp_path / "brain"
    (job / "logs").mkdir(parents=True)
    (job / "logs" / "events.jsonl").write_text(
        _line({"kind": "open", "at": "2026-12-13T10:00:00+00:00"}), encoding="utf-8"
    )
    projects = tmp_path / "projects" / "p"
    projects.mkdir(parents=True)
    stamp = "2026-12-13T10:00:05.000Z"
    lines = [
        _line(
            {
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
                        }
                    ],
                },
            }
        ),
        _line(
            {
                "type": "assistant",
                "timestamp": stamp,
                "message": {
                    "model": "claude-opus-5-5",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "t1",
                            "name": "Bash",
                            "input": {
                                "command": "python scripts/search.py",
                                "description": "Run the depth search",
                                "run_in_background": True,
                            },
                        }
                    ],
                },
            }
        ),
        _line(
            {
                "type": "user",
                "timestamp": stamp,
                "message": {
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": "t1",
                            "content": "Command running in background with ID: b1",
                        }
                    ]
                },
            }
        ),
        _line(
            {
                "type": "attachment",
                "timestamp": stamp,
                "attachment": {
                    "type": "queued_command",
                    "prompt": "<task-notification>\n<tool-use-id>t1"
                    "</tool-use-id>\n<status>completed</status>\n</task-notification>",
                },
            }
        ),
    ]
    (projects / "session.jsonl").write_text("".join(lines), encoding="utf-8")
    words = TranscriptWords(tmp_path / "projects", clock=lambda: 100.0)
    records = words.read(job, None, until=2e9)
    calls = [r for r in records if r["kind"] == "agent_call"]
    ends = [r for r in records if r["kind"] == "agent_call_end"]
    assert [c["words"] for c in calls] == ["Run the depth search"] and calls[0]["background"]
    assert [(e["id"], e["background"], e["failed"]) for e in ends] == [
        ("t1", True, False),
        ("t1", False, False),
    ]


def test_the_built_in_agents_session_is_read_from_the_one_event_log(tmp_path: Path) -> None:
    from langslice.gui.watch.jobs import JobWatcher
    from langslice.job.folder.layout import JobLayout
    from langslice.verbs.call_log import log_call

    job = tmp_path / "brain"
    (job / "logs").mkdir(parents=True)
    at = "2026-12-13T10:00:0{}+00:00"
    records = [
        {"kind": "session", "door": "agent", "agent": "linear_stack", "model": "m"},
        {"kind": "model", "door": "agent", "turn": 1, "text": "Looking first."},
        {"kind": "tool_start", "name": "look", "execution_id": "a", "door": "agent"},
        {"kind": "tool_end", "name": "look", "execution_id": "a", "door": "agent"},
        {"kind": "spend", "door": "agent", "turn": 1, "text": "Passed $5."},
        {"kind": "summary", "door": "agent", "tool_calls": 1, "turns": 1, "submitted": False},
    ]
    (job / "logs" / "events.jsonl").write_text(
        "".join(_line({**record, "at": at.format(n)}) for n, record in enumerate(records)),
        encoding="utf-8",
    )
    log_call(JobLayout(job), "status", [], outcome={"ok": True})
    watcher = JobWatcher(job)
    watcher.poll(force=True)
    texts = [item.get("text") for item in watcher.items]
    assert "Registration started (m)" in texts
    assert "Looking first." in texts
    assert "Passed $5." in texts
    assert "The agent stopped before submitting" in texts
    assert [item["phase"] for item in watcher.items if item["kind"] == "tool"] == ["start", "end"]
    assert watcher.status()["word"] == "Failed"
    last = json.loads((job / "logs" / "events.jsonl").read_text(encoding="utf-8").splitlines()[-1])
    assert (last["kind"], last["door"], last["tool"], last["outcome"]) == (
        "call",
        "cli",
        "status",
        {"ok": True},
    )


def test_a_resumed_run_is_no_longer_failed_and_a_script_run_is_read(tmp_path: Path) -> None:
    from langslice.gui.watch.jobs import JobWatcher
    from langslice.job.folder.layout import JobLayout
    from langslice.verbs.call_log import log_call

    job = tmp_path / "brain"
    (job / "logs").mkdir(parents=True)
    at = "2026-12-13T10:00:{:02d}+00:00"
    earlier: list[dict[str, object]] = [
        {"kind": "session", "door": "agent", "agent": "linear_stack", "model": "m"},
        {"kind": "error", "door": "agent", "message": "The model was out of quota"},
    ]
    resumed: list[dict[str, object]] = [
        {"kind": "session", "door": "agent", "agent": "linear_stack", "model": "m"},
        {"kind": "tool_start", "name": "look", "execution_id": "b", "door": "agent"},
    ]
    events = job / "logs" / "events.jsonl"

    def write(records: list[dict[str, object]], first: int) -> None:
        with events.open("a", encoding="utf-8") as handle:
            for number, record in enumerate(records, first):
                handle.write(_line({**record, "at": at.format(number)}))

    write(earlier, 0)
    watcher = JobWatcher(job)
    watcher.poll(force=True)
    assert watcher.status()["word"] == "Failed"
    write(resumed, 2)
    log_call(JobLayout(job), "python", ["a.py"], outcome={"exit": 1, "seconds": 2.5})
    watcher.poll(force=True)
    assert watcher.status()["word"] == "Running"
    notes = [item for item in watcher.items if item.get("error")]
    assert [item["text"] for item in notes] == [
        "The model was out of quota",
        "A script failed (exit 1, 2.5 s)",
    ]


def _watched(job: Path, records: list[dict[str, object]]) -> str:
    """The window's status word once *records* are in the job's event log."""
    from langslice.gui.watch.jobs import JobWatcher

    (job / "logs").mkdir(parents=True, exist_ok=True)
    at = "2026-12-13T10:00:{:02d}+00:00"
    (job / "logs" / "events.jsonl").write_text(
        "".join(_line({**record, "at": at.format(n)}) for n, record in enumerate(records)),
        encoding="utf-8",
    )
    watcher = JobWatcher(job)
    watcher.poll(force=True)
    return watcher.status()["word"]


def test_a_host_tool_after_an_unsubmitted_built_in_run_is_running(tmp_path: Path) -> None:
    ended: list[dict[str, object]] = [
        {"kind": "session", "door": "agent", "agent": "linear_stack", "model": "m"},
        {"kind": "summary", "door": "agent", "tool_calls": 1, "turns": 1, "submitted": False},
    ]
    assert _watched(tmp_path / "ended", ended) == "Failed"
    resumed = [*ended, {"kind": "tool_start", "name": "look", "execution_id": "c", "door": "mcp"}]
    assert _watched(tmp_path / "resumed", resumed) == "Running"


@pytest.mark.parametrize(
    "line",
    [
        {"kind": "script_write", "property": ["registration"], "sections": ["s1.png"]},
        {"kind": "work_start", "call": "w", "engine": "fireants_syn", "sections": ["s1.png"]},
        {"kind": "work_step", "call": "w", "section": "s1.png", "done": 1, "total": 2},
    ],
)
def test_a_script_after_an_error_is_running(tmp_path: Path, line: dict[str, object]) -> None:
    failed: list[dict[str, object]] = [
        {"kind": "session", "door": "agent", "agent": "linear_stack", "model": "m"},
        {"kind": "error", "door": "agent", "message": "The model was out of quota"},
    ]
    assert _watched(tmp_path / "failed", failed) == "Failed"
    assert _watched(tmp_path / "resumed", [*failed, line]) == "Running"
