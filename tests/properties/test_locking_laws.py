"""The laws of the job folder's lock and the machine's GPU queue that past
fixes restored, on drawn schedules of threads.

Each test starts its threads, lets them go one at a time in a drawn order
and names the fix whose bug it would have caught. The GPU queue stands on
lock files of its own in a temporary folder, never on the machine's, and its
fits are waits, not fits.
"""

from __future__ import annotations

import json
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import langslice
import langslice.job.job as job_module
from langslice.core import hardware
from langslice.core.hardware import GPU_SLOTS_VARIABLE
from langslice.doors.library.handle import opened_behind
from langslice.job.background import DONE, FAILED, Landed
from langslice.job.folder.lock import FolderLock, JobBusy
from tests.synthetic_job import POSITIONS, synthetic_job

SECTIONS = list(POSITIONS)
OK = "ok"
BUSY = "BUSY"
STALE_INPUT = "STALE_INPUT"
WAIT_S = 20.0
SHORT_TIMEOUT_S = 0.1
QUICK_POLL_S = 0.002
FEW = settings(max_examples=8, deadline=None, suppress_health_check=list(HealthCheck))
SOME = settings(max_examples=20, deadline=None, suppress_health_check=list(HealthCheck))
INPUTS = ("position_mm", "flip", "rotation_deg", "transform", "damaged_regions", "images")


class Crowd:
    """The threads inside a guarded block now, and the most there ever were."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self.inside: set[int] = set()
        self.most = 0

    def enter(self, who: int) -> None:
        with self._guard:
            self.inside.add(who)
            self.most = max(self.most, len(self.inside))

    def leave(self, who: int) -> None:
        with self._guard:
            self.inside.discard(who)

    def settles_at(self, count: int) -> bool:
        """Whether *count* threads come to be inside before the wait runs out."""
        deadline = time.monotonic() + WAIT_S
        while time.monotonic() < deadline:
            with self._guard:
                if len(self.inside) == count:
                    return True
                if len(self.inside) > count:
                    return False
            time.sleep(QUICK_POLL_S)
        return False


def started(bodies: list[Callable[[], None]]) -> list[threading.Thread]:
    """One started thread per body."""
    threads = [threading.Thread(target=body, daemon=True) for body in bodies]
    for thread in threads:
        thread.start()
    return threads


def finished(thread: threading.Thread) -> bool:
    """Whether the thread ends before the wait runs out."""
    thread.join(WAIT_S)
    return not thread.is_alive()


@contextmanager
def gpu_queue_of(slots: int) -> Iterator[None]:
    """The GPU queue with *slots* slots, on lock files in a folder of its own."""
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.object(hardware, "GPU_LOCK", Path(root) / "gpu.lock"),
        mock.patch.object(hardware, "GPU_SLOT_POLL_S", QUICK_POLL_S),
        mock.patch.dict("os.environ", {GPU_SLOTS_VARIABLE: str(slots)}),
    ):
        yield


@SOME
@given(
    st.integers(min_value=1, max_value=4),
    st.lists(st.booleans(), min_size=1, max_size=8),
    st.data(),
)
def test_the_gpu_queue_holds_as_many_fits_as_it_has_slots(
    slots: int, fails: list[bool], data: st.DataObject
) -> None:
    """90182750 and 4649f655: whatever order the fits end in, never more
    run on the GPU than the queue has slots, a free slot is taken by a
    waiting fit, a fit that raises gives its slot back, and a fit on the CPU
    waits for no slot."""
    order = data.draw(st.permutations(range(len(fails))))
    crowd = Crowd()
    leave = [threading.Event() for _ in fails]
    raised: list[int] = []

    def fit(who: int) -> None:
        try:
            with hardware.gpu_turn("cuda:0") as turn:
                assert turn.waited_s >= 0.0
                crowd.enter(who)
                leave[who].wait(WAIT_S)
                crowd.leave(who)
                if fails[who]:
                    raise MemoryError("CUDA out of memory")
        except MemoryError:
            raised.append(who)

    with gpu_queue_of(slots):
        threads = started([lambda who=who: fit(who) for who in range(len(fails))])
        waiting = set(range(len(fails)))
        while waiting:
            assert crowd.settles_at(min(slots, len(waiting)))
            with hardware.gpu_turn("cpu") as beside:
                assert beside.waited_s == 0.0
            goes = next(who for who in order if who in crowd.inside)
            leave[goes].set()
            assert finished(threads[goes])
            waiting.discard(goes)
        assert crowd.most == min(slots, len(fails))
        assert sorted(raised) == [who for who, failing in enumerate(fails) if failing]
        together = threading.Barrier(slots)

        def fit_beside_the_others() -> None:
            with hardware.gpu_turn("cuda"):
                together.wait(WAIT_S)

        again = started([fit_beside_the_others] * slots)
        assert all(finished(thread) for thread in again)
        assert not together.broken


writers = st.lists(
    st.tuples(st.integers(0, 1), st.integers(1, 3), st.booleans()), min_size=2, max_size=5
)


@SOME
@given(writers)
def test_the_job_lock_lets_one_writer_in(plans: list[tuple[int, int, bool]]) -> None:
    """c9e86d07 and 1971c052: of the threads that write through two handles
    on one job folder, one is inside at a time, however deep it holds the
    lock and whether or not it was reading first; while it is inside, a
    caller that will not wait is told so at once, on either handle."""
    crowd = Crowd()
    leave = [threading.Event() for _ in plans]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        handles = [FolderLock(Path(root)), FolderLock(Path(root))]

        def write(who: int) -> None:
            handle, depth, reads_first = plans[who]
            lock = handles[handle]
            with ExitStack() as held:
                if reads_first:
                    held.enter_context(lock.shared())
                for _ in range(depth):
                    held.enter_context(lock.held())
                assert lock.held_here()
                crowd.enter(who)
                leave[who].wait(WAIT_S)
                crowd.leave(who)
            assert not lock.held_here()

        threads = started([lambda who=who: write(who) for who in range(len(plans))])
        for _ in plans:
            assert crowd.settles_at(1)
            for lock in handles:
                with lock.held_if_free() as free:
                    assert free is False
            (goes,) = tuple(crowd.inside)
            leave[goes].set()
            assert finished(threads[goes])
        assert crowd.most == 1
        for lock in handles:
            with lock.held_if_free() as free:
                assert free is True


@SOME
@given(st.integers(min_value=2, max_value=6), st.integers(min_value=1, max_value=3))
def test_reads_run_side_by_side_and_keep_a_writer_out(readers: int, depth: int) -> None:
    """c9e86d07: the reads of one turn are inside together, however deep
    each reads, a caller that will not wait cannot write beside them, and
    the lock is free once the last has left."""
    together = threading.Barrier(readers + 1)
    leave = threading.Event()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        lock = FolderLock(Path(root))

        def read() -> None:
            with ExitStack() as held:
                for _ in range(depth):
                    held.enter_context(lock.shared())
                together.wait(WAIT_S)
                leave.wait(WAIT_S)

        threads = started([read] * readers)
        together.wait(WAIT_S)
        with lock.alone_if_free() as alone:
            assert alone is False
        with lock.held_if_free() as free:
            assert free is False
        leave.set()
        assert all(finished(thread) for thread in threads)
        with lock.held_if_free() as free:
            assert free is True


@SOME
@given(st.integers(min_value=1, max_value=3), st.integers(min_value=1, max_value=3))
def test_a_writer_that_waits_too_long_gives_up_holding_nothing(depth: int, tries: int) -> None:
    """1971c052: a writer that cannot get the folder's lock in its time is
    told the job is busy, holds nothing afterwards, and gets the lock once
    the other writer has gone."""
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root:
        holder = FolderLock(Path(root))
        waiter = FolderLock(Path(root), timeout=SHORT_TIMEOUT_S / 4)
        with ExitStack() as held:
            for _ in range(depth):
                held.enter_context(holder.held())
            for _ in range(tries):
                with pytest.raises(JobBusy), waiter.held():
                    raise AssertionError("two writers hold the job folder")
                assert not waiter.held_here()
                with waiter.alone_if_free() as alone:
                    assert alone is True
        with waiter.held():
            assert waiter.held_here()
            with holder.held_if_free() as free:
                assert free is False


def registered(job: Any) -> Any:
    """What a registration is: every section's record and the cutting angles."""
    state = json.loads(Path(job.folder, "state.json").read_text(encoding="utf-8"))
    return {"sections": state["slices"], "angles": state["cutting_angles_deg"]}


def saved(job: Any) -> dict[str, bytes]:
    """The job's state and undo files as they are on disk."""
    folder = Path(job.folder)
    return {
        name: Path(folder, name).read_bytes()
        for name in ("state.json", "history/undo.json", "registration.json")
        if Path(folder, name).is_file()
    }


section_names = st.sampled_from(SECTIONS)
places = st.floats(min_value=0.02, max_value=0.23).map(lambda value: round(value, 3))
turns = st.floats(min_value=-30.0, max_value=30.0).map(lambda value: round(value, 2))
writes = st.one_of(
    st.tuples(st.just("position_sections"), section_names, places),
    st.tuples(st.just("interactive_transform"), section_names, turns),
    st.tuples(st.just("mark_damage"), section_names, st.booleans()),
)


def write(job: Any, step: tuple[Any, ...]) -> dict[str, Any]:
    tool, section, value = step
    if tool == "position_sections":
        return job.position_sections(sections=[{"id": section, "position_mm": value}], view=False)
    if tool == "interactive_transform":
        return job.interactive_transform(
            sections=[{"id": section, "rotation_deg": value}], view=False
        )
    return job.mark_damage(section=section, regions=["root"] if value else [], note="")


@contextmanager
def impatient_job(**kwargs: Any) -> Iterator[Any]:
    """A synthetic job whose writers wait a moment for the folder's lock,
    not five minutes."""

    def lock(folder: Path) -> FolderLock:
        return FolderLock(folder, timeout=SHORT_TIMEOUT_S)

    with mock.patch.object(job_module, "FolderLock", lock), synthetic_job(**kwargs) as job:
        yield job


@FEW
@given(st.lists(writes, min_size=1, max_size=3))
def test_a_write_that_cannot_get_the_lock_is_refused_busy_and_changes_nothing(
    script: list[tuple[Any, ...]],
) -> None:
    """1971c052 and b350f13f: while another writer holds the job folder's
    lock past a write's patience, the write is answered BUSY and nothing on
    disk changes, a read still answers, and the same write goes through once
    the lock is free."""
    with impatient_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        elsewhere = FolderLock(Path(job.folder))
        before = saved(job)
        with elsewhere.held():
            for step in script:
                reply = write(job, step)
                assert reply["status"] != OK and reply["error"] == BUSY, reply
                assert job.status()["status"] == OK
            assert saved(job) == before
        for step in script:
            reply = write(job, step)
            assert reply["status"] == OK, reply


@FEW
@given(st.lists(st.tuples(section_names, places), min_size=1, max_size=4))
def test_a_read_answers_while_another_writer_holds_the_lock(
    moves: list[tuple[str, float]],
) -> None:
    """b350f13f: a read never waits for another writer of the job folder:
    it answers at once with the job as that writer last saved it."""
    with (
        synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as first,
        langslice.open_job(first.folder) as second,
    ):
        for section, place in moves:
            done = threading.Event()
            rows: list[dict[str, Any]] = []

            def read(rows: list[dict[str, Any]] = rows, done: threading.Event = done) -> None:
                rows.extend(second.status()["rows"])
                done.set()

            with opened_behind(first).job.writing():
                wrote = first.position_sections(
                    sections=[{"id": section, "position_mm": place}], view=False
                )
                assert wrote["status"] == OK, wrote
                reader = threading.Thread(target=read, daemon=True)
                reader.start()
                assert done.wait(WAIT_S)
            assert {row["id"]: row["position_mm"] for row in rows}[section] == place


scripts = st.lists(turns, min_size=1, max_size=3, unique=True)


@FEW
@given(st.lists(scripts, min_size=2, max_size=3), st.lists(st.booleans(), min_size=3, max_size=3))
def test_writes_made_together_all_land_each_its_own_undo_step(
    turned: list[list[float]], own_handle: list[bool]
) -> None:
    """da532b58 and c9e86d07: threads that write different sections at once,
    through one handle or several, each land every write: every section ends
    as its own thread left it, and undo takes the writes back one at a time,
    each section's in the order they were made."""
    with ExitStack() as opened:
        job = opened.enter_context(
            synthetic_job(positions=POSITIONS, tasks=["position", "transform"])
        )
        start = registered(job)
        handles = [
            opened.enter_context(langslice.open_job(job.folder)) if own else job
            for own in own_handle
        ]
        go = threading.Barrier(len(turned))
        replies: list[dict[str, Any]] = []

        def turn_section(which: int) -> None:
            go.wait(WAIT_S)
            for value in turned[which]:
                replies.append(
                    handles[which].interactive_transform(
                        sections=[{"id": SECTIONS[which], "rotation_deg": value}], view=False
                    )
                )

        threads = started([lambda which=which: turn_section(which) for which in range(len(turned))])
        assert all(finished(thread) for thread in threads)
        assert [reply["status"] for reply in replies] == [OK] * sum(map(len, turned)), replies
        rows = {row["id"]: row for row in job.status()["rows"]}
        for which, values in enumerate(turned):
            assert rows[SECTIONS[which]]["transform"]["rotation_deg"] == values[-1]
        left = [list(values) for values in turned]
        now = registered(job)
        for _ in range(sum(map(len, turned))):
            assert job.undo()["status"] == OK
            earlier = registered(job)
            changed = [
                index
                for index, (old, new) in enumerate(
                    zip(earlier["sections"], now["sections"], strict=True)
                )
                if old != new
            ]
            assert len(changed) == 1, changed
            (which,) = changed
            assert (
                now["sections"][which]["transform"]["physical"]["rotation_deg"] == left[which].pop()
            )
            now = earlier
        assert now == start
        assert job.undo()["status"] != OK


def inputs(job: Any, section: str) -> dict[str, Any]:
    """What a fit of the section reads, as the state file holds it."""
    record = next(row for row in registered(job)["sections"] if row["id"] == section)
    return {name: record[name] for name in INPUTS}


meanwhile = st.lists(st.one_of(writes, st.just(("undo",))), max_size=4)


@FEW
@given(section_names, meanwhile)
@example(SECTIONS[0], [("mark_damage", SECTIONS[0], True)])
@example(
    SECTIONS[0], [("mark_damage", SECTIONS[1], True), ("position_sections", SECTIONS[2], 0.21)]
)
@example(SECTIONS[1], [("interactive_transform", SECTIONS[1], 9.0), ("undo",)])
@example(SECTIONS[2], [("position_sections", SECTIONS[2], 0.21)])
def test_a_result_computed_from_a_changed_section_is_refused_stale(
    section: str, script: list[tuple[Any, ...]]
) -> None:
    """da532b58 and c9e86d07: a long tool computes outside the lock from
    what it read; when it comes to apply, its result is written exactly when
    the section still is what it was read as, whatever else was written
    meanwhile, and refused STALE_INPUT with nothing written when it is not."""
    with (
        synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as job,
        langslice.open_job(job.folder) as other,
    ):
        read_as = job.context.section(section).digest()
        held = inputs(job, section)
        for step in script:
            if step[0] == "undo":
                other.undo()
            else:
                assert write(other, step)["status"] == OK
        before = registered(other)
        unchanged = inputs(other, section) == held
        result = job.context.writes.set_transforms(
            [{"id": section, "params": [1.0, 0.02, 0.01, -0.02, 1.0, 0.03], "note": "fit"}],
            expect={section: read_as},
        )
        (row,) = result.rows
        if unchanged:
            assert row["status"] == OK and result.written == [section], row
            assert registered(job) != before
        else:
            assert row["status"] != OK and row["error"] == STALE_INPUT, row
            assert result.written == []
            assert registered(job) == before


works = st.lists(st.tuples(section_names, st.booleans()), min_size=1, max_size=5)


@FEW
@given(works, st.booleans())
def test_background_work_lands_once_and_is_noticed_once(
    plans: list[tuple[str, bool]], waiter_holds_the_lock: bool
) -> None:
    """a6534ba2 and 90182750: while work runs on a section a write to it is
    refused BUSY and a write to another goes through; every piece of work
    lands once, under the lock, also when the thread that waits for it
    holds that lock; it finishes done or failed as its landing did, and its
    notice is handed out once."""
    with synthetic_job(positions=POSITIONS, tasks=["position", "transform"]) as handle:
        job = opened_behind(handle).job
        go = threading.Event()
        landings: list[int] = []

        def landing(which: int, fails: bool) -> Callable[[], Landed]:
            def land() -> Landed:
                go.wait(WAIT_S)
                with job.writing():
                    assert job.lock.held_here()
                    landings.append(which)
                if fails:
                    raise RuntimeError("no fit")
                return Landed(status=DONE, text=f"work {which} landed")

            return land

        work = [
            job.background.start("fit", [section], landing(which, fails))
            for which, (section, fails) in enumerate(plans)
        ]
        worked_on = {section for section, _fails in plans}
        for name in SECTIONS:
            before = registered(handle)
            reply = handle.mark_damage(section=name, regions=["root"], note="")
            if name in worked_on:
                assert reply["status"] != OK and reply["error"] == BUSY, reply
                assert registered(handle) == before
            else:
                assert reply["status"] == OK, reply
        go.set()
        with ExitStack() as held:
            if waiter_holds_the_lock:
                held.enter_context(job.writing())
            job.background.wait_all(WAIT_S)
        assert sorted(landings) == list(range(len(plans)))
        assert [piece.status for piece in work] == [
            FAILED if fails else DONE for _section, fails in plans
        ]
        assert [piece.id for piece in job.background.notices()] == [piece.id for piece in work]
        assert job.background.notices() == []
        for name in SECTIONS:
            reply = handle.mark_damage(section=name, regions=[], note="")
            assert reply["status"] == OK, reply
