"""The laws of a job's state gate and files and the machine's GPU queue that
past fixes restored, on drawn schedules of threads.

Each test starts its threads, lets them go one at a time in a drawn order
and names the fix whose bug it would have caught. The GPU queue stands on
lock files of its own in a temporary folder, never on the machine's, and its
fits are waits, not fits.
"""

from __future__ import annotations

import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any
from unittest import mock

from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st

import langslice
from langslice.core.refusal import RefusedError
from langslice.job.folder.layout import JobLayout
from langslice.job.gate import StateGate
from langslice.job.stack_files import STACK_FILE, file_stamp, section_file
from langslice.runtime import slots
from langslice.verbs.handle import opened_behind
from tests.placing import adjusted, from_params
from tests.slab_job import POSITIONS, counted_saves, registered, slab_job

SECTIONS = list(POSITIONS)
OK = "ok"
STALE_INPUT = "STALE_INPUT"
WAIT_S = 20.0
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
def gpu_queue_of(count: int) -> Iterator[None]:
    """The GPU queue with *count* slots, on lock files in a folder of its own."""
    with (
        tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as root,
        mock.patch.object(slots, "SLOT_POLL_S", QUICK_POLL_S),
        mock.patch.dict(
            "os.environ",
            {slots.GPU_SLOTS_VARIABLE: str(count), slots.FOLDER_VARIABLE: root},
        ),
    ):
        yield


@SOME
@given(
    st.integers(min_value=1, max_value=4),
    st.lists(st.booleans(), min_size=1, max_size=8),
    st.data(),
)
def test_the_gpu_queue_holds_as_many_fits_as_it_has_slots(
    count: int, fails: list[bool], data: st.DataObject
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
            with slots.gpu_turn("cuda:0") as turn:
                assert turn.waited_s >= 0.0
                crowd.enter(who)
                leave[who].wait(WAIT_S)
                crowd.leave(who)
                if fails[who]:
                    raise MemoryError("CUDA out of memory")
        except MemoryError:
            raised.append(who)

    with gpu_queue_of(count):
        threads = started([lambda who=who: fit(who) for who in range(len(fails))])
        waiting = set(range(len(fails)))
        while waiting:
            assert crowd.settles_at(min(count, len(waiting)))
            with slots.gpu_turn("cpu") as beside:
                assert beside.waited_s == 0.0
            goes = next(who for who in order if who in crowd.inside)
            leave[goes].set()
            assert finished(threads[goes])
            waiting.discard(goes)
        assert crowd.most == min(count, len(fails))
        assert sorted(raised) == [who for who, failing in enumerate(fails) if failing]
        together = threading.Barrier(count)

        def fit_beside_the_others() -> None:
            with slots.gpu_turn("cuda"):
                together.wait(WAIT_S)

        again = started([fit_beside_the_others] * count)
        assert all(finished(thread) for thread in again)
        assert not together.broken


writers = st.lists(st.tuples(st.integers(1, 3), st.booleans()), min_size=2, max_size=5)


@SOME
@given(writers)
def test_the_gate_lets_one_writer_in(plans: list[tuple[int, bool]]) -> None:
    """c9e86d07 and 1971c052: of the threads that write one job's state, one
    is inside at a time, however deep it holds the gate and whether or not it
    was reading first; while it is inside, a caller that will not wait is
    told so at once."""
    crowd = Crowd()
    leave = [threading.Event() for _ in plans]
    gate = StateGate()

    def write(who: int) -> None:
        depth, reads_first = plans[who]
        with ExitStack() as held:
            if reads_first:
                held.enter_context(gate.shared())
            for _ in range(depth):
                held.enter_context(gate.held())
            assert gate.held_here()
            crowd.enter(who)
            leave[who].wait(WAIT_S)
            crowd.leave(who)
        assert not gate.held_here()

    threads = started([lambda who=who: write(who) for who in range(len(plans))])
    for _ in plans:
        assert crowd.settles_at(1)
        with gate.alone_if_free() as alone:
            assert alone is False
        (goes,) = tuple(crowd.inside)
        leave[goes].set()
        assert finished(threads[goes])
    assert crowd.most == 1
    with gate.alone_if_free() as alone:
        assert alone is True


@SOME
@given(st.integers(min_value=2, max_value=6), st.integers(min_value=1, max_value=3))
def test_reads_run_side_by_side_and_keep_a_writer_out(readers: int, depth: int) -> None:
    """c9e86d07: the reads of one turn are inside together, however deep
    each reads, a caller that will not wait cannot write beside them, and
    the gate is free once the last has left."""
    together = threading.Barrier(readers + 1)
    leave = threading.Event()
    gate = StateGate()

    def read() -> None:
        with ExitStack() as held:
            for _ in range(depth):
                held.enter_context(gate.shared())
            together.wait(WAIT_S)
            leave.wait(WAIT_S)

    threads = started([read] * readers)
    together.wait(WAIT_S)
    with gate.alone_if_free() as alone:
        assert alone is False
    leave.set()
    assert all(finished(thread) for thread in threads)
    with gate.alone_if_free() as alone:
        assert alone is True


def saved(job: Any) -> dict[str, bytes]:
    """The job's files as they are on disk: its stack file and every section's files."""
    folder = Path(job.folder)
    names = [STACK_FILE]
    names += [path.relative_to(folder).as_posix() for path in folder.glob("sections/**/*")]
    return {name: Path(folder, name).read_bytes() for name in names if Path(folder, name).is_file()}


section_names = st.sampled_from(SECTIONS)
places = st.floats(min_value=0.02, max_value=0.23).map(lambda value: round(value, 3))
turns = st.floats(min_value=-30.0, max_value=30.0).map(lambda value: round(value, 2))
writes = st.one_of(
    st.tuples(st.just("place"), section_names, places),
    st.tuples(st.just("turn"), section_names, turns),
    st.tuples(st.just("mark_damage"), section_names, st.booleans()),
)


def answer(write: Callable[[], Any]) -> dict[str, Any]:
    """A script write's answer as a tool's: ``status`` and, refused, ``error``."""
    try:
        result = write()
    except RefusedError as refusal:
        return refusal.payload()
    refused = next((str(row["error"]) for row in result.rows if "error" in row), None)
    return {"status": OK} if refused is None else {"status": "error", "error": refused}


def turn_to(job: Any, section: str, value: float) -> dict[str, Any]:
    """The section turned *value* degrees from the identity, as a script writes it."""
    return answer(
        lambda: job.write(
            [adjusted(job.section(section), rotate_deg=value, initial_transform="identity")]
        )
    )


def write(job: Any, step: tuple[Any, ...]) -> dict[str, Any]:
    tool, section, value = step
    if tool == "place":
        return answer(lambda: job.write([job.section(section).placed_at(value)]))
    if tool == "turn":
        return turn_to(job, section, value)
    try:
        return job.mark_damage(section=section, regions=["root"] if value else [], note="")
    except RefusedError as refusal:
        return refusal.payload()


def state_stamps(job: Any) -> dict[str, Any]:
    """Each state file's identity on disk, by its path in the job folder."""
    folder = Path(job.folder)
    layout = JobLayout(folder)
    paths = [folder / STACK_FILE, *(section_file(layout, name) for name in SECTIONS)]
    return {path.relative_to(folder).as_posix(): file_stamp(path) for path in paths}


@FEW
@given(st.lists(writes, min_size=1, max_size=4))
def test_a_save_writes_only_the_files_of_what_it_changed(script: list[tuple[Any, ...]]) -> None:
    """A write saves the file of each section it changed and no other state
    file, so a process that writes one section never puts back its older copy
    of another process's sections."""
    with slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job:
        layout = JobLayout(Path(job.folder))
        for step in script:
            before, rows_before = state_stamps(job), registered(job)["sections"]
            assert write(job, step)["status"] == OK
            after, rows_after = state_stamps(job), registered(job)["sections"]
            moved = {
                section_file(layout, old["id"]).relative_to(layout.folder).as_posix()
                for old, new in zip(rows_before, rows_after, strict=True)
                if old != new
            }
            assert {name for name in after if after[name] != before[name]} == moved


@FEW
@given(st.lists(st.tuples(section_names, places), min_size=1, max_size=4))
def test_a_read_answers_while_another_handle_is_in_its_write_block(
    moves: list[tuple[str, float]],
) -> None:
    """b350f13f: a read never waits for another handle's writes: it answers
    at once with the job as that handle last saved it, which is before the
    handle's block of writes, saved once as the block ends."""
    with (
        slab_job(positions=POSITIONS, tasks=["position", "transform"]) as first,
        langslice.open_job(first.folder) as second,
    ):
        for section, place in moves:
            done = threading.Event()
            rows: list[dict[str, Any]] = []
            saved_at = {row["id"]: row["position_mm"] for row in second.status()["rows"]}

            def read(rows: list[dict[str, Any]] = rows, done: threading.Event = done) -> None:
                rows.extend(second.status()["rows"])
                done.set()

            with opened_behind(first).job.writing():
                wrote = write(first, ("place", section, place))
                assert wrote["status"] == OK, wrote
                reader = threading.Thread(target=read, daemon=True)
                reader.start()
                assert done.wait(WAIT_S)
            assert {row["id"]: row["position_mm"] for row in rows}[section] == saved_at[section]
            after = {row["id"]: row["position_mm"] for row in second.status()["rows"]}
            assert after[section] == place


scripts = st.lists(turns, min_size=1, max_size=3, unique=True)


@FEW
@given(st.lists(scripts, min_size=2, max_size=3), st.lists(st.booleans(), min_size=3, max_size=3))
def test_writes_made_together_all_land_each_its_own_save(
    turned: list[list[float]], own_handle: list[bool]
) -> None:
    """da532b58 and c9e86d07: threads that write different sections at once,
    through one handle or several, each land every write: every section ends
    as its own thread left it, and every write is one save of the state."""
    with ExitStack() as opened:
        job = opened.enter_context(slab_job(positions=POSITIONS, tasks=["position", "transform"]))
        handles = [
            opened.enter_context(langslice.open_job(job.folder)) if own else job
            for own in own_handle
        ]
        saves = opened.enter_context(counted_saves())
        go = threading.Barrier(len(turned))
        replies: list[dict[str, Any]] = []

        def turn_section(which: int) -> None:
            go.wait(WAIT_S)
            for value in turned[which]:
                replies.append(turn_to(handles[which], SECTIONS[which], value))

        threads = started([lambda which=which: turn_section(which) for which in range(len(turned))])
        assert all(finished(thread) for thread in threads)
        assert [reply["status"] for reply in replies] == [OK] * sum(map(len, turned)), replies
        rows = {row["id"]: row for row in job.status()["rows"]}
        for which, values in enumerate(turned):
            assert rows[SECTIONS[which]]["transform"]["rotation_deg"] == values[-1]
        assert len(saves) == sum(map(len, turned))


def inputs(job: Any, section: str) -> dict[str, Any]:
    """What a fit of the section reads, as the state file holds it."""
    record = next(row for row in registered(job)["sections"] if row["id"] == section)
    return {name: record[name] for name in INPUTS}


meanwhile = st.lists(writes, max_size=4)


@FEW
@given(section_names, meanwhile)
@example(SECTIONS[0], [("mark_damage", SECTIONS[0], True)])
@example(SECTIONS[0], [("mark_damage", SECTIONS[1], True), ("place", SECTIONS[2], 0.21)])
@example(SECTIONS[1], [("turn", SECTIONS[1], 9.0)])
@example(SECTIONS[2], [("place", SECTIONS[2], 0.21)])
def test_a_result_computed_from_a_changed_section_is_refused_stale(
    section: str, script: list[tuple[Any, ...]]
) -> None:
    """da532b58 and c9e86d07: a long tool computes outside its write block
    from what it read; when it comes to apply, its result is written exactly when
    the section still is what it was read as, whatever else was written
    meanwhile, and refused STALE_INPUT with nothing written when it is not."""
    with (
        slab_job(positions=POSITIONS, tasks=["position", "transform"]) as job,
        langslice.open_job(job.folder) as other,
    ):
        read_as = job.section(section).digest
        held = inputs(job, section)
        for step in script:
            assert write(other, step)["status"] == OK
        before = registered(other)
        unchanged = inputs(other, section) == held
        fitted = from_params(
            job.section(section), [1.0, 0.02, 0.01, -0.02, 1.0, 0.03], note="fit", digest=read_as
        )
        result = job.write([fitted])
        (row,) = result.rows
        if unchanged:
            assert row["status"] == OK and result.written == [section], row
            assert registered(job) != before
        else:
            assert row["status"] != OK and row["error"] == STALE_INPUT, row
            assert result.written == []
            assert registered(job) == before
