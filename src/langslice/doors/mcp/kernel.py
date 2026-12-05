"""The ``python`` tools' kernel: one Python process per open job that keeps its variables.

In code mode (``JobSpec.agent_mode``) the MCP door gives the agent three tools
over one kernel (:class:`Kernel`): ``python`` runs code, ``python_wait`` waits
for code still running, and ``python_restart`` starts a fresh kernel. The
kernel is a child process of its own, started with the job's own Python
(``env/``, made when missing), so code that crashes, hangs or fills memory
never takes the server down, and the agent can always restart it.

The child (:func:`serve`) opens the job with the library
(:func:`langslice.open_job`) once, under the name ``job``, and runs each
piece of code it is sent in one namespace that lasts until a restart: the
variables of one call are there in the next. A call's reply is what the code
printed, the value of its last line when that line is an expression, the
error and its traceback, and the pictures it drew: every picture a ``job``
method saved during the call (:func:`langslice.job.pictures.captured`) and
every image the code passed to ``show``.

The two processes talk over a :mod:`multiprocessing.connection` pipe with
an authentication key, never over the child's standard streams: the child's
standard input is the null device and its output goes to
``logs/kernel.log``, so no thread of either process ever waits on the host's
stdin (``langslice.doors.stdio``).
"""

from __future__ import annotations

import ast
import code
import contextlib
import io
import os
import secrets
import subprocess
import sys
import threading
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass, field
from multiprocessing.connection import Client, Listener
from pathlib import Path
from typing import Any

AUTH_KEY_VARIABLE = "LANGSLICE_KERNEL_KEY"
CELL_FILE = "<python>"
SHOWN_FOLDER = "kernel_pictures"


@dataclass(frozen=True)
class KernelLimits:
    """How long the server waits for the kernel, and how much of a call's output
    comes back.

    A new kernel imports LangSlice and opens the job, which on a large atlas
    takes a while (``start_s``). A call waits up to ``max_wait_s`` before it
    answers that the code is still running. Printed output past
    ``output_chars`` keeps its last part. At most ``inline_pictures`` pictures
    come back in the reply, the newest ones; the others are listed by path.
    """

    start_s: float = 600.0
    default_wait_s: float = 120.0
    max_wait_s: float = 600.0
    output_chars: int = 20_000
    value_chars: int = 4_000
    inline_pictures: int = 8


LIMITS = KernelLimits()


@dataclass(frozen=True)
class CellResult:
    """What one piece of code did, as the child sends it back."""

    printed: str
    value: str | None
    error: str | None
    pictures: tuple[str, ...]
    seconds: float

    def as_message(self) -> dict[str, Any]:
        return {
            "printed": self.printed,
            "value": self.value,
            "error": self.error,
            "pictures": list(self.pictures),
            "seconds": self.seconds,
        }

    @classmethod
    def from_message(cls, message: dict[str, Any]) -> CellResult:
        return cls(
            printed=str(message.get("printed", "")),
            value=message.get("value"),
            error=message.get("error"),
            pictures=tuple(str(path) for path in message.get("pictures", [])),
            seconds=float(message.get("seconds", 0.0)),
        )


@dataclass(frozen=True)
class Outcome:
    """A ``python`` tool's answer: ``done`` (with the code's :class:`CellResult`),
    ``running`` (the code has not finished within the wait), ``busy`` (code
    sent earlier is still running), ``idle`` (nothing to wait for) or
    ``stopped`` (the kernel is gone; ``detail`` says why)."""

    status: str
    result: CellResult | None = None
    detail: str = ""
    waited_s: float = 0.0


def _tail(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    return f"[{len(text) - limit} earlier characters left out]\n" + text[-limit:]


class _Shown:
    """The ``show`` function of a kernel: saves an image the code made and
    returns it with the call's pictures."""

    def __init__(self, folder: Path) -> None:
        self.folder = folder
        self.paths: list[str] = []
        self.count = 0

    def __call__(self, image: Any) -> str:
        """Return *image* with this call's reply: a PIL image, a 2-D or 3-D
        array (grey, RGB or RGBA; floats from 0 to 1) or the path of an image
        file. Returns the path of the file the reply shows."""
        import numpy as np
        from PIL import Image

        if isinstance(image, (str, os.PathLike)):
            path = Path(image)
            if not path.is_file():
                raise FileNotFoundError(f"show: no image file at {path}")
            self.paths.append(str(path))
            return str(path)
        if not isinstance(image, Image.Image):
            array = np.asarray(image)
            if array.dtype.kind == "f":
                array = np.clip(array, 0.0, 1.0) * 255.0
            image = Image.fromarray(array.astype(np.uint8))
        self.folder.mkdir(parents=True, exist_ok=True)
        self.count += 1
        path = self.folder / f"{time.strftime('%H%M%S')}_{self.count:04d}.png"
        image.save(path)
        self.paths.append(str(path))
        return str(path)


class _Interpreter(code.InteractiveInterpreter):
    """Python's own interactive interpreter, its tracebacks kept instead of
    written to the console: it reports whatever the agent's code raises, as a
    console does."""

    def __init__(self, namespace: dict[str, Any]) -> None:
        super().__init__(namespace)
        self.errors: list[str] = []
        self.shown: list[str] = []

    def write(self, data: str) -> None:
        self.errors.append(data)

    def display(self, value: object) -> None:
        """``sys.displayhook`` while the last line runs: keeps its value."""
        if value is not None:
            self.shown.append(_tail(repr(value), LIMITS.value_chars))

    def run(self, source: str) -> None:
        """Run *source*; when its last line is an expression, keep that line's value."""
        try:
            tree = ast.parse(source, filename=CELL_FILE, mode="exec")
        except SyntaxError:
            self.showsyntaxerror(CELL_FILE)
            return
        last = tree.body.pop() if tree.body and isinstance(tree.body[-1], ast.Expr) else None
        self.runcode(compile(tree, CELL_FILE, "exec"))
        if last is None or self.errors:
            return
        hook = sys.displayhook
        sys.displayhook = self.display
        try:
            self.runcode(compile(ast.Interactive(body=[last]), CELL_FILE, "single"))
        finally:
            sys.displayhook = hook


def run_cell(source: str, namespace: dict[str, Any], shown: _Shown) -> CellResult:
    """Run *source* in *namespace*; its last line's value is kept when it is an
    expression, as in a notebook."""
    from langslice.job.pictures import artifacts, captured, flush_all

    started = time.monotonic()
    printed = io.StringIO()
    interpreter = _Interpreter(namespace)
    shown.paths = []
    with captured() as saved, redirect_stdout(printed), redirect_stderr(printed):
        interpreter.run(source)
        flush_all()
    listed, _unsaved = artifacts(saved, "python")
    drawn = [item["path"] for item in listed if item.get("kind") == "view"]
    return CellResult(
        printed=_tail(printed.getvalue(), LIMITS.output_chars),
        value=interpreter.shown[-1] if interpreter.shown else None,
        error="".join(interpreter.errors) or None,
        pictures=(*drawn, *shown.paths),
        seconds=round(time.monotonic() - started, 2),
    )


def _loader(reference: str) -> Any:
    """The atlas loader a ``module:function`` reference names (tests, offline hosts)."""
    import importlib

    module, _, name = reference.partition(":")
    return getattr(importlib.import_module(module), name)


def serve(address: str, folder: str, atlas_loader: str = "") -> None:
    """The child's whole life: connect to the server at *address*, open the job
    in *folder*, then run each piece of code the server sends until the pipe
    closes."""
    import langslice

    key = bytes.fromhex(os.environ.pop(AUTH_KEY_VARIABLE))
    connection = Client(address, authkey=key)
    try:
        loader = _loader(atlas_loader) if atlas_loader else None
        job = langslice.open_job(folder, atlas_loader=loader)
    except BaseException as exc:
        connection.send({"ready": False, "error": "".join(traceback.format_exception(exc))})
        raise
    shown = _Shown(Path(job.folder) / "scratch" / SHOWN_FOLDER)
    namespace: dict[str, Any] = {
        "__name__": "__main__",
        "job": job,
        "langslice": langslice,
        "show": shown,
    }
    connection.send({"ready": True})
    while True:
        try:
            code = connection.recv()
        except EOFError:
            break
        connection.send(run_cell(str(code), namespace, shown).as_message())


@dataclass
class Kernel:
    """The kernel of one job, as the server holds it (see the module text).

    *python* is the interpreter the child runs on; empty, the job's own
    (``env/``, made when missing: :mod:`langslice.doors.commands.job.environment`).
    *atlas_loader* is a ``module:function`` reference for the child's atlas.
    """

    folder: Path
    python: str = ""
    atlas_loader: str = ""
    _process: subprocess.Popen[bytes] | None = field(default=None, init=False)
    _connection: Any = field(default=None, init=False)
    _running: bool = field(default=False, init=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False)

    def _log(self) -> Path:
        path = self.folder / "logs" / "kernel.log"
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def _start(self) -> str:
        """Start a child and wait until it has opened the job: '' when it has,
        else why not."""
        from langslice.doors.commands.job import environment
        from langslice.job.folder.layout import JobLayout

        python = self.python
        if not python:
            layout = JobLayout(self.folder)
            environment.ensure(layout)
            python = str(environment.python_of(environment.env_dir(layout)))
        key = secrets.token_bytes(32)
        listener = Listener(authkey=key)
        accepted: list[Any] = []

        def accept() -> None:
            try:
                accepted.append(listener.accept())
            except (OSError, EOFError):
                return

        waiter = threading.Thread(target=accept, daemon=True)
        waiter.start()
        environment = {**os.environ, AUTH_KEY_VARIABLE: key.hex()}
        command = [
            python,
            "-c",
            "import sys; from langslice.doors.mcp.kernel import serve; serve(*sys.argv[1:])",
            str(listener.address),
            str(self.folder),
            self.atlas_loader,
        ]
        with self._log().open("ab") as log:
            process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
        self._process = process
        deadline = time.monotonic() + LIMITS.start_s
        while waiter.is_alive() and time.monotonic() < deadline and process.poll() is None:
            waiter.join(0.2)
        if waiter.is_alive():
            with contextlib.suppress(OSError, EOFError):
                Client(listener.address, authkey=key).close()
            waiter.join(5.0)
        listener.close()
        failed = f"The kernel did not start; its log is {self._log()}."
        if not accepted or process.poll() is not None:
            for connection in accepted:
                connection.close()
            self._stop_process()
            return failed
        connection = accepted[0]
        hello: dict[str, Any] = {}
        with contextlib.suppress(OSError, EOFError):
            if connection.poll(LIMITS.start_s):
                hello = connection.recv()
        if not hello.get("ready"):
            connection.close()
            self._stop_process()
            return "The kernel could not open the job.\n" + str(hello.get("error", failed))
        self._connection = connection
        return ""

    def _stop_process(self) -> None:
        process, self._process = self._process, None
        connection, self._connection = self._connection, None
        self._running = False
        if connection is not None:
            connection.close()
        if process is not None and process.poll() is None:
            process.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(10.0)

    def _gone(self) -> str:
        code = None
        if self._process is not None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                code = self._process.wait(2.0)
        self._stop_process()
        exit_code = "" if code is None else f" (exit code {code})"
        return (
            f"The kernel stopped{exit_code}: its variables are gone. The next "
            f"python call starts a new one. Its log is {self._log()}."
        )

    def _collect(self, wait_s: float) -> Outcome:
        """The running code's result, waiting up to *wait_s*."""
        connection = self._connection
        assert connection is not None
        started = time.monotonic()
        try:
            ready = connection.poll(wait_s)
            if not ready:
                if self._process is not None and self._process.poll() is not None:
                    return Outcome("stopped", detail=self._gone())
                waited = round(time.monotonic() - started, 1)
                return Outcome("running", waited_s=waited)
            message = connection.recv()
        except (OSError, EOFError):
            return Outcome("stopped", detail=self._gone())
        self._running = False
        waited = round(time.monotonic() - started, 1)
        return Outcome("done", result=CellResult.from_message(message), waited_s=waited)

    def run(self, code: str, wait_s: float) -> Outcome:
        """Run *code*, starting the kernel first when there is none; wait up to *wait_s*."""
        with self._lock:
            if self._running:
                return Outcome("busy")
            if self._connection is None or (
                self._process is not None and self._process.poll() is not None
            ):
                self._stop_process()
                why = self._start()
                if why:
                    return Outcome("stopped", detail=why)
            connection = self._connection
            assert connection is not None
            try:
                connection.send(code)
            except (OSError, EOFError):
                return Outcome("stopped", detail=self._gone())
            self._running = True
            return self._collect(wait_s)

    def wait(self, wait_s: float) -> Outcome:
        """Wait up to *wait_s* more for code still running."""
        with self._lock:
            if not self._running:
                return Outcome("idle")
            return self._collect(wait_s)

    def restart(self) -> Outcome:
        """Stop the kernel, running code and all, and start a fresh one."""
        with self._lock:
            self._stop_process()
            why = self._start()
            return Outcome("stopped", detail=why) if why else Outcome("idle")

    def close(self) -> None:
        """Stop the kernel for good (the job closes, or the server stops)."""
        with self._lock:
            self._stop_process()
