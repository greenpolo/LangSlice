"""``langslice job FOLDER env``: the job's own Python environment."""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

from langslice.cli.job.envelope import Envelope, Ok, failure, invalid
from langslice.job import library_copy
from langslice.job.folder.layout import ENV_DIR, JobLayout
from langslice.runtime.processes import build, module_command, start_detached

PARENT_PTH = "_langslice_parent.pth"
ENV_TIMEOUT_S = 1800


def command(layout: JobLayout, positional: list[str]) -> Envelope:
    """``env`` on the job in *layout*: its environment, made when missing, and its python."""
    if positional:
        return invalid("env takes nothing: it makes the job's environment when missing.")
    try:
        ensure(layout)
    except (OSError, subprocess.SubprocessError) as exc:
        return failure(str(exc))
    return Ok(
        result={
            "python": str(python_of(env_dir(layout))),
            "run": f"langslice job {layout.folder} python scripts/<script>.py [ARGS ...]",
        }
    )


def env_dir(layout: JobLayout) -> Path:
    return layout.folder / ENV_DIR


def python_of(folder: Path) -> Path:
    """The interpreter of the environment in *folder*."""
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


ENV_LOCK = "env.lock"
READY = ".langslice-ready"


def ensure(layout: JobLayout) -> None:
    """Make the job's environment when missing, once under :data:`ENV_LOCK`."""
    from filelock import FileLock

    compile_bytecode()
    if (env_dir(layout) / READY).exists():
        return
    layout.logs_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(layout.logs_dir / ENV_LOCK), timeout=ENV_TIMEOUT_S):
        _make(layout)
        (env_dir(layout) / READY).touch()


def _make(layout: JobLayout) -> None:
    folder = env_dir(layout)
    if python_of(folder).exists():
        return
    uv = shutil.which("uv")
    command = (
        [uv, "venv", "--quiet", "--python", sys.executable, str(folder)]
        if uv
        else [sys.executable, "-m", "venv", str(folder)]
    )
    subprocess.run(command, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    write_paths(layout)


def write_paths(layout: JobLayout) -> None:
    """What the job's environment imports: the agent's own copy of the library first when its
    folder holds one (also named by ``LANGSLICE_LIBRARY`` for the processes it starts), then the
    LangSlice that runs and its environment's packages (:func:`_parent_paths`)."""
    lines = []
    copy = library_copy.library_folder(layout.folder)
    if (copy / library_copy.PACKAGE / "__init__.py").is_file():
        held = str(copy.resolve())
        lines += [
            f"import os; os.environ[{library_copy.ENV_VARIABLE!r}] = {held!r}\n",
            f"import sys; sys.path.insert(0, {held!r})\n",
        ]
    lines += [f"import site; site.addsitedir({str(path)!r})\n" for path in _parent_paths()]
    (_site_packages(env_dir(layout)) / PARENT_PTH).write_text(
        "".join(lines), encoding="utf-8", newline="\n"
    )


def _site_packages(folder: Path) -> Path:
    if os.name == "nt":
        return folder / "Lib" / "site-packages"
    found = sorted((folder / "lib").glob("python*/site-packages"))
    if not found:
        raise OSError(f"No site-packages in {folder}")
    return found[0]


def compile_bytecode() -> bool:
    """Compile LangSlice's bytecode once per build, in a process of its own; True when started.

    A coding agent's shell often sets ``PYTHONDONTWRITEBYTECODE``, so every script compiled
    LangSlice, torch and BrainGlobe from source again (about two seconds each). A file under
    ``~/.cache/langslice`` names the build compiled; ``LANGSLICE_COMPILE=off`` skips it.
    """
    if os.environ.get("LANGSLICE_COMPILE", "on").strip().lower() in ("off", "0", "false"):
        return False

    cache = Path.home() / ".cache" / "langslice"
    mark = cache / f"bytecode-{build()}"
    if mark.exists():
        return False
    package = Path(__file__).resolve().parents[3]
    try:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        start_detached(
            module_command("compileall", "-q", "-j", "0", *_parent_sites(), str(package)),
            cache / "compile.log",
        )
    except OSError:
        return False
    return True


def _parent_sites() -> list[str]:
    """The site-packages of the environment LangSlice runs in."""
    return [path for path in site.getsitepackages() if Path(path).is_dir()]


def _parent_paths() -> list[str]:
    """What a job's environment adds to its path: the folder the running ``langslice`` is imported
    from, then :func:`_parent_sites`; its scripts import the LangSlice that runs, not another one
    installed beside it."""
    own = str(Path(__file__).resolve().parents[3])
    return list(dict.fromkeys([own, *_parent_sites()]))


PYTHON_USAGE = "langslice job FOLDER python SCRIPT [ARGS ...] | python -c CODE"


def script_path(layout: JobLayout, script: str) -> str:
    """The script ``python SCRIPT`` runs, as an absolute path: as given, else relative to the job
    folder."""
    path = Path(script)
    if path.is_absolute() or path.is_file():
        return script
    held = layout.folder / path
    return str(held) if held.is_file() else script


def python(folder: str, rest: list[str]) -> int:
    """``langslice job FOLDER python SCRIPT [ARGS ...]`` or ``python -c CODE``: *rest* run by the
    job's python.

    The environment is made first when missing. Stdout, stderr and exit code are the script's, and
    the call is logged. A call that cannot start the script prints the envelope of its refusal and
    returns its exit code."""
    from langslice.cli.job.envelope import emit
    from langslice.job.folder.events import CliCall
    from langslice.job.folder.opening import NoJob, find

    try:
        layout = JobLayout(find(folder))
    except NoJob as exc:
        return emit(invalid(str(exc)))
    inline = rest[:1] == ["-c"] and len(rest) >= 2
    if not rest or (rest[0].startswith("-") and not inline):
        return emit(
            invalid(
                f"python takes a script and its arguments, or -c and a line of code: "
                f"{PYTHON_USAGE} (no other interpreter options).",
            )
        )
    try:
        ensure(layout)
    except (OSError, subprocess.SubprocessError) as exc:
        return emit(failure(str(exc)))
    if not inline:
        rest = [script_path(layout, rest[0]), *rest[1:]]
    interpreter = python_of(env_dir(layout))
    sys.stdout.flush()
    sys.stderr.flush()
    started = time.perf_counter()
    code = subprocess.call([str(interpreter), *rest], stdin=None)
    seconds = round(time.perf_counter() - started, 3)
    layout.log(
        CliCall(
            door="cli", tool="python", args=tuple(rest), outcome={"exit": code, "seconds": seconds}
        )
    )
    return code
