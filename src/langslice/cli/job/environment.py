"""``langslice job FOLDER env`` and ``python``: the job's own Python environment."""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys
import time
from pathlib import Path

from filelock import FileLock
from pydantic import JsonValue

from langslice.cli.job.envelope import Envelope, Failed, Ok, emit, invalid
from langslice.job import library_copy
from langslice.job.folder.events import CliCall
from langslice.job.folder.layout import ENV_DIR, JobLayout
from langslice.job.folder.opening import NoJobError, find
from langslice.runtime.processes import build, module_command, start_detached

PARENT_PTH = "_langslice_parent.pth"
ENV_TIMEOUT_S = 1800
ENV_LOCK = "env.lock"
READY = ".langslice-ready"
PYTHON_USAGE = "langslice job FOLDER python SCRIPT [ARGS ...] | python -c CODE"


def command(layout: JobLayout, positional: list[str]) -> Envelope:
    """``env``: the job's environment, made when missing, and its python."""
    if positional:
        return invalid("env takes nothing: it makes the job's environment when missing.")
    try:
        ensure(layout)
    except (OSError, subprocess.SubprocessError) as exc:
        return Failed(message=str(exc))
    run = f"langslice job {layout.folder} python scripts/<script>.py [ARGS ...]"
    return Ok(result={"python": str(python_of(env_dir(layout))), "run": run})


def env_dir(layout: JobLayout) -> Path:
    return layout.folder / ENV_DIR


def python_of(folder: Path) -> Path:
    """The interpreter of the environment in *folder*."""
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def ensure(layout: JobLayout) -> None:
    """Make the job's environment when missing, once under :data:`ENV_LOCK`."""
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
    made = (
        [uv, "venv", "--quiet", "--python", sys.executable, str(folder)]
        if uv
        else [sys.executable, "-m", "venv", str(folder)]
    )
    subprocess.run(made, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    write_paths(layout)


def write_paths(layout: JobLayout) -> None:
    """What the job's environment imports: the agent's own copy of the library first when its
    folder holds one (also named by ``LANGSLICE_LIBRARY`` for the processes it starts), then the
    LangSlice that runs and its environment's packages."""
    lines: list[str] = []
    copy = library_copy.library_folder(layout.folder)
    if (copy / library_copy.PACKAGE / "__init__.py").is_file():
        held = str(copy.resolve())
        lines += [
            f"import os; os.environ[{library_copy.ENV_VARIABLE!r}] = {held!r}\n",
            f"import sys; sys.path.insert(0, {held!r})\n",
        ]
    own = str(Path(__file__).resolve().parents[3])
    for path in dict.fromkeys([own, *_parent_sites()]):
        lines.append(f"import site; site.addsitedir({path!r})\n")
    folder = env_dir(layout)
    found = [folder / "Lib"] if os.name == "nt" else sorted((folder / "lib").glob("python*"))
    if not found:
        raise OSError(f"No site-packages in {folder}")
    pth = found[0] / "site-packages" / PARENT_PTH
    pth.write_text("".join(lines), encoding="utf-8", newline="\n")


def _parent_sites() -> list[str]:
    return [path for path in site.getsitepackages() if Path(path).is_dir()]


def compile_bytecode() -> bool:
    """Compile LangSlice's bytecode once per build, in a process of its own; True when started.

    A coding agent's shell often sets ``PYTHONDONTWRITEBYTECODE``, so every script compiled
    LangSlice, torch and BrainGlobe again. ``LANGSLICE_COMPILE=off`` skips it."""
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
        compiling = module_command("compileall", "-q", "-j", "0", *_parent_sites(), str(package))
        start_detached(compiling, cache / "compile.log")
    except OSError:
        return False
    return True


def python(folder: str, rest: list[str]) -> int:
    """``python SCRIPT [ARGS ...]`` or ``python -c CODE`` run by the job's python, the
    environment made first; its output and exit code are the script's, and the call is
    logged. A call that cannot start prints its refusal's envelope."""
    try:
        layout = JobLayout(find(folder))
    except NoJobError as exc:
        return emit(invalid(str(exc)))
    inline = rest[:1] == ["-c"] and len(rest) >= 2
    if not rest or (rest[0].startswith("-") and not inline):
        return emit(
            invalid(
                "python takes a script and its arguments, or -c and a line of code: "
                f"{PYTHON_USAGE} (no other interpreter options).",
            )
        )
    try:
        ensure(layout)
    except (OSError, subprocess.SubprocessError) as exc:
        return emit(Failed(message=str(exc)))
    if not inline:
        script = Path(rest[0])
        held = layout.folder / script
        if not (script.is_absolute() or script.is_file()) and held.is_file():
            rest = [str(held), *rest[1:]]
    sys.stdout.flush()
    sys.stderr.flush()
    started = time.perf_counter()
    code = subprocess.call([str(python_of(env_dir(layout))), *rest], stdin=None)
    outcome: dict[str, JsonValue] = {
        "exit": code,
        "seconds": round(time.perf_counter() - started, 3),
    }
    layout.log(CliCall(door="cli", tool="python", args=tuple(rest), outcome=outcome))
    return code
