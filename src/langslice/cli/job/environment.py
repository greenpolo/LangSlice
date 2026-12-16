"""``langslice job FOLDER env``: the job's own Python environment."""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys
import time
from email.parser import HeaderParser
from pathlib import Path
from typing import Any

from langslice.cli.job.envelope import Envelope
from langslice.core.refusal import RefusalCode
from langslice.job import library_copy
from langslice.job.folder.layout import ENV_DIR, JobLayout
from langslice.runtime.files import remove_tree
from langslice.runtime.processes import build, module_command, start_detached

REQUIREMENTS = Path("scripts") / "requirements.txt"
PARENT_PTH = "_langslice_parent.pth"
SEEDED = frozenset({"pip", "setuptools", "wheel"})
INSTALL_TIMEOUT_S = 1800


def command(layout: JobLayout, positional: list[str]) -> Envelope:
    """``env``, ``env install PACKAGE ...`` or ``env remove`` on the job in *layout*."""
    action, packages = (positional[0], positional[1:]) if positional else ("", [])
    removing = action == "remove" and not packages
    if not removing and (action not in ("", "install") or (action == "install" and not packages)):
        return Envelope.failure(
            RefusalCode.BAD_ARGUMENT,
            "env takes nothing, `install PACKAGE [PACKAGE ...]` or `remove`.",
        )
    try:
        if removing:
            removed = remove(layout)
            requirements = str(layout.folder / REQUIREMENTS)
            return Envelope(result={"removed": removed, "requirements": requirements})
        built = ensure(layout)
        if packages:
            install(layout, packages)
    except (OSError, subprocess.SubprocessError) as exc:
        return Envelope.failure(RefusalCode.IO_ERROR, str(exc))
    return Envelope(result={**describe(layout), "rebuilt_from_requirements": built})


def env_dir(layout: JobLayout) -> Path:
    return layout.folder / ENV_DIR


def python_of(folder: Path) -> Path:
    """The interpreter of the environment in *folder*."""
    return folder / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


ENV_LOCK = "env.lock"
READY = ".langslice-ready"


def ensure(layout: JobLayout) -> bool:
    """Make the job's environment when missing, once under :data:`ENV_LOCK`; True when rebuilt."""
    from filelock import FileLock

    compile_bytecode()
    if (env_dir(layout) / READY).exists():
        return False
    layout.logs_dir.mkdir(parents=True, exist_ok=True)
    with FileLock(str(layout.logs_dir / ENV_LOCK), timeout=INSTALL_TIMEOUT_S):
        built = _make(layout)
        (env_dir(layout) / READY).touch()
        return built


def _make(layout: JobLayout) -> bool:
    folder = env_dir(layout)
    if python_of(folder).exists():
        return False
    uv = shutil.which("uv")
    command = (
        [uv, "venv", "--quiet", "--python", sys.executable, str(folder)]
        if uv
        else [sys.executable, "-m", "venv", str(folder)]
    )
    subprocess.run(command, check=True, capture_output=True, stdin=subprocess.DEVNULL)
    write_paths(layout)
    requirements = layout.folder / REQUIREMENTS
    if requirements.is_file() and requirements.read_text(encoding="utf-8").strip():
        _pip(folder, ["-r", str(requirements)])
        return True
    return False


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


def install(layout: JobLayout, packages: list[str]) -> None:
    """Install *packages* into the job's environment and list what it holds."""
    _pip(env_dir(layout), list(packages))
    write_requirements(layout)


def remove(layout: JobLayout) -> bool:
    """Delete the job's environment, its package list kept; False when there was none."""
    folder = env_dir(layout)
    if not folder.exists():
        return False
    write_requirements(layout)
    remove_tree(folder)
    return True


def installed(folder: Path) -> list[tuple[str, str]]:
    """The packages installed in the environment in *folder* itself, as (name, version)."""
    try:
        site_dir = _site_packages(folder)
    except OSError:
        return []
    found = []
    for meta in sorted(site_dir.glob("*.dist-info/METADATA")):
        headers = HeaderParser().parsestr(meta.read_text(encoding="utf-8", errors="replace"))
        name, version = headers.get("Name"), headers.get("Version")
        if name and version and name.lower() not in SEEDED:
            found.append((name, version))
    return found


def write_requirements(layout: JobLayout) -> None:
    """``scripts/requirements.txt``: the environment's own packages, pinned."""
    packages = installed(env_dir(layout))
    if not packages:
        return
    path = layout.folder / REQUIREMENTS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(f"{name}=={version}\n" for name, version in packages),
        encoding="utf-8",
        newline="\n",
    )


def describe(layout: JobLayout) -> dict[str, Any]:
    folder = env_dir(layout)
    python = python_of(folder)
    return {
        "python": str(python),
        "run": f"langslice job {layout.folder} python scripts/<script>.py [ARGS ...]",
        "install": f"langslice job {layout.folder} env install PACKAGE [PACKAGE ...]",
        "packages": [f"{name}=={version}" for name, version in installed(folder)],
        "requirements": str(layout.folder / REQUIREMENTS),
    }


def install_command(layout: JobLayout) -> str:
    """The command an agent types in its shell to install packages into the job's environment.

    uv's when uv is on the PATH (a uv environment has no pip of its own), else the environment's
    pip."""
    python = python_of(env_dir(layout))
    if shutil.which("uv"):
        return f'uv pip install --python "{python}"'
    return f'"{python}" -m pip install'


def _pip(folder: Path, arguments: list[str]) -> None:
    python = python_of(folder)
    uv = shutil.which("uv")
    command = (
        [uv, "pip", "install", "--quiet", "--python", str(python), *arguments]
        if uv
        else [str(python), "-m", "pip", "install", "--quiet", *arguments]
    )
    done = subprocess.run(
        command,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=INSTALL_TIMEOUT_S,
        stdin=subprocess.DEVNULL,
    )
    if done.returncode != 0:
        raise subprocess.SubprocessError(
            (done.stderr or done.stdout).strip()[-4000:] or "the install failed"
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


PYTHON_USAGE = "langslice job FOLDER python SCRIPT [ARGS ...]"


def script_path(layout: JobLayout, script: str) -> str:
    """The script ``python SCRIPT`` runs, as an absolute path: as given, else relative to the job
    folder."""
    path = Path(script)
    if path.is_absolute() or path.is_file():
        return script
    held = layout.folder / path
    return str(held) if held.is_file() else script


def python(folder: str, rest: list[str]) -> int:
    """``langslice job FOLDER python SCRIPT [ARGS ...]``: *rest* run by the job's python.

    The environment is made first when missing. Stdout, stderr and exit code are the script's, and
    the call is logged. A call that cannot start the script prints the envelope of its refusal and
    returns its exit code."""
    from langslice.cli.job.envelope import emit
    from langslice.verbs.call_log import log_call
    from langslice.verbs.jobs import NoJob, find

    try:
        layout = JobLayout(find(folder))
    except NoJob as exc:
        return emit(Envelope.failure(RefusalCode.NOT_FOUND, str(exc)))
    if not rest or rest[0].startswith("-"):
        return emit(
            Envelope.failure(
                RefusalCode.BAD_ARGUMENT,
                f"python takes a script and its arguments: {PYTHON_USAGE} "
                "(no interpreter options).",
            )
        )
    try:
        ensure(layout)
    except (OSError, subprocess.SubprocessError) as exc:
        return emit(Envelope.failure(RefusalCode.IO_ERROR, str(exc)))
    rest = [script_path(layout, rest[0]), *rest[1:]]
    interpreter = python_of(env_dir(layout))
    sys.stdout.flush()
    sys.stderr.flush()
    started = time.perf_counter()
    code = subprocess.call([str(interpreter), *rest], stdin=None)
    log_call(
        layout,
        "python",
        rest,
        outcome={"exit": code, "seconds": round(time.perf_counter() - started, 3)},
    )
    return code
