"""``langslice job FOLDER env``: the job's own Python environment.

A coding agent that wants a package LangSlice does not ship installs it here,
never into LangSlice's environment: ``env/`` in the job folder, a virtual
environment that also sees every package of the environment LangSlice runs in
(a ``.pth`` file adds that environment's site-packages, so ``import
langslice`` works in the agent's scripts), with its own packages first.
Installing goes through ``env install`` (uv when it is on the PATH, else the
environment's pip); uv links each package from its cache, so the same package
in many jobs is stored once.

The packages installed are listed in ``scripts/requirements.txt`` after every
install, and ``env remove`` deletes ``env/`` and keeps that list, from which
the next ``env`` (or ``env install``) rebuilds it. The harness plugins remove
it when the agent's session ends (:mod:`langslice.cli.transcripts`).

Subcommands: ``env`` (make it when missing; its paths and packages),
``env install PACKAGE [PACKAGE ...]`` (pip requirement strings),
``env remove``, and for test rounds ``env editable`` (the job's own copy of
LangSlice, first on the environment's path) and ``env diff`` (what the agent
changed in it), :mod:`langslice.cli.job.library_copy`.

``langslice job FOLDER python SCRIPT [ARGS ...]`` (:func:`python`) runs the
agent's script with the environment's python (made first when missing).
"""

from __future__ import annotations

import os
import shutil
import site
import subprocess
import sys
from email.parser import HeaderParser
from pathlib import Path
from typing import Any

from langslice.cli.job.envelope import Envelope
from langslice.core.refusal import RefusalCode
from langslice.job.folder.layout import ENV_DIR, JobLayout
from langslice.runtime.files import remove_tree
from langslice.runtime.processes import build, module_command, start_detached

REQUIREMENTS = Path("scripts") / "requirements.txt"
PARENT_PTH = "_langslice_parent.pth"
SEEDED = frozenset({"pip", "setuptools", "wheel"})
INSTALL_TIMEOUT_S = 1800


def command(layout: JobLayout, positional: list[str]) -> Envelope:
    """``env``, ``env install PACKAGE ...`` or ``env remove`` on the job in *layout*."""
    from langslice.cli.job import library_copy

    action, packages = (positional[0], positional[1:]) if positional else ("", [])
    removing = action == "remove" and not packages
    alone = action in ("editable", "diff") and not packages
    if (
        not removing
        and not alone
        and (action not in ("", "install") or (action == "install" and not packages))
    ):
        return Envelope.failure(
            RefusalCode.BAD_ARGUMENT,
            "env takes nothing, `install PACKAGE [PACKAGE ...]`, `remove`, `editable` or `diff`.",
        )
    try:
        if action == "editable":
            ensure(layout)
            return Envelope(result=library_copy.make_copy(layout, _site_packages(env_dir(layout))))
        if action == "diff":
            return Envelope(result=library_copy.write_diff(layout))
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
    """Make the job's environment when it is missing (once, under
    :data:`ENV_LOCK`, however many calls ask at once); True when it was
    rebuilt from ``scripts/requirements.txt``."""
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
    (_site_packages(folder) / PARENT_PTH).write_text(
        "".join(f"import site; site.addsitedir({str(path)!r})\n" for path in _parent_sites()),
        encoding="utf-8",
        newline="\n",
    )
    from langslice.cli.job import library_copy

    if library_copy.has_copy(layout):
        library_copy.make_copy(layout, _site_packages(folder))
    requirements = layout.folder / REQUIREMENTS
    if requirements.is_file() and requirements.read_text(encoding="utf-8").strip():
        _pip(folder, ["-r", str(requirements)])
        return True
    return False


def install(layout: JobLayout, packages: list[str]) -> None:
    """Install *packages* into the job's environment and list what it holds."""
    _pip(env_dir(layout), list(packages))
    write_requirements(layout)


def remove(layout: JobLayout) -> bool:
    """Delete the job's environment, its package list kept; False when there
    was none."""
    folder = env_dir(layout)
    if not folder.exists():
        return False
    write_requirements(layout)
    remove_tree(folder)
    return True


def installed(folder: Path) -> list[tuple[str, str]]:
    """The packages installed in the environment in *folder* itself (not the
    ones it sees through LangSlice's), as (name, version)."""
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
    """Return the command that installs packages into the job's environment.

    It is what an agent types in its shell, without the packages: uv's when
    uv is on the PATH (a uv environment has no pip of its own), else the
    environment's pip. ``scripts/requirements.txt`` lists what it installed
    when the environment is removed (:func:`remove`).

    Parameters
    ----------
    layout
        The job folder.

    Returns
    -------
    str
        The command, the interpreter's path quoted.
    """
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
    """Compile the bytecode of LangSlice's environment once per LangSlice
    build, in a process of its own that outlives this one; True when it was
    started.

    A coding agent's shell often runs Python with ``PYTHONDONTWRITEBYTECODE``
    set, so every script compiled LangSlice, torch and BrainGlobe from source
    again (about two seconds of each script's start). Python still reads
    bytecode it did not write, so compiling it once ends that for every later
    script. A file under ``~/.cache/langslice`` names the build compiled; a
    failure only leaves scripts as slow as before. ``LANGSLICE_COMPILE=off``
    skips it."""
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


PYTHON_USAGE = "langslice job FOLDER python SCRIPT [ARGS ...]"


def script_path(layout: JobLayout, script: str) -> str:
    """The script ``python SCRIPT`` runs: *script* as given when it names a
    file from the working folder, else a relative one in the job folder when
    it is there (the card keeps an agent's scripts in ``<job>/scripts/``, and
    an agent's working folder is often another), as an absolute path."""
    path = Path(script)
    if path.is_absolute() or path.is_file():
        return script
    held = layout.folder / path
    return str(held) if held.is_file() else script


def python(folder: str, rest: list[str]) -> int:
    """``langslice job FOLDER python [--background] SCRIPT [ARGS ...]``: *rest*
    (the script and its arguments, verbatim) run by the job's environment's
    python, the
    environment made first when missing (:func:`ensure`). A relative SCRIPT
    the working folder does not hold is read from the job folder
    (:func:`script_path`). Its stdout, stderr
    and exit code are the script's, as ``env/bin/python SCRIPT ARGS``
    (``env/Scripts/python.exe`` on Windows) gives them: this process becomes that
    python. A call that cannot start the script prints the envelope of its
    refusal (``NOT_FOUND``, ``BAD_ARGUMENT``, ``IO_ERROR``) and returns its exit
    code. With ``--background`` the script runs detached, as a run of the
    job (:func:`langslice.cli.job.background.start_script`): the
    call answers at once with its id, and ``wait`` blocks until it ends,
    answering its exit code and its log's last lines."""
    from langslice.cli.job.envelope import emit
    from langslice.toolbox.call_log import log_call
    from langslice.toolbox.jobs import NoJob, find

    try:
        layout = JobLayout(find(folder))
    except NoJob as exc:
        return emit(Envelope.failure(RefusalCode.NOT_FOUND, str(exc)))
    detached = bool(rest) and rest[0] == "--background"
    if detached:
        rest = rest[1:]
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
    log_call(layout.logs_dir, {"verb": "python", "arguments": list(rest)})
    interpreter = python_of(env_dir(layout))
    if detached:
        from langslice.cli.job import background

        run_id = background.start_script(layout, interpreter, rest)
        return emit(
            Envelope(
                result={"run": run_id, "log": f"logs/runs/{run_id}.log"},
                next=[f"langslice job {layout.folder} wait {run_id}"],
            )
        )
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "nt":
        return subprocess.call([str(interpreter), *rest], stdin=None)
    os.execv(interpreter, [str(interpreter), *rest])
