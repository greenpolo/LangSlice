"""Audit the wheel's distribution boundaries without importing LangSlice."""

import configparser
import sys
import zipfile
from pathlib import PurePosixPath

REQUIRED_FILES = frozenset(
    {
        "langslice/providers/credentials.py",
        "langslice/job/exports/abba.py",
        "langslice/gui/static/index.html",
        "langslice/gui/static/ui.css",
        "langslice/gui/static/ui.js",
        "langslice/gui/static/ui-outlines.js",
        "langslice/engines/deepslice_fit/LICENSE",
    }
)
"""Files the installed program reads at run time, and the licence the vendored DeepSlice
code ships with."""


def check(path: str) -> None:
    with zipfile.ZipFile(path) as archive:
        names = set(archive.namelist())
        for name in names:
            parts = PurePosixPath(name).parts
            if (
                not parts
                or ".." in parts
                or name.startswith("/")
                or not (parts[0] == "langslice" or parts[0].endswith(".dist-info"))
            ):
                raise ValueError(f"Unexpected wheel path: {name}")
            if any(part.startswith(".env") or part == "__pycache__" for part in parts):
                raise ValueError(f"Private or generated file in wheel: {name}")
        if not REQUIRED_FILES.issubset(names):
            raise ValueError(f"Missing runtime files: {sorted(REQUIRED_FILES - names)}")
        entry_files = [name for name in names if name.endswith(".dist-info/entry_points.txt")]
        if len(entry_files) != 1:
            raise ValueError("Expected one entry-point metadata file")
        parser = configparser.ConfigParser()
        parser.read_string(archive.read(entry_files[0]).decode())
        if parser["console_scripts"].get("langslice") != "langslice.cli:main":
            raise ValueError("Missing langslice console entry point")
    print(f"Verified {path}: {len(names)} package files")


if __name__ == "__main__":
    check(sys.argv[1])
