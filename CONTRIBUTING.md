# Contributing to LangSlice

Bug reports, feature suggestions, and pull requests are welcome.

## Reporting issues

Open a [GitHub issue](https://github.com/greenpolo/LangSlice/issues) with:

- LangSlice version (`langslice version`)
- Python and OS version
- A minimal reproduction (command + slice image dimensions are usually enough)
- The full error or unexpected output

For pipeline questions and discussion with the broader community, the
[image.sc forum](https://forum.image.sc/) is a good place to start.

## Development setup

```bash
git clone https://github.com/greenpolo/LangSlice.git
cd LangSlice
uv venv --python 3.11 .venv
uv export --frozen --extra dev --no-hashes --no-emit-project -o "$TMP/langslice-lock.txt"
uv pip install -r "$TMP/langslice-lock.txt" --torch-backend=auto
uv pip install --no-deps -e .
```

This installs the versions in `uv.lock`; `--torch-backend=auto` installs the
CUDA build of torch that fits the GPU (PyPI's torch on Windows is CPU-only). In
PowerShell write `$env:TEMP` for `$TMP`. On Windows, turn long paths on
(`LongPathsEnabled`) and Developer Mode on, so the tests can make symlinks.

## Verifying changes

Before opening a PR, please run:

```bash
uv run python -m ruff check .
uv run python -m ruff format --check .
uv run python -m basedpyright
uv run lint-imports
uv run python -m pytest
uv run python -m langslice version
```

`pytest` runs in about a minute on six workers (`-n 6`): jobs on a slab of the
Allen atlas kept in the repository, the state records, the import graph, the
comment and waiver rule (`tests/repo/test_no_comments_or_waivers.py`), and the
Markdown file kinds. The tests that fit an engine or search on the GPU are
marked `slow` and left out, one registration from start to export
(`tests/verbs/test_every_tool.py`) among them; `uv run python -m pytest -m slow`
runs them. A change to pictures is judged by running a real brain and looking
at the pictures.

## The style

The code style is in `AGENTS.md` ("Rules that hold in the code"). ruff (100
columns), basedpyright (standard mode) and import-linter check what a program
can decide, with no baseline and no waiver: a finding is fixed in the code.

## Pull requests

- Branch from `main`, open the PR against `main`.
- Keep a PR to one logical change; it is easier to review.
- The app plugins' manifests (`connectors/claude-code/.claude-plugin/plugin.json`, `connectors/codex/.codex-plugin/plugin.json`) carry the package's version: a version change in `pyproject.toml` changes them too because Claude Code and Codex update an installed plugin only when its version changes.
- CI runs `ruff`, `basedpyright` and import-linter on Linux, and the tests on Linux and Windows, all on Python 3.11 in the environment locked by `uv.lock` (with CPU torch), since basedpyright's findings change with the libraries' type stubs.

## License

By contributing, you agree that your contributions will be licensed
under the project's BSD-3-Clause license.
