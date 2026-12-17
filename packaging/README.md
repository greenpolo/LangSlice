# Distribution

## Install from source

In the root folder of a checkout or source archive:

```bash
conda env create -f environment.yml
```

It makes a conda environment named `langslice` with Python 3.11 and installs
LangSlice and its dependencies from `pyproject.toml` with pip: a regular
installation, not an editable checkout.

## Build and verify the Python wheel

```bash
python -m pip install build
python -m build --wheel
python packaging/check_wheel.py dist/langslice-0.2.1-py3-none-any.whl
python -m pip install dist/langslice-0.2.1-py3-none-any.whl
langslice version
```

The package workflow builds and audits the wheel, installs it in an isolated
Python environment on Linux, Windows, and macOS, and runs the installed
commands outside the repository, and uploads the wheel as a CI artifact. The
audit checks package boundaries, required modules and browser assets, and the
console entry point.

## Publish to PyPI

Publishing a GitHub release runs the publish workflow
(`.github/workflows/publish.yml`): it builds the sdist and the wheel, audits
the wheel, checks that the release tag is `v` and the version in
`pyproject.toml`, and uploads both to PyPI through trusted publishing (the
`pypi` environment; no token is stored).
