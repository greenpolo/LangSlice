"""The core: atlas, sections, stack state, renders, pictures and the stored registration.

Plain inputs (a :class:`~langslice.core.workspace.Workspace`, the
:class:`~langslice.core.stack.stack.Stack`, ids, numbers, the core's
:class:`~langslice.core.pictures.options.DisplayOptions`) in; plain PIL
pictures (captions burned in), numpy arrays and plain metadata out. A door
turns the pictures into what its caller reads (ADK message parts, MCP image
blocks, files).

The layer rule (``pyproject.toml`` ``[tool.importlinter]``, run by
``tests/repo/test_import_layers.py``): modules here import other core modules and
:mod:`langslice.runtime` only; never the job, the tools, the library, an
engine, a door, a provider, or ``google.*``, ``litellm``, ``openai``.

Sub-packages: :mod:`.atlas` (BrainGlobe access, atlas planes and their
sampling), :mod:`.sections` (section files: channels, images, masks, damage,
renders), :mod:`.stack` (the stack state and its JSON), :mod:`.geometry`
(affine maps, triangulation), :mod:`.fits` (a registration's transforms,
deformations and landmarks as stored, and the arithmetic on them),
:mod:`.maps` (section maps and their ITK and imported forms), :mod:`.pictures`
(every picture drawn and its options). Single modules: :mod:`.workspace` (one
job's sections and atlas), :mod:`.space`, :mod:`.refusal`, :mod:`.plugins`,
:mod:`.failures`, :mod:`.jsonable`, :mod:`.plain` and :mod:`.tool_kinds`.
"""
