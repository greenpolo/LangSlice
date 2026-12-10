# STalign in LangSlice

STalign 2.0 (Clifton et al. 2023, Nat Commun; JEFworks-Lab main 8a84bf1f, GPL-3.0) as a
script calls it: `langslice.engines.stalign(sections, ...)` returns deformation proposals,
nothing written; `job.write` writes the ones the script keeps.

- `api.py`: the call.
- `settings.py` (constants, `Options`), `prepare.py` (a section's target image and the atlas
  source), `landing.py` (each section's fit and its proposal).
- `engine.py`: the STalign calls, in LangSlice's process; STalign is imported when a call runs.

## STalign itself

STalign is vendored: `src/langslice/_vendor/stalign/` holds the Python files of its `STalign/`
package at JEFworks-Lab/STalign commit 8a84bf1facc5173f7155400867a09c302125904e, unchanged,
with its GPL-3.0 `LICENSE` and a header in `__init__.py` naming the commit. Its optional C++
engine (`STalign/_cpp`, the compiled `_stalign_cpp`) is not included, so STalign runs its
pure-torch engine on the CPU as on the GPU (`backend_info()` reports `torch`). It needs nothing
beyond LangSlice's own dependencies (numpy, torch, matplotlib); `pandas`, `requests` and `pynrrd`
are imported only by STalign's atlas download and analysis helpers, which LangSlice does not call.

## The call

`stalign(sections, section_image="preprocessed", extra_images=(), atlas_image="nissl",
kernel_um=500.0, displacement_um=94.0, sorting=None, iterations=2000)`: STalign's 2-D `LDDMM`
per section at its written placement, one section after another. It runs on the GPU at float32
when there is one, else on the CPU at float64 (`Options`: `device` `auto`, `threads` 4, STalign's
`num_threads`). `kernel_um` is STalign's `a`, the width of the kernel that smooths the velocity,
not a Gaussian sigma on the displacement. The fit holds the transform and bends only; on a
section that holds a deformation (a landmark warp, an earlier fit) the atlas is first carried
through it, so the landmark move is kept (the 2026-10-18 test: kept on all six
displaced-tissue sections, while STalign's own landmark term failed on one). The fit draws no
figures (`draw=False`) and reads its energy per iteration from the `Esave` entry of STalign's
result, which the vendored `_result` adds. Each proposal carries STalign's own EM sorting
weights; a section that cannot be fitted is in the answer's `.failed`.

Inputs: the section image named by `section_image`, grey, scaled slide 0 / tissue 1 at 10 um,
with each `extra_images` image as one more channel, the atlas image at 50 um with the published
two-channel recipe, marked damage (with the native margin) painted as atlas background. Sorting
defaults are STalign's own (`classic`, sigmaM 1, sigmaB 2, sigmaA 5); on the sections tried so
far they set nothing aside.

## Checked (2026-10-18)

- Rat sagittal s139 with a noisy landmark warp: the bend landed in 33 s (GPU), started from the
  landmark warp.

## Limits (the engine's own)

Takes no section mask (it sorts the section's pixels itself). The section image and any
`extra_images` are fitted jointly against one atlas image. Brightness: slide 0, tissue 1.
