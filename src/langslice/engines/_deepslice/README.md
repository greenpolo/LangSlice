# DeepSlice as a script calls it

`langslice.engines.deepslice` runs DeepSlice 1.2.8 (Carey et al. 2023, Nat Commun) in
LangSlice's process and returns its answer as proposals, not written.

DeepSlice's inference is vendored here from DeepSlice 1.2.8
(https://github.com/PolarBean/DeepSlice, commit b0d6965ee1861403bc5686eccab4f226c8b15c8b;
Copyright (c) 2023 Harry Carey; MIT License, `LICENSE`): exactly what the call uses, the
mouse network and its weights, the image reading, the prediction and the ensemble, the angle
vote and the spacing along an order. The `deepslice` package is not a dependency (it pins
`urllib3==1.26.6`).

- `api.py`: the call.
- `proposing.py`: the run over a job's sections and its answer as proposals; `Options`.
- `engine.py`: one run in DeepSlice's own order, the QUINT files, `EngineRun`.
- `network.py` (vendored): the weights (fetched and checked), the Keras model, the images,
  the prediction and the ensemble.
- `alignment.py` (vendored): the angle vote and the spacing, DeepSlice's pandas steps
  ported to numpy operation for operation.
- `proposal.py`: the run's answer as per-section rows, read through LangSlice's
  registration reader; the stack's angle pair.

## Install

TensorFlow 2.21 and tf-keras 2.21 are dependencies of LangSlice. TensorFlow 2.21 has no
wheels for Intel Macs. TensorFlow caps `h5py` below 3.15, so LangSlice installs h5py 3.14.
DeepSlice runs with `Options`' defaults: `ensemble` true (the paper's two-network model,
DeepSlice's own default for mouse), `long_edge` 3072 (the long edge in pixels of the image
written for DeepSlice; a file of that size or smaller goes in with its delivered pixels,
DeepSlice shrinks to 299 itself), the weights in `~/.cache/langslice/deepslice`.

**In the process.** Nothing of TensorFlow is imported until a call runs. A call is refused
`ENGINE_UNAVAILABLE` when the weights cannot be fetched; a TensorFlow that fails to import
is `FIT_FAILED`. TensorFlow runs on the CPU: every GPU is hidden from it before it sets up
its devices, so it never takes the GPU memory the fits on torch use. `TF_USE_LEGACY_KERAS=1`
and `TF_CPP_MIN_LOG_LEVEL=2` are set unless the environment sets them. One DeepSlice run at
a time per process, each in a fresh Keras session: without the reset, a second model in the
same process answered differently from the first by up to 32 atlas voxels on a test stack,
with no error (Keras renames a rebuilt model's layers, and the weights are loaded by layer
name). A run has no time limit; its files go in a temporary folder deleted after.

**Weights.** Fetched once, on the first call, from the EBRAINS bucket DeepSlice's metadata
names (`data-proxy.ebrains.eu/api/v1/buckets/deepslice/weights/`):
`xception_weights_tf_dim_ordering_tf_kernels.h5`, `Allen_Mixed_Best.h5`,
`Synthetic_data_final.hdf5` (about 260 MB together), each checked by its SHA-256 (the files
DeepSlice 1.2.8 itself downloads); a download goes to a `.part` file renamed into place once
checked, so a broken download leaves nothing. Checked on Windows.

## The call

`deepslice(sections, order=(), bad_sections=None)` returns `Proposals`. It is refused
`PRECONDITION` unless the job's atlas is `allen_mouse_*um` or `ccfv3augmented_mouse_25um`
and its plane is coronal.

| Argument | Meaning | Default |
|---|---|---|
| `sections` | the sections to run; the angle vote and the spacing use exactly these | |
| `order` | the cutting order, anterior to posterior, covering every section run; empty: each section keeps its own predicted position, no spacing | `()` |
| `bad_sections` | filenames left out of DeepSlice's angle vote and spacing fit; `[]`: none | every section with marked damage |

- **Input**: each section as oriented (quarter turn, then flip), the delivered pixels, no
  preprocessing. The answer is read back with `read_registration(registered_on="oriented")`,
  so the six in-plane numbers are for the oriented render.
- **Interval sign**. With `order` anterior first, DeepSlice's depth falls along the index,
  so the interval it is given is NEGATIVE: the call passes `-interval` (the job's positive
  micrometres) and a script never chooses a sign. A job without an interval passes none and
  DeepSlice estimates it.
- **Bad sections**: a section with a marked damage region is a DeepSlice bad section unless
  the call names its own list. DeepSlice still predicts it, leaves it out of the angle vote
  and spacing fit, gives it the stack's angles and, with `order`, places it from its
  neighbours. DeepSlice's vote fails (`FIT_FAILED`, an `IndexError` of its own) when two
  sections or fewer are left to vote.
- **Proposals**: each holds at DeepSlice's plane (`at_position_mm` and the stack's voted
  `at_angles`) and is the section's in-plane transform read there, or its position alone
  where the affine is frozen or the section has no pixel size. A section DeepSlice placed
  nowhere is in `.failed`. Nothing is written until the script passes them to `job.write`.

## The run (`engine.py`)

In DeepSlice's own order: each image's anchoring (`DSModel.predict`: Keras's generator at
299 x 299, grey, divided by its standard deviation, one image a batch; the primary network,
and with the ensemble the mean of both), the table sorted by cutting index when an order is
given and by predicted depth otherwise, a copy (`own`), the angle vote over the good
sections applied to every section, twice (`propagate_angles`), with an order the spacing
(`enforce_index_spacing`: the good sections' depths reordered along the index, then even
steps of the interval given or DeepSlice's weighted estimate, fitted to the predicted
depths). A table without an order is numbered in its final order, as DeepSlice's
`save_predictions` numbers it. The spacing reported is the interval passed, or the estimate
in micrometres, and DeepSlice's reading of the reordered depths' direction. DeepSlice's own
vote fails (`FIT_FAILED`, an `IndexError`) when two sections or fewer are left to vote, and
so does this one. The rows (`proposal.py`) round position to 4 decimals (mm) and angles to
3, as the importer does; the stack pair is the median over the placed rows.

## Checked (2026-11-15, Windows, CPU; no model quota)

On LSD M02 (38 sections, pixel size 4.4 um/px given so that transforms exist):

- The vendored engine against the saved DeepSlice 1.2.8 runs of 2026-10-19 (Linux, the
  `deepslice` package) on the same images: plain on Allen and on the augmented atlas, a
  marked-damage bad section (pair -3.077 / 0.368), the true order with the interval (-200
  um passed) and with DeepSlice's estimate (-209.31 um, `caudal-rostro`): three bit-identical,
  two within 3.84e-4 atlas voxel (0.01 um) and 7.5e-7 degrees. Those saved runs differ from
  each other by the same 3.97e-4 voxel on identical images (TensorFlow on the CPU, run to
  run), so every vendored answer is bit-identical to one of DeepSlice's own. The same on
  h5py 3.14 and 3.16.
- Weights: 260 MB fetched from EBRAINS into `~/.cache/langslice/deepslice`, the SHA-256s
  matching; then about 16 s for 38 sections.

Measured (Linux): plain median position error 174 um against the truth; `order` with no job
interval (DeepSlice estimates 209.3 um) 231 um; `order` with the job interval 200 87 um,
worst 482 um; the filename order of the interleaved series 2248 um. A mirrored section's own
yaw changes sign (DeepSlice has one handedness), and a mixed stack skews the voted yaw: turn
and flip sections before the call. On `ccfv3augmented_mouse_25um` every position is the
Allen job's + 0.350 mm, the angles equal.
