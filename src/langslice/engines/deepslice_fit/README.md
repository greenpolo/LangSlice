# DeepSlice as a script calls it

`langslice.engines.deepslice` runs DeepSlice 1.3.0 (Carey et al. 2023, Nat Commun; the
`deepslice` package, a dependency of LangSlice) in LangSlice's process and returns its answer as
proposals, not written.

- `api.py`: the call, the run over a job's sections and its answer as proposals, read through
  LangSlice's registration reader; the stack's angle pair.
- `engine.py`: one run of DeepSlice's `DSModel`, from images to each section's anchoring, and
  its weights.

## Install

DeepSlice 1.3.0 runs its network on torch. It pins `urllib3==1.26.6`, so that is the urllib3
LangSlice installs. `deepslice` takes `ensemble` (default true: the paper's two-network model,
DeepSlice's own default for mouse) and `long_edge` (default 3072: the long edge in pixels of the
image written for DeepSlice; a file of that size or smaller goes in with its delivered pixels,
DeepSlice shrinks to 299 itself) as plain keyword arguments.

**In the process.** Nothing of DeepSlice is imported until a call runs. A call is refused
`ENGINE_UNAVAILABLE` when the weights cannot be fetched; any failure of DeepSlice or torch is
`FIT_FAILED`. The network runs on the GPU when torch sees one (DeepSlice's own choice), holding a
slot of the machine's GPU queue (`gpu_turn`), else on the CPU. DeepSlice's printing is kept off
standard output. A run has no time limit; the images written for it go in a temporary folder
deleted after.

**Weights.** Fetched once, on the first call, from the EBRAINS bucket DeepSlice's metadata
names (`data-proxy.ebrains.eu/api/v1/buckets/deepslice/weights/`):
`xception_weights_tf_dim_ordering_tf_kernels.h5`, `Allen_Mixed_Best.h5`,
`Synthetic_data_final.hdf5` (about 260 MB together), into the package's own
`DeepSlice/metadata/weights/`, where `DSModel` reads them. Each is checked by its SHA-256 and
goes to a `.part` file renamed into place once checked, so a broken download leaves nothing
(DeepSlice's own download keeps whatever the server answered).

## The call

`deepslice(sections, order=(), bad_sections=None, ensemble=True, long_edge=3072)` returns
`Proposals`. It is refused
`PRECONDITION` unless the job's atlas is `allen_mouse_*um` or `ccfv3augmented_mouse_25um`
and its plane is coronal.

| Argument | Meaning | Default |
|---|---|---|
| `sections` | the sections to run; the angle vote and the spacing use exactly these | |
| `order` | the cutting order, anterior to posterior, covering every section run; empty: each section keeps its own predicted position, no spacing | `()` |
| `bad_sections` | filenames left out of DeepSlice's angle vote and spacing fit; `[]`: none | every section with marked damage |

- **Input**: each section as oriented (quarter turn, then flip), the delivered pixels, no
  preprocessing. The anchorings go to `read_registration(registered_on="oriented")` in memory
  (no QUINT file is written), so the six in-plane numbers are for the oriented render.
- **Interval sign**. With `order` anterior first, DeepSlice's depth falls along the index,
  so the interval it is given is NEGATIVE: the call passes `-interval` (the job's positive
  micrometres) and a script never chooses a sign. A job without an interval passes none and
  DeepSlice estimates it.
- **Bad sections**: a section with a marked damage region is a DeepSlice bad section unless
  the call names its own list. DeepSlice still predicts it, leaves it out of the angle vote
  and spacing fit, gives it the stack's angles and, with `order`, places it from its
  neighbours. At least one section must be left to vote.
- **Proposals**: each holds at DeepSlice's plane (`at_position_mm` and the stack's voted
  `at_angles`) and is the section's in-plane transform read there, or its position alone
  where the section has no pixel size. A section DeepSlice placed
  nowhere is in `.failed`. Nothing is written until the script passes them to `job.write`.

## The run (`engine.py`)

Each section's image goes to DeepSlice as `image<place>_s<cutting index>.png` with an order and
`image<place>_.png` without, so DeepSlice reads the index from the name (`_s<number>`) and a bad
section is named by a pattern in exactly one file name. Then DeepSlice's own steps: `predict`
(299 x 299, grey, centred and divided by its standard deviation; the primary network, and with
the ensemble the mean of both), the table sorted by cutting index when an order is given and by
predicted depth otherwise; `set_bad_sections`; `propagate_angles` (the angle vote over the good
sections applied to every section, twice); with an order `enforce_index_spacing` (the good
sections' depths reordered along the index, then even steps of the interval given or
DeepSlice's weighted estimate, fitted to the predicted depths). A table without an order is
numbered in its final order. The reader rounds position to 4 decimals (mm) and angles to 3, as
the importer does; the stack pair is the median over the placed rows.

## Checked (2026-12-21, Linux, CPU; no model quota)

On DeepSlice's example brain (`examples/example_brain/GLTa` of its 1.3.0 source, 35 sections,
section numbers from the file names, two bad sections, DeepSlice's interval estimate), the run
repeats DeepSlice's reference results in the same folder (`MyResults.csv`): the same order,
numbers and sizes, every anchoring number within 1.4e-4 atlas voxel. 5.5 s for the 35 sections
on 4 cores, the network built included. With two sections and no order the vote runs (DeepSlice
1.2.8's failed with an `IndexError`).

Measured with DeepSlice 1.2.8 (Linux): plain median position error 174 um against the truth; `order` with no job
interval (DeepSlice estimates 209.3 um) 231 um; `order` with the job interval 200 87 um,
worst 482 um; the filename order of the interleaved series 2248 um. A mirrored section's own
yaw changes sign (DeepSlice has one handedness), and a mixed stack skews the voted yaw: turn
and flip sections before the call. On `ccfv3augmented_mouse_25um` every position is the
Allen job's + 0.350 mm, the angles equal.
