# Job folder and file formats

Every job keeps everything in one job folder: `langslice/` beside the
section images. The job stores its settings in `job.json` and its working
state in `state.json`. `registration.json`, the maps, the exports and the
pictures are derived from the state and never read back, so editing one does
not change the registration: change the job through its tools. A
registration made elsewhere can be imported when the job is created
([below](#importing-a-registration)).

The files most readers use are the exports (`exports/quicknii.json`,
`exports/visualign.json`), `registration.json`, and each section's maps
(`coords.tif`, `labels.tif`, `labels_fiji.tif`), which `export_maps` writes.

## The job folder

```text
<images>/langslice/
  job.json              settings (the job spec), `format_version`, `created_at`, `image_folder` (`..` beside the images, else absolute), the user's `notes`
  job.lock              the write lock, held while a writer saves
  state.json            the checkpoint: the truth
  registration.json     its public rendering
  sections/<name>/      per section (<name>: the filename's stem): its maps
                        (written by export_maps), landmarks.json (readable
                        corresponding pairs), deformation records (deformable/),
                        every write that changed it, with the registrations it
                        held (history.jsonl),
                        its made section images (images/<name>.png), its pictures
                        (views/)
  views/                pictures of several sections
  views.jsonl           the picture index: number, tool, history step, sections, caption
  views.seq             the picture and call numbers handed out (and `views.seq.lock`)
  review.json           the review comments drawn in the LangSlice window
  exports/              spend.json, quicknii.json, visualign.json and the section images they name (<stem>_sNNN.png), layers/ (copies of the layers scripts left), dmc_brainmap/<animal>/ (a DMC-BrainMap animal folder, on request), <image folder>.abba and abba_export.json (an ABBA project, on request), qupath/ (a QuPath project with the sections' regions, on request), fiji/ (an ImageJ ROI set per section, on request), napari/ (an OME-Zarr image with its label image per section, on request), viewer/ (the run viewer's zip and page, on request)
  converted/            the sections of the image folder's slides, converted ([Converted slides](#converted-slides-converted)); a job of a folder without slides has none
  layers/               the layers a script left through job.context (layers.json and the files)
  logs/                 events.jsonl (the job's one record: opens, every tool call on every
                        door, every agent CLI command, the built-in agent's session and model
                        turns, a script_write line per write a script's job.context landed,
                        a script's script_start and script_end),
                        replies/<n>_<verb>.json (each agent CLI command's whole envelope as printed and each MCP tool's full answer),
                        launches/<n>_<role>.md (the exact launch prompts of `langslice job FOLDER launch`),
                        engine.log (what the registration engines printed while they fit),
                        library.patch (written at submit for an agent with its own copy of the
                        library, the one LANGSLICE_LIBRARY or library_copy.json names: the unified
                        diff of its core, job, engines and verbs against the release),
                        library_copy.json (the copy of the agent last launched on the brain);
                        env.lock, held while env/ is made
  cache/renders/        the sections' renders up to 2048 px, named by what they show and their image file's size and time, read by later processes instead of decoding the image again (safe to delete)
  trace/                a coding agent's session copied in by its harness plugin, and its launch check (<harness>_<session>.launch.json)
  env/                  the job's own Python environment (`langslice job FOLDER env`), removed when the harness session that submitted the job ends
  scripts/, scratch/    a coding agent's own files; scripts/requirements.txt lists the packages env/ holds
  AGENTS.md, CLAUDE.md  the reference card for coding agents (CLAUDE.md imports AGENTS.md)
  LIBRARY.md            the names a script uses, one line each (written by init and launch)
  ENGINES.md            what each engine is for, what its paper and LangSlice's tests found (written with LIBRARY.md)
```

The job folder is `<images>/langslice/` unless [`--job-dir`](settings.md#folders) says otherwise (a
read-only image folder falls back to `~/.langslice/jobs/<id>/`). Output artifact
paths are relative to the job folder. The default image folder reference is
`..`; a separately located job records an absolute image path. Relative paths
use `/` on every system; an absolute path is written as the system spells it
(`C:\...` on Windows). `~/.langslice` is `C:\Users\<name>\.langslice` on
Windows.

### Old job folders

A job folder of `state.json` format 5, 6, 7, 8 or 9 opens as the current format
(10), unless it is of format 7 or older and its stack is horizontal: format 8
lays a horizontal plane with the
midline down the picture (anterior up, the hemispheres left and right), and a
horizontal registration written in the older layout, with the
anterior-posterior axis across, is refused with a message that says to start a
new job.
From format 5, every
section gets a `position_source` (`input` when the job's `inputs.positions`
names it, else `written`); a section history line without a position leaves
the section's current one. A job folder with a section that has no position
at format 5 is refused. From format 6, a section's `border_trace` and the
settings `nonlinear.provider`, `nonlinear.image_model` and
`nonlinear.image_prompt` are left out, as is `trace_borders` in the tool lists; the deformation a section holds stays, and the files under
`sections/<name>/border_trace/` are left as they are. When a section held a
trace or the settings named an image model, the open says so in one progress
line. From format 8, a region's side keeps its meaning under a new name: up
to format 8 `left`, `right`, `top` and `bottom` named halves of the section's
picture, and from format 9 `left` and `right` are the animal's hemispheres, so
a stored `"CTX:left"` becomes `"CTX:shown_left"` (and so `shown_right`,
`shown_top`, `shown_bottom`) in every section's `damaged_regions` and in
`inputs.damaged_regions`. From format 10 a section's named `masks` and the settings `plugins` and `plugin_config` are left out. An open that writes (the agent CLI, the library, MCP,
`Job.open`) writes `state.json` again at format 10 once, and logs a `migrated`
event; a dry run (`--dry-run`) changes nothing on disk. A `job.json` of
format 1 or 2 is read as format 3, by the same rules for its settings and
without a format 1's `image_model` entry. One of format 3 or 4 is read as format 5: without `enabled` and
`transform.max_parallel`, and with the tools that no longer exist dropped from
`disabled`.
One of format 5 is read as format 6: without `disabled`, as every run has every
tool, and with each entry of `frozen` read as a fact of the job ("Keep the
cutting angles of every section as the job gave them: the person checked
them."), as nothing in a run is frozen. One of format 6 is read as format 7:
without `plugins` and `plugin_config`. It is at format 7 the next time
`job.json` is written.

A job folder of an older format was made by a pre-release LangSlice and
cannot be opened: start a new job in another folder. A key `state.json` does
not declare, or a setting no LangSlice wrote, is refused, naming it.

## Projects (`langslice-project.json`)

A project is one experiment's brains, the agents that register them and what
they are asked, in a folder the person chose (`langslice.job.project`):

```text
<project>/
  langslice-project.json   the project file
  brains/<brain>/          each brain's job folder (its image folder too)
  agents/<agent>/          each agent's own folder
  converted/               the sections of the slides and QuPath projects added ([Converted slides](#converted-slides-converted))
```

The project file is JSON: `format` (1), `revision`, `name`, `atlas`, `plane`,
`thickness_um`, `interval_um` and `pixel_size_um` (the project's; a brain may
set its own), `tasks`, `instructions`, `exports`, `programs`, `brains`,
`agents` and `unsorted`.

- `revision` counts the writes. The LangSlice window and `langslice project`
  both write the file, whole and in one step, and a write made from an older
  revision is refused, so neither undoes the other's change.
- `brains`: brain name to `images` (absolute paths of its image files, in
  section order; the files are listed where they are, never copied or
  linked; a slide's sections are listed in `converted/`), optional `atlas`, `plane`, `thickness_um`, `interval_um`,
  `pixel_size_um`, and `stain`, `registration` (a file to start the brain
  from), `notes` and `cells`. A section is named by its file name, with its folder's
  name and `_` in front when two files of one brain share a name. A brain's
  job settings list those files (`spec.images`, section name to file).
- A brain's `cells` are its cell maps, one per channel: `channel` (1-26
  letters, digits, `_` or `-`), `marker` (what it marks), its cells as a
  `folder` of files (each matched to a section by name) or one `table`
  (`.csv`, `.tsv`, `.parquet`, each row's section in `section_column`),
  `units` (`px`, pixels of the section images, or `um`) and `pixel_size_um`
  (the size of a pixel of the coordinates when it is another). They become
  the brain's job's `inputs.cells`
  ([settings](settings.md#cell-maps)).
- `agents`: agent name to `brains` (the brains it registers, each on at most
  one agent), `model` and `effort` (empty: the main session's own).
- `unsorted`: absolute paths of image files added to the project but in no
  brain yet (the window's **Add images**); no agent registers them until they
  are moved into a brain (`langslice project FOLDER move`).
- `tasks`: the steps asked for, of `position`, `transform`, `nonlinear`.
  `instructions`: the person's own text to the agents. `exports`: the
  programs the person will open the results in, of `quint` (the QUINT tools
  and VERSO), `dmc-brainmap`, `abba`, `qupath`, `fiji` and `napari`; the main
  agent prepares their files once a brain is checked. `programs`: the programs
  the person runs agents in, of `claude-code`, `codex` and `antigravity`, whose
  models the window offers for each agent; the main agent sets its own, and
  with none set the window offers those it finds installed.

Each launch gives each agent it starts its own copy of LangSlice's library,
made anew from the LangSlice that runs, in `<agent folder>/library/langslice/`
(for one brain launched alone, its job folder plays the agent's folder): the
subpackages `core`, `job`, `engines` and `verbs` whole, and the package's
`__init__.py` and `__main__.py`; the `__init__.py` ends by adding the running LangSlice's package folder to
`__path__` so the other subpackages load from there. The agent's Python
(`env/`) puts `library/` first on its path and sets `LANGSLICE_LIBRARY` to it
for the processes it starts; an edit in one agent's copy reaches no other
agent and no later launch. Each brain's `logs/library_copy.json` names the
copy of the agent last launched on it.

Brain and agent names are folder names: letters, digits, spaces, `_`, `-` and
`.`, at most 64 characters, not starting with a dot or a space.

## Converted slides (`converted/`)

A slide (a file of several sections LangSlice does not read as it is: `.czi`,
`.nd2`, `.lif`, `.vsi`, `.svs`, `.ndpi`, an OME-Zarr folder, an OME-TIFF of
more than one image, of axes other than YX, YXS or CYX, or of other than 8 or
16 bits) and each image of a
QuPath project are converted when they are added (`langslice project FOLDER
add`, the window's **Add images**, a job made from an image folder that holds
slides). The original is never changed. The converted files are written in
the project's `converted/` folder, or in the job folder's for a job made
from an image folder (`langslice.job.converting`):

```text
converted/<folder>-<hash>/          one per folder of slides, or per QuPath project
  <slide>_sNN.ome.tif               one section: NN the scene's number in the slide, from 1
  langslice-converted.json          what each file was converted from
  .lock                             held while the folder is written
```

`<folder>` is the name of the slide's folder (the QuPath project's folder),
`<hash>` the first 8 hex digits of the SHA-1 of its full path, and `<slide>`
the slide's name without its format's suffix. The scenes a scanner adds for
its label, macro image, overview, thumbnail or preview are left out unless
the slide holds nothing else.

Each file is a pyramidal OME-TIFF (BigTIFF): the scene at full resolution,
then levels each half the one above (rounded up, pixels averaged) until the
longer side is at most 1024 pixels, as SubIFDs, in 512-pixel tiles. RGB
scenes are 8-bit YXS, JPEG at quality 90; other scenes are CYX at 8 or 16 bits
(another type is clipped into 16 bits), zlib with a predictor. The OME
metadata names the scene (`Image/@Name`) and its channels, and gives the pixel
size in micrometres (`PhysicalSizeX`, `PhysicalSizeY`): the size set in
QuPath for a QuPath image, else the slide's. Of a time series or a Z stack
the first time point and the middle plane are written.

`langslice-converted.json`: `format` (1); `files`, file name to `source` (the
slide), `scene` (its index in the slide, from 0), `scene_name`, `source_size`
and `source_mtime_ns` (the slide as it was converted), `pixel_size_um` (the
size it was given, null for the slide's own), `qupath_project` (the
`project.qpproj` it was listed in, empty otherwise) and `qupath_entry` (its
image's entry id); `sources`, each slide converted whole to its
`source_size`, `source_mtime_ns` and `files`. A slide added again whose size
and modification time are unchanged gives the files already there; a changed
slide is converted again.

## Conventions

- **Atlas coordinates** are BrainGlobe micrometres in the atlas's own axis
  order, given by its orientation string (`atlas.orientation`). For `asr`,
  axis 0 runs anterior to posterior, axis 1 superior to inferior, and axis 2
  right to left. Voxel `i`'s centre is at
  `i * resolution_um`, so an atlas id is read at
  `annotation[round(x0 / r0), round(x1 / r1), round(x2 / r2)]`.
- **Image pixels** are `[row, col]` of the image file as stored (no rotation or
  flip applied: those are part of the mapping), pixel centres at integers,
  row 0 at the top.
- A section's **plane** passes through the volume's in-plane centre at its
  position: `position_mm * 1000 / resolution_um` voxels along the slicing
  axis, continuous, at every cutting angle. A flat plane (cutting angles 0/0)
  has that one slicing-axis coordinate at every pixel, `position_mm * 1000`
  micrometres, on a voxel plane or between two. Every picture, map, export
  and import uses that plane. A plane that lies on a voxel plane (cutting
  angles 0/0, position within a millionth of a voxel of a whole one) is read
  off the atlas grid; any other is sampled, the template interpolated and
  the annotation by nearest label. A flat plane whose nearest voxel plane is
  outside the volume is refused; outside the volume a plane reads zero.
- A section without an in-plane transform is placed by the identity (as its
  pictures show it); `registration.json` says so (`mapping`).

## `registration.json` (job folder root)

Rewritten atomically on every write to the state (with every checkpoint).
Format 1.

| Field | Meaning |
|---|---|
| `format_version` | 1 |
| `written_by` | the LangSlice version |
| `source` | the code that wrote it: `version`, `commit` (the git commit of the LangSlice checkout, null for an installed package) and `uncommitted_changes` (whether that checkout had uncommitted edits to tracked files), read once per process; when the brain's agent was launched with its own copy of the library (`logs/library_copy.json` names it), also `library_copy` (the copy's folder) and `library_copy_hash` (SHA-256 of the copy's files as they are now) |
| `note`, `convention` | what the file is; the conventions above, in words |
| `atlas` | `name`, `version`, `orientation`, `shape` (voxels per axis), `resolution_um` (per axis) |
| `plane` | `coronal`, `sagittal` or `horizontal` |
| `cutting_angles_deg` | the stack's `pitch` and `yaw`; null when the sections' angles differ (a registration supplied per section), each section's `parameters.plane` then giving its own |
| `image_folder` | the images' folder: `".."` (the job folder's parent) for the default job folder beside the images, so the file stays right when the folder moves with them; the absolute path for an explicit job folder |
| `submitted` | whether the run was submitted |
| `sections` | one entry per section, in the stack's order (below) |
| `exports` | relative paths of `exports/quicknii.json` and `exports/visualign.json` when written |

Each section:

| Field | Meaning |
|---|---|
| `id` | the image filename |
| `order` | its index in the stack's order |
| `folder` | its folder, relative to the job folder (`sections/<name>`) |
| `parameters` | Registration settings in public units (below) |
| `image` | `file`, `size` (`[width, height]` of the file), `pixel_size_um` (of the file), `pixel_size_source` (`host`, `file`, or `uncalibrated`: neither gives one, so the scale is the one every placement picture draws the section at, the image width mapped onto the atlas plane's width at its current position) |
| `pixel_to_atlas_um` | 3x3: a file pixel `[row, col, 1]` -> atlas micrometres (3 rows, the atlas axes), the linear placement; null without a placement |
| `mapping` | `linear`, `linear (identity in-plane: no transform written)`, `linear + residual` (the maps hold the complete mapping), or null |
| `problem` | why there is no matrix (a stale or unusable transform, an unreadable file, ...), or, with a matrix, that the pixel size is unknown (`uncalibrated`, as the pictures draw it); else null |
| `parameters_digest` | SHA-256 of the parameters, the matrix and the image facts |
| `maps` | null until `export_maps` wrote the section's maps (`submit` writes none); else `files` (kind -> relative path), `grid_size`, `full_resolution`, the grid's `pixel_to_atlas_um`, and `current` (false once the section changed after the maps were written) |

### Section parameters

| Key under `parameters` | Content |
|---|---|
| `atlas` | `name`, `version` |
| `plane` | `name`, `position_mm`, `position_um`, `position_source` (`initial`: the job's start and spacing; `input`: the host; `written`: a tool or a script), `pitch_deg`, `yaw_deg` |
| `orientation` | `rotation_deg` (counter-clockwise quarter turn), `flip` (left-right, after the turn), `order` (that rule in words) |
| `affine` | Null without a transform; otherwise `kind`, `params`, `params_convention`, `physical` and `mirrored` |
| `deformation` | Null, or a residual record with `kind`, `record`, `key`, `steps`, `inverse_source` |
| `damaged_regions` | Atlas regions excluded from fits, optionally with a side (`"CTX:left"`: the animal's left hemisphere) |
| `damaged` | True exactly when `damaged_regions` is nonempty |

Affine `params` are `[a,b,tx,c,d,ty]` on the oriented section render:
`x' = a*x + b*y + tx`, `y' = c*x + d*y + ty`, with x normalized by width
and y by height. `physical` records rotation, scales, shear, translations
in millimetres and pivot. A residual's `record` is its folder relative to
the job folder ([deformation records](#deformation-records-sectionsnamedeformablekey));
coordinate maps include that deformation as well as the affine.
Each of its `steps` says how a step was made: a native fit's `method`
(`fireants_syn`; `trace_borders` on a step an old job folder holds; a step a job saved
before steps named their method has none and is read as one of these),
`start` (`linear` or `current`), settings (`fit_section`, `fit_atlas`, `mask`,
`smoothness_um`, and for a stain fit `metric`, `edges` and `detail`; a step
saved before these were recorded lacks them) and regions; a landmark
application's `method` `landmark_triangulation`; a deformation a script wrote through the library's `job.context`
([your own method](../developers/library.md#your-own-method)), `{"method": "script", "start": "linear" |
"current", "note"?, "settings"?}` (`current`: made on top of the deformation
the section held, whose steps come first and whose record is its record's
`parent`; `settings`: the call's), whose record has the
engine name `script`, the engine's own numbers and version where the
script gave them (`engine.native_parameters`, `engine.version`), the
`inverse_source` `fixed-point inversion of the supplied map`, and in its
`provenance` `start`, `settings` and the `script` (`call`, `note`, `meta`,
`argv0`: the path of the running script); a deformation from
`section.proposal_from` (`langslice.register`) gives the method's name,
version and runtime with the call's settings under `meta` and the step's
`settings` (`fixed`, `moving`, `channels`, `preprocess`, `metric`, `weights`,
`masks`, `position_mm`, `angles`), and the method's own numbers. A transform a script wrote has the `kind` `script`
(and its `note`; from `section.proposal_from`, under `fit` in `state.json`,
the method's name, version, runtime and parameters and the call's settings).
A `script_write` line in `logs/events.jsonl` (`property`, `sections`, `notes`,
`argv0`, `call`) marks each write a script landed.

## Per-section maps (`sections/<name>/`)

Written only by the `export_maps` verb (CLI and library), for every section
with a position; never on a write or at `submit` (they are large). The
library's `job.section_maps(section)` returns the same arrays in memory
without writing them ([library](../developers/library.md#reading-results)). The grid
is the section's working copy (a whole-slide TIFF's smallest pyramid level of at least 1536 px, otherwise the
file downsampled to at most 3072 px), or with `full_resolution` the file's
own pixels. A grid pixel `[row, col]` maps to the file by pixel centres
(`langslice.core.geometry.affine.pixel_center_map`); `maps.json` gives the grid's own
`pixel_to_atlas_um`.

The maps cover every pixel that maps into the atlas volume.

| File | Content |
|---|---|
| `coords.tif` | float32, ImageJ hyperstack, axes CYX, shape `(3, rows, cols)`: channel k is atlas axis k in micrometres. NaN outside the atlas volume. Calibrated in µm per grid pixel; the channel labels are `axis0_um`..`axis2_um`; the ImageJ Info property holds the grid facts as JSON. |
| `labels.tif` | uint32, `(rows, cols)`: the atlas annotation id under each pixel (nearest neighbour on the atlas plane, as the pictures' labels layer and the deformable record do), 0 where `coords.tif` is NaN and where the atlas has no region. Deflate with the horizontal predictor; not an ImageJ file (Fiji turns uint32 into float32, which loses the larger Allen ids). |
| `labels_fiji.tif` | uint16, ImageJ, `(rows, cols)`: a dense index of the section's regions (1..n in the order of their atlas ids, 0 none), with an ImageJ lookup table giving each index its atlas colour (display range 0-255; a section with more than 255 regions shows the rest without their colour). Opens in Fiji as is. |
| `labels.csv` | `index,id,acronym,name,r,g,b`: the dense index -> atlas id, acronym, name and RGB colour (the atlas structure tree's). |
| `residual.tif` | only with an applied deformation. float32, ImageJ, axes CYX, `(2, rows, cols)`: `(d_row, d_col)` in grid pixels, defined on the whole grid, such that `atlas_um = pixel_to_atlas_um @ [row + d_row, col + d_col, 1]` (`maps.json`'s matrix). Its source is the deformation record named in `registration.json`. |
| `cells_ccf.csv` | only for a job with cell maps (`inputs.cells`). One row per cell of every channel: `channel`, `marker`, `cell` (its 0-based row in its table, or its label in its mask), `x_px`, `y_px` (to 0.001 px; the image file's pixels, column and row, centres at integers), `axis0_um`..`axis2_um` (atlas micrometres, empty outside the atlas volume), `region_id` (0 outside), `acronym`, `fitted_on` (`true` when a fit of the section's current registration, its transform or a step of its deformation, read an image made from that channel, directly or through an image blended from one). Cells are placed exactly as the maps place a pixel. `export_maps`'s reply lists the sections and channels with `fitted_on` under `circular`. |
| `maps.json` | `format_version` 1, `section`, `grid_size` (`[width, height]`), `full_resolution`, `um_per_px`, `pixel_to_atlas_um` (the grid's), `parameters_digest` (what they were written from; `registration.json` compares it), `deformation_record`, `files`. |

Float maps are deflate-compressed without TIFF's floating-point predictor,
which ImageJ 1.x cannot decode. At working size a section's `coords.tif` is
tens of MB; at full resolution of a whole-slide scan, hundreds.

## Deformation records (`sections/<name>/deformable/<key>/`)

Every deformation a section held (each fit, landmark application and
script's warp; `<key>` the first 24 hex digits of the record's input digest)
is a folder that stays as long as a line of the section's history names it
(or names a record whose `parent` chain leads to it), so undo and
a written history entry can return to it. A folder no line names, a fit saved
and never applied, is deleted after the section's next write. It holds:

- `record.json`, written last (a folder without it is incomplete):
  `version` 3, `step` (0 for a deformation on the linear placement),
  `parent` (the folder name of the record this step was fitted on, a sibling
  in the same `deformable/` folder, or null), `placement` (position,
  plane, angles, `atlas_to_section`: native atlas-plane pixel centres to
  fixed image grid pixel centres, `section_mm_per_px`; LangSlice reads these keys
  only, an older record's `atlas_name` and `source` are not read), `section_size` (the fit
  grid, `[width, height]`: the oriented section render the fit ran on, not
  the image file), `settings`, `field_convention`, `fields` (how the
  fields are stored, below), `inverse_source`,
  `labels`, `excluded_ids`, `engine`, `diagnostics`, `atlas` (name,
  orientation, `resolution_um`, `native_size`, `native_to_volume_index`),
  `provenance` and, for `fields` `engine_grid` and `landmark_mesh`,
  `fields_sha256`: the SHA-256 of the forward then the inverse field as
  made, float16 `(rows, cols, 2)` `(dx, dy)` in C order. Loading rebuilds
  the fields and logs a warning when their digest differs (another
  OpenCV, SciPy or CPU can round a few values the other way); the record
  is still read.
- `warp.ome.zarr`: the arrays, a Zarr v3 store in the OME-Zarr 0.6 layout,
  every array one chunk compressed with Blosc zstd and byte shuffle (bit
  shuffle for one-byte arrays):

| Path | Content |
|---|---|
| `coordinateTransformations/field/s0` | `fields` `section_grid` only. float16 `(2, rows, cols)`: `(dy, dx)` in mm on the fixed image grid. A section point `p = (row, col) * section_mm_per_px` corresponds to the placed atlas point `p + field[:, row, col]`. Stored as float16 (rounding under 0.25 µm on displacements below 0.5 mm; LangSlice reads it as float32) |
| `coordinateTransformations/inverse_field/s0` | `fields` `section_grid` only. The same for the inverse, on the placed-atlas grid: placed point `q` corresponds to section point `q + inverse_field(q)`; absent when the record has none. Past the grid's edge, where it does not reach, pictures find a placed point's section point by inverting the forward field, so tissue the warp moves beyond the linear placement is drawn |
| `coordinateTransformations/step_field/s0`, `.../step_inverse_field/s0` | `fields` `engine_grid` only. float32 `(2, rows, cols)`: the engine's own forward and inverse fields of this step, `(dy, dx)` in mm on its working grid (`engine.working_grid`), as it produced them |
| `warped_labels/s0` | uint32 `(rows, cols)`: the leaf atlas ids under the composed warp |
| `footprint/s0` | bool `(rows, cols)`: the placed atlas footprint |
| `left_out/s0` | bool `(rows, cols)`: the section pixels an engine's own mixture weights left out; absent otherwise |
| `weights/s0` | float16 `(rows, cols)` in [0, 1]: the engine's own mixture weights (P(match)) on the fixed image grid; absent when the engine estimated none |

The record's fields (forward and inverse, `(rows, cols)` on the fixed image grid)
are what `fields` says:

| `fields` | Stored | The fields are |
|---|---|---|
| `engine_grid` | the engine's step on its working grid, float32 | that step resized bilinearly onto the fixed image grid (OpenCV `INTER_LINEAR`, pixel centres on pixel centres) and, with a `parent`, composed with the parent's fields (forward: `u(p) = w(p) + u_parent(p + w(p))`; inverse: `v(q) = v_parent(q) + v_w(q + v_parent(q))`, both sampled bilinearly), then rounded to float16 precision |
| `landmark_mesh` | nothing: the mesh is `engine.native_parameters` (`source_xy`, `target_xy` in fixed image grid pixels, the four fixed corners first, and `simplices`) | the mesh's piecewise-affine map and its inverse on the same triangles at every fixed image grid pixel, composed with the parent's as above, then rounded to float16 precision |
| `section_grid` | the fields themselves, float16 on the fixed image grid | read as stored: a map made elsewhere (a script's, whose fields are the whole map even with a `parent`), a restricted fit (`settings.structures`: its tapered step's inverse takes seconds to compute), and a fit whose working grid is the fixed image grid |

LangSlice reads format 3 only; a record of another format is refused,
naming its `record.json`.

Each group is an OME-Zarr multiscale image of one level whose `s0` scale is
the grid's millimetres per pixel (1 on the displacement axis, `type`
`displacement`); a working-grid group's is a `sequence` of that `scale`
and a `translation` to its first pixel's centre. The root group's
`ome.scene` states the mapping with the OME-NGFF 0.6 coordinate
transformations, so another program can read it without LangSlice:
coordinate systems `section` and `placed_atlas` (`y`, `x` in millimetres)
and `atlas` (`axis0`..`axis2` in micrometres, the atlas's own axis order,
voxel `i`'s centre at `i * resolution`); when the stored fields are the
whole deformation (`section_grid`, or `engine_grid` without a `parent`), a
`bijection` `section` -> `placed_atlas` whose forward and inverse are the
`displacements` of the two fields (the forward `displacements` alone when
there is no inverse; a step to compose with its parent and a landmark
mesh are not stated); a `sequence` `placed_atlas` -> `atlas` of a `scale`
(mm to placed pixels), an `affine` (placed pixels to native atlas-plane
pixels: the inverse of the record's `atlas_to_section`), an `affine` from the 2-D plane
into the 3-D volume (`native_to_volume_index`) and a `scale` by the
resolution; and an `identity` from each image group's `section` system to
the scene's. The metadata is written from `record.json` and never read back.

## Section history (`sections/<name>/history.jsonl`)

Every write that changed the section, one JSON line each, appended under the
job folder's lock and never rewritten. A line is the section's row of
`state.json` (with its own `cutting_angles_deg`) beside:

| Field | Meaning |
|---|---|
| `seq` | the line's number in the file, from 1 |
| `step` | the job's write that appended it (0: the job's opening) |
| `by` | the tool whose write it was; `script` for a script's own write or an edit of `state.json` from outside; `host` for a state LangSlice found rather than made (each section's opening line, and the state before a write when no line held it yet) |
| `at` | local time, `YYYY-MM-DD HH:MM:SS` |
| `registration` | the number of the registration the line holds, or null |
| `digest` | that registration's identity: a digest of the orientation, the transform and the deformation's record key (null while the section holds none) |
| `format_version` | the `state.json` format of the row |

A section's registration is its orientation (`flip`, `rotation_deg`), its
`transform` and its `deformation` while that still sits on the same linear
placement. Each distinct one is numbered per section, from 1, when a write
changes the section's registration to it (the one it replaced is numbered
first when it never was), or when `section.history` lists the one the
section holds; a later line holding the same one repeats its number. A
status row's `registration` is the number of the one the section holds.
`section.history` lists the first line of each number: `by` and `at`
are that line's (for a `host` line, `by` is what the content says made it:
the deformation's last method, else the transform's tool, else `supplied`,
and `at` is left out), and the pictures its write saved: the `views.jsonl`
pictures drawn by the tool named in `by` whose `registrations` give the
section that number. A line cut short is skipped.

## Pictures

Each picture a door showed is saved as a folder `<number>_<tool>[_<mode>]/`
under `views/` (several sections) or `sections/<name>/views/` (one;
`job/views.py`), holding `view.jpg` (the bytes the model got) and `view.json`
(tool, arguments, caption, history step, the recipe `zoom` redraws it from,
and `registrations`: the number of the registration each of its sections was
drawn under, `{filename: number}`, for the sections that held a listed one or
a `look` drew under one), and listed in `views.jsonl` (with the same
`registrations`). A `look` sheet is a picture of mode `sheet` whose recipe
(`renderer` `sheet`) lists each tile's `picture`, its `box` on the sheet and
the picture's `size`. A
placement picture carries
`labels.tif` (the atlas id under every pixel below the caption, no tissue
rule), `borders.png` and a frame record in `view.json`: `picture_size`,
`content_box`, `um_per_px`, the picture's `frame` (as in a recipe's
`frames`), the `deformation` record drawn (relative to the job folder) and
`pixel_to_atlas_um`.
In a script, a saved picture's `atlas_um()` (`job.pictures.saved(number).atlas_um()`) gives every pixel's atlas
micrometres.
A picture an earlier LangSlice saved with a `residual.tif` beside it
(float32, `(2, rows, cols)`, `(d_row, d_col)` in picture pixels), which its
frame's `residual` names, is read from that file. A picture a script saves (`pictures.show`) is tool
`script` (`<number>_script_overlay`, `<number>_script_positioning`,
`<number>_script_sheet`); one of a proposal not written has its caption
saying `NOT written`, its recipe a `transport_snapshot` (a zoom crops the
saved picture); a linear proposal's overlay keeps its layers and frame, a
deformation proposal's has none.

## Events (`logs/events.jsonl`)

One JSON object per line, appended as things happen, each with `kind` and
`at` (UTC, ISO 8601, seconds). Readers in another process (the LangSlice GUI)
follow the job through it.

| `kind` | When | Other fields |
|---|---|---|
| `open` | the job is opened (`Job.open`: created or resumed) | `resumed` |
| `migrated` | a job folder of state format 5, 6, 7, 8 or 9 was written again at format 10 ([old job folders](#old-job-folders)) | `migrations` (the steps that ran: `state_5_to_6`, `state_6_to_7`, `state_7_to_8`, `state_8_to_9`, `state_9_to_10`) |
| `script_write` | a script's `job.context` write landed | `property`, `sections`, `notes`, `argv0`, `call` |
| `script_start` | a script file opened the job through `langslice.open_job` or `create_job` (once per process and job folder) | `script` (its absolute path), `pid`, `source` (the file's text, its first 32,000 characters), `cut` (whether it was longer) |
| `script_end` | that script's process exits | `pid`, `failed` (whether an uncaught exception ended it) |
| `tool_start` | a tool call begins, on any door | `name`, `execution_id`, `door`, `target_ids`, `args` |
| `tool_end` | that call ends | the same, plus `step`, `views`, `failed`, `status` |
| `call` | an agent CLI command, a script run with `langslice job FOLDER python`, or a script the built-in agent runs, ended | `door`, `tool` (the verb), `args` (as given), `outcome` (`exit` and `seconds`; a command's envelope adds `ok`, `error`, `message`, `warnings`, `artifacts`), `reply` (the command's envelope in `logs/replies/`) |
| `session` | the built-in agent's session starts | `door`, `agent`, `model` |
| `model` | one of its model turns | `door`, `turn`, `text`, `thought`, `function_calls`, `usage` |
| `spend` | its spend estimate passed another step | `door`, `turn`, `text`, `usd`, `threshold` |
| `error` | the model answered with an error; the session stops | `door`, `message` |
| `summary` | its session ends | `door`, `tool_calls`, `turns`, `submitted`, `tokens`, `spend` |
| `work_start` | an engine call or a stack search starts, from a script or a tool (`langslice.job.activity`) | `call`, `engine`, `work` (`fit`, `search`, `refine`), `sections` (this brain's), `total` (candidates), `argv0`; a search also `positions`, `from_mm`, `to_mm`, `angles` |
| `work_step` | an engine call finishes one candidate | `call`, `engine`, `section`, `outcome`, `done`, `total` |
| `work_end` | that call ends | `call`, `engine`, `done`, `total`, `failed` |

The tool lines are written for every door (the MCP door's own `start_job` and `show_stack`, and a call it refuses before a tool runs, too): `door` is `agent` (the built-in
agent and `langslice linear run`), `mcp`, `cli` (the agent
CLI) or `library` (a script). `execution_id` pairs a call's two lines.
`target_ids` are the sections the call names (every section for `status`,
`submit` and a stack-wide call), as filenames. `args` are the
call's arguments as JSON; past 2048 bytes they are that JSON cut to 2048
bytes, as a string, and the line adds `args_truncated: true`. `step` is the
number of the latest write after the call, as a picture's `step` in `views.jsonl`.
`views` are the `view.jpg` paths of the pictures the call saved, relative to
the job folder (written in the background: a file can appear shortly after the
line). `failed` is true when the reply's status is `error` or `refused`, or the
tool raised; `status` is the reply's status word (`ok` when it has none,
`error` when the tool raised). The reply itself and picture bytes are never
written. A dry run (`--dry-run`) writes no line.

The work lines tell the LangSlice window what a script runs. A call over
sections of several brains writes its `work_start` and `work_end` into each
brain's log, with the same `call`; a call inside another reported call (a
search's own fits) writes none of its own. Writing one never fails the work.

## Review comments (`review.json`)

The comments a person left in the LangSlice window's Review, in the job
folder; the window is the only writer, the `review_comments` tool reads it.
Not part of the state: no undo takes a comment back and no tool writes
one.

```json
{"last_id": 1,
 "comments": [{"id": "1", "section": "s012.png", "box": [0.55, 0.25, 0.8, 0.5],
               "text": "Hippocampus sits too far up here",
               "at": "2026-11-16T18:41:32+00:00", "key": "98f7f1bbbdd8eee6"}]}
```

| Field | Meaning |
|---|---|
| `id` | the comment's number, as text: one more than `last_id`, the last number the file handed out, so a deleted comment's number never comes back |
| `section` | the section's filename |
| `box` | `[x0, y0, x1, y1]`, fractions of the section's overlay picture without its caption band (`look` mode `overlay`; mode `section` for a section with no position), left to right and top to bottom |
| `text` | the person's words, runs of whitespace made single spaces, cut at 500 characters |
| `at` | when it was written, UTC |
| `key` | 16 hex digits of the section's look snapshot when it was written; a comment is revised once the section's key differs |

## Recent jobs (`~/.langslice/recent_jobs.jsonl`)

Outside the job folder: every `Job.open` (a run, `langslice job FOLDER init`,
`create_job`, an MCP `start_job` that makes or resumes a job) appends one line
with `folder` (the job folder), `image_folder`, `atlas` and `at` (UTC, ISO
8601), so the GUI can list the jobs opened on this computer. Past 256 KB the
file is rewritten with the newest line of each of the newest 500 job folders.
`LANGSLICE_RECENT_JOBS` names another file, or `off` for none.

## What the window shows (`~/.langslice/window.json`)

Outside the job folder: what the person is looking at in the LangSlice window,
written by the window (rewritten shortly after they go somewhere else, marked
closed when it ends) and read by `langslice window` and `langslice project
FOLDER show` (`result.window`), so the person and their agent see one picture
([the LangSlice window](../developers/gui.md#what-your-agent-sees)).
`LANGSLICE_WINDOW` names another file, or `off` for none.

```json
{"open": true, "pid": 18420, "at": "2026-12-16T20:40:32+00:00",
 "page": "setup", "step": "agents", "project": "D:/Exp12 cFos", "name": "Exp12 cFos",
 "job": "", "brain": "F38", "section": "", "shown": [],
 "says": "On the Agents step of Exp12 cFos. Brain F38 is open."}
```

| Field | Meaning |
|---|---|
| `open` | true while the window's process (`pid`) lives; `langslice window` prints `{"open": false}` once it does not |
| `at` | when the person last went somewhere else, UTC |
| `page` | `projects`, `setup`, `run` or `jobs` (a job opened without a project) |
| `step` | on `setup`: `images`, `registration`, `agents` or `launch` |
| `project`, `name` | the open project's folder and name |
| `job` | the shown job's folder, on `run` and `jobs` |
| `brain`, `section` | the brain open and the section the person picked |
| `shown` | the sections on screen |
| `says` | all of it as one sentence |

## Settings (`~/.langslice/settings.json`)

Outside the job folder: the built-in agent's model choice
([built-in agent](../developers/builtin.md)), written by hand. No key is in it.

```json
{
 "version": 1,
 "connection": "openai-api",
 "agent": {
  "openai-api": {"model": "gpt-6.1-sol", "reasoning": null},
  "anthropic-api": {"model": "anthropic-api/claude-opus-5-5", "reasoning": "high"}
 }
}
```

`connection` is one of `openai-api`, `anthropic-api`,
`gemini-api`, or null. `agent` keeps a model per connection, spelled as
`langslice linear run --model` takes it, and a `reasoning` effort (`low`,
`medium`, `high`, `xhigh`, `max`, or null for the provider's own).
`langslice linear run` started without `--model` runs on the chosen
connection's saved model, with its saved effort unless `--reasoning` is
given. A value LangSlice does not know reads as
unset. `LANGSLICE_SETTINGS` names another file, or `off` for none.

## Exports (`exports/`)

Written at `submit`, by `export_maps`, and by the window's **Export ‣
QuickNII** or **VisuAlign**. Both are QuickNII-format JSON (`name`, `target`,
`aligner`, `slices`: `filename`, `anchoring`, `width`, `height`, `nr`,
`markers`), one slice per placed section in the stack's order, `width`/`height`
the image file's pixels.

- **The image copies.** Beside the two files, one PNG per placed section,
  which the files' `filename` names (QuickNII and VisuAlign open the images
  in the file's own folder, and read PNG and JPEG only): the section's
  `preprocessed` image (8-bit gray, what every picture draws when it names no
  image) at the working copy's size (at most 3072 pixels on the long side,
  under VisuAlign's 16 megapixels), in the file's own orientation. QuickNII
  and VisuAlign scale an image to the slice's `width` and `height`, so these
  stay the image file's. A copy is named `<stem>_sNNN.png`, NNN the section
  number zero-padded to three digits, or `<stem>.png` when the stem already
  carries that `_sNNN`. A copy an earlier export named and this one does
  not is removed. The copies are listed with kind `quint_image`.
- **`nr`, the section number.** The `_sNNN` number in each section's
  filename (`_s` then digits) when every section of the stack has exactly one
  and no two share it; otherwise the section's place in the stack's order,
  from 1. Nutil pairs a segmentation named `..._sNNN...` with the slice whose
  `filename` contains that `_sNNN`; PyNutil pairs it with the slice whose
  `nr` is that number.
- `quicknii.json`: the linear anchoring of every section, `markers` empty.
  The anchoring `o, u, v` is taken from the section's exact
  `pixel_to_atlas_um` (any plane, any cutting angle): the image's top-left
  corner and its two corner-to-corner vectors, converted to QuickNII voxel
  space (x left to right, y posterior to anterior, z inferior to superior;
  voxel edges), then made perpendicular: QuickNII and VisuAlign make `u`
  and `v` perpendicular when they read a file (`u` kept, `v` turned to it)
  while Nutil and PyNutil use them as written, so the export writes the
  perpendicular anchoring nearest the exact one (same plane, same image
  centre, least squares over the image), which all four read alike. It
  lacks the section's shear (on two sections sheared by 3 and 4 degrees,
  the image corners moved about 200 µm). Allen mouse jobs at any
  supported resolution export to
  `ABA_Mouse_CCFv3_2017_25um.cutlas` with its anchoring rescaled to that
  target's voxels (voxel-edge coordinates scale with the voxel size; the
  volumes span the same millimetres). `ccfv3augmented_mouse_25um` (the Allen
  25 um volume with 38 more planes in front and 24 behind) exports to the
  same target on the Allen grid: positions are 0.350 mm (14 planes) further from
  the front than in the Allen volume, and an anchoring is read back onto the
  augmented atlas with the same offset, so one QuickNII or DeepSlice file
  placed on `allen_mouse_25um` and on the augmented atlas differs by 0.350 mm
  in position and in nothing else. The rat target is DeepSlice's name
  (`WHS_Rat_v4_39um.cutlas`) and `kim_unified_25um` exports to
  `Kim_UnifiedMouse_v1_25um.cutlas`; any other atlas exports to
  `<atlas name>.cutlas`, assumed to share the BrainGlobe voxel grid
  (untested). `target` is the
  `.cutlas` name for known atlases. PyNutil ignores `target` and reads the
  anchoring as voxels of the atlas it is given: `allen_mouse_25um` for every
  Allen and augmented job.
- `visualign.json`: the same anchoring, plus VisuAlign markers `[x, y, nx,
  ny]` in the image's continuous pixel coordinates (top-left corner at 0):
  the section point `(nx, ny)` corresponds to the point `(x, y)` of the
  anchored plane (the direction of VisuAlign's triangulation as the QUINT
  team's reference code reads it: `triangulate` on `(nx, ny)`, mapped to
  `(x, y)`). A section with an applied deformation gets a marker per point
  of a grid of 36 steps along the long edge (at least 32 px apart), from 1
  px outside the image on every side, each point moved off the grid by up
  to 0.2 of a step (the outline's points along the outline only; the same
  movement every time), so no edge of the readers' triangles runs through
  the pixel centres (where a point on an edge falls in no triangle in their
  arithmetic). Each marker takes its section point through the deformation
  and the shear the perpendicular anchoring drops, exactly; between markers
  the readers interpolate linearly, which follows a FireANTs warp within
  about 4 to 8 µm (median) and 18 to 36 µm (95th percentile) on the
  sections measured. A section without a deformation whose anchoring was
  sheared gets a few markers (a grid of 2 steps along the long edge),
  which carry the shear exactly; one with neither gets none.

### `<image folder>.abba` and `abba_export.json`

Written only on request, by the window's **Export ‣ ABBA project** or the library's `job.export("abba", landmarks=, warps=)` (`job/exports/abba.py`): an ABBA 0.25
state file, which ABBA's File ‣ Load State opens on its Allen Brain Adult
Mouse Brain CCF 2017 (v3p1) atlas, started coronal (x RL, y SI, z AP). It is
a zip of the three files ABBA's own save writes:

| File | Holds |
|---|---|
| `_bdvdataset_0.xml` | a BigDataViewer dataset opening each section's image file with Bio-Formats (`BIOFORMATS` openers, RGB files split into channels), one view setup per channel, the view transform a bare voxel scale (the section's pixel size in mm), which ABBA centres on its world origin |
| `sources.json` | one entry per channel source, `<file>-ch_<n>`, naming its view setup |
| `state.json` | `version` `0.25.0`, `rotationX` / `rotationY` (ABBA's slicing rotations: LangSlice's `-pitch`, `-yaw` in radians), per slice its actions: `CreateSliceAction` (its sources), `MoveSliceAction` (its `location` on ABBA's slicing axis), an `AffineRegistration` named `LangSlice affine [<file>]` and, for a section with an applied deformation, a `BigWarpSource2DRegistration` named `LangSlice warp [<file>]` |

The frame. ABBA's world is `A(rx, ry) (atlas_mm - (5.69, 4.0, 0)) + (0, 0,
0.985)`, `atlas_mm` the atlas point in (ML, DV, AP) millimetres (BrainGlobe
`asr` reversed) and `A` ABBA's reslicing; every
section, cut at the stack's angles, lies in one world plane, its location. A
file pixel `(x, y)` is first ABBA's centred source point `((x - (W - 1)/2)
v, (y - (H - 1)/2) v)`, then the affine registration takes it to world `x,
y`, exactly LangSlice's linear map. The warp registration is a thin-plate
spline through at most `landmarks` pairs (16 to 1089, 1089 by default) placed where it errs most
(`job/exports/abba.py`), stored as ABBA
stores BigWarp's: `srcPts` the atlas side (where the deformation takes each
point), `tgtPts` the section side (the point as the affine step placed it).

`abba_export.json` beside it: `project`, `rotation_x_rad`, `rotation_y_rad`,
`sections`, `warped`, `landmarks`, `skipped` (each section left out and why: no
placement, a file Bio-Formats cannot be told about, a warp whose spline
folds everywhere), `warp_error_um` (per warped section, the spline's
distance from the deformation over the atlas overlap: `median`, `p99`,
`max`) and `note`. A stack whose sections' cutting angles differ, an atlas
other than the Allen mouse CCFv3 (10, 25, 50 or 100 um) or a plane other
than coronal is refused (`BAD_ARGUMENT`).

### `dmc_brainmap/<animal>/`

Written only on request, by the window's **Export ‣ DMC-BrainMap (folder)**
or the library's `job.export("dmc_brainmap", channel="dapi",
section_image="preprocessed")`; neither `submit` nor `export_maps` writes it. A
DMC-BrainMap animal folder (written against napari-dmc-brainmap 0.2.0b2),
`<animal>` the image folder's name, which DMC-BrainMap reads as the animal id:

| File | Content |
|---|---|
| `params.json` | `general` (`animal_id`, `chans_imaged`: the channel) and `atlas_info` (`atlas`, `orientation`: the plane, `resolution`: the atlas plane's `[x, y]` voxels, `xyz_dict`: each axis's BrainGlobe name, voxel count and micrometres), as DMC-BrainMap's params widget writes them |
| `sharpy_track/<channel>/<name>_downsampled.tif` | every section's image (`section_image`, by default `preprocessed`), 8-bit gray, resized to the atlas plane's `x` by `y` voxels; `<name>` as for `sections/<name>/`. Images an earlier export left that this one does not write are removed |
| `sharpy_track/<channel>/registration.json` | SHARPy-track's registration, keyed by each image's place in the folder's natural-sorted `*.tif` listing: `imgName` every image; `atlasLocation` (`[x_angle_deg, y_angle_deg, z_mm]`), `atlasDots` and `sampleDots` (`[x, y]` pairs on the atlas plane and on the resized image) for each placed section |
| `langslice_export.json` | `linear_only` (true), `note`, `warps_left_out` (the sections whose applied deformation was not written), `sections` (each section's file and whether it is registered), `not_registered` (each section written without a registration and why: no position, or a plane DMC-BrainMap refuses), `channel`, `section_image`, `job_folder`, `written_by` |

DMC-BrainMap holds a linear registration only. Each section is written with
its linear placement, and an applied deformation is left out and listed under
`warps_left_out`: on those sections, the regions DMC-BrainMap assigns differ
from LangSlice's own maps by what the warp moved.

How the linear placement is written. DMC-BrainMap fits one projective
transform from at least five point pairs, so the pairs (a 5 x 5 grid over the
image, of the points that fall on DMC-BrainMap's atlas plane; a finer grid
when fewer than five do) reproduce the section's in-plane map exactly. Its
cutting plane is a shear of the volume held to whole voxels: a centre voxel
along the plane's normal (`z_mm` from DMC-BrainMap's bregma voxel) and a
whole-voxel depth shift across each half of the atlas plane (from the two
angles). The export takes the shifts nearest the section's slopes and the
centre voxel that agrees best with its depth, so DMC-BrainMap's depth is
within 1.5 voxels of LangSlice's everywhere (half a voxel for the centre,
half for the slope at the plane's edge, half for DMC-BrainMap's truncation).
DMC-BrainMap truncates every index and rounds a cell position up onto the
resized image; the pairs are placed half a voxel and half a resized pixel on,
so its rounding lands on average where LangSlice's nearest voxel is. A
section whose plane leaves the atlas volume anywhere on DMC-BrainMap's atlas
plane (a steep cut near either end of the volume) is written as an image
without a registration: DMC-BrainMap refuses such a plane.

Showing a section in DMC-BrainMap's SHARPy-track window rewrites that
section's pairs rounded to whole pixels, as the window stores its own
pairs, which moves the fitted transform by a fraction of a voxel.

### `qupath/` and the QuPath projects sections came from

Written only on request, by the window's **Export ‣ QuPath project
(.qpproj)** or the library's `job.export("qupath")` (`sections`: the section
ids to write; every placed section when empty), `job/exports/qupath.py`.
Each placed section's atlas regions go into a QuPath project as the files
ABBA's **Export registrations to QuPath project** writes (ABBA 0.25), which
QuPath's ABBA extension reads (0.4 for QuPath 0.6, 0.5 for QuPath 0.7):

- a section converted from a QuPath project's image goes back into that
  project, in `data/<entry id>/` beside the image's own data;
- every other section goes into `exports/qupath/project.qpproj`, a QuPath
  project whose images (`serverBuilder` of `builderType` `uri`, no
  `providerClassName` and no `metadata`, so QuPath picks the reader and reads
  the pixel size from the file) are the section files, each with its files
  in `exports/qupath/data/<entry id>/`. Written again, the project keeps the
  entry of each image it already lists.

`<atlas>` is the atlas as ABBA names a BrainGlobe atlas, `<name>@<version>`
from its metadata (`allen_mouse_25um@3.1`; the name alone without a
version); `facts["atlas"]` gives it.

- `<atlas>-Ontology.json`, beside each `.qpproj`: ABBA's serialized ontology,
  `{"name": <atlas>, "namingProperty": "acronym", "root": <node>}`, each node
  `{"id": <id>, "color": [r, g, b, 255], "data": {"name", "acronym", "id"},
  "children": [<node>, ...]}` with every `data` value text, the regions
  nested and ordered as the atlas's structures list them. Written again on
  every export.
- `data/<entry id>/ABBA-RoiSet-<atlas>.zip`: an ImageJ ROI set, one entry
  `<name>.roi` per ROI. Each region on the section, with every region above
  it up to the ontology's root, is one ROI named by its atlas id (`"385"`),
  holding the region and its subregions on both hemispheres, listed after
  the region above it (`997` first); then the ROIs `Left` and `Right`, each
  hemisphere's outline over the whole image (a pixel outside the atlas on the
  side of the nearest pixel inside), which the extension intersects with each
  region when it splits them. A ROI in one piece without holes is a polygon
  ROI with subpixel coordinates; any other is a composite ROI of its pieces
  and holes (filled even-odd).
- `data/<entry id>/ABBA-Transform-<atlas>.json`: the section's map from an
  atlas point (x, y, z the atlas's axes 2, 1 and 0 in millimetres from the
  centre of its first voxel: for an `asr` atlas left-right, dorsal-ventral,
  anterior-posterior) to the image's full-resolution pixels (`z` the distance
  off the section in pixels), as imglib2 transforms in Gson with a `type`
  each: an `InvertibleRealTransformSequence` (`size`, `realTransform_0`, ...)
  of one `AffineTransform3D` (`affinetransform3d`, 12 numbers row-packed) for
  a linear placement; for a deformation, the affine to the section's plane
  (millimetres along its two orthonormal in-plane axes from the plane's point
  at pixel `(0, 0)`, and off it), an `InvertibleWrapped2DTransformAs3D` of a
  `WrappedIterativeInvertibleRealTransform` of a `ThinplateSplineTransform`
  (`srcPts` the landmarks where the deformation puts them, `tgtPts` where they
  lie by the linear placement, each `[[x, ...], [y, ...]]` in plane
  millimetres), and the affine from the plane to the pixels. The spline's
  landmark pairs are placed as for the ABBA export's warps (to within 5 µm);
  measured at held-out points on the tissue, a spline more than 10 µm from
  the deformation anywhere is not written, and the section is listed in
  `facts["no_transform"]` with the reason. `facts["warp_error_um"]` gives each
  written spline's median, 99th percentile and largest distance from the
  deformation.

The outlines are traced on the section's maps on its working-copy grid (the
deformation included), simplified to 0.75 working pixels, pieces smaller
than 4 working pixels left out, and scaled to the file's full-resolution
pixels (QuPath's and ImageJ's: x right, y down from the image's top left
corner, a pixel one unit): a contour point at working pixel `(x, y)` is
written at `((x + 0.5) * fx, (y + 0.5) * fy)`, `fx` and `fy` the file's width
and height over the grid's.

### `fiji/`

Written only on request, by the window's **Export ‣ Fiji ROI sets (.zip)** or
the library's `job.export("fiji")` (`sections`: the section ids to write;
every placed section when empty), `job/exports/fiji.py`.
`fiji/<name>.zip` (`<name>` as for `sections/<name>/`) is an ImageJ ROI set
of the section's regions, traced as for `qupath/` but per hemisphere (the
animal's, from each pixel's atlas point), on the pixels of its image file at
full resolution. Each region of each hemisphere is one ROI, its zip
entry `<label>.roi` and its name `Left: <acronym>` or `Right: <acronym>`,
outlined in the atlas colour and listed after the region above it (`root`
first). A region in one piece without holes is a polygon ROI with subpixel
coordinates; any other is a composite ROI of its pieces and holes (filled
even-odd). Each ROI carries the properties `id`, `parent_id`, `acronym`,
`name` and `hemisphere`. `facts["images"]` names each set's image file.

### `napari/`

Written only on request, by the window's **Export ‣ napari OME-Zarr
(.ome.zarr)** or the library's `job.export("napari")` (`sections` as above),
`job/exports/napari.py`. `napari/<name>.ome.zarr` is one OME-Zarr 0.4 image
(Zarr v2, Blosc zstd, `/` chunk keys, chunks of 1,024 pixels a side): the
section's image file as stored (its channels and sample type; `omero` gives
the channel colours and, for samples wider than 8 bits, a display range from
the 0.5 and 99.5 percentiles), with
one label image, `labels/regions` (axes `c`, `y`, `x`, one channel). Each
atlas region on each hemisphere (the animal's) is one value, 1 up in the
order of the atlas ids, left before right (uint16, uint32 past 65,535 values;
0 outside the atlas). Its `image-label` metadata gives each value its atlas
colour and the properties `index` (the value), `id` (the atlas id),
`acronym`, `name` and `hemisphere`.

The image and the label image share one grid: the file's own pixels while
its long edge is at most 8,192 pixels, else the file halved until it is
(`facts["downsample"]` names each such section). Below it, levels each half
the size of the one above, until the long edge is at most 512 pixels: image levels
by 2x2 means, label levels by taking every second pixel. `scale` is in
micrometres; `translation` places each level's pixel centres.

### `viewer/`: the run viewer zip

Written only on request, by the window's **Export ‣ Run viewer (.zip)** or
the library's `job.export("viewer")`: `viewer/<job name>.zip` (the job's
name is its image folder's, or its own folder's for a job elsewhere) and,
when the package holds the page, `viewer/index.html`, the page that opens
it. Options: `sections` (ids; every section when empty), `compare` (other
job folders of the same images), `finest_um` (the level-0 pixel size asked
for: the file is reduced by the power of two that brings its pixel nearest
to it, never enlarged; None keeps the file's own) and `quality` (JPEG, 88).

A plain ZIP (ZIP64 when large) whose JPEG entries are stored and JSON
entries deflated, every name ASCII:

```text
run.json                                    the job, the levels, the layers, the regions, the sections
sections/<k>/thumb.jpg                      k: 000, 001 ... in stack order
sections/<k>/borders.json                   a placed section's borders
sections/<k>/tiles/<level>/<col>_<row>.jpg  image mode rgb
sections/<k>/tiles/<level>/<col>_<row>_<c>.jpg  image mode channels, c the channel
```

Everything of a section is in its display pixels: the image file turned by
`rotation_deg`, then flipped (`flip`), as LangSlice shows it, x right and y
down, pixel `(i, j)` covering `[i, i + 1) x [j, j + 1)`. Level 0 is the
file's own pixels (`size` `[W, H]`); level `L` is level 0 reduced `2^L` times
by area averaging, `ceil(W / 2^L)` by `ceil(H / 2^L)`, down to the first
level that fits in one tile. Tile `(col, row)` of a level covers level
pixels `[col * 512, (col + 1) * 512)` by `[row * 512, (row + 1) * 512)`,
cut at the level's edge and extended by one pixel on every side that is not
the edge (`run.json` `tile`: `size` 512, `overlap` 1). Image mode `rgb`
(every section an 8-bit colour file) writes colour tiles; mode `channels`
(anything else, a single grey channel included) writes one greyscale tile
per channel, the file's intensities stretched to 0 to 255 as its working
planes are, with no colour or contrast in them. A TIFF LangSlice can cut
is read a window at a time; any other file is decoded once. The thumbnail
is the section at a long edge of 384 pixels, its channels drawn in their
colours between `image.channels`' limits.

`run.json`: `format` (`langslice-viewer`), `version` (2), `title` (the
job's name), `created`, `langslice` (the version), `atlas` (`name`,
`resolution_um`), `plane`, `tile`, `image` (`mode`, and per channel `name`,
`color` as LangSlice's overlay draws it and `limits`, the median over the
sections of LangSlice's automatic limits, in tile values), `levels` (the
detail levels, coarse to fine: `key`, `label`, `depth`; at depth `d` each
region is drawn as its ancestor at depth `d`, and the last level, `leaf`,
`depth` null, draws the regions themselves; a depth is kept when it draws
the atlas's annotated regions differently from the next finer level kept,
at most six levels, the root's depth left out), `layers` (`key`, `label`),
`regions` (`{"<id>": [acronym, name, [r, g, b], parent id or 0, depth]}`:
every region drawn and every region above it) and `sections`, each with
`key`, `id`, `file` (the image file's name), `size`, `levels`, `um_per_px`
(level 0's, null when the pixel size is unknown), `position_mm` (null when
not finite), `pitch_deg`, `yaw_deg`, `rotation_deg`, `flip`, `stage`
(`warped`, `linear`, `positioned` or `unplaced`), `layers` (the layers it
has borders in), `damage` (its damage note) and, in mode `channels`,
`channel_limits` (its own automatic limits).

The layers: `final` (Registration, or the job's name when `compare` is
given), the job's registration as it stands, its applied warp included;
`linear` (Before warp, or `<name>, before warp`), the same without the warp,
for a section with one; and `j1`, `j2` ... for the jobs in `compare`,
labelled with their names, each section matched by image file name and
placed as that job places it. The page shows each layer as a button: any
number can be on at once, each drawn in its own colour when more than one
is, and holding Space flickers through them one at a time. A section with no placement (`unplaced`) has
tiles and a thumbnail but no `borders.json`; `facts["unplaced"]` says why.

`borders.json`: `{"unit": 0.25, "layers": {"<layer>": [<level>, ...]},
"left": {"<layer>": [ring, ...]}}`, one `<level>` per `run.json` level in its
order, each `[[id, [ring, ...]], ...]`; `left` outlines the animal's left
hemisphere. A ring is a flat list of integers in `unit`s of level-0 display
pixels: the first point, then each point's step from the one before
(`[x0, y0, x1 - x0, y1 - y0, ...]`), closed without repeating its first
point; a region's rings are filled even-odd. (Version 1 zips stored the
points themselves, rounded to 0.1 pixel, with no `unit`; the page reads
both.) The labels are LangSlice's maps of the section
(its frame and its warp, as `export_maps` places them) on a grid of the
image file of a third of an atlas voxel a pixel (never finer than the
file's pixels, at most 4096 on the long edge). Each region's pixels are
contoured with marching squares at 0.5 on the mask padded by one empty
pixel, so two neighbouring regions run through the same points; only
exactly collinear points are dropped, and rings of fewer than three points
or under two grid pixels of area are left out. A grid pixel centre `(c, r)`
lies at file coordinate `((c + 0.5) * file_w / grid_w, (r + 0.5) * file_h /
grid_h)`, then turned and flipped into the display.

### `spend.json`

Written by `langslice linear run` after every model
call, so it holds the account so far while the run goes, and once more when
the session ends (also when it fails), for the person or agent monitoring the
run: `provider` and `model`; `tokens`
(`input_uncached`, `input_cached`, `output`, `reasoning`, the model's reported
counts summed over the run); `usd_estimate` (list prices times tokens,
null for a model without a known price); `note`.

## Importing a registration

Use `langslice job FOLDER init --registration FILE`, `langslice linear run
FOLDER --registration FILE`, or `langslice.create_job(FOLDER,
registration=FILE)`. The file's linear placement becomes supplied positions,
cutting angles, orientation and affine transforms. Tasks default to
`nonlinear`; explicitly enable linear tasks to revise that placement.

| Format | What is read |
|---|---|
| QuickNII / VisuAlign JSON or XML | Target atlas and each section's anchoring, dimensions and filename |
| DeepSlice CSV, JSON or XML | Section anchorings and dimensions; CSV assumes the mouse target (also for jobs on `ccfv3augmented_mouse_25um`, read on the Allen grid) |
| LangSlice `registration.json` | Each section's `pixel_to_atlas_um` and source image size |

Matching tries the basename first, then the stem ignoring case, then the
stem without a final `_sNNN` (the image copies a LangSlice export names),
then a unique QuickNII `_sNNN` section number. Ambiguous matches are refused.
The import report names placed sections, unmatched entries, missing sections,
refused placements and warnings. Missing placements must be resolved before
submission. A file that places no section is refused.

A registration on resized copies transfers by image fractions. Calibration
comes from the caller, then file metadata; otherwise the imported mapping
supplies an estimated pixel size. Per-section cutting angles are preserved.
An incompatible atlas target or a plane tilted more than 45 degrees from
the job's slicing plane is refused. The position a file holds is the
position the section gets, between voxel planes when it is, and the plane it
is drawn on, flat planes included. An angle under a millionth of a degree is
read as 0.

`registration` cannot be combined with separately supplied positions,
transforms, angles or orientation. Only the linear placement is imported:
VisuAlign markers and saved LangSlice residual deformations are not applied
as a new job's deformation. VisuAlign markers produce a warning.


## Landmarks

`state.json` stores each section's authoritative `landmarks` object:
`next_id` and a list of `pairs`. Every pair has a stable `id`,
`section_fraction_xy` (edge fractions of the original, unrotated, unflipped
image) and `atlas_native_xy` (pixel centres in that section's native atlas
plane). `plane` records atlas, plane, position and cutting angles; `stale`
compares it with the section's current plane. The endpoint records `section`
and `atlas` include `canonical_xy`, input `picture` number, input `pixel_xy`,
its `registration_context` and the exact saved `geometry` used to resolve it.
Appearance does not enter the correspondence's staleness test.

`sections/<stem>/landmarks.json` is a readable derived copy, regenerated on
every checkpoint. It has `format_version: 1`,
`section`, `next_id`, and `pairs`. Editing this file does not change the job.
A landmark application records its revision in the section's deformation
reference, with `landmark_pairs` (each applied pair id with a digest of its two
endpoints, what `applied` / `pending` is read from) and `landmark_folds`
(`area_fraction` and the pair ids of each folded triangle, empty when none); the saved `DeformableRecord` includes its source/target vertices
and mesh connectivity in `engine.native_parameters`, and its full pair set
in `provenance`; the mesh vertices of `native_parameters` are the four fixed
corners, then the pairs (`pair_count`). A reference or record saved by an
earlier version may also carry automatic holds (`landmark_holds`,
`hold_count`, `automatic_holds_xy`, fold vertices named `~K`); they are read
and ignored. `landmark_baseline_key` and `landmark_baseline_steps` in the
section's deformation reference identify the registration before the current
landmark method; its record's `parent` holds that baseline. Consecutive landmark
applications replace the landmark method on that baseline. The section's
history separately preserves the previously applied landmark result. Maps and exports
consume the composed residual field through
the same path as other applied deformations.

Saved look/zoom recipes carry `frames`, one per content area of the
picture: its `size` and `origin` in the picture's pixels, and the spaces it
shows. `atlas` (the plane: `plane`, `position_mm`, `pitch_deg`, `yaw_deg`,
`native_size`, `pixel_to_native` and the `section` whose own plane it is)
and `section` (`id`, `render_size`, `pixel_to_render` onto the section's
oriented render, `orientation` from the render's fractions to the image
file's, and `warp_key`, the applied deformation drawn). The matrices act on
a content pixel `[x, y, 1]` (pixel centres at integers, the content's
top-left pixel `(0, 0)`); they are separate from the `[row, col, 1]`
convention of public atlas maps. `registration_context` identifies the atlas
plane and registration drawn. Side-by-side pictures keep each frame's
origin. Repeated saved-image crops keep the original frames under
`source_frames` and carry the cropped `frames`.

When MCP shrinks a numbered picture to fit its reply budget, the delivered
JPEG gets a new picture number and geometry at its delivered size. The
original picture remains unchanged; `extra.transport_source_picture` names
it. Look pictures retain their native-detail redraw recipe. Other resized
pictures use `transport_snapshot` and subsequent zooms crop that snapshot.

## Layers

A script leaves layers on sections through `job.context`
([layers](../developers/library.md#layers)). The files go under `layers/`;
nothing else of the job is written by it.
`layers/layers.json` is the manifest of every layer ever made:
`tool` (`script`), `next` (the number of the next layer file) and `layers`, each with `id`
(`script/<number>`), `section`, `name`, `kind`, `frame`, `file` (relative to the
job folder), `tool`, `call` (the call that made it) and `created`. The layers a
section shows now are its `layers` in `state.json` (the same fields, without
`section`; the key is absent while a section has none), and putting an earlier
registration back does not change them.

The files are `layers/<stem>_<NNNN>_<name>.<ext>` (NNNN the layer number, four digits):

| Kind | File | Content |
|---|---|---|
| `points` | `.csv` | header `x,y,label,value` for `section_px`, `x_um,y_um,z_um,label,value` for `atlas_um`; `label` and `value` empty where absent |
| `lines` | `.json` | `{"kind": "lines", "frame", "features": [...]}`; a feature is a GeoJSON `LineString`, or a `Polygon` (one ring, first point repeated) for a closed line, with `properties.label` when labelled |
| `labels` | `.png` | 16-bit grey, the integer ids; `.npz` (`labels`, `uint32`) when an id is 65536 or more |
| `scalar` | `.npz` | `values` (`float32`, 2-D) and `level` (the level drawn as an outline) |
| `picture` | `.png` | the picture as given |

Frames: `section_px` is `[x, y]` pixels of the section's image file (pixel
centres at integers, `(0, 0)` the centre of the first pixel; a raster covers
the whole file whatever its size, in the file's orientation: not turned or
flipped); `atlas_um` is `[x, y, z]` in BrainGlobe
micrometres in the atlas's axis order (the convention above). `export_maps`
copies the layers the sections show to `exports/layers/` with a
`layers.json` listing them (`file` the name inside that folder).

## Section images (`sections/<stem>/images/<name>.png`)

One 8-bit gray PNG per made section image a section holds (`make_image`, a
script's `add_image`, and the opening `preprocessed`; see [`make_image`](tools.md#make_image)):
the working copy's size, in the image file's orientation (the quarter turn and
flip are applied where it is drawn). Files are never deleted: undo only hides
the state reference, and a name made again with other pixels gets a new file
(`<name>.2.png`, ...). `state.json` holds the entry under the section's
`images`, absent while empty: `source` (`{"recipe": {...}}` with the recipe's
`weights` (`"auto"` or `{image name: weight}`), `clahe_clip`, `clahe_tiles`,
`n4`, `contrast` (`[low, high]` or null), `gamma` (or null),
`invert`; `{"script": note}`; or `{"opening": "adaptive" | "host" | "plain"}`,
with the host's `settings` for `host`), `file`, `digest` (8 hex digits of the
pixels and their shape), `made` (ISO time) and, for a recipe with automatic
weights and no `cells`, `weights_used` (the weights it resolved to, by raw
channel). An image made from cell maps has `cells` (`{channel: weight}`) and
`cell_kernel_um` in its recipe, `weights` `"auto"`, and no `weights_used`. A section's stored transform records the section
images its fit read under `fit_images` when they were other than
`preprocessed` alone (an engine's `section_image` and `extra_images`); a
`langslice.register` fit with `channels` records each pair (`section_image`,
`atlas_image`, `weight`, `metric`, `normalize`) under its `fit` (a
deformation: its step's `settings`). The
opening `preprocessed` file is the automatic path run on the working copy;
like every made image, each reader reads the file, resized to its own size.
The opening images are made on threads when the job opens: as many files at once
as the processor's cores (`LANGSLICE_CPU_CORES` sets the core count) and as fit
in half of the memory free at that moment, counting 12 bytes for each pixel the
largest file decodes (a pyramid's level, a JPEG at its draft scale, else the
whole file). The images are the ones made in turn.

A deformation record's `provenance` holds the `inputs` and
`estimated` blocks of the fit that made it.
