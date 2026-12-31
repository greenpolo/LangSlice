# Python library

The library lets a coding agent write its own registration workflow: open a
job, call tools, inspect their pictures and choose the next step. It uses
the same operations, checkpoints and outputs as the [agent interfaces](../agents/index.md).
Importing `langslice` loads no agent framework or model client.

## Open a job and call tools

```python
import langslice

with langslice.open_job("/scans/brain1") as job:
    print(job.verbs)
    print(job.status()["rows"])
    reply = job.look(mode="overlay", sections=["s07.tif"])
    for picture in reply.pictures:  # saved pictures, in reply order
        print(picture.number, picture.path, picture.caption)
    image = reply.pictures[0].image  # a PIL image
    detail = job.zoom(region="CA1:left")
```

`open_job` accepts a job folder or its image folder. Each enabled verb is a
method with the same name and arguments as the agent tool. `help(job)` lists
them, grouped, with the handle's own methods; `help(job.look)` gives one
verb's arguments, `job.verbs` their names. `help(langslice)` is the index of
the rest of the library.
Sections are named by filename or a unique filename stem; a tool's method
also takes a `Section` (`job.section(name)`, one of `job.sections`) wherever
it takes a filename.

A reply is a JSON-safe dict: the full tool result, each entry of its
`pictures` with the `path` of its file. `reply.pictures` is an attribute, not
a JSON key: the reply's pictures as `Picture` objects, each saved (`image`,
the PIL image; `number`, what `zoom` takes; `path`, its `view.jpg`, beside
which the folder holds its `view.json` and atlas layers; `caption`;
`atlas_um()`). A sheet's tiles are numbered under `reply["tiled"]`, and
`job.pictures.saved(number)` gives any saved picture. Refusals are replies too: check `status` and `error` and,
for batch calls, the individual section results. Pictures are saved before
the method returns. `look(resolution=N)` is bounded by source pixels, with
no model-viewer cap.

Each write checkpoints the job.
A section's own history is
`job.section(name).history`: the registrations written to it, oldest first
(`Registration`: `number`, `by`, `at`, `transform`, `deformation`, `held`,
`not_here`, `pictures`). `job.write([entry])` puts one back (orientation,
transform and deformation together), whatever was written since, as one write
that touches no other section; a deformation fitted at another position
or cutting angles is refused `STALE_INPUT`. `job.section(name).undo()`
writes the entry before the one held, so undoing one section never reverts
work that landed on another. `look(..., registrations={id: n})` draws an entry
without writing it. `look(...,
sheet=True)` tiles the pictures into sheets
([looking](../reference/tools.md#look)).
The handle reloads other processes' saved changes before each call; a read
never waits for another process's write lock.
Registration requirements still apply. See [tools](../reference/tools.md).

Leaving the `with` block or calling `close()` waits for the picture writes.
`submit(summary=..., notes=[...], interval_breaks=[...])` takes the submit
tool's three arguments, all three required (`notes` and `interval_breaks` may
be empty lists); it ends the run and writes the QuickNII and VisuAlign
exports, not the per-section maps.
`export_maps(full_resolution=False)` writes the maps of placed sections at
any point, submitted or not; `True` uses the source pixels.

## Create a job

```python
with langslice.create_job(
    "/scans/brain1",
    atlas="allen_mouse_25um",
    tasks=["position", "transform", "nonlinear"],
    pixel_size_um=0.65,
) as job:
    opening = job.look(mode="positioning")
```

Image formats are PNG, JPEG and TIFF. `create_job` creates or continues
`<images>/langslice/`; `job_dir=` chooses another location. Changed supplied
inputs are refused on resume; `resume=False` starts over. Source images remain
untouched.

| Argument | Meaning |
|---|---|
| `atlas`, `plane` | `JobSpec` fields: BrainGlobe atlas and `coronal`, `sagittal` or `horizontal` plane |
| `tasks` | Enabled tasks: `position`, `transform`, `nonlinear`; omitted: all, minus what the supplied answers settle |
| `positions` | `{filename: position_mm}` along the atlas slicing axis |
| `transforms` | `{filename: [a,b,tx,c,d,ty]}` or saved transform dictionaries; normalized in-plane affine on the oriented section |
| `angles` | `{"pitch": degrees, "yaw": degrees}`, or `{filename: {"pitch": ..., "yaw": ...}}` |
| `orientation` | Per filename: a `rotation_deg` quarter turn and `flip` boolean; rotation then left-right flip |
| `pixel_size_um` | Source pixel size in µm: one number for every file, or `{filename: um}` (a file it does not name uses its metadata); otherwise file metadata, else uncalibrated (image width mapped onto the atlas plane's width) |
| `inputs` | Other `JobSpec.inputs`, including `order`, `damaged`, `damaged_regions`, `channel_names` |

The defaults are those of every door. `tasks` None turns every task on
except `position` when `positions` names every section and `transform` when
`transforms` does; set `tasks` to override. Any other `JobSpec` field is a
keyword (`atlas`, `plane`, `preprocess`, `position={"interval_um": 100}`...),
checked by the model. Passing a `JobSpec` as the first
argument uses it directly; only `atlas_loader` and `emit`
may accompany it.

### Import a linear registration

```python
with langslice.create_job(
    "/scans/brain1",
    registration="/scans/brain1/quicknii.json",
) as job:
    print(job.imported)
```

Supported files are QuickNII/VisuAlign JSON or XML, DeepSlice CSV/JSON/XML,
and LangSlice `registration.json`. Positions, cutting angles, orientation
and affine transforms become supplied inputs; tasks default to `nonlinear` alone.
VisuAlign's nonlinear markers are not imported. `registration=` cannot be
combined with the placement arguments above. Check `job.imported` for
unmatched, missing or refused sections and warnings. See
[file matching and import constraints](../reference/file_formats.md#importing-a-registration).

## Your own method

A method of the script's own (an affine from a feature matcher, a
displacement field from SimpleITK, an outside engine's answer) goes into the
job from the job's own things. It reads through `job.atlas` (`planes`,
`regions`, `find`, `partition`, `volume`), `job.sections`
and `job.section(name)` (a section's facts, `fixed_size`, `spacing_um`,
`frame`, `raster`, `tissue_mask`, `plane`, `to_atlas_um`, ...); its result is
a `Proposal` the section makes (`placed_at`, `transform_from`,
`deformation_from`, `fit`), which `proposal.picture()` draws and
`job.write([proposal, ...])` writes; `job.pictures` tiles and saves pictures
(`sheet`, `show`). `help(job)` indexes all of them with their arguments. The
rest is on `job.context`, a script's context, which holds the same things (`c.atlas`, `c.section(name)`,
`c.pictures`, `c.writes.write`) and two parts: `c.exchange` (`write_frame`,
`map_from_itk`, `transform_from_itk`, `read_registration`) and `c.writes`
(`mark_damage`, `add_layer`, `add_image`). Every write goes through the
operations the native tools use. A section is as it stood when it was asked
for: ask `job.section(name)` again after a write. For a script:

- each write is recorded as `script`: a transform's `kind`, a deformation's
  step `method` and record engine, and the record's provenance `script`
  (`call`, `note`, `meta`, and `argv0`, the path of the running script); each
  write that lands is a `script_write` line in `logs/events.jsonl`;
- a script file that opens a job (`open_job`, `create_job`) logs `script_start`
  there with its source, and `script_end` when its process exits, so the
  LangSlice window can show the script while it runs;
- each outermost write is one write; `with job.writing():` makes several one.
- each read first picks up what another writer saved (a running agent, a CLI
  call), so a section and a proposal's digest are taken from the job as it stands;
- a placement write drops the deformations it made stale in the same write;
- a script keeps its files in `scripts/` and `scratch/` and is its own computation.

A proposal carries the digest of the section it was computed from. A
computation reads `d = job.section(id).digest` first and makes its proposal
with `digest=d`; a proposal made without one takes the section as it
stands when it is made. `job.write(proposals, angles=None)` writes the
positions, then the transforms, then the deformations as one write and
answers a `WriteResult` with one row per proposal, in order: a section whose
placement, made images, damage or deformation changed since the proposal's
digest is that row's `STALE_INPUT`, nothing written for it. Each section holds
its own cutting angles (a brain cut in two blocks can hold two planes): a
proposal made at a candidate plane gives its section those angles.
`angles=(pitch_deg, yaw_deg)` sets one plane for every section, alone or with
every section's position. An engine's `Proposals` written whole adds, after
its proposals' rows, one row for each section that has only failed candidates
in it, with the first one's refusal, so `ok` is False when a fit failed. An
entry that is neither a proposal nor a history entry refuses the whole write
(`BAD_ARGUMENT`).

`section.overlay(proposal=None, resolution=None, space="atlas",
acronyms=False, regions=None, **look)` draws the overlay `look` draws (atlas
borders on the section), as it stands or with a proposal NOT written, with
every option `look` takes (`images`, `atlas_layers`, `atlas_opacity`,
`warp="none"` for the linear placement alone, `zoom`, `highlight`,
`region_only`, `layers`, `depth`); `proposal.picture()` is the same
picture. `space="section"` draws the section's own pixels, never resampled,
with the borders its registration (or the proposal) puts on them (`image`,
`images` and `depth` apply). `acronyms=True` writes each region's acronym in
it, once in each part large enough; `regions` (a `RegionSet` or names) names
and borders those regions only. `job.pictures.labelled(picture, regions=None,
depth=None, borders=False, min_area_px=None)` writes the acronyms on any
placement picture (a `look` reply's, a saved one).
`proposal.at(position_mm=, angles=(pitch, yaw))` is the proposal at a
candidate plane: its picture, `matrix` and `map` hold there, and a write
writes that position and those angles for its section too, so what is written
is what the picture showed (a write that sets `angles=` for every section
refuses the row of a proposal made at other angles). `job.write` answers a `WriteResult`: `ok` only
when every row was written, `failed()` the rows that were not, `accepted`
False when the call was refused whole.
`c.pictures.positioning_picture(ids, proposals=[...], angles=None)` draws the
positioning picture the same way. `job.pictures.planes(section,
positions_mm=[...], angles=None)` draws the section beside the atlas plane at
each position (at most 15), every tile at one scale with the section at its
registered size: one picture per `(pitch, yaw)` pair in `angles` (one pair,
several, or None for the section's own), what `look` mode `planes` draws. None
of them saves anything.
Every one of these is a `Picture`, the type a reply's pictures have: one a
section or a proposal drew is not saved yet (`number` and `path` are None).
`job.pictures.sheet(tiles, labels=(), title="", long_edge=None, columns=None)`
tiles any number of pictures into one (`columns` fixes the columns), each
under its label: pictures these calls drew, a reply's,
saved pictures, PIL images, or arrays (`uint8` as they are, a mask white on
black, other numbers stretched); `job.pictures.sheets(tiles, labels=(),
title="", per_sheet=None, columns=None)` pages any number of them into sheets, each titled
with its page. `job.pictures.show(pictures, caption="",
sections=())` saves one picture or several as numbered pictures of the job
(tool `script`) before it returns, and gives them back saved (`path` of its
`view.jpg`, `number`, the picture number `zoom` takes, `caption`, `image`);
`job.pictures.caption(picture, text)` adds a caption band. A saved picture's
`gridded(step=100)` draws a labelled pixel grid on a new picture (show it to save it
under a number of its own; same pixels, same coordinates) to read a point's `[x, y]` off, and `to_section(xy, section,
grid="fixed")` carries such pixels onto the section, through the atlas point
under each and the section's registration. A proposal's
picture is saved with a caption band saying it is NOT written and with no
registration; a linear proposal's keeps its layers (`labels.tif`,
`borders.png`, the frame); a deformation's has none, its record not being in
the job. A sheet whose tiles are all saved pictures keeps their numbers, so a
`zoom` box on it reads the picture under the box at full detail; any other
sheet is zoomed as the pixels it has. So one section against several
candidate planes is one picture to open:

```python
section = job.section(sid)
tiles = [section.placed_at(mm).picture() for mm in candidates]
sheet = job.pictures.sheet(tiles, labels=[f"{mm:.2f} mm" for mm in candidates])
print(job.pictures.show(sheet)[0].path)
```

The written result is `job.look(...)`.

`section.initial_transform(regions=None, size=None, turn=True, tissue=None)`
proposes a first in-plane transform from the section's shape: its centre on
the centre of `regions` on the section's plane (region names or a
`RegionSet`; None, the whole brain), its size matched by spread (the root mean
square distance from the centre) or held at `size` times the physical size
(`search_depths`' `scale`), turned so the long axes agree; a start for
Elastix or FireANTs' affine, or for a piece placed on its own regions. The
shape is `tissue` when given (a mask, a piece); without it no tissue is cut
and the shape is the preprocessed image's brightness over its ground
(inverted on a white slide).
`section.adjusted(shift_mm=(x, y), rotate_deg=0, scale=1 | (sx, sy), shear=0,
initial_transform="current")` moves the section's in-plane transform by affine parameters in plain units (millimetres of tissue, degrees
counter-clockwise on screen, scale factors, the slant `decompose_affine`
reads), about the section's centre, and returns a proposal not written.
`initial_transform` is what the parameters move: `"current"` (the written transform, the
identity when there is none), `"identity"` (the parameters are the whole
transform) or an unwritten transform proposal, so adjustments chain before a
single `job.write`.

`job.pictures.zoom(picture, box=[x0, y0, x1, y1], region="", long_edge=None)`
draws a box of a picture again at more detail, as the `zoom` tool does, and
returns it saved and numbered: `box` is in the picture's pixels above its
caption band, `region` (an acronym, optionally with a side) zooms on that
region's whole extent on an overlay instead. `picture` is a `Picture` (saved
first when it is not) or a saved picture's number.

### A registration in your own code: the fixed image space

`section.fixed_space(size=None, square=False, fixed=("preprocessed",), moving=("nissl",), initial_transform=None)`
returns a `FixedSpace`: the section's fixed image space (its reference image,
`space.reference`), with the section images (`space.fixed`) and the atlas
images resampled into it through the initial transform (`space.moving`) as
float32 `(H, W)` arrays, and the atlas's label image resampled the same way
(`space.labels`). `fixed` and `moving` are lists of names, or `{key: image}`
with images of your own as `register` takes them (a fixed image grid array or
an `Image` in the section's millimetres; an atlas-grid volume or an `Image`
in atlas micrometres), held under their keys. The initial transform is the section's linear placement, or
with its deformation (`initial_transform="current"`). The space is the
section's fixed image grid, or `size` pixels on the long edge; `square=True` pads the
short side, so the spaces of several sections stack into one batch.
`box=(x0, y0, x1, y1)` (fixed image pixels) makes a space over that part of
the section only. `space.mask(m)` resamples a `SectionMask` or an `AtlasMask`
(`AtlasMask.damage(s)`, regions) into the space, and
`job.atlas.regions(names).mask(space.labels)` gives regions by name.
`section.transform_points(xy, src=space.reference, dst="native")` takes pixels
of the space to any coordinate space (`"fixed"`, `"native"`, `"atlas_um"`), and
back with `src` and `dst` swapped.

A registration returns, per pixel `p = (x, y)` of the space, the point the
moving image is sampled at: `space.proposal(affine=A)` for `A @ (x, y, 1)`
(2x3, pixels of the space), `space.proposal(displacement_field=u)` for
`p + u(p)` (`(H, W, 2)`, `(dx, dy)` pixels), or both for
`A @ (x, y, 1) + u(p)`: torch's `grid_sample` convention in pixels. The
proposal is the section's result, not written: an affine alone its in-plane
transform, with a displacement field the whole transform as its deformation,
its inverse computed by LangSlice and its folding (the share of pixels with a
Jacobian determinant of 0 or less) in the record's diagnostics.
`unfold=True` smooths a folding displacement field around its folds only, with widening Gaussians
until every Jacobian determinant is at least 5% of the median. A space made
before a write is stale after it (`STALE_INPUT` at `job.write`). `section.deformation_from(native_xy, unfold=True)` does the same for a
full map of your own.

### A worked example

A multi-resolution B-spline with mutual information (SimpleITK, a core
dependency) stands for "your engine": mutual information because the stain
and the atlas template differ in brightness.

```python
import numpy as np, cv2, SimpleITK as sitk, langslice

job = langslice.open_job("/scans/brain1")
c, sid = job.context, "s07.tif"
section = job.section(sid)
read = section.digest                                # marks this read of the section
w, h = section.fixed_size
to_native = section.fixed_to_moving                    # 2x3: fixed image grid px -> native atlas px (current placement)
template = np.asarray(job.atlas.reslice(section.slice_plane, "template"))     # the atlas plane, native px
atlas_on_grid = cv2.warpAffine(template.astype(np.float32), to_native, (w, h),
                               flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

fixed = sitk.GetImageFromArray(np.asarray(section.image("preprocessed")))     # the section, fixed image grid
moving = sitk.GetImageFromArray(atlas_on_grid.astype(np.float32))       # the atlas, same grid
reg = sitk.ImageRegistrationMethod()
reg.SetMetricAsMattesMutualInformation(32)           # stain and template differ in brightness
reg.SetMetricSamplingStrategy(reg.RANDOM); reg.SetMetricSamplingPercentage(0.2, seed=1)
reg.SetOptimizerAsLBFGSB(numberOfIterations=100)
reg.SetShrinkFactorsPerLevel([4, 2, 1]); reg.SetSmoothingSigmasPerLevel([2, 1, 0])
reg.SetInitialTransform(sitk.BSplineTransformInitializer(fixed, [8, 8]), inPlace=True)
reg.SetInterpolator(sitk.sitkLinear)
found = reg.Execute(fixed, moving)                   # a B-spline: section point -> placed-atlas point
native_xy = c.exchange.map_from_itk(sid, found)         # the full map: fixed image grid px -> native atlas px

proposal = section.deformation_from(native_xy, note="SimpleITK B-spline, MI", digest=read)
print(proposal.summary)                              # displacement, fold fraction, flags
print(job.pictures.show(proposal.picture())[0].path) # look before writing
done = job.write([proposal])
print(done.reply())                                                     # rows: ok (flagged: its flags, if any), or why not
job.look(mode="overlay", sections=[sid])                                # the written result, numbered
```

`map_from_itk` does the bookkeeping that is the usual mistake by hand (ITK
arrays are `[y, x]` with `(dx, dy)` last, a transform maps fixed points to
moving ones, the placed atlas is not the native plane); the preview is where
a wrong map shows. The fit compares the whole grid, so where the atlas has
anatomy the section lost (a tear, missing ventral tissue, tissue past the
image's edge) it pulls the nearby tissue toward the empty outlines, and at a
cut image edge it smears the edge's pixels outward; leave such parts out with
a fixed mask (`reg.SetMetricFixedMask`).

### An outside engine's files

`c.exchange.write_frame(id, folder, format="tif")` writes what an engine outside
LangSlice registers: on the fixed image grid `section` (RGB), `stain` (the
preprocessed channel the native fits read) and `placed_template` /
`placed_annotation` (the atlas plane drawn there at the section's current
placement), on the native atlas grid `template` and `annotation`, and
`frame.json` (the sizes, the fixed image grid's millimetres per pixel,
`section_to_plane` and `identity_section_to_plane` (section millimetres to
native atlas pixels, the current placement and the unplaced one),
`native_to_um`). `format` is `tif`,
`nii.gz`, `nii`, `mha` or `nrrd`; every image has spacing 1 and origin 0, so
an engine's answer is in pixels.

`c.exchange.map_from_itk(id, source, fixed="section", atlas="placed", spacing=1.0)`
reads the answer back as the full map `section.deformation_from` takes: a
displacement-field image (`.nii.gz`, `.mha`, `.nrrd`), a transform file
(`.mat`, `.txt`, `.tfm`, `.h5`, as ANTs and ITK write them), a SimpleITK
transform or vector image, or a `(H, W, 2)` array of `(dx, dy)` pixels. It is
read in ITK's convention (a fixed point to its moving point); `fixed="atlas"`
says the engine had the atlas fixed (the map is inverted on the fixed image grid),
`atlas="native"` that it registered against `template` rather than
`placed_template`. `c.exchange.transform_from_itk(id, source, ...)` reads an affine
(ANTs' `0GenericAffine.mat`, either way round) as a transform proposal;
a transform that is not affine is `BAD_ARGUMENT`. For Elastix, `transformix
-def all` writes the deformation field file.

### Points, regions and atlas planes

`LIBRARY.md` in the job folder (written by `init` and `launch`) lists every
class and function a script uses, each with its signature and the first
paragraph of its help, and ends with a worked example: a piece of tissue
fitted on its own regions and joined back with `pieces_deformation`. `ENGINES.md` beside it
(`src/langslice/engines/ENGINES.md`, copied as the package ships it) says what each engine is
built for, what its paper reported and what LangSlice's benchmark found, section by section. A section is named by its filename, its filename
without the extension, its short name, or the start of exactly one filename;
a region by its acronym or its full name, in any case.

`section.transform_points(xy, src=, dst=, proposal=None)` is the one route
between a section's coordinate spaces and the atlas. A coordinate space is one of
`langslice.core.geometry.coordinate_space.CoordinateSpace` (or its name): `file` (the image file's
pixels as stored), `working` (the working copy, unoriented), `oriented` (the
working copy turned and flipped as the section is), `fixed` (the fixed image grid every
fit uses), `native` (the section's native atlas plane) and `atlas_um` (atlas
micrometres, the atlas's axis order); an image of the section's
(`section.raster(...)`) stands for its own pixels. `xy` is `(..., 2)` pixels, or `(..., 3)` micrometres for `atlas_um`.
Every coordinate space is an image grid placed on the fixed image grid
(`langslice.core.geometry.image.Image`), and the section's registration is a
transform from the fixed image grid to the native plane
(`langslice.core.geometry.transforms`: an `AffineTransform`, then a
`DisplacementField` read linearly, its edge carried on past the grid); the
native plane lies in atlas micrometres by its own affine, and atlas points are
projected onto it. Between the section and the atlas the points go through
the section's registration, its deformation included, or through `proposal`
(at its candidate plane when it has one); points off the atlas volume are
NaN. From the atlas back to the section, a proposal holding a deformation is
refused (`PRECONDITION`); the section's own registration is inverted,
deformation and all. `to_atlas_um`, `from_atlas_um`, `region_at` and the job
folder's maps go the same way.

`job.section(id).to_atlas_um(xy, grid="file")` takes `(N, 2)` `[x, y]` pixels of the
image file (`grid="fixed"`: of the fixed image grid) to `(N, 3)` atlas micrometres
through the section's current registration, its deformation included (NaN
outside the atlas). `job.section(id).from_atlas_um(xyz_um, grid="file")` goes back,
each atlas point projected onto the section's plane and carried through the
deformation's inverse; `job.section(id).plane_distance_um(xyz_um)` says how far off the
plane each lies. `job.section(id).region_at(xy, grid="file")` gives `{"id", "acronym",
"name"}` under each point, None outside the atlas.

`job.atlas.planes(position_mm, pitch_deg=0, yaw_deg=0)` gives atlas planes at any
placements, one from plain numbers or many from arrays (broadcast against each
other; every result leads with their shape), and `job.atlas.planes(sections=[...])`
the planes the sections are placed on now. They are `AtlasPlanes`
(`help(planes)`), so a script can search positions and angles itself:

- `planes.sample(what, xy=None, order=1, device="cpu")` reads the atlas on the
  planes: `"annotation"` (the region ids, exact), an atlas image (`"template"`,
  `"nissl"`), regions (below), or a volume of your own on the atlas grid. With
  `xy=None` it reads every pixel of each plane's native grid, `(*planes, rows,
  columns)`; with native pixels `xy` `(..., 2)` it reads those points on every
  plane, and with `xy_per_plane=True` each plane has its own `(*planes, ...,
  2)`. `device="cuda"` does the work on the GPU and takes a slot of the
  machine's GPU queue for the call; a torch tensor `xy` gives a tensor back,
  differentiable in `xy`.
- `planes.masks(regions, xy=None, xy_per_plane=False, device="cpu")` and
  `planes.mask(...)` return boolean per-region (`(*planes, R, ...)`) and union
  (`(*planes, ...)`) masks with each entry's hemisphere side applied;
  `regions` may be a `RegionSet` or a sequence of names/ids.
- `planes.areas_mm2(regions, device="cpu")` is each region's area on each
  plane (chunked to stay within memory budget on CPU and GPU): a table over
  depths and angles says where a structure appears and ends.
- `planes.slice_planes()` flattens the batch into a tuple of `SlicePlane`
  values (position and cutting angles);
  `planes.pixel_to_um()` (3x3 on a native `[x, y, 1]`), `planes.points_um(xy)`,
  `planes.px_um` and `planes.grid_shape` say where the planes lie;
  `planes.left_hemisphere()` marks the animal's left.
- A section carries `section.plane` (its own plane), `section.spacing_um`,
  `section.affine` (its stored transform, None without one),
  `section.fixed_to_moving` (2x3 fixed image grid px -> native atlas px under its linear
  placement, the identity without a transform), and
  `section.native_xy(M=None, warp="applied", stride=1)` (the native pixel under
  each fixed image grid pixel for a candidate map `M`, or the current registration, its
  deformation included, with `warp="applied"`, or the linear placement alone with
  `warp="linear"`, optionally subsampled by `stride`), so
  `planes.sample("annotation", xy=f.native_xy(M))` is the atlas on the
  section's grid at any candidate plane.

`job.atlas.regions(["<acronym>:left", "<acronym2>"])` resolves region entries
(acronyms or ids, descendants included, optionally one hemisphere of the
animal) into a `RegionSet`, an immutable set of the atlas's regions. Unknown
names are refused (`NOT_FOUND`) with the closest structures in the job's
atlas listed. `job.atlas.find(text, section=None, limit=40)` searches the
regions' ids, acronyms and names (best match first; with `section=`, only
those its atlas plane shows) and returns a `RegionSet` too, and
`job.atlas.partition("major_divisions" | "summary_structures")` the partition
an atlas publishes as data (Allen, Kim and SilvaLab mouse atlases;
`NOT_FOUND` names them for any other). A `RegionSet`:

- holds `entries` (each with `entry` as given, `name`, `side`, `root`, the
  id it names, and `ids`, sorted `int64` with descendants), `ids` (their
  union, ready for `np.isin`), `names`, `acronyms`, `depths`, `colours`, and
  iterates, indexes by position or name, and answers `in` for a name or an id;
- walks the hierarchy, each step a new set that keeps each member's side:
  `children()`, `descendants()`, `parents()`, `ancestors()`, `siblings()`,
  `leaves()`, `at_depth(n)`;
- reduces: `cover()` is the minimum tree cover (while every child of a region
  is a member, the region takes their place), and `partition_of(labels)`
  replaces each label id of a label map by the member that holds it (0 where
  none does), so a label plane collapses to the set's regions in one call;
- filters: `referenced()` keeps the members the annotation volume has voxels
  of at this atlas's resolution, `present_in(labels)` those a label map shows,
  `partition(name)` the published partition within the members;
- combines with `|`, `&` and `-`;
- masks a label map: `mask(labels, sides=None, left_hemisphere=None)`,
  `masks(...)`, and `merged()` joins the members into one region.

`job.atlas.volume(kind, um=None)` is a whole atlas volume (`annotation` or an
atlas image), read only; `um` averages an image to about that voxel size
(kept on disk for every process). `job.atlas.tree` is the region hierarchy
(`parent`, `depth`, `acronym`, `name`, `colour` by id; `children`,
`descendants`, `ancestors`, `leaves`, `at_depth`), `job.atlas.acronyms(ids)`
names every id of a label image at once, and `job.atlas.brainglobe` is
BrainGlobe's own atlas object for anything LangSlice does not wrap (its first
read imports `brainglobe_atlasapi`, a second or two).

### Masks: what a fit compares

A fit compares the section (fixed) with the atlas placed on it (moving).
`SectionMask` and `AtlasMask` (`langslice.SectionMask`, `langslice.AtlasMask`)
are sets of pixels, `True` (1.0) in the set, as numpy, scikit-image, OpenCV,
ITK and torch read a mask: a fit compares what is in the mask. Making one
writes nothing. Wherever a fit takes a mask it also takes a plain array on
the same grid, so a mask made with scikit-image or scipy goes straight in.

- `SectionMask` holds `weights`, float on the section's fixed image grid (`inside` is
  the bool, `fraction` its share). Build one with `SectionMask.empty(section)`,
  `full(section)`, `tissue(section, **cut)` (LangSlice's tissue cut, any of
  `section.tissue_mask`'s arguments and settings),
  `unobserved(section, edge_um=100)` (the band along the image's border, a
  crop or cut edge that says nothing about where the brain ends),
  `seen_background(section, edge_um=100, tissue=None)` (off the tissue and off
  that band: with the two before it, tissue, seen background and unobserved),
  `pieces(section, min_area_mm2=0.5, split_um=0, tissue=None)` (the
  tissue's separate pieces, largest first; `split_um` above 0 also splits
  pieces joined by a bridge narrower than twice it: the tissue eroded by a
  disc of that radius, the cores left of at least `min_area_mm2` the pieces,
  every tissue pixel given to the nearest; to split along a line of your
  own, erase it and pass the result as `tissue`), `from_regions(section, regions, proposal=None)` (the
  section pixels a `RegionSet` falls on, through the registration or a
  proposal, sides applied), `from_polygon(section, points, grid="fixed")`,
  `from_brush(section, strokes, radius_um=, grid="fixed")` or
  `from_array(section, array, grid="fixed")`; `grid` is any coordinate space `transform_points`
  knows, or an image of the section's. Combine with `|`, `&`, `-` and `~`;
  `dilate(um)`, `erode(um)`, `paint(strokes, radius_um=)` and `erase(...)` give
  new masks, and `on(image)` carries one onto any image of the section's.
- `AtlasMask` is a set of pixels on a section's native atlas plane, worked
  out for the section a fit asks it for: `AtlasMask.full()`, `empty()`,
  `from_regions(regions)` (the regions on every plane, sides applied),
  `damage(section)` (what `mark_damage` marked on it, on every plane: the same
  pixels LangSlice's damage-aware fits leave out, before their margin
  `damage_margin_um(section)`),
  `from_array(section, array)`, `from_brush(section, strokes, radius_um=,
  grid="native")`, `from_polygon(...)`, with `|`, `&`, `-`, `~`, `dilate(um)`,
  `erode(um)`, `.paint(section, ...)` and `.erase(section, ...)`.
  `~AtlasMask.from_regions(lost)` leaves regions out; nothing widens a mask
  unless you `dilate` it. `atlas_mask.on(section)` is the bool mask on that
  section's native plane.
- `job.pictures.masks(section, mask, atlas_mask)` draws the section beside its
  atlas plane, each hatched where the fit leaves it out, so the two can be
  painted until they match; `job.pictures.show` saves it.
- `langslice.register(section, method, fixed_mask=..., moving_mask=...)` and
  `langslice.engines.spomialign(section, mask=...)` fit with them.

### The tissue cut

`section.tissue_mask(image="preprocessed", images=None, signal=None,
grid="fixed", soft=False, threshold=0.5, **settings)` is LangSlice's tissue cut
(`langslice.core.sections.tissue`) with any of its settings changed by name:
`brightfield` (True or False skips the slide test), `debris` (False keeps
every large piece), `fill_holes` (False keeps ventricles and tears out of the
tissue), and every threshold of `SlideTest`, `Segmentation`, `DebrisRules`,
`ScanEdgeRules` and `GlareFilter` (`floor_factor`, `grain_fraction`,
`piece_fraction`, `part_fraction` ...; `RULES.settings()` lists each with its
default). `images` cuts several raw channels drawn together; `signal` cuts a
signal of your own (`(H, W)`, 0 to 255, tissue high: a cell density, a local
contrast, a channel sum). No setting fits every stain: where the cut misses,
change a setting, cut a signal of your own, or make the mask yourself and
pass it on. No fit, search or start runs the cut on its own: a mask counts
only where a script passes one (the window cuts its pictures' ground with it,
for display).

### Engines over many sections and planes

`langslice.register(sections, method, ...)` (below) and the other engines run on one section or a list of them and
return `Proposals`, nothing written. For `register`, `at` is None
(each section's own plane), a position in millimetres or several,
`(position_mm, (pitch_deg, yaw_deg))` pairs, or `job.atlas.planes(...)`:
every section is fitted at every plane, each proposal holding there. `mask`
and `atlas_mask` are a `SectionMask` / `AtlasMask` or an array on the same
grid, or a dict of them by section id (`fixed_mask` and `moving_mask` in
`register`). `Proposals` iterates in the order the fits were made; `failed`
holds each candidate that gave none with its refusal, so one bad section never
loses the rest; `select(include=(), exclude=())` (filenames, with or without
the extension, or sections), `where(keep)` (the proposals a callable of one
answers True for), `sections` (the proposals' sections as they stand now, to
fit them again), `for_section(name)`, `by_section`,
`best_per_section(score)`
(a score ranks candidates to look at; the pictures decide) and `pictures()`
read it, and `job.write(proposals)` writes a batch. `proposals.save(path)`
keeps a batch for a later script (a pickle with its arrays packed beside it; a
deformation proposal carries its fields and full map) and
`Proposals.load(path, job)` reads it back bound to the job, each proposal with
the digest it was computed from, so
a write still refuses one whose section changed since (`STALE_INPUT`);
`langslice.Proposals` is the class (`langslice.engines.Proposals` too). An engine call over more than one
candidate writes a line to standard error as each ends (flushed) and keeps
each candidate's proposal once in the folder `logs/partial/<engine>-<time>/`,
a path it names first, so `Proposals.load(path, job)` reads the finished
sections while the rest run (a folder of saved batches loads as one batch).
When it starts, it removes earlier calls' folders, oldest first, past 4 GiB in
all, sparing any written to in the last six hours. `submit` removes
`logs/partial/` whole. A deformation proposal holds about 60 MB; made while less
than a quarter of the computer's memory is free, it keeps its arrays in
temporary files instead, with the same values.

Before any fit, `register` estimates the call on this computer and writes the
estimate to standard error: `[FireantsSyNRegistration] 40 fits: about 3 min (4
at once, 16 s a fit alone); a fit adds at most 0.6 GB of RAM and 0.8 GB of GPU
memory, 50 GB free (from a trial)`. The time comes from a trial on the first
candidate: the method once with one iteration a level, then at 0.5% of its
iterations, then at twice the last until two lengths differ by half a second
or one reaches 32%. The line
through those times parts what a fit pays once from its iterations' share,
scaled to the full count. When the call runs fits together, the warm-up and then
the longest length that stays within 30 s run as many times side by side (so
Elastix's worker processes are started first), and what that adds is laid on the
iterations' share of each fit; where no length stays within 30 s, the fits are
taken to run one after another. The trial also measures the RAM and GPU memory a fit
adds, wherever it runs (`executor.measured`). A method's `iterations` field (an
int or one per level) is what a trial cuts, with `iterations` and
`MaximumNumberOfIterations` in its `options` or `parameters`. Trials are kept
per method and settings in `~/.cache/langslice/estimates.json` and serve a later
call on images within 1.5 times the pixels and a method within twice the
iterations, scaled by both. Those with the call's settings serve first; where
there are none, those of the method with other settings do, and the estimate
says so (`from an earlier trial with other settings`). Each call's real time is kept too, per number of
fits at once, and the next call with the same iterations and fits at once reads
it: it counts early stops, which a trial's extrapolation does not (FireANTs
stops when its loss settles). A method with no `iterations` field is estimated
from its earlier real calls only. When the estimate passes an hour, or one fit
needs more RAM than is free, `register` refuses the call before any fit runs
(`BAD_ARGUMENT`, the estimate in the message); a call inside
`with langslice.engines.allow_long_fits():` runs anyway.
`langslice.engines.estimate(sections, method, ...)` takes `register`'s
arguments and returns the `FitEstimate` without fitting (`fresh=True` runs a
new trial). `LANGSLICE_ESTIMATES=off` stops `register`'s estimate.
`register` with a FireANTs method sends a call's sections to
the engine service together, as many at once as the GPU has slots, so one
call over the whole stack is the quick way to fit it. The count is the
service's: its address file says whether torch sees a GPU there and the
GPU's slots, so a script whose fits run in the service loads no torch and
opens no GPU of its own to count them.
`langslice.map_folds(xy, mask=None)` measures a pixel map of your
own (`fold_fraction`, where it turns over, as a deformation's record counts
it; `min_area_ratio`, `max_area_ratio`). The engine calls and a section's
`raster`, `tissue_mask`, `native_xy`, `adjusted` and `placed_at` take numpy
numbers as plain ones, and `gpu_turn` takes a `torch.device`.
`langslice.engines.spomialign(sections, fit="transform", rigid=False,
mask=None, smoothness_um=150, matches=5000, max_match_shift_um=None,
initial_transform="current", atlas_window=(0.5, 99.5), device="auto", ...)`
matches each section with its atlas plane (RoMa, one model load for all of
them, one section matched while the CPU works on others) and proposes a
transform (`fit="transform"`, rigid with `rigid=True`) or a deformation
(`fit="warp"`), which holds on the transform the section
already has: propose the transform, write it, then propose the warp. The
warp starts on the section's registration, its deformation included
(`initial_transform="current"`), or on its linear placement alone
(`"linear"`: the warp replaces the deformation, the way to fit a bad warp
again; a transform written again unchanged keeps the deformation).
`max_match_shift_um` drops the matches that move tissue further than that
from where the fit starts (SPOmiAlign rejects no outliers of its own).
To fit again only the sections a warp threw:
`bad = out.where(lambda p: p.summary["displacement_mm"]["max"] > 3)`,
`job.write(out.select(exclude=bad))`, then
`spomialign(bad.sections, fit="warp", max_match_shift_um=1500)`.
`langslice.engines.spomialign_matches(section, ...)` (the same arguments
but the fit's) is the matching alone: `(section_xy, atlas_um, certainty)`,
the matches `spomialign` would fit, as `(n, 2)` image file pixels, `(n, 3)`
atlas micrometres and RoMa's edge-weighted certainty, most confident first.
`spomialign(sections, landmarks={section id: (section_xy, atlas_um)})`
fits a section's own matches instead of RoMa's (a third entry is not read;
the mask, the marked damage, `max_match_shift_um` and `matches` apply to
them as to RoMa's), and loads no model when every section has its own. So
a script can filter or add to RoMa's matches before the fit, or hand them
to another one: `stalign`'s `landmarks=` takes the first two entries.
`langslice.engines.stalign(sections, kernel_um=500, displacement_um=94,
mixture="classic", artifact=False, match_sd=None, background_sd=None,
artifact_sd=None, background_mean=None, artifact_mean=None, iterations=2000,
fit="warp", landmarks=False, landmark_sd_um=20, ...)` proposes STalign's LDDMM
deformation of each section at its written placement, as many sections at
once as the GPU has slots (one at a time without a GPU; `mixture`, STalign's EM
mixture weighting: `classic`, `em` or `none`; the spreads and brightnesses of its classes, None for
STalign's own). It only orders public stages:
`register(sections, method, fixed=section_image, moving=atlas_image,
moving_mask=<the section's damage left out>, initial_transform=<"current" on a
bent section>, preprocess=StalignPreprocessing().steps,
at_once=parallel_fits())`, the method a
`LDDMMRegistration` per section with a `StalignMixture(mixture, spreads=...)`
as its `mixture`. `StalignPreprocessing(slide=None, tissue=None,
fixed_spacing_um=10, moving_spacing_um=50)` is `MaskMovingImage(keep_mask=False)`
(the damage set to 0 and compared as background), `SlideTissueLevels` (the
section image's slide 0 and tissue 1, measured on its border and inside the
placed atlas outline, or given), `AreaAverage` (each image averaged to its own
pixel size) and `SquaredDeviationChannel` (the atlas over its mean, and its
squared deviation as a second channel); call `register` with your own fixed
image, levels or steps to change one stage. `fit="both"` refits the affine with
the warp (STalign's default) and proposes the whole map as the deformation; a
section that holds a deformation is refused it. `landmarks=True` adds STalign's
point term over the section's landmark pairs on its current plane (`sigmaP`
`landmark_sd_um`, pulled through the deformation a section holds); a section
without pairs is refused. `landmarks={section id: (section_xy, atlas_um)}`
takes a script's own pairs instead: `section_xy` `(n, 2)` image file pixels,
`atlas_um` `(n, 3)` atlas micrometres (projected onto the section's plane), or
`(section_xy, atlas_um, sd_um)` with a `sigmaP` per pair; a section the dict
leaves out fits without landmarks. `LDDMMRegistration(landmark_sd_um=)` takes
one spread or one per pair.
`langslice.engines.stalign_plane(sections)` runs STalign's plane search on
the registration stages: the section registered in plane (Elastix's affine)
at STalign's 27 candidate planes about its written placement
(`langslice.engines.planes_near`: tilts of -6, 0 and 6 degrees, shifts of
-300, 0 and 300 um), each scored by `langslice.engines.matched_fraction` (the
share of the section image's variance the atlas image explains under it), the
best searched again on finer grids; it proposes the in-plane transform held
at the plane found (`at_position_mm`, `at_angles`). Any method and score make
the same search: `register(sections, method,
at=planes_near).best_per_section(score)` (`at` takes a callable of the
section).
`langslice.engines.stalign_3d(sections, kernel_um=500, displacement_um=94,
iterations=2000, ...)` runs STalign's `LDDMM_3D_to_slice` (the 3-D affine
and warp, on `LDDMMRegistration` with the atlas volume as its moving image)
from each section's written placement; search the plane first with
`stalign_plane`.
The fit carries the section to a curved surface in the atlas; the proposal
keeps the plane through it at the stack's cutting angles (its position, held
there) and the section's in-plane map on that plane as the deformation, and
`proposal.meta` reports how far the surface bends off the plane (`off_plane_um`) and
the angles the surface's own plane would have (`own_angles`). STalign has no
landmark term in 3-D. A section whose surface leaves the atlas is in `failed`.
`langslice.engines.emlddmm(sections, slot_um, kernel_um=500,
warp_freedom=10000, iterations=100, fit="warp", out_of_plane=False,
plane="held", match_sd=None, background_sd=None, artifact_sd=None,
background_mean=None, artifact_mean=None, ...)` fits one 3-D warp to the
placed sections together (at least two with transforms, `slot_um` apart along
the slicing axis) and proposes each section's cut of it as its deformation; a
section left out of the stack is in `failed`.
`fit="transform"` fits each section's rigid motion alone and proposes it as
the section's transform (folded into the deformation of a section that holds
one); `fit="both"` fits the motions and the warp together and proposes the
whole map as the deformation. `out_of_plane=True` lets the warp move points
along the slicing axis too (emlddmm's `out_of_plane`); each section keeps the
in-plane part and `meta` reports the largest bend off its plane
(`off_plane_um`). `plane="free"` (with `fit="both"` only) fits the stack's
3-D affine, each section's motion and the warp together and proposes each
section's deformation held at the plane found, with its position: write them
with that plane's angles (`job.write(made, angles=made[0].at_angles)`).
`langslice.engines.emlddmm_plane(sections, slot_um, iterations=100)` runs
emlddmm's joint fit of one 3-D affine and each section's rigid motion, with no
warp, and proposes each section's position held at the stack's one plane.
`langslice.engines.deepslice(sections, order=(), bad_sections=None, ensemble=True,
long_edge=3072)` runs
DeepSlice once over the sections (Allen mouse coronal jobs) and proposes, at
DeepSlice's plane (`at_position_mm`, the stack's voted `at_angles`), each
section's in-plane transform read there; keep a plane by writing
`section.placed_at(position_mm)`.
None of these writes or keeps a file in the job.
The engines' own code is in the packages `langslice.engines.stalign_fit`,
`spomialign_fit`, `emlddmm_fit` and `deepslice_fit`, named apart from the calls
so `import langslice.engines.emlddmm_fit.stack` works.

### Fitting the whole stack at once

The engines fit one section at one plane. `langslice.engines.stackfit` holds the
pieces for moving every section's position, the stack's cutting angles and
every in-plane map together, in torch, against the 3-D atlas; the loss, its
weights and the loop are the script's:

```python
import torch
from langslice.engines import stackfit

sections = sorted(job.sections, key=lambda s: s.position_mm)
sampler = job.atlas.sampler(images=("template",), regions=("HF",), um=50)
images = stackfit.StackImages.read(sections, um_per_px=50.0, device=sampler.device)
model = stackfit.StackPlacement(sections, device=sampler.device)
optimizer = torch.optim.Adam([
    {"params": [model.shift], "lr": 0.3},
    {"params": [model.matrix], "lr": 0.002},
    {"params": [model.offset_mm, model.start_mm], "lr": 0.003},
    {"params": [model.spacing_mm], "lr": 0.0003},
    {"params": [model.angles_deg], "lr": 0.03},
])
for step in range(400):
    optimizer.zero_grad()
    read = sampler(model.points(images.fit_xy))
    atlas = read["template"][:, None]
    loss = -stackfit.losses.correlation(
        images.stain, atlas, images.tissue, blurs=(1, 3, 9)
    ).mean() + 20.0 * model.drift().mean()
    loss.backward()
    optimizer.step()
job.write(model.proposals(), angles=model.angles)
```

- `job.atlas.sampler(images=, regions=, device=, um=)` reads the atlas at any
  tensor of atlas micrometres with gradients: each image (divided by its 99th
  percentile in the brain), `inside` (1 in the brain, its outline softened by a
  voxel), `distance(region)` in millimetres (0 inside, clipped at 2 mm, kept in
  the atlas disk cache), and `labels(points)` (region ids, no gradient). `um`
  averages the volumes by a whole number of voxels first.
- `job.atlas.add_image(name, regions={region: value})` paints an atlas image
  from a value per region (each with its descendants, a later entry over an
  earlier one) for a sampler, a fit or a picture to read by name;
  `job.atlas.region_means(sections, image=, size=, tissue=,
  initial_transform=)` reads those values from the sections where they lie
  now: each region's mean of the section image and its pixel count, by
  region id.
- `StackImages.read(sections, um_per_px=, image=, edge_px=, device=,
  tissue=None)` gives the sections on one padded grid: `stain` (tissue bright;
  a white slide's image is inverted), `tissue` (yours: a dict of masks or
  fixed image grid arrays by section id, or a function `(section, raster) -> weights`;
  with none, every observed pixel, and no tissue is cut), `masked` (whether
  you gave one), `background` (background your tissue leaves in view, zero
  without one: the `edge_px` band along the image border is unobserved,
  neither tissue nor background), `valid`, `fit_xy` (each pixel's fixed image grid
  position) and `rasters`. The searches' `default_metric` reads the whole
  section without a mask: one minus the stain's correlation with the atlas
  template over every observed pixel (`WHOLE`: weight and blurs), plus the
  inner contrast; with your tissue it is `outline` on it plus the inner
  contrast inside it.
- `StackPlacement(sections)` starts from the job's placement: `start_mm` and
  `spacing_mm` (a depth line through the positions), `offset_mm` per section,
  `angles_deg`, and per section `matrix` (2x2) and `shift` (native pixels).
  `points(fit_xy)` maps section pixels to atlas micrometres exactly as the
  job does (`plane_to_um` is `AtlasPlanes.pixel_to_um` with gradients);
  `drift()` measures how far each matrix moved from its start, the term that
  keeps a partial or damaged section from stretching over the atlas.
  `proposals()` gives each section's position and its transform held at its
  new plane; `job.write(model.proposals(), angles=model.angles)` writes them
  as one write.
- `WarpField(n, grid)` is a smooth warp per section on a coarse grid of
  native-pixel displacements (`native(model.native(fit_xy))`, `smoothness()`);
  `warp_proposals(sections, images.rasters, native)` proposes each section's
  deformation once its placement is written.
- `VelocityField` is LDDMM's transform: the flow of smooth, time-varying
  velocity fields over a few steps, a diffeomorphism that bends without
  folding where the same bend made in one step folds. It maps points of the
  fixed image (the section) to points of the moving image (the atlas), as
  ITK's and ANTs's transforms do. Its parameters (`whitened_velocity`, zero
  to start) are what a smoothing kernel turns into the velocities, so any
  torch optimizer fits them; `kernel_um` is the width below which the
  transform does not bend (the `a` of STalign and emlddmm, whose regularizer
  the kernel inverts), and `regularization()` what the regularizer charges,
  in square micrometres (a shift of everything by `d` um costs `d * d`).
  `VelocityField.per_section(placement, kernel_um=)` holds one in-plane
  transform per section and is read as `WarpField` is
  (`native(placement.native(fit_xy))`, then `warp_proposals`);
  `VelocityField.whole_stack(placement, kernel_um=)` holds one 3-D transform
  of the atlas volume for every section
  (`transform_points(placement.points(fit_xy))`, atlas micrometres for the
  sampler), and `placement.in_plane(points_um)` gives the native pixels of
  the part of it on each section's plane, for `warp_proposals`, and how far
  off the plane the rest lies. `steps`, `spacing_um`, `margin_um` and
  `power` are options of the class; a bend many kernel widths large needs
  more steps. `field.transform(index, frame=)` is one fitted field as a
  `VelocityTransform`, a `Transform` of fixed points to moving points
  (`inverse()` flows back) that `section.proposal_from` takes.
- `mixture_weights(residual, fixed, observed)` is the EM step of STalign and
  emlddmm on its own: each pixel's posterior probability of three classes,
  `matching` (the moving image as fitted predicts it), `background` (it has
  the slide's intensity: `background=`, or each section's
  `border_intensity`) and `artifact` (some other intensity, `artifact=`; no
  such class without one). `matching` is a weight for any metric, so tissue
  the section lacks, or a fold or a label the atlas lacks, stops pulling the
  fit. Nothing calls it unless the script does. `spreads`, `priors`,
  `matching_floor`, `rounds` and `variance` (the matching class's, when
  known) are its options.
- An LDDMM fit of each section in its plane, from those pieces (the metric,
  its weights and the loop are the script's):

  ```python
  images = stackfit.StackImages.read(sections, um_per_px=50.0)
  sampler = job.atlas.sampler(images=("nissl",))
  placement = stackfit.StackPlacement(sections)
  field = stackfit.VelocityField.per_section(placement, kernel_um=500.0)
  linear = placement.native(images.fit_xy).detach()
  weight = images.tissue * images.valid
  matching = torch.ones_like(weight)
  optimizer = torch.optim.Adam(field.parameters(), lr=4.0)
  for step in range(150):
      optimizer.zero_grad()
      native = field.native(linear)
      moving = sampler(placement.points(images.fit_xy, native))["nissl"][:, None]
      matched = stackfit.losses.intensity_matched(moving, images.stain, weight)
      if step % 10 == 0:
          residual = matched - images.stain
          matching = stackfit.mixture_weights(residual, images.stain, images.valid).matching
      metric = stackfit.losses.mean_squares(matched, images.stain, weight * matching)
      (metric + 1e-8 * field.regularization()).sum().backward()
      optimizer.step()
  proposals = stackfit.warp_proposals(sections, images.rasters, native.detach())
  ```

  Without the `mixture_weights` lines it is plain LDDMM; with
  `losses.correlation` or `losses.unexplained` in place of `mean_squares` the
  same transform is fitted on another metric.
- `stackfit.losses`: `outline`, `correlation` (masked, at several blurs,
  `high_pass=` for the inner contrast alone), `unexplained` (the share of the
  stain's variance one brightness per atlas class leaves; the classes come
  from `job.atlas.sampler(classes=job.atlas.partition("major_divisions"))` or
  any region set, `sample.classes`), `anchors` (the mean distance of points to
  the regions they should lie in, from `sampler(points).distance`) and `folds`
  (where a map folds or tears against the one it bends), and
  `intensity_matched` (the moving images in the fixed images' intensities:
  a closed-form gain and offset per section, or a polynomial with `order=`;
  `ridge=` and `hold_map=True` as STalign fits it)
  with `mean_squares` (the mean-squares metric: its weighted squared
  difference from the fixed images), LDDMM's matching term. `folds` takes a
  mirrored placement and, with `weight=images.valid`, leaves a stack's
  padding out. Each gives one value per section but
  `intensity_matched`, which gives the images.
- The stack searches below (`search_depths`, `search_angles`) score how
  much each section looks like the atlas image over the whole axis or many
  angles, so they place sections imaged like it and not stained histology.
  `refine_stack` moves a placement already roughly right: from agents'
  finished placements of five stained brains (December 2026) it brought the
  median section nearer the curators' on four and moved it away on one;
  from rough starts, one call over the whole stack was nearer than one call
  per section on three of five and level on two. December
  2026, at the true angles over the whole axis: on four Allen two-photon
  brains against the Allen two-photon template the median section landed
  19 to 51 um from Allen's placement and 86 to 97% of sections scored best
  within 0.3 mm of their own depth; on ten stained series (DAB, DAPI) the
  median section landed 68 to 320 um from the curators', with whole-stack
  shifts up to 0.27 mm, and 9 to 79% of sections scored best within 0.3 mm.
  A 3-degree tilt raised the loss a median 0.029 per section on the
  two-photon brains and 0.0038 on the stained series.
- `search_depths(sections, images, sampler, positions_mm=, pitch_deg=,
  yaw_deg=, spacing_mm=)` finds where each section of a stack lies: every
  section is fitted at every candidate position at a few stack sizes (the
  tissue's size over its physical size, held hard), one candidate per section
  is kept in cutting order, and the size whose choice costs least is the
  stack's. Images finer than 100 um per pixel get two passes: every
  candidate on images read again at 100 um (`DepthSearchSettings.coarse_um`),
  then the best size and its neighbours at the images' own pixel size, each
  only at the candidates its coarse ordered path could still take (within
  `window_mm` of the path, or a small `ordered_slack`), each pair starting
  from its coarse fit. Sizes compare by `ordered_cost`, the image cost and
  the spacing prior's together. When the best size is
  the first or last tried, the sizes go on further that way (`extend`). It
  returns `DepthSearch` (`scale`, `positions_mm`, `totals` per size, `fits`,
  where a candidate the coarse pass ruled out keeps an infinite loss,
  `coarse_scales`, `coarse_totals`, `proposals()`). `spacing_mm` is one
  number or one per step (a gap between section numbers is a wider step).
  `DepthSearchSettings` holds the sizes, the weights and the two passes;
  `coarse_um=None` fits every candidate at the images' own pixel size.
  `positions_mm` is `(D,)` for every section or `(n, D)`, each section its
  own: candidates around a placement read from the anatomy cost a fraction
  of the whole axis, since the search fits every candidate it is given.
  Up to `most_close_sizes` other coarse sizes within `size_slack` per
  section (at least `size_slack_floor`) of the best go on to the fine pass
  too, beside the best and its two neighbours, so a tie on coarse images is decided at the images'
  own pixel size. `DepthSearch.choices` holds every size's ordered choice
  and `DepthSearch.ties` (`AngleSearch.ties` for angle pairs) the sizes that
  come close to the kept one as `Tie`s: how much more each costs, per
  section, the paired z of the sections' differences (within 2 of 0 the
  sections do not tell the two apart), the share of sections it fits better, and the
  median distance between the two paths. A tie with paths a few tenths of a
  millimetre apart is one to settle by looking at both. With
  `pool_tau` above 0, sizes and angles compare by the free energy of all
  their ordered paths instead of the least one's cost
  (`ordered_pool(cost, positions_mm, tau=)`, which also gives each
  candidate's share of the paths' weight and each section's expected depth
  and its spread); the chosen path stays the least one.
- `search_angles(sections, images, sampler, positions_mm=, angles=[(pitch,
  yaw), ...], spacing_mm=)` runs `search_depths` once, at the pair nearest
  the middle of `angles` (`AngleSearch.reference`), then fits every pair,
  that one too, in one batched pass at the images' own pixel size, only at
  the candidates within `DepthSearchSettings.angle_window_mm` of that path,
  each starting from the map found there, at its size and one `refine_step`
  either side (a pair's size goes on further while its best is the last
  tried). Pairs compare by `ordered_cost`, the image cost and the spacing
  prior's together. It returns `AngleSearch`
  (`searches`, one `DepthSearch` per pair, `totals`, `best`, `reference`,
  `kept`): a sweep of angles costs about one depth search. To search one
  pair's depths over every candidate, call `search_depths` at it.
- `refine_stack(sections, images, sampler, initial_transform=, spacing_mm=,
  seeds_deg=, hold=)` refines the stack's pitch and yaw, its size, every
  section's position and every section's in-plane map together, in one
  gradient descent over the whole stack, from one placement: `initial_transform=` a
  `DepthSearch`, an `AngleSearch`, an earlier `StackRefinement`, or None for
  the job's own placement (`positions_mm=`, `angles=` and `affine=`, the
  `(n, 2, 3)` in-plane maps a search or an earlier refinement found,
  replace the start's; a refinement moves each section's map a little and
  does not find one, so from the job's own placement a section with no
  in-plane transform is refused unless `affine=` gives its map). Every section's gradient pulls on the same two angles, and
  nothing is held to a grid step. The total is the depth search's: each
  section's loss and priors (rotation, stretch and shear from where it
  started, its log size off the stack's) and the spacing prior. A descent
  finds the well nearest its start: `seeds_deg` (offsets from the start's
  angles, such as a cross of five) run side by side in the same descent,
  and seeds ending at the same angles say the answer does not hang on the
  start. `hold` keeps any of `"pitch"`, `"yaw"`, `"depths"`, `"spacing"`,
  `"size"`, `"in_plane"` where they are. It returns `StackRefinement`
  (`angles_deg`, `positions_mm`, `scale`, `spacing_mm`, `affine` and `loss`
  per seed, `totals`, `start_totals`, `best`, `angles`, `proposals(seed)`)
  with `angle_rise`: each moving angle held `RefineSettings.probe_deg` (2)
  either side and the rest refined again, how much the total rises there.
  Near 0 the loss barely tells that angle apart, and the pictures decide.
  With a tissue mask given, a section whose mask covers almost nothing is
  refused (`PRECONDITION`): its outline term would pull the whole stack;
  give it another mask or leave it out. After every step each
  section is put at least a quarter of its wanted step past the one before
  it (`least_step_share`), so the cutting order holds. `RefineSettings`
  holds every rate, prior and the probe.
- `fit_at_planes(sections, images, sampler, positions_mm=, pitch_deg=,
  yaw_deg=, metric=, shear=False, settings=)` fits every section's in-plane map
  at every candidate plane (a number, `(D,)` or `(n, D)` each) as one batched
  descent, starting from the tissue's centre on the brain's centre at each
  plane; it returns `CandidateFits` (`loss` `(n, D)`, `affine`, `best()`,
  `proposals(choice)`, two per section: position, then transform);
  `initial_transform=` (`(n, D, 2, 3)`, an earlier fit's `affine`) starts each pair
  from that map instead of the tissue's centre on the brain's.
  `SearchSettings` holds every part of the descent a script may change: the
  atlas image `default_metric` compares (`image`, the template unless an
  image of your own is named, the sampler made with it), the
  size the sections are held near (`scale`, relative to their physical size)
  and how hard (`keep_scale`), the rotations each pair starts from
  (`turns_deg`), the steps and rates (each falling on a cosine to
  `final_rate_share` of itself, with Adam's `adam_eps`; a pair answers its
  best step). With `smooth_share` above 0 (0 by default), that share of
  the steps reads the images averaged to about `smooth_um` (100) per pixel,
  so a pair slides across a millimetre or a few degrees of misfit before the
  images as given decide its best step; images already that coarse are read
  as given.
  `start_from="held"` starts each pair from the section's own in-plane
  placement, moved with the brain's centre between its own plane and the
  pair's, instead of the tissue's centre on the brain's (`"brain"`, the
  default): a half brain, a patch or a section already lined up keeps where
  it lies. A free size per section lets a section
  shrink onto a smaller plane; `search_depths` is the way to find depths.
  Each pair's pixel goes to the atlas through one affine per pair, read by
  `sampler.at_grid` (`sampler.to_grid` maps atlas micrometres to its grid);
  with the default metric each descent step on a GPU is one CUDA graph launch,
  and a script's own metric runs one kernel at a time. Before its batches a
  fit runs one step on 16 pairs and on the first alone: a metric whose value
  for a pair is not that pair's own (not `(m,)`, or changed by the rest of
  its batch, as an `(m, H, W)` sample channel times an `(m, 1, H, W)` image
  is) is refused with `BAD_ARGUMENT`, and on a GPU the memory a pair adds,
  its images among it, sizes each batch to one fit's share (2 GB), or to what
  the card has free when the batch starts if that is less, so a search shares
  the card with other processes instead of spilling into system memory (which
  Windows does in place of an out-of-memory error). A fit or search that runs
  more than one batch or more than 20 s writes its progress to standard
  error (`[stackfit] <what>: batch 2/5, step 60/120, 41 s so far, about 63 s
  left`, at most every 20 s, and a `done` line), so a slow search can be
  told from a stuck one.
  `ordered_choice(fits.loss, fits.positions_mm, spacing_mm=)` picks one
  candidate per section with the positions in cutting order;
  `ordered_slack(...)` (same arguments) gives, per candidate, how much more
  the best ordered path through it costs than the best path.
- `job.atlas.extents(regions, pitch_deg=, yaw_deg=)` gives where each region
  begins and ends along the slicing axis at those angles (`"HF:left"` counts
  one side); `section.coverage(regions, tissue=)` how much of each region's
  footprint on the section lies on the tissue you give; `SectionMask.pieces(section)` the tissue's
  separate pieces and `section.pieces_deformation([(piece, map), ...])` one
  deformation that carries each piece by its own map (a 2x3 matrix or an
  `(H, W, 2)` map) and the ground between by a log-Euclidean polyaffine flow
  of the pieces' affines, which never folds and whose inverse is the flow run
  backwards; DISPLACEMENT_OUTSIZED counts only what the maps add to the
  pieces' affines.

Run the loop inside `with langslice.gpu_turn(device):` to take a
slot of the machine's GPU queue. A slot is one fit's 2 GB and the 1.5 GB a
fitting process holds besides (CUDA and the atlas on the GPU), so a 16 GB card
has four; while another process holds a slot, a turn waits until the card has
that much free. On the lab PC the loop above takes about 9 s
for 47 mouse sections at 50 um.

### Registration, stage by stage

Registration with Elastix or FireANTs is five public stages, each a call of
its own; the section is the fixed image and the atlas the moving one, and a
transform maps fixed points to moving points (ITK's convention):

1. `section.image(name="preprocessed")`: the fixed image, an `Image` (pixels
   and the affine from index to physical point) on the section's fixed image grid,
   grey 0 to 255, in the section's millimetres (`section.spacing_mm` apart,
   pixel 0 at the origin).
2. `job.atlas.reslice(plane, image="nissl")`: the moving image, an `Image` on
   the plane's native pixels placed in atlas micrometres. `plane` is a
   `SlicePlane(position_mm, pitch_deg, yaw_deg)` (`section.slice_plane` is
   the section's own); `image` is one of the atlas's images (one added with
   `job.atlas.add_image` too), `annotation` (ids gathered exactly) or a volume
   on the atlas grid (integers gathered exactly).
3. Preprocessing: none runs unless you name it. A step is a callable of a
   `RegistrationInputs` (`fixed`, `moving`, `initial_transform`, `fixed_mask`,
   `moving_mask`, `labels`: the atlas ids on the moving grid) that returns
   one. LangSlice's steps, each usable alone and in any order:
   `RescaleMovingIntensity()` scales each atlas channel to 0 to 1 by a high
   percentile inside the atlas brain and the moving mask;
   `MaskMovingImage()` sets the atlas pixels the moving mask leaves out to 0;
   `ResampleToSpacing(spacing_um=20)` puts both images, the labels and the masks on one
   working grid (the atlas read through the initial transform; a held warp, as
   `initial_transform="current"` gives, is read exactly, the method starts from its
   least-squares affine and `register` puts the rest of the warp back on the result);
   `FootprintMasks(margin_um=200, damage_margin_um=100)` makes the masks from
   the atlas footprint on that one grid (widened by `margin_um`; a given
   section mask narrows the fixed one; a given atlas mask's left-out pixels,
   widened by `damage_margin_um`, stay out of the moving one);
   `WindowFixedIntensity(percentiles=(1, 99))` stretches each section channel
   to 0 to 1 between those percentiles inside the fixed mask;
   `EdgeChannel(sigma_um=30, weight=1)` adds a gradient-magnitude channel
   after the first on both sides, at its own weight and the first channel's
   metric. `StainPreprocessing(spacing_um=20, margin_um=200,
   damage_margin_um=100, edges=True, edge_sigma_um=30, edge_weight=1)` is
   LangSlice's stain preparation, those six in that order
   (`StainPreprocessing().steps`); `.scaled(brain_scale)` sizes its distances
   to another brain. STalign's preparation, `StalignPreprocessing()`, is
   `MaskMovingImage(keep_mask=False)` (the masked atlas pixels set to 0 and the
   mask dropped, so they are compared as background),
   `SlideTissueLevels(slide=None, tissue=None, top_percentile=99)` (the first
   section channel scaled to slide 0 and tissue 1, each level measured on the
   border and inside the placed atlas outline or given; further channels over
   their top percentile there), `AreaAverage(fixed_spacing_um=10,
   moving_spacing_um=50)` (each image averaged down on its own grid, the
   section's pixel taken in atlas micrometres) and `SquaredDeviationChannel()`
   (each atlas channel over its mean absolute value, then its squared
   deviation as a further channel).
4. `method.register(fixed, moving, initial_transform=None, fixed_mask=None,
   moving_mask=None, metric=None, regularizer=None, weights=None)` returns a
   `RegistrationResult` (`transform`, `method`, `version`, `runtime_s`,
   `parameters`). A method is any object with that `register`; LangSlice's:
   - `ElastixAffineRegistration(transform="affine", resolutions=3,
     iterations=500, spatial_samples=4096, histogram_bins=32, parameters=None)`
     (`similarity` or `rigid` too; `parameters` sets any key of Elastix's
     parameter map, `{"MaximumNumberOfIterations": 2000,
     "NumberOfResolutions": 5}`, a list one value per resolution or metric).
     A fit runs on eight threads; where the cores hold two or more such fits
     (`LANGSLICE_CPU_CORES`, sixteen or more), each runs in a kept worker
     process and a call's sections are fitted that many at once, as far as
     each worker beside the first has 0.3 GiB of memory free when the call
     starts (`at_once=` says otherwise), in turn in the calling process
     elsewhere. Elastix loads ITK without PyTorch or xarray where the process
     has not imported them: `itk`'s own functions (`itk.median_image_filter`
     and the like) then read a tensor or a `DataArray` as a plain array for
     the rest of the process, so a script that hands them one imports
     `torch` or `xarray` before its first Elastix fit;
   - `ElastixBSplineRegistration(grid_spacing_um=400, bending_weight=1.0,
     resolutions=3, iterations=500, parameters=None)`, the bending energy
     penalty unless `regularizer` names another of Elastix's penalties.
     Both Elastix methods take corresponding points, `fixed_points` `(n, 2)`
     (the fixed image's millimetres: fixed image grid pixels times
     `section.spacing_mm`) and `moving_points` `(n, d)` (atlas micrometres on
     an atlas plane), pulled together beside the image metric by Elastix's
     `CorrespondingPointsEuclideanDistanceMetric` weighted `points_weight`
     (default 1; the metric is the mean distance in millimetres, listed
     after the regularizer). A section's own points go in a method per
     section: `register(sections, {section.id: ElastixAffineRegistration(
     fixed_points=..., moving_points=...)})`;
   - `FireantsAffineRegistration(scales=(4, 2, 1), iterations=(200, 100, 50),
     learning_rate=0.03, correlation_radius_um=80)`;
   - `FireantsSyNRegistration` and `FireantsGreedyRegistration`
     `(smoothness_um=80, iterations=(100, 70, 50, 25), scales=None,
     learning_rate=0.8, correlation_radius_um=80, options=None)`; `options`
     sets any argument of FireANTs' registration (`iterations`, `scales`,
     `smooth_grad_sigma` in grid pixels, `loss_type` ...);
   - `LDDMMRegistration(kernel_um=500, displacement_um=94.03, time_steps=4,
     iterations=2000, matching_sd=1.0, learning_rate=None,
     regularizer_sd=None, power=2.0, expand=2.0, contrast_order=1,
     contrast_ridge=0.1, mixture=None, mixture_start=50, mixture_every=5,
     starting_weight=1.0, device="auto")`, STalign's 2-D LDDMM on
     `stackfit.VelocityField`: the moving image mapped into each fixed
     channel's intensity (`losses.intensity_matched`), mean squares, the
     regularizer's weight from the expected displacement and the step from
     the images (STalign's) unless given; `mixture=stackfit.mixture_weights`
     (or a callable of its arguments) weighs each pixel every
     `mixture_every` steps; its result's transform is the initial transform
     after a `VelocityTransform`. `metric` is `mean_squares` or a callable
     `metric(moving, fixed, weight)`, `regularizer` a callable of the
     velocity field. `refit_affine=True` and landmark pairs on an atlas plane
     fit in the plane's micrometres, the section taken at the atlas's scale.
     On a GPU with the default metric and no regularizer each step after the
     first three is one CUDA graph launch; the mixture weighting runs between
     launches.
     `StalignMixture("classic" or "em", spreads=(1, 2, 5))` is STalign's
     EM mixture weighting as a `mixture`, one per fit (give `register` a method per section,
     `method=lambda section, plane: LDDMMRegistration(mixture=StalignMixture(...))`).
   - `StackLDDMMRegistration(kernel_um=500, velocity_spacing_um=1000,
     regularizer_sd=10000, iterations=(100, 50, 25),
     moving_shrink_factors=((4, 4, 4), (2, 2, 2), (1, 1, 1)),
     fixed_shrink_factors=((1, 4, 4), (1, 2, 2), (1, 1, 1)),
     learning_rate=0.01, warp_start=0, affine_learning_rate=1e7,
     slice_learning_rate=1e5, contrast_block=(1, 16, 16), mixture_every=5,
     matching_sd=1.0, background_sd=2.0, artifact_sd=5.0,
     background_mean=None, artifact_mean=None, lock_slice_axis=False,
     out_of_plane=True, up_vector=None, reduce_every=10, reduce_factor=0.9,
     device="auto", dtype="float64")`, emlddmm's slice-matching fit of a 3-D
     moving image (the atlas volume) to a fixed stack of sections (both 3-D
     images, physical axis k along array axis k; the stack's axes are depth,
     row, column): one 3-D affine, a rigid motion per slice and one 3-D
     `stackfit.VelocityField` flowed on its grid, the contrast fitted in
     blocks, `stackfit.mixture_weights` every `mixture_every` steps, emlddmm's
     metric-raised affine steps, the step reduction and a pyramid of levels;
     its result's transform is a `SliceAffineTransform`, the affine's inverse
     and the flow, its parameters the affine, the slice motions, the weights
     and the energy. `engines.emlddmm` and `emlddmm_plane` run on it.

   `metric` is a name (`mutual_information`, the default;
   `local_correlation`, `mean_squares`; Elastix's own names too) or, for
   FireANTs, a callable `metric(warped, fixed, mask)` of torch tensors; a
   sequence gives one per channel. FireANTs' SyN and Greedy take a callable
   `regularizer(displacement)` added to the loss each step. `weights` weigh
   the channels. A mask is an array on its image's grid or an `Image` in its
   image's space, True where compared; none compares every pixel. A run
   Elastix stops is raised with Elastix's own reason, read from its log: when
   too few of the points it samples in the section mask lie inside the atlas
   mask (two thin masks that part as the fit moves), it gives the count and
   names `RequiredRatioOfValidSamples` (0.25 unless `parameters` sets it).
5. `section.proposal_from(result, plane=None, note="", record=None)`: the
   result as a proposal, not written (`taper=` as in `register` below); a
   `Transform` of your own from the section's millimetres to atlas micrometres
   is taken as a result too (method `script`); an
   affine as the in-plane transform
   (its record's `fit` holds the method, version, runtime, parameters and
   `record`), anything else as a deformation over the fixed image grid.

`section.transform(plane=None, initial_transform=None, deformation=False)` is the initial
transform: the section's placement from its millimetres to atlas
micrometres, at its own plane or another, its written transform or `initial_transform`
(a transform proposal or a 2x3 fixed image grid-to-native map), with
`deformation=True` its held deformation too.

`langslice.register(sections, method, fixed="preprocessed", moving="nissl",
preprocess=(), initial_transform=None, fixed_mask=None, moving_mask=None,
metric=None, regularizer=None, weights=None, channels=(), at=None,
at_once=None)` orders the stages over sections and candidate planes and
returns `Proposals`. `method` is an object with `register(fixed, moving,
...)`, a dict of them by section id, or a callable `f(section, plane)`
returning one; anything else (a name, the class in place of an instance) is
refused before any fit runs (`BAD_ARGUMENT`). Each slot takes your own value (an `Image`, an array, a
`Transform`, a `SectionMask` or `AtlasMask`), a dict of them by section id,
or a callable `f(section, plane)`. `channels=[...]` adds pairs of images the
fit compares besides `fixed` and `moving`: each `(section_image,
atlas_image)`, `(section_image, atlas_image, weight)` or a dict with `metric`
(the call's own when left out) and `normalize` too. The section image takes
what `fixed` takes and the atlas image what `moving` takes, one image a side: a
name (a raw channel, `preprocessed`, one made with `c.writes.add_image`, or one
`job.atlas.add_image` added), an `Image`, an array of your own (on the fixed
image grid for the section; for the atlas a volume on the atlas grid, or an
image on the plane's native pixels as `job.atlas.reslice` gives one), a dict of them by
section id or a callable `f(section, plane)`. Each pair is one more channel of
both images, at its weight and metric (FireANTs a loss term, Elastix a metric
with its image pair).
The intensity steps rescale them as the first pair, unless the
dict says `"normalize": False`: then the section image's 0 to 255 is read as 0
to 1 and the atlas image keeps the values it was painted with, as a mask or a
painted map needs. A section without one of the images is in `failed`,
`NOT_FOUND`. `initial_transform="current"`
starts from the held deformation. `taper=` (a `SectionMask` or fixed image grid
weights) weighs a deformation the method added over its initial transform,
1 keeping it and 0 the transform before it (a refitted affine stays): a fit of some regions'
neighbourhood only is `fixed_mask=SectionMask.from_regions(section,
regions).dilate(300)`, `moving_mask=AtlasMask.from_regions(regions).dilate(300)`
and `taper=SectionMask.from_regions(section, regions).dilate(300).taper(300)`
(`mask.taper(um)`: 1 in the mask, a raised cosine to 0 across `um` beyond).
With `preprocess=(StainPreprocessing(),)` a
call fits on the inputs LangSlice's fits read before they were opened.
`weights=` (and a `metric=` sequence) hold one entry for the first pair and
one per channel, in order; a channel a step adds carries its own
(`EdgeChannel`'s `weight`, the first pair's metric), so `weights=[2.0]`
with `StainPreprocessing()` weighs the first pair 2 and the edges 1. A
candidate whose inputs cannot be made is in `failed` with `BAD_ARGUMENT`;
one whose step, method or proposal fails, with `FIT_FAILED`.

`job.section(id).image_names` lists the section images a fit can read, and
`job.section(id).image(name)` gives one of them on the fixed image grid, grey, placed in
the section's millimetres; `job.atlas.reslice(section.slice_plane, "nissl")` gives
the atlas's Nissl plane on its native pixels.
`section.deformation_from(..., weights=)` stores an engine's own mixture weights (float
`(H, W)` on the fixed image grid) with the record;
`initial_transform="current"` marks a map made on top of the held deformation (read
through `section.native_xy()`), so the written step keeps the section's chain;
`settings=` (the call's), `engine_settings=` and
`engine_version=` are kept as a native fit keeps its own.

### An image of your own for the fits

A script hands the fits and the pictures an image it computed (a colour
deconvolution of a brightfield stain, a cell-density map, an edge map) with
`c.writes.add_image(id, name, array, note="")`: `array` is `(H, W)` on the
section's working grid in the image file's orientation, before the section's
quarter turn and flip. Compute it from
`job.section(id).raster(name, oriented=False)[..., 0]` (one channel) or
`job.section(id).raster(raw=True, oriented=False)` (the working copy as
read, `(H, W, 3)`), which are in that frame; never from an oriented `raster()`,
which is turned and flipped as the section is (a flipped section's oriented
raster handed back would be a mirror image). It is `uint8`, or floats from 0
to 1 (floats past that are refused: divide grey levels by 255). `array` may
instead be an `Image` of the section's, grey levels 0..255 or RGB (read as
luminance): `section.image(name)` changed in place, an oriented or unoriented
`raster()`, or one of your own placed in the section's millimetres; it is read
onto the working grid, so its orientation needs no undoing. The image is saved as `sections/<stem>/images/<name>.png` with `note` as
its source, one write; then `job.look(mode="section", sections=[id],
images=[name])` draws it and every fit reads it by name (`fixed=name` in `register`, `section_image=name` in
the other engines). The engines also take the pixels themselves without a
write: `section_image` and `atlas_image` of `spomialign`, `spomialign_matches`,
`stalign`, `stalign_plane`, `stalign_3d`, `emlddmm` and `emlddmm_plane`, and
`matched_fraction`'s `fixed` and `moving`, are names or what `register`'s
`fixed` and `moving` take (a fixed image grid array or an `Image`, an
atlas-grid volume or an `Image`, a dict by section id or a callable; the 3-D
fits take one atlas volume for the call, and SPOmiAlign one grey channel
at 0 to 255). A reply's `inputs` names an image of your own by its type. A
haematoxylin channel, for example:

```python
from skimage.color import rgb2hed

rgb = np.asarray(job.section(sid).raster(raw=True, oriented=False))  # file orientation, working size
hema = rgb2hed(rgb)[..., 0]
hema = (hema - hema.min()) / (hema.max() - hema.min())
c.writes.add_image(sid, "hema", hema, note="haematoxylin, skimage rgb2hed")
```

### Marks of your own on the pictures

`c.writes.add_layer(id, Layer.points(...) | Layer.lines(...) | Layer.labels(...) |
Layer.scalar(...) | Layer.picture(...))` (`from langslice import Layer`;
[layers](#layers)) leaves the script's detections (cells,
edges, matched points) on a section; its file goes under `layers/`,
`status` lists it and `job.look(mode="overlay", sections=[id],
layers=[name])` draws it, as outlines and marks, never fills.

### Already in reach

A proposal's numbers without writing it: `section.deformation_from(xy).summary`
(displacement, fold fraction, flags), the same numbers a native fit's reply
carries. Both `section.transform_from(M, from_grid=raster)` and
`section.deformation_from(xy, from_grid=raster | "oriented")` accept results
computed on an image of the section's (or any oriented grid for `deformation_from`)
and map them onto the fixed image grid automatically. The current composed map:
`job.section(id).native_xy()`, `job.section_maps(id)`. Raw and
preprocessed rasters at any physical scale or pixel size:
`job.section(id).raster(image=None, um_per_px=, long_edge=, level=, raw=False,
oriented=True)`, returning an `Image`: its RGB pixels and the affine placing
them in the section's millimetres (the fixed image grid's pixel `i` at `i * spacing_mm`),
which `transform_points` carries to every other coordinate space. Brightfield and
darkfield tissue segmentation, every setting open: `job.section(id).tissue_mask(image="preprocessed",
grid="fixed" | "working" | raster, soft=False, threshold=0.5, **settings)` (The
tissue cut above). Fixed image grid
dimensions and scale: `section.fixed_size`, `section.spacing_um`,
`section.spacing_mm`. A registration made
elsewhere: `c.exchange.read_registration(path)`. The atlas: `job.atlas`.

`read_registration` reads any file the script names: a benchmark that keeps a
ground-truth registration inside or beside the job folder would be readable
through it, so answer keys are kept out of the job folder.

## Reading results

`picture.atlas_um()` returns a saved picture's pixel-to-atlas
coordinates as a `(rows, cols, 3)` float32 array in atlas micrometres,
including its deformation (a reply's picture, one `job.pictures.show` saved,
or `job.pictures.saved(number)`).

`job.section_maps(section, full_resolution=False)` returns one section's
maps in memory, writing nothing: the arrays `export_maps` writes, as a
`langslice.core.maps.section_maps.SectionMaps`. `coords` is `(rows, cols, 3)` float32
atlas micrometres (NaN outside the atlas volume), `labels` `(rows, cols)`
uint32 atlas ids, `residual` `(rows, cols, 2)` float32 `(d_row, d_col)` in
grid pixels over the whole grid (None without a deformation),
`pixel_to_atlas_um` the grid's 3x3 matrix on `[row, col, 1]`, so that
`coords = pixel_to_atlas_um @ [row + d_row, col + d_col, 1]`, plus
`grid_size` (`(width, height)`), `um_per_px` and `full_resolution`. The grid
is the section's working copy, or with `full_resolution=True` the image
file's own pixels. A section without a placement raises `ValueError` saying
why.

`job.export(format, **options)` writes the job in one format of
`langslice.job.exports.formats.EXPORTERS`, from the stack as it stands, and
returns a `langslice.job.exports.exporter.Written`: `path` (the file or
folder to open), `message`, `files` (`(path, kind)`), `sections` (written),
`skipped` (`{"id", "reason"}` per section left out), `written`, `seconds`
and `facts`, the format's own. `progress=`, a function of `(done, total)`,
is called as the QuPath, Fiji, napari and maps exports write their sections, from
`(0, total)` to `(total, total)`. The formats:

- `"abba"`: an ABBA 0.25 project, `exports/<image folder>.abba` (File ‣ Load
  State in ABBA, on its Allen CCFv3 atlas), each section with its affine
  registration and its applied deformation as a BigWarp landmark
  registration; `landmarks=1089`, 16 to 1089, the most landmark pairs per
  warp: 1089 for about 2.5 um from the deformation, 100 for about 45 um.
  `facts`: `warped`, `landmarks` and `warp_error_um`. The warps are converted
  in LangSlice's worker processes, which never run the calling script
  again. `warps=False` writes the affines only.
- `"quicknii"`, `"visualign"`, `"pynutil"`: both QUINT files and the PNG
  copies they name, in `exports/`; `path` is the file that program opens
  (`"pynutil"`: `visualign.json`).
- `"qupath"`: each section's atlas regions as ABBA writes them for QuPath's
  ABBA extension (`sections=[...]`), in the QuPath project the section came
  from or in `exports/qupath/project.qpproj`; `facts["atlas"]` is the atlas
  name the extension asks for.
- `"fiji"`: an ImageJ ROI set per section, `exports/fiji/<name>.zip`, on the
  image file's full-resolution pixels (`sections=[...]`);
  `facts["images"]` maps each set to its image file.
- `"napari"`: an OME-Zarr image per section with its atlas label image,
  `exports/napari/<name>.ome.zarr` (`sections=[...]`), several sections at a
  time as memory allows; `facts["downsample"]` names each section written below
  full resolution.
- `"dmc_brainmap"`: a DMC-BrainMap animal folder,
  `exports/dmc_brainmap/<animal>/`, linear placements only (`channel="dapi"`,
  `section_image="preprocessed"`); `facts["warps_left_out"]` names each
  section whose applied deformation was left out.
- `"viewer"`: the job as one ZIP for the run viewer page,
  `exports/viewer/<job name>.zip`, with the page beside it as
  `exports/viewer/index.html` (`sections=[...]`, `compare=[other job folders]`,
  `finest_um=None`, `quality=88`); `facts`: `tiles`, `layers` and `unplaced`
  ([the viewer zip](../reference/file_formats.md#viewer-the-run-viewer-zip)).
- `"maps"`: each section's maps in `sections/<name>/` (`sections=[...]`,
  `full_resolution=False`), what `export_maps` writes before the stack's
  files.
- `"registration"`: `registration.json` and the layers' copy. `"quicknii"`
  and `"registration"` are what `submit` writes after its step.

An unknown format or option is refused with `BAD_ARGUMENT`.
The handle exposes `folder`, `imported` and `verbs`; the job's state is
read through `job.sections`, `job.status()` and the job folder's files, and
changed through the tools and `job.context.writes`.

[File formats](../reference/file_formats.md) defines the coordinate conventions, map
arrays and exports. Change a registration through the tools; editing
exported files does not change the job.

## What a raster shows

`raster()` defaults to the section as its orientation sets it (`oriented=True`:
quarter turn, then flip) and accepts `oriented=False` for the image file's own
orientation. Size is set by at most one of `um_per_px`, `long_edge`, or `level`.
What the pixels are depends on `image`, `images`, and `raw`:

| Call | Pixels |
|---|---|
| no `image` / `images` | The section's `preprocessed` image (gray RGB), what the native fits read by default: its file, resized (the opening one is the automatic path run once on the working copy: CLAHE and coverage-weighted blend with `preprocess="auto"`, the file in gray with `preprocess="none"`) |
| `image=name` or `images=[name]` | That section image alone, gray RGB (three equal planes): a raw channel as the file holds it, a made image from its file |
| `images=[names]` | Those raw channels together, each in its own colour with automatic contrast; a made image among several is `BAD_ARGUMENT` |
| `raw=True` | The file as an image viewer shows it, 8-bit RGB: no preprocessing, no contrast changes. For a PNG or JPEG this is the delivered image (in file orientation when `oriented=False`) |
| `raw=True, image=name` | That one raw channel as gray RGB, as read from the file. More than one image, or a made one, is `BAD_ARGUMENT` |

A name the section has no image of is `NOT_FOUND`.

Pixels come from LangSlice's working copy (a file over 3072 pixels on the long
edge is already reduced to it) and never above the source size, so
`raw=True` with `level` at or above the file's long edge returns the
delivered pixels exactly for a file of that size or smaller; a larger file
or a smaller `level` is resampled with Lanczos.

## Reading a registration

`c.exchange.read_registration(path, sections=(), at=None, registered_on="file")` reads a file from QuickNII,
VisuAlign, DeepSlice or `registration.json` for the job's sections (default all)
and returns `{"placements", "refused": {id: reason}, "missing": [id],
"unmatched": [names in the file]}`. It writes nothing. A placement:

| Key | Meaning |
|---|---|
| `id`, `position_mm`, `pitch_deg`, `yaw_deg` | The section's plane in the job's terms (atlas millimetres along the slicing axis; the job's own cutting-angle convention). On an augmented-atlas job the file is read on the Allen grid and the position includes the 0.350 mm offset |
| `rotation_deg`, `flip` | The section's **current** quarter turn and flip: each section is read in the orientation the agent set, never one chosen by the reader |
| `params` | The six normalized numbers `[a, b, tx, c, d, ty]` of the section's in-plane transform **for that oriented render**, at that plane: what `section.transform_from(params=...)` takes. A section the job has no pixel size for is read at the job's uncalibrated mapping (its width onto the atlas plane's width at that plane, `pixel_size_source` `uncalibrated`) |
| `in_plane` | The six numbers as rotation, scales and shear on the render |
| `pixel_size_um`, `pixel_size_source` | The calibration the numbers are relative to (`uncalibrated` means the job had none: the width mapping above) |
| `out_of_plane_um` | How far the file's map lies off the plane it was read on (about 0 on the file's own plane) |

`registered_on="oriented"` says the file's entries were made on the section as its
orientation turns and flips it (the image `raster()` gives a method), not on the
image file as stored: the entry's width, height and fractions then refer to the oriented
image, and the numbers come out for the same orientation the section holds. A script that
hands an engine `raster()` and reads its answer back uses it; with the default
`"file"` an engine's answer about a flipped or turned section would come back with the
flip in its numbers.

`at={id: {"position_mm": mm, "angles": (pitch, yaw)}}` reads a section's map on a
plane of your choosing (a section's final position and angles, e.g. a stack's
propagated angle), not the file's own: `params` are then the file's map projected
onto that plane (least squares) and `out_of_plane_um` says how much was
discarded. `params` are only right for the plane they were read at, so a tool
that writes a registration's placement and transform together does it as:

```python
read = c.exchange.read_registration(path, at=planes)        # planes = the final placement per section
with c.writes.writing():                                    # one write number
    placed = [c.section(r["id"]).placed_at(r["position_mm"]) for r in read["placements"]]
    c.writes.write(placed, angles=(p, y))
    turned = [c.section(r["id"]).transform_from(params=r["params"]) for r in read["placements"]]
    c.writes.write(turned)
```

Positions and angles go first: `transform_from` builds its record on the placement
the section holds when it is called, and takes its digest then. `write` takes one
stack-wide angle pair (`angles`). A transform write clears the deformation, and
the whole block is one step.

## Layers

Anything the agent or the user should see that is not a section property is a
layer a script leaves: `c.writes.add_layer(id, Layer...)`. A layer has a name (default: `script`)
and a kind with a fixed file and frame; a layer of the same name on a section
replaces the earlier one.

| Constructor | Content | Frames | File |
|---|---|---|---|
| `Layer.points(points, labels=, values=, frame=, name=)` | `N` x 2 (or 3) coordinates | `section_px`, `atlas_um` | `.csv` |
| `Layer.lines(lines, closed=, labels=, frame=, name=)` | polylines or polygons | `section_px`, `atlas_um` | `.json` |
| `Layer.labels(raster, frame=, name=)` | integer label raster | `section_px`, `oriented` | 16-bit `.png`, `.npz` past 65535 |
| `Layer.scalar(raster, frame=, level=, name=)` | float raster | `section_px`, `oriented` | `.npz` |
| `Layer.picture(image, name=)` | a finished picture | none | `.png` |

### Frames

`section_px` is `[x, y]` pixels of the section's image file as stored: full
size, not turned, not flipped (pixel centres at integers; `(0, 0)` is the
centre of the first pixel). The array `c.section(id).raster()`
returns is **not** in that frame when `oriented=True`: it is reduced, turned
by the section's quarter turn and flipped as its orientation sets it. A point
found in that array maps to `section_px` via the 3x3 matrix `raster.to_file`
(`raster.from_file` goes the other way, and `raster.to_fit` / `raster.from_fit`
map between the raster and the fixed image grid) before it is a `Layer.points` or
`Layer.lines` coordinate. A label or
scalar raster covers the whole file whatever its size, so it needs no scaling
but must be in the file's orientation; `frame` is required to say which it is:
`frame="section_px"` for a raster already in the file's orientation, or
`frame="oriented"` for one computed on the array of `raster()`, which
`add_layer` turns into the file's orientation. `atlas_um` coordinates are `[x, y, z]`
BrainGlobe micrometres in the atlas's axis order. The file formats are in
[file formats](../reference/file_formats.md#layers).

The **fixed image grid** is `c.section(id).image()`'s grid: the section turned and flipped
as its orientation sets it, at the size LangSlice's fits run at (a long edge of
1536 pixels, never larger than the file), pixel centres at integers. **Native
atlas pixels** are `[x, y]` pixels of the atlas plane at the section's
position and cutting angles (`job.atlas.reslice(section.slice_plane, ...)`; `section.plane`, an `AtlasPlanes` of one, says where it lies
in atlas micrometres). A section's placement
(`langslice.core.geometry.placement.Placement`: its `SlicePlane` and
`section_to_plane`, the affine from the section's millimetres to native atlas
pixels; fixed image grid pixel `i` is at `i * spacing_um / 1000` mm) is the one
record of where it sits; `section.fixed_to_moving` is it on the fixed image grid's pixels,
the direction `transform_from` and `deformation_from` take. The fixed image grid is
a resize of the 512-pixel working frame the stored transform is normalized
against, pixel centre onto pixel centre (ITK's convention: pixel centres at
integer indices), so `section.fixed_to_moving` with `plane.pixel_to_um()` gives
exactly the atlas micrometres `to_atlas_um`, the maps and
`registration.json` give.

`look` takes `layers=[names]` (or `["all"]`) for modes `section` and `overlay`
on every job . Points and lines are drawn with a dark halo, label
and scalar rasters as outlines (a scalar at its `level`), never as translucent
fills. `section_px` layers follow the section through the picture (and its
applied deformation in an overlay); `atlas_um` layers are placed on the
overlay's atlas plane, or in a section picture through the section's linear
placement. A picture layer is not drawn on other pictures. The reply's `layers`
says, per picture and layer, whether it was drawn (and why not). A zoom of such a
picture draws the same layers again. `status` lists each section's layers
(`name`, `kind`, `frame`, `tool`: `script`).

A layer is part of the checkpoint; putting an earlier registration back does
not change it. Its files stay under `layers/`. `export_maps` copies
the layers the sections show to `exports/layers/` with a manifest.
