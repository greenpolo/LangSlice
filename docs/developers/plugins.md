# Tool plugins

LangSlice's own engines (DeepSlice, STalign, SPOmiAlign, emlddmm)
are tools of every job, not plugins a job names
([in-tree engines](#in-tree-engines)); they are written against the API on
this page. The page is for a tool of your own.

A tool plugin adds tools to a job's toolbox when the job is made. An added tool
is a tool like the native ones: it has its own name, description and
arguments, is listed with them, is called the same way (the built-in agent,
the agent CLI, the Python library), and can read and write the job through the
same operations. LangSlice supplies the seam; the code of the tool lives in the
plugin.

A plugin has two parts. The **adapter** is a small Python module that runs in
LangSlice's process and imports `langslice.plugin_api` (the in-tree engines also use `langslice.engines._shared.declared`). The **engine** is
the method itself, imported into LangSlice's process when a tool runs: a
package from LangSlice's dependencies, or code vendored beside its
adapter or in `langslice._vendor`, as the five in-tree engines are (below). An
engine whose dependencies cannot install beside LangSlice's can instead run in
its own environment as a subprocess that exchanges files or JSON with the
adapter and never imports LangSlice.

## A plugin module

A plugin names a function, `module:factory`, that returns a list of `ToolSpec`.
A small one, a write tool that shifts sections:

```python
from langslice.plugin_api import ToolContext, ToolResult, ToolSpec


def nudge_sections(sections: list[str], dx: float = 0.01) -> dict:
    """Shift sections sideways in the plane by dx of their width.

    Args:
        sections: Filenames of the sections to shift.
        dx: The shift as a fraction of the section's width.
    """
    ...


def _nudge(ctx: ToolContext, sections: list[str], dx: float = 0.01) -> ToolResult:
    proposals = [ctx.section(name).transform_from(params=[1, 0, dx, 0, 1, 0]) for name in sections]
    done = ctx.writes.write(proposals)
    return ToolResult(done.reply(), [ctx.section(done.written[0]).overlay()] if done.written else [])


def tools() -> list[ToolSpec]:
    return [ToolSpec("nudge_sections", nudge_sections, _nudge, kind="write",
                     group="Linear", task="transform", writes=("affine",))]
```

`langslice.plugin_api` is the one import path; `PLUGIN_API_VERSION` (2) changes
when the names in it change incompatibly. The context gives the job's things (`ctx.atlas`,
`ctx.sections`, `ctx.section(name)`, whose results are `Proposal`s) and its parts:
`ctx.exchange`, `ctx.writes` and `ctx.pictures`. Besides the context and the
records, it holds `flag_words` (below), the GPU queue, `gpu_turn` and
`retried_on_oom` (below), and `map_sections` (below). A module may set its own
`PLUGIN_API_VERSION`, and a `ToolSpec` has `api_version`; a plugin written for
another version is refused.

### `ToolSpec`

| Field | Meaning |
|---|---|
| `name` | The tool's name: an identifier; not a native tool's nor another plugin tool's |
| `stub` | A function whose signature is the tool's arguments and whose docstring is its description, laid out as the native tools' descriptions read: a summary line, paragraphs, then `Args:` and `Returns:`. The arguments may be keyword-only (after `*`). Whatever its return annotation, the tool is declared to return its reply (`dict[str, Any]`), as every native tool is |
| `description` | The tool's description in place of the stub's docstring, laid out the same way: a string, or a function of `ToolsOn` (importable from `langslice.plugin_api`) that returns the string. A sentence that names another tool is built only where `on.has("zoom")` is true, for example `on.say("zoom", ", or zoom")`, so no description names a tool the job switched off. Empty: the stub's docstring |
| `handler` | `handler(ctx, **arguments)`, returns a `ToolResult` |
| `kind` | `read` or `write` |
| `group` | `Common`, `Positioning`, `Linear` or `Nonlinear`: where a host lists it |
| `task` | `position`, `transform`, `nonlinear` or `None`: the tool exists only while that task is on; `angles`: while the agent may write the cutting angles, as `position_sections` does (the position task on, or the transform task leaving the angles to the agent) |
| `writes` | The section properties it may write (`position`, `angles`, `orientation`, `affine`, `deformation`, `damage`). A write outside this set is refused; a tool that writes only properties frozen on every section is not offered |
| `long` | Computes outside the job's write lock and applies under it (see [long tools](#long-tools-and-stale_input)). A write tool not declared `long` runs whole under the write lock, so the agent's other calls in the process wait for it; a read tool runs beside the other reads |
| `limits` | The most one call takes: `{"sections": 4}` refuses a longer `sections` argument (`BAD_ARGUMENT`); `{"pictures": 2}` sends at most two pictures |
| `needs` | What the tool needs while it is on: groups of tool names, one of each on (`(("fireants_syn",),)`), as for native tools |
| `version` | The plugin's own version, kept in the provenance |
| `meta` | JSON values kept with the tool in the provenance |
| `atlases` | Shell-style patterns for the job's atlas name (`("allen_mouse_*um", "ccfv3augmented_mouse_25um")`); the tool is offered on a job whose atlas matches one. Empty: every atlas |
| `planes` | The section planes it is offered on (`("coronal",)`); empty: every plane |

A tool whose stub has a `view` argument also takes `resolution` in a job whose
`image_resolution` is `auto`: LangSlice adds the argument and its text to the
declaration and holds the size for the call, so the pictures `ctx.pictures`
draws take it. The handler is not handed it unless it names `resolution` itself.

A tool whose `atlases` or `planes` do not fit the job is absent, as a disabled
tool is: it is not declared or listed, and every sentence
that names it in the other tools' descriptions (built from the job's
`ToolsOn`, as a plugin's `description` is) is left out. The provenance records
the two fields.

A plugin's `description` is also called by the tools the job's tasks leave out:
`on.has("elastix_affine")` is true only where the Linear task is on and
`elastix_affine` is not disabled or frozen away. The native tools' texts are
built the same way.

The checks run when the factory is called: a name that clashes (with a native
tool, another plugin tool, or `script`, the name a script's writes are
recorded under), an unknown
`task`, `planes` that are no plane, `atlases` that are not name patterns, `writes` outside the six properties, `writes` on a read tool, a bad
limit, a stub with no docstring, another API version. Each is refused with one
line.

### `ToolResult` and errors

A handler returns `ToolResult(reply, pictures)`. `reply` is a dict of JSON
values; the tool's reply is `{"status": "ok", **reply}` (a handler may set
`status`). `pictures` are `Picture` objects, as the context draws them
(`ctx.section(id).overlay()`, `proposal.picture()`, `ctx.pictures`), or PIL images
or arrays of the handler's own, with their captions burned in
(`ctx.pictures.caption(picture, text)`); they are sent with the reply and saved in the job
folder, numbered, like every picture a tool shows, so `zoom` and `read_file`
reach them. A `Picture` keeps what it shows with its image (the section, its frame
and layers), through a caption too,
and `ctx.pictures.caption(image, text, sections=[id])` names the sections a picture of
the handler's own shows: the saved picture then records the registration each
section holds, so `section.history` names it among the pictures the
call's write saved; a picture of a proposal not written records none. Raising `Refused(code, message, **details)` refuses the call with
`{"status": "error", "error": code, "message": message, **details}` (the
message says what was attempted, what was found and what to do, as every
refusal LangSlice raises does); any other
exception is a reply `INTERNAL` naming it, and the job carries on.
`Refused` is LangSlice's one refusal, the same a native tool and the
context raise; `code` is a member of
`langslice.plugin_api.RefusalCode`, which lists every code LangSlice answers
with and what it means, or a code of the plugin's own.

## `ToolContext`

One per call; a handler must not keep it. It gives the job's things: `ctx.atlas` (the
atlas: its planes, regions and volumes) and `ctx.sections` / `ctx.section(name)`
(a `Section`: its facts as they stood when it was asked for, and methods that
read its images, its fit grid, its atlas plane and its points as they stand
when called). A section also makes the results for it: a `Proposal` is a
method's result as the position, transform or deformation LangSlice stores,
not written, with the digest of the section it was computed from. The rest is
in three parts, each a plain object of its own: `ctx.exchange` (an outside
engine's files, and registration files made elsewhere), `ctx.writes`
(`ctx.writes.write(proposals)`, and marks, images and layers) and
`ctx.pictures`. A script gets the same context as
`job.context` ([your own method](library.md#your-own-method)): its writes are
recorded as `script` instead of `plugin:<tool>`, each outermost write is one
undo step, its reads sync the job first, and `work_dir` and `start_work` are
refused (`TOOL_OFF`).

**The job.** `ctx.spec` (the job's spec as a read-only mapping), `ctx.job_dir`,
`ctx.work_dir()` (`<job>/plugins/<tool>/`, made on use), `ctx.task_on(task)`.

**Reading.** All in LangSlice's documented units and frames.

| Call | Gives |
|---|---|
| `ctx.sections`, `ctx.section(id)` | `Section`: `id`, `index`, `file_size`, `pixel_size_um`, `pixel_size_source`, `position_mm`, `angles`, `flip`, `rotation_deg`, `affine` (`kind`, the six normalized numbers `params`, `knobs`, `mirrored`, `note`, `fit`), `deformation`, `damaged_regions`, `damage_note`, `layers`, `frozen` |
| `ctx.section(id).channels` | The names of the section's raw channels in file order (`red`, `green`, `blue` or `gray` for a colour file; the host's names or `ch1`, `ch2`... for a multi-page file) |
| `ctx.section(id).image_names` | Every section image of the section ([section images](../reference/tools.md#make_image)): its raw channels, then `preprocessed` and the images made since; what `images=[name]`, `fit_frame(image=)` and every fit's `section_image` take |
| `ctx.section(id).fit_size`, `ctx.section(id).fit_um_per_px` | `(width, height)` and micrometres per pixel of the section's oriented fit grid |
| `ctx.section(id).tissue_mask(image="preprocessed", grid="fit", soft=False, threshold=0.5)` | Brightfield/darkfield tissue mask on `"fit"`, `"working"`, or a `SectionRaster` (`bool` or `float32` weights when `soft=True`) |
| `ctx.section(id).raster(image=None, *, level=, long_edge=, um_per_px=, images=, raw=False, oriented=True)` | `SectionRaster`: `array` (RGB `uint8`, oriented when `oriented=True` or in file orientation when `oriented=False`, sized by `um_per_px`, `long_edge`, or `level`), `file_size`, `fit_size`, `oriented`, `um_per_px`, 3x3 pixel-centre matrices `to_file`, `from_file`, `to_fit`, `from_fit`, and `mask_to_section_px(raster)`: see [what a raster shows](#what-a-raster-shows) |
| `ctx.atlas` | `Atlas`: `name`, `resolution_um`, `orientation`, `species`, `slicing` (the plane the sections are cut along), `shape`, `images`; `regions(entries)`, `find(text, section=None, limit=40)` and `partition(name)` return a `RegionSet` (see the library page) |
| `ctx.section(id).frame(atlas=, image=, stain=, channels=)` | `FitFrame`: the section on its fit grid (`image`: its `preprocessed` image; `fit_um_per_px`: its scale in µm/px; `section_image` and `section_image_ref` (`{name, kind, file, digest}`, what a fit reply's `inputs.section_image` names) for `image=`, any name `ctx.section(id).image_names` lists; `stain=True` is `image="preprocessed"`; `channels` and `channel_refs` for `channels=[name, ...]`, further section images on the same grid (gray, by name) for an engine that fits several at once), `"nissl"` in `atlas=` the atlas's Nissl plane (under both names), the atlas plane at its position and angles on the native atlas grid (`atlas["template"]`, `["annotation"]`, and any other of the atlas's images asked for with `atlas=`, by its BrainGlobe name), `atlas_to_section` (3x3: native atlas pixels to fit-grid pixels with no in-plane transform), `placed_atlas_to_section` (the same map under the section's stored transform, its current linear placement; None without a transform), `linear_atlas_to_section` (3x3 active linear map), `linear_section_to_atlas` (2x3 inverse), `identity_section_to_atlas` (2x3 unplaced inverse), `excluded` (the native plane's pixels of the section's marked damage regions, sides included, which every native fit leaves out; None when none are marked), `damage_zone` (`excluded` widened by the margin the native fits also leave out of their comparison, 0.1 mm scaled to the atlas's brain size), `stain` with `stain=True` (the section's `preprocessed` image on the grid of `image`, the picture the native fits read by default), `applied_map` (the native atlas pixel of every fit-grid pixel through the section's current registration, its deformation included, `(H, W, 2)` as `deformation_from` takes it: where an engine that builds on a landmark warp or an earlier fit starts; None without a deformation), `plane` (the plane as an `AtlasPlanes` of one: `plane.pixel_to_um()` is the 3x3 taking a native pixel centre `[x, y, 1]` to its atlas micrometres, `plane.px_um` and `plane.grid_shape` its grid, `plane.sample(what, xy=frame.native_xy(warp="applied"|"linear", stride=1))` the atlas on the fit grid), `id`, `position_mm` and `angles` (the placement the plane was cut at), `damage_margin_mm` (the margin that widens `excluded` into `damage_zone`), `atlas_resolved` (each atlas image name asked for and the image it was read as), `atlas_image_note` (the same in words; None otherwise) and `digest` (the digest of the section as the frame read it, which a proposal made with `digest=frame.digest` carries) |
| `ctx.section(id).mask(name)` | A section's mask by name as a `MaskView` (`weights` float `(H, W)`, `kind`, `params`, `left_out`; `NOT_FOUND`, `STALE_INPUT`) |
| `ctx.exchange.read_registration(path, sections=(), at=None, registered_on="file")` | A registration file made elsewhere (QuickNII, VisuAlign, DeepSlice, `registration.json`) as `placements`, nothing written; see [reading a registration](#reading-a-registration) |
| `ctx.section(id).layer_refs()` | The layers the section shows |
| `ctx.atlas.planes(position_mm, pitch_deg=0, yaw_deg=0, sections=None)` | `AtlasPlanes`: atlas planes at any positions and angles (numbers for one, arrays for many), or the planes `sections` are placed on. `planes.sample(what, xy=None, order=1, device="cpu")` reads ids, an image, regions or a volume of your own on the native grid or at native pixels, on the CPU or a GPU; `planes.masks(regions)`, `planes.mask(regions)`, `planes.areas_mm2(regions, device="cpu")`, `planes.placements()`, `planes.pixel_to_um()`, `planes.left_hemisphere()` |
| `ctx.atlas.regions(entries)` | `RegionSet`: entries (acronym or id, descendants included, `"<acronym>:left"` for one hemisphere of the animal) resolved against the atlas: `ids` (sorted 1-D `int64` union), `entries[i].ids`, `mask(labels, sides, left_hemisphere=)`, `masks`, `merged()`, `sides_on(planes)`, and the hierarchy walks (`children()`, `ancestors()`, `cover()`, `partition_of(labels)`, ...) |
| `ctx.atlas.volume(kind)` | A whole atlas volume (`annotation` or one of the atlas's images), read only |
| `ctx.section(id).to_atlas_um(xy, grid="file")`, `ctx.section(id).from_atlas_um(xyz_um, grid="file")`, `ctx.section(id).plane_distance_um(xyz_um)`, `ctx.section(id).region_at(xy, grid="file")` | Section points (`[x, y]` pixels of the file, or `grid="fit"` of the fit grid) to atlas micrometres through the current registration, its deformation included, and back (projected onto the section's plane, through the deformation's inverse); how far atlas points lie off the plane; the region (`id`, `acronym`, `name`) under each point |

**Proposing.** `ctx.section(id).transform_from(matrix)` takes the 2x3 map from
the fit grid's pixels to native atlas pixels that registration engines return
and gives a `Proposal`: the transform as an Elastix fit would store it
(`proposal.transform`, as `section.affine` gives a section's: its `params`, and its `knobs`, what
`interactive_transform` takes about the section's pivot), refining the
section's current placement. `ctx.section(id).transform_from(params=params)`
does the same for six normalized numbers `[a, b, tx, c, d, ty]`. Both take
`images=`, the section images the method read, stored with the transform
(`fit_images`) so an export can tell which cell maps a placement was fitted
on. `ctx.section(id).placed_at(position_mm)` proposes a position. Every maker
takes the digest of the section as it stands, or `digest=frame.digest` for an
answer computed from an earlier `frame()`
([long tools](#long-tools-and-stale_input)). `proposal.matrix` is the section's
linear placement under the proposal (the 2x3 map above), `proposal.map` the
native atlas pixel under each fit-grid pixel, and
`proposal.at(position_mm=, angles=)` the proposal at a candidate plane, for
its picture and its maps only: a write ignores the candidate plane.

`ctx.atlas.placement_of(normal_um, point_um)` takes a plane in atlas
micrometres (a normal and a point on it, the atlas's axis order, as
a frame's `plane.pixel_to_um()` gives a plane's points: its normal is the cross product of the first two columns) and gives the
placement that says it in the stack's conventions: `position_mm` (where the
plane crosses the volume's in-plane centre), `pitch_deg` and `yaw_deg`.
Nothing is written; a plane tilted past what a cutting angle can say is
`BAD_ARGUMENT`.

`ctx.exchange.write_frame(id, folder, format="tif")` writes an outside engine's
inputs (the section, its preprocessed channel and the atlas plane placed on
the fit grid, the atlas plane on its native grid, `frame.json`; spacing 1,
origin 0); `ctx.exchange.map_from_itk(id, source, fixed="section", atlas="placed")`
reads its answer (an ITK/ANTs displacement field or transform file, a
SimpleITK object, an array of pixel displacements) as the full map
`deformation_from` takes, and `ctx.exchange.transform_from_itk(...)` an affine as a
proposal ([an outside engine's files](library.md#an-outside-engines-files)).
`langslice.engines.fireants(ctx.section(id), restrict_to=, exclude=,
section_image=, atlas_image=, mask=, smoothness_um=, metric=, edges=, detail=,
start=, marked=)` and `langslice.engines.elastix(ctx.section(id), at=,
restrict_to=, exclude=, section_image=, atlas_image=, mask=, edges=, marked=)`
run the native engines with settings and a section mask of the caller's own,
by the tools' names and with their defaults, and return proposals, not written
([the native engines](library.md#the-native-engines-with-settings-of-your-own)).

`ctx.section(id).deformation_from(native_xy, note="", meta=None, weights=None, provenance=None, start="linear", settings=None, engine_settings=None, engine_version="", digest=None)` (`weights`: the float `(H, W)` sorting the engine estimated, kept with the record for `make_mask(source="fit")`; `provenance`: the fit's `inputs` and `estimated` blocks; `settings`: the call's settings by the tool's names, the step's `settings` that `status` and the registration list show; `engine_settings` and `engine_version`: what the engine ran at, in its own units, kept as the record's `engine.native_parameters` and `engine.version`, as a FireANTs record keeps its own) takes a
deformable method's result: `native_xy` is a float array `(H, W, 2)`, `H` by
`W` the fit grid's `image`, giving for each fit-grid pixel centre `(x, y)` the
native atlas pixel `(x, y)` it corresponds to. It is the whole map, linear
placement and deformation composed, in the frames `transform_from`
takes; an engine started from the section's current placement
(`placed_atlas_to_section`) composes that placement into its answer. It gives a
`Proposal`: `summary` (the largest and median displacement over
the placed atlas footprint in millimetres, the fold fraction and the
plausibility flags, as for a native fit) and `inverse_consistency_mm`.
The map is stored as every
deformation is: the residual over the section's current linear placement
(`field_mm = (placed_atlas_to_section @ native - pixel) * mm_per_px`, which
gives the map back exactly, to float32 rounding), with an inverse LangSlice
computes by fixed-point iteration (`inverse_consistency_mm` is how far the
two disagree). With `start="linear"` (the default: the map was made from the
section's linear placement) it replaces whatever deformation the section
holds. With `start="current"` (the map was made on top of the deformation the
section holds, read through `FitFrame.applied_map`) the held record is its
record's parent and the section's steps stay before its own, as a native fit
chains, so the section's files keep what the warp was built on; it is written
only while the section still holds that deformation (`STALE_INPUT`
otherwise), and a section holding none is `BAD_ARGUMENT`. Either way the map is
the whole registration. `note` and `meta` (JSON values) are kept in the
record's provenance.

**Writing.** Each write goes through the operation a native tool uses.

| Call | Writes | Needs in `writes` |
|---|---|---|
| `ctx.writes.write(proposals, angles=None)` | the proposals as one undo step: the positions first (clamped into the atlas range and reported; the stack is renumbered by position), then the transforms, then the deformations (each replaces the section's deformation, or, made with `start="current"`, builds on it; ok rows carry the proposal's `summary`); `angles=(pitch_deg, yaw_deg)` sets the stack's cutting angles, alone or with every section's position | `position`, `affine`, `deformation`, `angles`: those of the parts written |
| `ctx.writes.mark_damage(rows)` | rows `{"id", "regions", "note"?}`, as `mark_damage` | any write tool |
| `ctx.writes.add_layer(id, layer)` | a [layer](#layers) | any write tool |
| `ctx.writes.add_image(id, name, array, note="")` | a made [section image](../reference/tools.md#make_image): `array` `(H, W)` on the working grid in the file's orientation (computed from `raster(name, oriented=False)` or `raster(raw=True, oriented=False)`), `uint8` or floats from 0 to 1, saved as `sections/<stem>/images/<name>.png` with `note` as its source; returns its entry (`source`, `file`, `digest`); a raw channel's name, another shape or values is `BAD_ARGUMENT` | any write tool |

A write returns a `WriteResult`: `ok` is false when the call was refused whole
(`error`, `message`); otherwise `rows` has one row per proposal (or section) asked, in order
(`status` `ok` or `error` with the code: `FROZEN`, `STALE_INPUT`,
`NOT_FOUND`, ...) and `written` the ids written. `result.reply()` is
those as reply fields; `result.refusal(id)` is the `Refused` that says why
one section was not written. A read tool that writes, or a write outside `writes`, is
refused (`INTERNAL`). The door adds `registration`
`{section: number}` to the tool's reply for each section whose registration the
call changed (the `number` of its entry in `section.history`; see
[the library](library.md)), and a background notice ends
with it.

A deformation is written as a native fit's is: the record is saved in the
section's folder (`sections/<name>/deformable/<key>/`, its engine
`plugin:<tool>`), the section's `deformation` names it with a step
`{"method": "plugin:<tool>", "start": "linear" | "current", "note"?,
"settings"?}` (after the held deformation's steps for `current`), and `look`,
`export_maps`, `registration.json`, the VisuAlign markers and the ABBA
connector read it like any other. A section whose transform cannot be used is
that section's row `PRECONDITION`, as a native fit refuses it; a
map of another shape, not float or not finite is `BAD_ARGUMENT`. Maps are
converted before the job's write lock is taken.

Everything a write tool's call writes is one undo step: `undo` reverts it
whole, the checkpoint and `registration.json` follow, a property the job froze
is refused for that section, and a write that changes a section's placement
clears its deformation as it does for a native tool. `with ctx.writes.writing():`
holds the job's write lock around several writes.

**Showing.** `ctx.section(id).overlay(proposal=None, resolution=None)` is the overlay `look`
draws, as it stands or with a proposal not written yet (its position or
candidate plane, its transform, or its deformation on the current placement);
`proposal.picture()` is the same picture.
`ctx.pictures.positioning_picture(ids, proposals=(), angles=None, resolution=None, part=None)` is
the positioning picture `position_sections` shows (`look` mode `positioning`:
the sections in position order under their atlas planes, captioned) as a list of
PIL images, one per part of a long stack (`part=` picks one, 0-based; the
caption says which part). With `proposals` (each section at the position its
proposal gives) or `angles=(pitch, yaw)` (the whole stack at those cutting
angles) it is drawn as proposed, ordered by the proposed positions, and carries one more caption band, `proposal: ...
NOT written`; the job is not touched. `ctx.pictures.caption(image, text)`. `ctx.pictures.sheet(tiles, labels=(), title="", long_edge=None)` tiles up to 16 pictures (these, saved pictures, PIL images or arrays) into one, each under its label, for the tool to return. Each of these gives a `Picture` (`image`, `caption`, and once saved `number` and `path`). A tool returns its pictures and the tool door saves them with the reply. `ctx.pictures.show(pictures)` saves pictures at once, for a script (as the tool `script`) and for a tool (under its own name), and gives them back saved: a tool that needs a picture's number or file before it answers calls it, a saved picture it then returns reaches the model under that number and is not saved again, and one it does not return stays a picture of the job the model was not sent. `ctx.pictures.saved(number)` gives any saved picture of the job, and `picture.atlas_um()` a saved picture's pixels in atlas micrometres.

### What a raster shows

`raster()` defaults to the section as its orientation sets it (`oriented=True`:
quarter turn, then flip) and accepts `oriented=False` for the image file's own
orientation. Size is set by at most one of `um_per_px`, `long_edge`, or `level`.
What the pixels are depends on `image`, `images`, and `raw`:

| Call | Pixels |
|---|---|
| no `image` / `images` | The section's `preprocessed` image (gray RGB), what the native fits read by default: its file, resized (the opening one is the automatic path run once on the working copy: CLAHE and coverage-weighted blend with `preprocess="auto"`, a host's own blend with `host_preprocessing`, the file in gray with `preprocess="none"`) |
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

### Reading a registration

`ctx.exchange.read_registration(path, sections=(), at=None, registered_on="file")` reads a file from QuickNII,
VisuAlign, DeepSlice or `registration.json` for the job's sections (default all)
and returns `{"placements", "refused": {id: reason}, "missing": [id],
"unmatched": [names in the file]}`. It writes nothing. A placement:

| Key | Meaning |
|---|---|
| `id`, `position_mm`, `pitch_deg`, `yaw_deg` | The section's plane in the job's terms (atlas millimetres from the anterior edge; the job's own cutting-angle convention). On an augmented-atlas job the file is read on the Allen grid and the position includes the 0.350 mm offset |
| `rotation_deg`, `flip` | The section's **current** quarter turn and flip: each section is read in the orientation the agent set, never one chosen by the reader |
| `params` | The six normalized numbers `[a, b, tx, c, d, ty]` of the section's in-plane transform **for that oriented render**, at that plane: what `section.transform_from(params=...)` takes. None (with `params_note`) when the job has no pixel size for the section |
| `in_plane` | The six numbers as rotation, scales and shear on the render |
| `pixel_size_um`, `pixel_size_source` | The calibration the numbers are relative to (`imported` means the job had none and the file's maps implied one) |
| `out_of_plane_um` | How far the file's map lies off the plane it was read on (about 0 on the file's own plane) |

`registered_on="oriented"` says the file's entries were made on the section as its
orientation turns and flips it (the image `raster()` gives a method), not on the
image file as stored: the entry's width, height and fractions then refer to the oriented
image, and the numbers come out for the same orientation the section holds. A tool that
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
read = ctx.exchange.read_registration(path, at=planes)        # planes = the final placement per section
with ctx.writes.writing():                                    # one undo step
    placed = [ctx.section(r["id"]).placed_at(r["position_mm"]) for r in read["placements"]]
    ctx.writes.write(placed, angles=(p, y))
    turned = [ctx.section(r["id"]).transform_from(params=r["params"]) for r in read["placements"]]
    ctx.writes.write(turned)
```

Positions and angles go first: `transform_from` builds its record on the placement
the section holds when it is called, and takes its digest then. `write` takes one
stack-wide angle pair (`angles`). A frozen affine is that row's `FROZEN`, a transform
write clears the deformation, and `undo` takes the whole block back.

### Long tools and `STALE_INPUT`

A tool declared `long=True` runs beside the agent's other calls, not under the
job's write lock: the state is brought up to date once at its start. It reads
`ctx.section(id).frame()` for each section first and keeps `frame.digest`,
computes (an engine can take minutes while the agent or other commands keep
working), then makes its proposals with `digest=` that digest and writes them.
A section whose placement, made images, damage or deformation changed
meanwhile comes back as that proposal's row `STALE_INPUT`, nothing written for
it; the others are written. A tool that writes a transform and then a
deformation on it makes the second proposal after the first write, so it
takes the section as the tool's own write left it. A long call's writes are one undo step too, unless
another write landed on the job between two of them: then they stay separate
steps, so `undo` never takes back a write that was not the call's.

### Background work

`ctx.start_work(sections, land)` starts `land` as a piece of the job's
background work on `sections` and returns its id (`w3`) at once; the tool
returns meanwhile (a tool that does is declared `long=True`). On a work
thread `land(ctx)` gets a context of its own, computes and writes through it
(`with ctx.writes.writing():` makes its writes one undo step; make its proposals with
the `digest` of the frames read at the start), and returns a `ToolResult` whose `reply["notice"]` is
the notice's text, the rest of the reply its result, and whose pictures are
saved and numbered with the job's. A `Refused` it raises fails
the work with its message. The next tool reply
carries the notice under `background` with the pictures; `status` lists the
work still running; `submit` waits for it; the agent session waits for it
when the model ends its turn; an agent-CLI call that started work waits for
it before the process ends and puts the notice on its reply.

While the work runs, any write to its sections, by any tool, native or
plugin, is refused `BUSY` naming the work (a call over several
sections gives that section's row); so is starting work on a section that
already has some. The work's own landing is not refused.

## In-tree engines

The five engines in `langslice.engines` are tools of every job, on every
door (`langslice job FOLDER init`, `langslice linear run`, the MCP server's
`start_job`, the library); no job names them in `plugins`.
Each tool is a row of the tool table (`job/settings/tool_table.py`,
`ToolDef.engine`, with the atlases and planes it is offered on), listed
after the other tools, switched off by the job's
[`disabled`](../reference/settings.md#disabled) like any tool, and declared
once, by that row (kind, group, task, writes, long, limits, needs, atlases,
planes); the engine's adapter (`langslice/engines/<engine>/plugin.py`) builds
its `ToolSpec` from the row (`langslice.engines._shared.declared.engine_tool`) and
binds the stub and the handler, and is imported only for a run that has one
of its tools. The engines are first-party code in `langslice.engines`, a layer
above `langslice.library`. `stalign_lddmm`, `stalign_plane_search`,
`spomialign`, `emlddmm_stack` and `emlddmm_plane` are on;
`deepslice_place` starts off
and is switched on by the job's
[`enabled`](../reference/settings.md#enabled) (`--enabled deepslice_place`). An engine's options are its entry of `plugin_config`, by
its reference (`{"langslice.engines._stalign.plugin:tools": {"device":
"cpu"}}`; `--plugin-config REF=JSON` on `linear run`). A job made when the
engines were named in `plugins` opens with the same tools: the references
are dropped and a tool that starts off is switched on. Their provenance is
LangSlice's version; `job.json`'s `plugins` records only the job's own
plugins.

DeepSlice is `langslice.engines._deepslice.plugin:tools`, one tool,
`deepslice_place` (Positioning, with `position_sections`; offered on the
Allen mouse atlases and `ccfv3augmented_mouse_25um`, coronal jobs only): DeepSlice places each
section as the agent oriented it, votes the stack's cutting angles and, with
an `order`, spaces the sections; `write` names the parts written as one undo
step (`positions`, `angles`, and `transform` where the transform task and
`elastix_affine` are on), an empty `write` proposes. It runs in LangSlice's
process: DeepSlice 1.2.8's inference (its network, its angle vote and its
spacing) is vendored in `langslice/engines/_deepslice/` under the MIT licence,
and runs on CPU TensorFlow (`tensorflow` and `tf-keras`, dependencies of
LangSlice), imported only when the tool runs. Its weights are fetched once from the EBRAINS bucket
DeepSlice names, checked by SHA-256, into `~/.cache/langslice/deepslice`
(`plugin_config` `cache_folder`); a call whose weights cannot be fetched is
refused `ENGINE_UNAVAILABLE`. Options (`plugin_config`):
`ensemble` (true), `long_edge` (3072), `cache_folder`; any other is refused
when the plugin loads. Its README (`src/langslice/engines/_deepslice/README.md`)
gives the reply, the files of each call and its parity with DeepSlice.

STalign, SPOmiAlign and emlddmm are `langslice.engines._stalign.plugin:tools`, `langslice.engines._spomialign.plugin:tools` and `langslice.engines._emlddmm.plugin:tools`. All three run in LangSlice's process, their method imported when a tool runs, never when the plugin loads. SPOmiAlign runs on RoMa (`romatch`, a dependency of LangSlice); its one option is `device`. STalign and emlddmm need nothing beyond LangSlice's own dependencies either: both are vendored, STalign (GPL-3.0) as `langslice._vendor.stalign` (its pure-torch engine, without its optional C++ engine) and emlddmm (Apache-2.0) as `langslice._vendor.emlddmm`. Their 3-D fits read the atlas image from BrainGlobe at 50 um (`langslice/engines/_atlas_average.py`, kept in the core's atlas cache). Each engine's README lists its `plugin_config` options. Each takes `section_image`, `atlas_image` (`"nissl"`), and STalign's and emlddmm's fits `extra_images` (further section images, such as an image `make_image` made from cell maps, each one more channel of the target their contrast map matches to the atlas image; 0 where it holds nothing, 1 at its 99th percentile in the tissue; recorded in the reply's `inputs.extra_images`; an extra image with nothing in the tissue is refused), a section `mask` by name where it can use one (STalign refuses one with `BAD_ARGUMENT`, naming the engines that take one), and answers with the `settings`, `inputs` and `estimated` blocks of the native fits
(the same shapes: `inputs.mask` an object, `inputs.damage.margin_mm` the margin the engine leaves
around marked damage, no `restrict_to` where the engine takes none). `ctx.pictures.caption` also
sets the caption its picture's entry in the reply's `pictures` carries.

One vocabulary runs across them and the native fits. `fit` says what is fitted:
`"transform"`, `"warp"` (on top of the section's registration) or `"both"`
(`spomialign`: all three, required, and `rigid=True` with `"transform"` for a
rotation and a shift alone; `stalign_lddmm`: `"warp"` (default) or `"both"`;
`emlddmm_stack`: all three, default `"both"`). `smoothness_um` is a Gaussian
sigma on the displacement field wherever it appears (`fireants_syn`'s update
field, 80; `spomialign`'s matched-pair field, 150); the LDDMM engines' velocity
kernel is `kernel_um` (`stalign_lddmm`'s and `emlddmm_stack`'s `a`, 500 each).
`iterations` is one whole number (`stalign_lddmm`: its steps, 2000;
`emlddmm_stack` and `emlddmm_plane`: the 200 um scale's steps, 100, the 100 and
50 um scales taking half and a quarter, [100, 50, 25] as published). `sorting`
is one shape everywhere (`make_mask`'s, `stalign_lddmm`'s and `emlddmm_stack`'s):
the five starting points `match_sd`, `background_sd`, `artifact_sd`,
`background_mean`, `artifact_mean`, plus `method` and `artifact` where the
engine takes them (STalign alone); a key a tool cannot honour is refused by
name. A transform's knobs come back under `transform` in every reply that
carries them. Each writes its deformation with its call's `settings`, its own
numbers (`engine_settings`: SPOmiAlign's matcher, working grid and smoothing in
its pixels; STalign's target and atlas grids and the settings it chose;
emlddmm's stack, slots and per-scale configuration) and its version, as a
FireANTs record holds them; a warp made on the deformation the section holds
(`spomialign`'s and `stalign_lddmm`'s warp on a held deformation, an
`emlddmm_stack` section read through its deformation) is written with
`start="current"`, keeping the section's chain. All three are long tools: an engine computes
outside the job's write lock, so its minutes never hold up the other commands, and writes
proposals that carry the digest of the frame they were computed from. Each call's files go in a folder of its own,
`plugins/<tool>/calls/NNNN_<kind>/`, made when the call starts, so calls running at once
never share one. A notice words a fit's plausibility flags as the native fits do: each code
once, a region code with its regions (`flag_words(summary)` of `langslice.plugin_api`,
on a proposal's `summary`: `FOLDS, REGION_VANISHED (CA1, DG)`).

Every GPU fit on the machine, these engines' and `fireants_syn`'s, takes a slot of one queue (file locks: `~/.cache/langslice/gpu.lock`, or `LANGSLICE_GPU_LOCK`, and `gpu.1.lock`, `gpu.2.lock` and so on beside it), as many at once as the queue's slots (`LANGSLICE_GPU_SLOTS`, else the GPU's memory over 2 GB: 15 on a 32 GB GPU), whatever job, process or thread they come from; a fit beyond them waits for a free slot, and a fit that still runs out of GPU memory waits and runs again. A plugin that fits in LangSlice's process takes the queue with `gpu_turn(device)` of `langslice.plugin_api` (a context manager; a device whose name starts with `cuda` takes a slot, any other none; it yields how long it waited as `waited_s`) and runs a fit again while the GPU is out of memory with `retried_on_oom(gpu, call)` (`call()` again up to four times, waiting longer each time, while `gpu` is True and the error is the GPU's memory; it returns the value and how many times it ran again), as SPOmiAlign and `fireants_syn` do. A wait of a second or more for the queue is in the reply: `gpu_wait_s` on each SPOmiAlign row (the call's one wait) and on an STalign or emlddmm notice's result, and in the notice's words; a SPOmiAlign section that ran again after the GPU ran out of memory says so in its row's `retried`. `spomialign` and `stalign_lddmm` take up to 20 sections a call (`stalign_plane_search` 8).

The engines' fits (SPOmiAlign, STalign, emlddmm, DeepSlice, FireANTs) run in the machine's engine service (`langslice.runtime.service`): one process per LangSlice build, `python -m langslice.runtime.service`, started by the first fit that finds none and ended after 30 minutes with nothing to do. Its queue takes the next task from each calling process in turn, so a script that sends forty sections does not hold back an agent that sends one; it runs as many tasks at once as the GPU queue has slots. What is slow to load stays loaded there between calls (torch, the RoMa matcher for ten minutes after its last use, STalign's worker pool, TensorFlow), so a script run afresh pays none of it again. A task is a module-level function and its pickled arguments, and its answer and its refusal come back to the caller as if it had run there. Where the service cannot start, or with `LANGSLICE_SERVICE=off`, a fit runs in the caller's own process. Its address and key are in `~/.cache/langslice/service/` (`LANGSLICE_SERVICE_FOLDER` moves it), with its log `service.log`.

A tool that works on several sections runs them at once with `map_sections(step, items, threads_each)`: `step` of each item, in order, on as many threads as the machine's cores divided by the threads one step keeps busy (`LANGSLICE_CPU_CORES` sets the core count; `1` runs them in turn), each in a copy of the caller's context so its pictures are kept; the first error is raised once every step has finished. GPU fits inside the steps still take the queue in turn, so what runs beside them is each section's reading, preparation and pictures. `stalign_plane_search` searches its sections this way, on the CPU. Threads help only where the work releases Python's lock (numpy, OpenCV, torch); a library that holds it (ITK's Python wrapping, SimpleITK) runs in worker processes instead (`langslice.runtime.pool`).

Each engine's description opens with what the method is and where it comes from (its paper),
as `fireants_syn`'s does; the job statement does not describe the engines.

## Layers

Anything the agent or the user should see that is not a section property is a
layer: `ctx.writes.add_layer(id, Layer...)`. A layer has a name (default: the tool's)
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
centre of the first pixel). The array `ctx.section(id).raster()`
returns is **not** in that frame when `oriented=True`: it is reduced, turned
by the section's quarter turn and flipped as its orientation sets it. A point
found in that array maps to `section_px` via the 3x3 matrix `raster.to_file`
(`raster.from_file` goes the other way, and `raster.to_fit` / `raster.from_fit`
map between the raster and the fit grid) before it is a `Layer.points` or
`Layer.lines` coordinate. A label or
scalar raster covers the whole file whatever its size, so it needs no scaling
but must be in the file's orientation; `frame` is required to say which it is:
`frame="section_px"` for a raster already in the file's orientation, or
`frame="oriented"` for one computed on the array of `raster()`, which
`add_layer` turns into the file's orientation. `atlas_um` coordinates are `[x, y, z]`
BrainGlobe micrometres in the atlas's axis order. The file formats are in
[file formats](../reference/file_formats.md#plugin-layers).

The **fit grid** is `ctx.section(id).frame().image`: the section turned and flipped
as its orientation sets it, at the size LangSlice's fits run at (a long edge of
1536 pixels, never larger than the file), pixel centres at integers. **Native
atlas pixels** are `[x, y]` pixels of the atlas plane at the section's
position and cutting angles (the frame's `atlas`; `plane`, an `AtlasPlanes` of one, says where it lies
in atlas micrometres). `atlas_to_section` and `placed_atlas_to_section` map
native atlas pixels to fit-grid pixels; `transform_from` and
`deformation_from` take maps the other way. The fit grid is a resize of
the 512-pixel working frame the stored transform is normalized against,
pixel centre onto pixel centre, so `placed_atlas_to_section` with
`plane.pixel_to_um()` gives exactly the atlas micrometres `to_atlas_um`,
the maps and `registration.json` give.

`look` takes `layers=[names]` (or `["all"]`) for modes `section` and `overlay`
on every job (a script leaves layers too, under `plugins/script/`). Points and lines are drawn with a dark halo, label
and scalar rasters as outlines (a scalar at its `level`), never as translucent
fills. `section_px` layers follow the section through the picture (and its
applied deformation in an overlay); `atlas_um` layers are placed on the
overlay's atlas plane, or in a section picture through the section's linear
placement. A picture layer is not drawn on other pictures. The reply's `layers`
says, per picture and layer, whether it was drawn (and why not). A zoom of such a
picture draws the same layers again. `status` lists each section's layers
(`name`, `kind`, `frame`, `tool`).

A layer is part of the checkpoint: undoing the call that made it hides it,
redoing shows it. Its files stay under `plugins/<tool>/`. `export_maps` copies
the layers the sections show to `exports/plugins/<tool>/` with a manifest.

## Loading

| Where | How |
|---|---|
| Job spec | `JobSpec.plugins`: `["module:factory", ...]`, saved in `job.json` (an in-tree engine's reference is dropped: its tools are in every job); `JobSpec.plugin_config`: options for a factory, by reference (the factory is called with the options object when it has one) |
| `langslice linear run` | `--plugins MODULE:FACTORY` (repeatable); `--plugin-config 'MODULE:FACTORY=JSON-or-file'` |
| Python | `langslice.create_job(folder, plugins=[...], plugin_config={...})`: references, factory functions defined at module level, or `ToolSpec` objects |
| Reopening | `open_job(folder)` and `langslice job FOLDER VERB` read `plugins` from `job.json` and load them again |

A plugin that cannot be loaded, or whose tools clash, is refused with one line
when the spec is made. The plugin tools follow the native ones in every
listing: the built-in agent's tools and job statement, `langslice job FOLDER ops` and
`schema` (in a job folder), the job's `AGENTS.md` card, the library's `verbs`,
and `status`' `can_change`. They are named in `disabled` like native tools
(`--disabled nudge_sections`), are absent while their task is off, and plugin
writers do not count toward a task's requirement that one of its own tools
stays on. An agent CLI reply from a plugin tool is the plugin's reply as it is.

A job without plugins has LangSlice's own tools only, the engines' among
them: no `plugins` in its `job.json`.

## Provenance

A tool's description is an experimental variable, so a job records what it ran
with. When the tools are built, `job.json` gets `plugins`: per plugin its
reference, module, factory, `version`, package version, `api_version`, the
SHA-256 of the source files that declared its tools, and per tool its kind,
group, task, `writes`, `limits`, `meta` and `declaration`: the name,
description and argument schema as the model sees them. A change is also a
`plugins` line in `logs/events.jsonl`. The built-in agent's trace
(`<job>/trace`, and `--trace-dir` when given) has a `plugins` record after `session` with
the same content; plugin tool calls and replies are traced like native ones.

## Where plugins load

A plugin is loaded, in the process that opens the job, by every door that opens
a job naming it: the library, `langslice linear run`, the agent CLI and the
MCP server.
The in-tree engines load the same way on every door, for every job that has
one of their tools.
A plugin keeps its files under `plugins/<tool>/` of the job (`ctx.work_dir()`).

## Errors a plugin tool can reply

A refusal's code is one of twelve (`RefusalCode`, in `langslice.plugin_api`); its message says the specific reason and what to do next. A plugin may give a code of its own, a plain string, in `Refused`.

| Code | Meaning for a plugin tool |
|---|---|
| `BAD_ARGUMENT` | A wrong argument: more sections than `limits["sections"]` (the message says so, and that it is the plugin's limit); a degenerate or non-finite linear map; a deformation map that is not a finite float `(H, W, 2)` array on the fit grid; a malformed layer; a made image among several in `images`; regions that cannot be fitted (too small, a side a sagittal plane lacks) |
| `NOT_FOUND` | A named section, image, mask, region or `look` layer that does not exist |
| `FROZEN` | A write to a property the job froze (a row of a write, as for native tools) |
| `BUSY` | Background work is running on the section |
| `STALE_INPUT` | The section changed under a fit, or a mask is stale (a row of a write, as for native tools) |
| `PRECONDITION` | A section whose transform is missing or cannot be used (marked stale, made on another orientation), or that holds a deformation a new transform would leave misplaced; regions with no sides on this plane |
| `TOOL_OFF` | `work_dir` or `start_work` from a script's `job.context` |
| `ENGINE_UNAVAILABLE` | The engine does not import, or its weights cannot be fetched |
| `FIT_FAILED` | An engine ran and failed or gave an unusable result |
| `IO_ERROR` | A section's deformation whose record cannot be read (a format this version no longer reads, its files gone), or whose inverse a point conversion cannot read |
| `INTERNAL` | A write by a read tool, or of a property not in `writes`; the handler raised something other than `Refused` |
