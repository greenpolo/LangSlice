# QuPath

LangSlice reads the images of a [QuPath](https://qupath.github.io) project
and writes each section's atlas regions back as QuPath annotations, on the
images QuPath shows. It works with QuPath 0.5 to 0.7.

## Bring a QuPath project in

Choose **Add images** and select its `project.qpproj`, or **Add a folder** and
choose the QuPath project's folder (or give it to `langslice project FOLDER add`). Each image of the QuPath
project becomes a section:

- the series QuPath shows of a file that holds several;
- at the pixel size set in QuPath (the **Image** tab's pixel width), which
  replaces the one the file records.

LangSlice converts each image into an OME-TIFF in the project's `converted/`
folder, as it does a slide ([Tutorial](register.md#prepare-the-images)).
The QuPath project and its images stay as they are. **Make brains** puts the
images of one QuPath project in one brain named after its folder.

An image that is not a file on this computer (an OMERO image), was rotated
or cropped in QuPath, or whose file is missing is left out, and the window
or the command names it with the reason.

## Send the regions to QuPath

Once a brain is checked, choose **Export ‣ QuPath project (.qpproj)** on
**Review & export** with the brain shown, or ask your agent. From Python,
`job.export("qupath")` writes the same files.

- A section that came from a QuPath project goes back into that project:
  its regions in `data/<image id>/langslice-regions.geojson`, beside the
  image's own data.
- Any other section goes into a QuPath project of its own,
  `exports/qupath/project.qpproj` in the brain's folder (in the project,
  `brains/<brain>/`), whose images are the section files.

Each of those projects gets the script **LangSlice regions**. In QuPath,
open the project, choose **Automate ‣ Project scripts ‣ LangSlice regions**
and, in the script editor, **Run ‣ Run for project**. Each image then holds
one annotation, `LangSlice`, with the regions inside it the way the atlas
nests them: each named by its acronym, classed `Left: <acronym>` or
`Right: <acronym>` in the atlas's colour, and locked. Running it again
replaces them.

The outlines are traced on the image LangSlice registered (its working copy:
a large scan's pyramid level 1,536 to 3,072 pixels on its longer side) and
scaled to the image's full resolution.
