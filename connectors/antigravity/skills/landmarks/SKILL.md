---
name: landmarks
description: How LangSlice's set_landmarks and landmark_triangulation move tissue with point pairs, how anchors hold tissue in place, how to bring a detached or displaced piece back, and how to fix one small structure a warp left off its outline. Read it when a piece of tissue has moved off its place, or a structure stays off its outline after a warp.
---

# Landmarks

You zoom on a section after its warp and most borders sit on their tissue,
but a few places do not: a flap of cortex lying off its outline, a piece that
came loose, one small tract a little off. A whole-section fit will not move
those on its own; landmarks can, locally.

A landmark pair goes from a point on the section to the place where the same
point is drawn on the atlas. `landmark_triangulation` turns a section's pairs
into a mesh of triangles and moves each triangle so its pairs meet. The mesh
also holds four fixed corners just outside the image. An **anchor** is a pair
whose two endpoints are the same point: it holds that tissue where it is.

## How the mesh behaves

- **Pairs pull the mesh between them and everything else.** Without anchors,
  a move spreads over the intact tissue: the pairs pull the mesh between them
  and the image corners, and the whole section is dragged along
  (`examples/detached_no_anchors.jpg`). Anchors around the moving tissue keep
  the move local.
- **An anchor in the way folds the mesh.** An anchor between a piece and its
  atlas place, one the piece has to pass, folds the mesh; LangSlice outlines
  folded triangles in magenta in the `landmark_triangulation` picture
  (`examples/anchors_on_path_fold.jpg`). A piece whose atlas place lies beyond
  the edge of the image folds against the fixed corners, whatever the anchors.
- **Pairs set the shape as well as the place.** Pairs on only two ends of a
  structure pull it the wrong shape; pairs spread around it, and on its
  internal landmarks, move it whole.
- **A new transform clears the move.** Fitting a new affine afterwards clears
  the warp and the landmark move with it. A warp fitted after the move
  (`fireants_syn`) keeps it.

## A detached piece

A dense warp refines borders that are already close; it does not carry a
piece of tissue across a gap. Left to FireANTs alone, a piece lying off its
place stayed where the affine put it (`examples/fireants_alone.jpg`). Pairs
from the piece to its atlas place, anchors on the intact tissue around it
(most of all along the gap), then a warp to refine the borders, brought it
back (`examples/detached_good.jpg`).

## One small structure off its outline after a warp

Now and then, after a good whole-section warp, a small structure that is easy
to see on its own still sits off its outline: the anterior commissure, the
fasciculus retroflexus, the mammillothalamic tract, the habenula. Pairs around
the structure to its drawn outline, with anchors in a ring where the warp is
already right, move only the tissue inside the ring;
`landmark_triangulation` is composed onto the warp. Example:
`examples/region_fix.jpg`.

## Picking endpoints

- A close `zoom` gives more exact endpoints than the whole-section picture.
  The zoom's grid labels are in the whole picture's pixels, which is what
  `set_landmarks` takes.
- An atlas endpoint outside the atlas is refused, and the refusal offers the
  nearest point inside it; for an outline pair, on or just inside the drawn
  border is accepted. Example: `examples/picking_points.jpg`.

## Check it

Look at the `landmark_triangulation` picture and zoom on the moved tissue and
its surroundings: the piece should sit in its outline, magenta (folded)
triangles should be gone, and the tissue around the anchors should not have
moved.
