"""Measures of how alike two samplings are, for a script's own search.

``mutual_information(a, b)`` (two images of different contrast),
``correlation_ratio(values, groups)`` (how well regions explain an image's
brightness) and ``overlap(a, b)`` (the Dice overlap of two masks): each over
the trailing sample axes, batched over the leading ones, with a ``mask``, on
numpy arrays or torch tensors (differentiable). They pair with
``job.atlas.planes(...).sample(...)``, which reads the atlas on many
candidate planes at once::

    from langslice import similarity

    planes = job.atlas.planes(positions_mm, pitch_deg=4.0)
    scores = similarity.mutual_information(section_image, planes.sample("template", xy=xy))

A score ranks candidates to look at and never chooses a fit. These scores
often fail on histology against an MRI-like template: on a rat brain, mutual
information chose planes 0.3 to 1 mm from the ones its authors placed. Draw
the best few (``proposal.picture()``, ``job.pictures.sheet``) and let the
picture decide.
"""

from langslice.core.similarity import correlation_ratio, mutual_information, overlap

__all__ = ["correlation_ratio", "mutual_information", "overlap"]
