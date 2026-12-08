"""The image-model border trace: the canvas, the request, the reply read back."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image, ImageDraw

import langslice
from langslice.core.fits.trace.frames import (
    gemini_aspect_for,
    is_nano_banana_3,
    native_output_size,
)
from langslice.core.fits.trace.lines import extract_thinned_lines, is_layer, line_mask
from langslice.core.fits.trace.prompts import border_svg_prompt
from langslice.core.fits.trace.request import (
    BorderTraceRequest,
    GeneratedSegmentation,
    ImageModel,
)
from langslice.core.fits.trace.svg import moved_points, paths_mask, plane_svg, svg_paths
from langslice.core.fits.trace.trace import border_trace, trace_canvas
from langslice.providers.image_calls import (
    DEFAULT_IMAGE_MODEL,
    reply_contents,
    request_body,
)
from tests.synthetic_job import PIXEL_SIZE_UM, POSITIONS

YELLOW = (255, 255, 0)


def test_nano_banana_3_canvas_is_the_documented_frame() -> None:
    assert is_nano_banana_3(DEFAULT_IMAGE_MODEL)
    assert native_output_size(DEFAULT_IMAGE_MODEL, "gemini-api", (1900, 1500), "2K") == (2272, 1817)
    assert native_output_size(DEFAULT_IMAGE_MODEL, "gemini-api", (1500, 1900), "1K") == (895, 1120)
    assert gemini_aspect_for(1.3, "4K", DEFAULT_IMAGE_MODEL) == "4:3"
    assert native_output_size("gemini-3.1-flash-image", "gemini-api", (1900, 1500)) == (1152, 928)


def test_request_body_names_the_mask_the_layer_and_the_earlier_reply() -> None:
    picture = Image.new("RGB", (2336, 1752))
    mask = Image.new("L", (2336, 1752), 200)
    body = request_body(
        BorderTraceRequest(
            slice_image=picture,
            reference_images=[picture],
            prompt="move the lines",
            model=DEFAULT_IMAGE_MODEL,
            size_tier="2K",
            background="transparent",
            mask=mask,
            thinking_level="high",
            previous="earlier",
        )
    )
    kinds = [
        part.get("annotations", [{}])[0].get("reference_type", part["type"])
        for part in body["input"]
    ]
    assert kinds == ["base_image", "mask", "image", "text"]
    assert body["response_format"] == {
        "type": "image",
        "mime_type": "image/png",
        "aspect_ratio": "4:3",
        "image_size": "2K",
        "background": "transparent",
    }
    assert body["generation_config"] == {"thinking_level": "high"}
    assert body["previous_interaction_id"] == "earlier"


def test_reply_contents_keeps_pictures_svg_and_text_apart() -> None:
    buffer = io.BytesIO()
    Image.new("RGBA", (4, 4)).save(buffer, format="PNG")
    blocks = [
        SimpleNamespace(type="text", text="done"),
        SimpleNamespace(
            type="image", mime_type="image/svg+xml", data=base64.b64encode(b"<svg/>").decode()
        ),
        SimpleNamespace(
            type="image", mime_type="image/png", data=base64.b64encode(buffer.getvalue()).decode()
        ),
    ]
    interaction = SimpleNamespace(
        steps=[
            SimpleNamespace(type="thought", content=blocks),
            SimpleNamespace(type="model_output", content=blocks),
        ]
    )
    images, svg, text = reply_contents(interaction)
    assert [image.mode for image in images] == ["RGBA"]
    assert svg == "<svg/>"
    assert text == "done"


def test_lines_are_read_off_a_layer_by_alpha_and_off_a_photograph_by_yellow() -> None:
    layer = Image.new("RGBA", (64, 48), (0, 0, 0, 0))
    ImageDraw.Draw(layer).line([(5, 24), (58, 24)], fill=(255, 140, 0, 255), width=3)
    photograph = Image.new("RGB", (64, 48), (40, 40, 40))
    ImageDraw.Draw(photograph).line([(5, 24), (58, 24)], fill=YELLOW, width=3)
    assert is_layer(layer) and not is_layer(photograph)
    assert line_mask(layer).sum() == line_mask(photograph).sum() > 0
    thinned = extract_thinned_lines(layer, (64, 48))
    assert thinned.shape == (48, 64)
    assert 40 <= thinned.sum() <= 60


class TwoRegions:
    """An atlas of two regions under one root, enough for an SVG's groups."""

    structures = {
        1: {"id": 1, "acronym": "root", "structure_id_path": [1]},
        2: {"id": 2, "acronym": "CTX", "structure_id_path": [1, 2]},
        3: {"id": 3, "acronym": "HPF", "structure_id_path": [1, 3]},
    }


def test_a_moved_svg_point_is_a_landmark_pair() -> None:
    labels = np.zeros((40, 60), dtype=np.int32)
    labels[5:35, 5:30] = 2
    labels[5:35, 30:55] = 3
    double = np.array([[2.0, 0.0, 0.5], [0.0, 2.0, 0.5], [0.0, 0.0, 1.0]])
    written = plane_svg(labels, TwoRegions(), double, (120, 80))
    assert '<g id="group-root">' in written
    before = svg_paths(written)
    assert sorted(before) == ["CTX-0", "HPF-0"]
    assert paths_mask(before, (120, 80)).any()
    first = before["CTX-0"][0]
    moved_to = first + np.array([4.0, -3.0])
    edited = written.replace(
        f"M {first[0]:.1f} {first[1]:.1f}", f"M {moved_to[0]:.1f} {moved_to[1]:.1f}", 1
    )
    source, target, counts = moved_points(before, svg_paths("```svg\n" + edited + "```"))
    assert counts == {"kept": 2, "resampled": 0, "missing": 0, "added": 0}
    assert np.allclose(source, [first]) and np.allclose(target, [moved_to])
    assert "number of points" in border_svg_prompt("coronal")


def test_a_placed_section_is_shown_to_an_image_model_and_its_lines_read(images: Path) -> None:
    sent: list[BorderTraceRequest] = []

    def echo(request: BorderTraceRequest) -> GeneratedSegmentation:
        sent.append(request)
        lined = request.reference_images[0] if request.background else request.slice_image
        return GeneratedSegmentation(image=lined, provider="custom", model="echo", route="test")

    model = ImageModel(provider="custom", model=DEFAULT_IMAGE_MODEL, call=echo)
    with langslice.create_job(
        images,
        positions=POSITIONS,
        pixel_size_um=PIXEL_SIZE_UM,
        preprocess="none",
        tasks=["transform"],
    ) as job:
        assert job.elastix_affine(sections=["s0.png"])["status"] == "ok"
        shown = trace_canvas(
            job.state, job.workspace, "s0.png", image_model=DEFAULT_IMAGE_MODEL, size_tier="1K"
        )
        assert shown.canvas.size == shown.rough.size
        assert shown.canvas.size == native_output_size(
            DEFAULT_IMAGE_MODEL, "gemini-api", shown.canvas.size, "1K"
        )
        placed = line_mask(shown.rough)
        assert placed.any() and not line_mask(shown.canvas).any()
        _reply, lines = border_trace(shown, model, size_tier="1K")
        assert sent[0].slice_image is shown.rough and sent[0].background is None
        assert lines.any() and lines.shape == placed.shape
        border_trace(shown, model, layer=True, size_tier="1K")
        assert sent[1].slice_image is shown.canvas and sent[1].background == "transparent"
