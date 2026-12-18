"""DeepSlice's mouse network: its weights, its model and its prediction."""

from __future__ import annotations

import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

import numpy as np
import numpy.typing as npt
from PIL import Image

from langslice.engines.deepslice_fit.weights import fetch

BUCKET = "https://data-proxy.ebrains.eu/api/v1/buckets/deepslice/weights"
XCEPTION = (
    "xception_weights_tf_dim_ordering_tf_kernels.h5",
    "c5bf1c05b020c4177164039b854c3ef92b16b73384734647c1f0ad5cf79f6975",
)
PRIMARY = (
    "Allen_Mixed_Best.h5",
    "da34a5bca0245314a68daff30c1446758c0851b21370ef9797d5288018b08717",
)
SECONDARY = (
    "Synthetic_data_final.hdf5",
    "b85b7325158d117b2ac7559495c0b50dfcf3545aa29281a345f9ef1e33542e42",
)
ENGINE = "deepslice"
DOWNLOAD_TIMEOUT_S = 600
SIDE_PX = 299
GREY_WEIGHTS = (0.2125, 0.7154, 0.0721)


@dataclass(frozen=True)
class Weights:
    """The paths of DeepSlice's three weight files: ``xception`` (the ImageNet Xception the model is
    built from), ``primary`` (``Allen_Mixed_Best.h5``) and ``secondary``
    (``Synthetic_data_final.hdf5``).
    """

    xception: Path
    primary: Path
    secondary: Path


@dataclass(frozen=True)
class Prediction:
    """DeepSlice's answer for a list of images: one QuickNII anchoring per image, in the order
    given, and each image's ``widths`` and ``heights`` in pixels.
    """

    anchorings: npt.NDArray[np.float64]
    widths: list[int]
    heights: list[int]


class _Variable(Protocol):
    @property
    def name(self) -> str: ...


class _Layer(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def weights(self) -> Sequence[_Variable]: ...

    @property
    def layers(self) -> Sequence[_Layer]: ...

    def set_weights(self, weights: list[npt.NDArray[np.float32]]) -> None: ...


class _Model(Protocol):
    @property
    def layers(self) -> Sequence[_Layer]: ...

    def add(self, layer: object) -> None: ...

    def predict(self, x: object, *, steps: int, verbose: int) -> npt.NDArray[np.float32]: ...


class _Node(Protocol):
    @property
    def attrs(self) -> dict[str, npt.NDArray[np.bytes_]]: ...

    def __getitem__(self, key: str) -> _Node: ...

    def __array__(self) -> npt.NDArray[np.float32]: ...


class _File(_Node, Protocol):
    def __enter__(self) -> _File: ...

    def __exit__(self, *details: object) -> None: ...


class _Generator(Protocol):
    @property
    def n(self) -> int: ...

    def reset(self) -> None: ...


@dataclass(frozen=True)
class _Keras:
    """The parts of tf_keras and h5py the network is built and read with."""

    xception: Callable[..., _Layer]
    sequential: Callable[[], _Model]
    dense: Callable[..., object]
    image_generator: Callable[..., object]
    open_h5: Callable[[str, str], _File]


def fetch_weights(cache_folder: Path) -> Weights:
    """Fetch DeepSlice's three weight files into *cache_folder*, once, each checked by its SHA-256.

    ``ValueError`` when a file is not DeepSlice's; ``OSError`` when one cannot be fetched or written
    (a failed download leaves nothing there).
    """
    folder = cache_folder.expanduser()
    return Weights(
        xception=_fetched(folder, XCEPTION),
        primary=_fetched(folder, PRIMARY),
        secondary=_fetched(folder, SECONDARY),
    )


def _fetched(folder: Path, file: tuple[str, str]) -> Path:
    """Return one weight file in the folder, fetching it when missing."""
    name, digest = file
    return fetch(f"{BUCKET}/{name}", digest, folder / name, timeout_s=DOWNLOAD_TIMEOUT_S)


def predict(images: Sequence[Path], weights: Weights, *, ensemble: bool) -> Prediction:
    """One QuickNII anchoring (float64) per image (PNG or JPEG) from DeepSlice's network.

    The model is built anew for the call in Keras's current session (the caller clears it first:
    ``engine.fresh_keras_session``); *ensemble* averages the two networks' answers.
    """
    keras = _load_keras()
    model = _built(keras, weights)
    generator = _generator(keras, images)
    steps = generator.n
    primary = model.predict(generator, steps=steps, verbose=0)
    anchorings = primary.astype(np.float64)
    if ensemble:
        generator.reset()
        _load_weights(keras, model, weights.secondary)
        secondary = model.predict(generator, steps=steps, verbose=0)
        anchorings = cast(
            "npt.NDArray[np.float64]",
            np.mean([anchorings, secondary], axis=0),
        )

    sizes = [_size(path) for path in images]
    return Prediction(
        anchorings=np.asarray(anchorings, np.float64),
        widths=[width for width, _ in sizes],
        heights=[height for _, height in sizes],
    )


def _load_keras() -> _Keras:
    """Import tf_keras's model parts and h5py."""
    import h5py
    from tf_keras.applications import Xception
    from tf_keras.layers import Dense
    from tf_keras.models import Sequential
    from tf_keras.preprocessing.image import ImageDataGenerator

    return _Keras(
        xception=cast("Callable[..., _Layer]", Xception),
        sequential=cast("Callable[[], _Model]", Sequential),
        dense=cast("Callable[..., object]", Dense),
        image_generator=cast("Callable[..., object]", ImageDataGenerator),
        open_h5=cast("Callable[[str, str], _File]", h5py.File),
    )


def _built(keras: _Keras, weights: Weights) -> _Model:
    """Build DeepSlice's mouse model with its primary network's weights."""
    model = keras.sequential()
    model.add(keras.xception(include_top=True, weights=str(weights.xception)))
    model.add(keras.dense(256, activation="relu"))
    model.add(keras.dense(256, activation="relu"))
    model.add(keras.dense(9, activation="linear"))
    _load_weights(keras, model, weights.primary)
    return model


def _load_weights(keras: _Keras, model: _Model, path: Path) -> None:
    """Set the model's layers from one of DeepSlice's weight files."""
    with keras.open_h5(str(path), "r") as file:
        for index, name in enumerate(("dense", "dense_1", "dense_2")):
            group = file[name][name]
            kernel = np.asarray(group["kernel:0"])
            bias = np.asarray(group["bias:0"])
            model.layers[index + 1].set_weights([kernel, bias])

        saved = file["xception"]
        names = cast("list[bytes]", saved.attrs["weight_names"].tolist())
        saved_layers = {name.decode("utf-8").split("/")[0] for name in names}
        for layer in model.layers[0].layers:
            if layer.name in saved_layers:
                group = saved[layer.name]
                keys = [_weight_key(weight.name) for weight in layer.weights]
                layer.set_weights([np.asarray(group[key]) for key in keys])


def _weight_key(name: str) -> str:
    """Return the key a layer's weight is saved under in DeepSlice's file."""
    parts = name.split("/")
    return parts[1] if len(parts) > 1 else f"{name}:0"


def _generator(keras: _Keras, images: Sequence[Path]) -> _Generator:
    """Return Keras's reader of the images, as DeepSlice builds it."""
    import pandas as pd

    frame = pd.DataFrame({"Filenames": [str(path) for path in images]})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        generator = cast(
            "_DataGenerator",
            keras.image_generator(
                preprocessing_function=_grey,
                samplewise_std_normalization=True,
            ),
        )
        return generator.flow_from_dataframe(
            frame,
            x_col="Filenames",
            y_col=None,
            target_size=(SIDE_PX, SIDE_PX),
            batch_size=1,
            color_mode="rgb",
            shuffle=False,
            class_mode=None,
        )


class _DataGenerator(Protocol):
    @property
    def flow_from_dataframe(self) -> Callable[..., _Generator]: ...


def _grey(image: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Make an RGB image grey as scikit-image's ``rgb2gray`` does."""
    weights = np.array(GREY_WEIGHTS, dtype=image.dtype)
    return (image @ weights).reshape(SIDE_PX, SIDE_PX, 1)


def _size(path: Path) -> tuple[int, int]:
    """Return an image file's width and height in pixels."""
    with Image.open(path) as image:
        width, height = image.size
    return width, height
