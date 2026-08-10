"""FAUSTLR MATLAB data loading and schema validation."""

SUPPORTED_FAUST_SHAPE_IDS = range(11)


from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.io import loadmat


@dataclass(frozen=True, slots=True)
class FaustShape:
    """The data consumed by the matching algorithm for one FAUST shape."""

    geodesics: NDArray[np.generic]
    hks: NDArray[np.generic]
    labels: NDArray[np.generic]


def load_faust_shape(data_dir: Path, shape_id: int) -> FaustShape:
    """Load one supplied FAUSTLR `.mat` file and verify its vertex dimensions."""
    if isinstance(shape_id, bool) or not isinstance(shape_id, int) or shape_id < 0:
        raise ValueError("shape_id must be a non-negative integer")
    if shape_id not in SUPPORTED_FAUST_SHAPE_IDS:
        raise ValueError("shape_id must be in the supplied FAUSTLR subset 0 through 10")

    filename = Path(data_dir) / f"tr_reg_lr_{shape_id:03d}.mat"
    if not filename.is_file():
        raise FileNotFoundError(f"FAUST shape file does not exist: {filename}")

    contents = loadmat(filename)
    required = ("geodesics", "hks", "labels")
    missing = [field for field in required if field not in contents]
    if missing:
        raise ValueError(f"{filename} is missing required fields: {', '.join(missing)}")

    geodesics = np.asarray(contents["geodesics"])
    hks = np.asarray(contents["hks"])
    labels = np.asarray(contents["labels"])
    _validate_vertex_dimensions(filename, geodesics, hks, labels)
    return FaustShape(geodesics=geodesics, hks=hks, labels=labels)


def _validate_vertex_dimensions(
    filename: Path,
    geodesics: NDArray[np.generic],
    hks: NDArray[np.generic],
    labels: NDArray[np.generic],
) -> None:
    if geodesics.ndim != 2 or geodesics.shape[0] != geodesics.shape[1]:
        raise ValueError(f"{filename} has non-square geodesics")
    if hks.ndim != 2:
        raise ValueError(f"{filename} has non-matrix hks")
    if labels.ndim not in (1, 2):
        raise ValueError(f"{filename} has invalid labels dimensions")

    vertex_count = geodesics.shape[0]
    if hks.shape[0] != vertex_count or labels.shape[0] != vertex_count:
        raise ValueError(f"{filename} has inconsistent vertex counts")
