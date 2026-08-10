"""Validated runtime configuration for the FAUST-only pipeline."""

from dataclasses import dataclass
from pathlib import Path

SUPPORTED_FAUST_SHAPE_IDS = range(11)


def _faust_file(data_dir: Path, shape_id: int) -> Path:
    return data_dir / f"tr_reg_lr_{shape_id:03d}.mat"


@dataclass(frozen=True, slots=True)
class ExperimentConfig:
    """Runtime parameters constrained to the supplied FAUSTLR file layout."""

    data_dir: Path
    output_dir: Path
    shape_ids: tuple[int, ...]
    nr_worst: int
    steps: int
    reads: int
    sweeps: int
    seed: int

    def __post_init__(self) -> None:
        data_dir = Path(self.data_dir)
        output_dir = Path(self.output_dir)
        object.__setattr__(self, "data_dir", data_dir)
        object.__setattr__(self, "output_dir", output_dir)

        if not data_dir.is_dir():
            raise FileNotFoundError(f"FAUST data directory does not exist: {data_dir}")
        if not isinstance(self.shape_ids, tuple) or not self.shape_ids:
            raise ValueError("shape_ids must be a non-empty tuple of FAUST shape IDs")
        if len(set(self.shape_ids)) != len(self.shape_ids):
            raise ValueError("shape_ids must not contain duplicates")
        for shape_id in self.shape_ids:
            if isinstance(shape_id, bool) or not isinstance(shape_id, int) or shape_id < 0:
                raise ValueError("shape_ids must contain non-negative integers")
            if shape_id not in SUPPORTED_FAUST_SHAPE_IDS:
                raise ValueError("shape_ids must be in the supplied FAUSTLR subset 0 through 10")
            filename = _faust_file(data_dir, shape_id)
            if not filename.is_file():
                raise FileNotFoundError(f"FAUST shape file does not exist: {filename}")

        if isinstance(self.nr_worst, bool) or not isinstance(self.nr_worst, int):
            raise ValueError("nr_worst must be an even integer greater than or equal to 2")
        if self.nr_worst < 2 or self.nr_worst % 2:
            raise ValueError("nr_worst must be an even integer greater than or equal to 2")

        for name in ("steps", "reads", "sweeps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
