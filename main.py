"""Command line entry point for FAUST-only CCuantuMM matching."""

from __future__ import annotations

import argparse
from pathlib import Path

from ccuantum_kaiwu.config import ExperimentConfig
from ccuantum_kaiwu.pipeline import MatchingPipeline
from ccuantum_kaiwu.solver import KaiwuSASolver


DEFAULT_DATA_DIR = Path("/essfs10/daicheng/datasets/FAUSTLR")


def _shape_ids(value: str) -> tuple[int, int, int]:
    try:
        shape_ids = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError("shape IDs must be comma-separated integers") from error
    if len(shape_ids) != 3:
        raise argparse.ArgumentTypeError("exactly three comma-separated shape IDs are required")
    return shape_ids


def parse_args(argv: list[str] | None = None) -> ExperimentConfig:
    """Parse the FAUST-only CLI and create validated experiment configuration."""
    parser = argparse.ArgumentParser(description="FAUST triplet matching with Kaiwu local classical SA")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--shape-ids", type=_shape_ids, required=True)
    parser.add_argument("--nr-worst", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--reads", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    return ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        shape_ids=args.shape_ids,
        nr_worst=args.nr_worst,
        steps=args.steps,
        reads=args.reads,
        sweeps=args.sweeps,
        seed=args.seed,
    )


def main(argv: list[str] | None = None) -> int:
    """Run a validated FAUST triplet matching experiment."""
    config = parse_args(argv)
    solver = KaiwuSASolver(config.reads, config.sweeps, config.seed)
    result = MatchingPipeline(config, solver).run()
    print(
        f"Completed FAUST matching for {result.shape_ids}; "
        f"anchor={result.anchor_shape_id}; final_energy={result.energy_trace[-1]:.6f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
