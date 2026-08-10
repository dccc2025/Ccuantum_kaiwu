#!/usr/bin/env python3
"""Match several FAUST shapes independently to one fixed anchor with Kaiwu SA."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
from scipy.optimize import linear_sum_assignment


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from ccuantum_kaiwu.config import ExperimentConfig
from ccuantum_kaiwu.data import FaustShape, load_faust_shape
from ccuantum_kaiwu.matching import (
    build_cycle_lists,
    select_worst_vertices,
    update_permutation,
)
from ccuantum_kaiwu.metrics import correspondence_energy, geodesic_errors, pck_curve
from ccuantum_kaiwu.qubo import build_two_shape_qubo
from ccuantum_kaiwu.solver import KaiwuSASolver


DEFAULT_DATA_DIR = Path("/essfs10/daicheng/datasets/FAUSTLR")


def _shape_ids(value: str) -> tuple[int, ...]:
    try:
        shape_ids = tuple(int(item) for item in value.split(","))
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            "shape IDs must be comma-separated integers"
        ) from error
    if len(shape_ids) < 2:
        raise argparse.ArgumentTypeError("at least two shape IDs are required")
    return shape_ids


def _initial_correspondence(source: FaustShape, anchor: FaustShape) -> np.ndarray:
    rows, columns = linear_sum_assignment(
        -np.asarray(source.hks, dtype=float) @ np.asarray(anchor.hks, dtype=float).T
    )
    if not np.array_equal(rows, np.arange(rows.size)):
        raise ValueError("descriptor assignment did not cover every source vertex")
    return columns.astype(int)


def _two_shape_upper_qubo(
    correspondence: np.ndarray,
    cycles: np.ndarray,
    source: FaustShape,
    anchor: FaustShape,
) -> tuple[np.ndarray, np.ndarray]:
    pairwise, base = build_two_shape_qubo(
        correspondence,
        cycles,
        source.geodesics,
        anchor.geodesics,
    )
    linear = base + np.diag(pairwise)
    quadratic = np.triu(pairwise + pairwise.T, k=1)
    return linear, quadratic


def _match_to_anchor(
    source: FaustShape,
    anchor: FaustShape,
    *,
    nr_worst: int,
    steps: int,
    solver: KaiwuSASolver,
    rng: np.random.Generator,
) -> tuple[np.ndarray, list[float], int]:
    correspondence = _initial_correspondence(source, anchor)
    energy_trace = [
        correspondence_energy(
            correspondence, source.geodesics, anchor.geodesics
        )
    ]
    candidate_count = 0

    for _ in range(steps):
        worst = select_worst_vertices(
            correspondence,
            source.geodesics,
            anchor.geodesics,
            nr_worst,
        )
        for cycles in build_cycle_lists(worst, rng):
            linear, quadratic = _two_shape_upper_qubo(
                correspondence, cycles, source, anchor
            )
            solve_result = solver.solve(linear, quadratic)
            correspondence = update_permutation(
                correspondence, cycles, solve_result.bits
            )
            candidate_count += solve_result.candidate_count

        energy_trace.append(
            correspondence_energy(
                correspondence, source.geodesics, anchor.geodesics
            )
        )

    return correspondence, energy_trace, candidate_count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Match multiple FAUST shapes to one fixed anchor with Kaiwu local SA"
    )
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=Path("results/anchor_batch"))
    parser.add_argument("--shape-ids", type=_shape_ids, required=True)
    parser.add_argument("--anchor-id", type=int, required=True)
    parser.add_argument("--nr-worst", type=int, default=4)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--reads", type=int, default=8)
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = ExperimentConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        shape_ids=args.shape_ids,
        nr_worst=args.nr_worst,
        steps=args.steps,
        reads=args.reads,
        sweeps=args.sweeps,
        seed=args.seed,
    )
    if args.anchor_id not in config.shape_ids:
        raise ValueError("anchor-id must be included in shape-ids")

    shapes = {
        shape_id: load_faust_shape(config.data_dir, shape_id)
        for shape_id in config.shape_ids
    }
    anchor = shapes[args.anchor_id]
    solver = KaiwuSASolver(config.reads, config.sweeps, config.seed)
    rng = np.random.default_rng(config.seed)
    thresholds = np.linspace(0.0, 0.1, 101)
    matches: dict[str, object] = {}
    all_errors: list[np.ndarray] = []
    total_candidates = 0

    for shape_id in config.shape_ids:
        if shape_id == args.anchor_id:
            continue
        correspondence, energy_trace, candidate_count = _match_to_anchor(
            shapes[shape_id],
            anchor,
            nr_worst=config.nr_worst,
            steps=config.steps,
            solver=solver,
            rng=rng,
        )
        errors = geodesic_errors(correspondence, anchor.geodesics)
        pck = pck_curve(errors, thresholds)
        all_errors.append(errors)
        total_candidates += candidate_count
        matches[str(shape_id)] = {
            "correspondence_to_anchor": correspondence.tolist(),
            "energy_trace": [float(value) for value in energy_trace],
            "initial_energy": float(energy_trace[0]),
            "final_energy": float(energy_trace[-1]),
            "pck_at_0.1": float(pck[-1]),
            "candidate_count": candidate_count,
        }
        print(
            f"shape={shape_id} anchor={args.anchor_id} "
            f"energy={energy_trace[-1]:.6f} pck@0.1={pck[-1]:.2f}%"
        )

    aggregate_errors = np.concatenate(all_errors)
    aggregate_pck = pck_curve(aggregate_errors, thresholds)
    payload = {
        "shape_ids": list(config.shape_ids),
        "anchor_shape_id": args.anchor_id,
        "target_shape_ids": [
            shape_id for shape_id in config.shape_ids if shape_id != args.anchor_id
        ],
        "solver_backend": solver.backend,
        "parameters": {
            "nr_worst": config.nr_worst,
            "steps": config.steps,
            "reads": config.reads,
            "sweeps": config.sweeps,
            "seed": config.seed,
        },
        "candidate_count": total_candidates,
        "pck_thresholds": thresholds.tolist(),
        "aggregate_pck": aggregate_pck.tolist(),
        "aggregate_pck_at_0.1": float(aggregate_pck[-1]),
        "matches": matches,
    }
    config.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = config.output_dir / "result.json"
    output_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(
        f"completed {len(matches)} matches with {solver.backend}; "
        f"aggregate_pck@0.1={aggregate_pck[-1]:.2f}%; output={output_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
