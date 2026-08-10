"""FAUST-only three-shape matching pipeline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.optimize import linear_sum_assignment

from .config import ExperimentConfig
from .data import FaustShape, load_faust_shape
from .matching import build_combined_qubo, build_cycle_lists, select_worst_vertices, update_permutation
from .metrics import correspondence_energy, geodesic_errors, pck_curve
from .qubo import build_three_shape_qubo, build_two_shape_qubo
from .solver import KaiwuSASolver


@dataclass(frozen=True)
class RunResult:
    """Serializable results from one FAUST triplet matching run."""

    shape_ids: tuple[int, int, int]
    anchor_shape_id: int
    correspondences_to_anchor: dict[int, NDArray[np.int_]]
    energy_trace: tuple[float, ...]
    pck_thresholds: NDArray[np.float64]
    pck: NDArray[np.float64]
    candidate_count: int
    solver_backend: str


class MatchingPipeline:
    """Initialize and iteratively improve a cycle-consistent FAUST triplet."""

    def __init__(self, config: ExperimentConfig, solver: KaiwuSASolver) -> None:
        if len(config.shape_ids) != 3:
            raise ValueError("MatchingPipeline requires exactly three FAUST shape IDs")
        self.config = config
        self.solver = solver

    def run(self) -> RunResult:
        """Execute the configured three-shape schedule and persist JSON output."""

        shapes = [load_faust_shape(self.config.data_dir, shape_id) for shape_id in self.config.shape_ids]
        anchor_index, correspondences = self._initial_correspondences(shapes)
        other_indices = [index for index in range(3) if index != anchor_index]
        x_index, z_index = other_indices
        p_xy = correspondences[x_index]
        p_zy = correspondences[z_index]
        p_yz = _invert_permutation(p_zy)
        rng = np.random.default_rng(self.config.seed)
        energy_trace: list[float] = []
        candidate_count = 0

        for _ in range(self.config.steps):
            for phase in range(3):
                worst_xy, worst_yz = _select_triplet_vertices(
                    phase,
                    p_xy,
                    p_yz,
                    shapes[x_index].geodesics,
                    shapes[anchor_index].geodesics,
                    shapes[z_index].geodesics,
                    self.config.nr_worst,
                )
                cycles_xy = build_cycle_lists(worst_xy, rng)
                cycles_yz = build_cycle_lists(worst_yz, rng)
                p_xy, p_yz, candidates = self._solve_cycle_schedule(
                    p_xy,
                    p_yz,
                    cycles_xy,
                    cycles_yz,
                    shapes[x_index].geodesics,
                    shapes[anchor_index].geodesics,
                    shapes[z_index].geodesics,
                )
                candidate_count += candidates

            correspondences[x_index] = p_xy
            correspondences[z_index] = _invert_permutation(p_yz)
            energy_trace.append(
                self._total_anchor_energy(correspondences, shapes, anchor_index)
            )

        result = self._make_result(
            correspondences,
            shapes,
            anchor_index,
            energy_trace,
            candidate_count,
        )
        self._write_output(result)
        return result

    def _initial_correspondences(
        self, shapes: list[FaustShape]
    ) -> tuple[int, dict[int, NDArray[np.int_]]]:
        scores: list[float] = []
        candidate_maps: list[dict[int, NDArray[np.int_]]] = []
        for anchor_index in range(3):
            mappings = {anchor_index: np.arange(shapes[anchor_index].geodesics.shape[0], dtype=int)}
            score = 0.0
            for source_index in range(3):
                if source_index == anchor_index:
                    continue
                mapping = _descriptor_correspondence(
                    shapes[source_index].hks, shapes[anchor_index].hks
                )
                mappings[source_index] = mapping
                score += correspondence_energy(
                    mapping,
                    shapes[source_index].geodesics,
                    shapes[anchor_index].geodesics,
                )
            scores.append(score)
            candidate_maps.append(mappings)
        anchor_index = int(np.argmin(scores))
        return anchor_index, candidate_maps[anchor_index]

    def _solve_cycle_schedule(
        self,
        p_xy: NDArray[np.int_],
        p_yz: NDArray[np.int_],
        cycles_xy: NDArray[np.int_],
        cycles_yz: NDArray[np.int_],
        geodesics_x: NDArray[np.floating],
        geodesics_y: NDArray[np.floating],
        geodesics_z: NDArray[np.floating],
    ) -> tuple[NDArray[np.int_], NDArray[np.int_], int]:
        candidates = 0
        for cycle_xy, cycle_yz in zip(cycles_xy, cycles_yz):
            two_xy, linear_xy = build_two_shape_qubo(
                p_xy, cycle_xy, geodesics_x, geodesics_y
            )
            two_yz, linear_yz = build_two_shape_qubo(
                p_yz, cycle_yz, geodesics_y, geodesics_z
            )
            alpha_bias, beta_bias, alpha_block, beta_block, cross = build_three_shape_qubo(
                p_xy, p_yz, cycle_xy, cycle_yz, geodesics_x, geodesics_z
            )
            alpha_linear = alpha_bias + np.diag(alpha_block) + np.diag(two_xy) + linear_xy
            beta_linear = beta_bias + np.diag(beta_block) + np.diag(two_yz) + linear_yz
            linear, quadratic = build_combined_qubo(
                alpha_linear=alpha_linear,
                beta_linear=beta_linear,
                alpha_quadratic=alpha_block + two_xy,
                beta_quadratic=beta_block + two_yz,
                alpha_beta=cross,
            )
            solve_result = self.solver.solve(linear, quadratic)
            dimension = cycle_xy.shape[0]
            p_xy = update_permutation(p_xy, cycle_xy, solve_result.bits[:dimension])
            p_yz = update_permutation(p_yz, cycle_yz, solve_result.bits[dimension:])
            candidates += solve_result.candidate_count
        return p_xy, p_yz, candidates

    @staticmethod
    def _total_anchor_energy(
        correspondences: dict[int, NDArray[np.int_]],
        shapes: list[FaustShape],
        anchor_index: int,
    ) -> float:
        return float(
            sum(
                correspondence_energy(
                    correspondences[index],
                    shapes[index].geodesics,
                    shapes[anchor_index].geodesics,
                )
                for index in range(3)
                if index != anchor_index
            )
        )

    def _make_result(
        self,
        correspondences: dict[int, NDArray[np.int_]],
        shapes: list[FaustShape],
        anchor_index: int,
        energy_trace: list[float],
        candidate_count: int,
    ) -> RunResult:
        errors = np.concatenate(
            [
                geodesic_errors(correspondences[index], shapes[anchor_index].geodesics)
                for index in range(3)
                if index != anchor_index
            ]
        )
        thresholds = np.linspace(0.0, 0.1, 101)
        return RunResult(
            shape_ids=tuple(self.config.shape_ids),
            anchor_shape_id=self.config.shape_ids[anchor_index],
            correspondences_to_anchor={
                self.config.shape_ids[index]: correspondence.copy()
                for index, correspondence in correspondences.items()
            },
            energy_trace=tuple(float(value) for value in energy_trace),
            pck_thresholds=thresholds,
            pck=pck_curve(errors, thresholds),
            candidate_count=candidate_count,
            solver_backend=self.solver.backend,
        )

    def _write_output(self, result: RunResult) -> None:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {
            "config": {
                key: str(value) if isinstance(value, Path) else list(value) if isinstance(value, tuple) else value
                for key, value in asdict(self.config).items()
            },
            "solver_backend": self.solver.backend,
        }
        payload = {
            "shape_ids": list(result.shape_ids),
            "anchor_shape_id": result.anchor_shape_id,
            "solver_backend": result.solver_backend,
            "candidate_count": result.candidate_count,
            "energy_trace": list(result.energy_trace),
            "final_energy": result.energy_trace[-1] if result.energy_trace else None,
            "correspondences_to_anchor": {
                str(shape_id): correspondence.tolist()
                for shape_id, correspondence in result.correspondences_to_anchor.items()
            },
            "pck_thresholds": result.pck_thresholds.tolist(),
            "pck": result.pck.tolist(),
        }
        trace = [
            {"iteration": iteration, "anchor_energy": energy}
            for iteration, energy in enumerate(result.energy_trace)
        ]
        _write_json(self.config.output_dir / "manifest.json", manifest)
        _write_json(self.config.output_dir / "result.json", payload)
        _write_json(self.config.output_dir / "iteration_trace.json", trace)


def _descriptor_correspondence(
    source_descriptors: NDArray[np.floating], target_descriptors: NDArray[np.floating]
) -> NDArray[np.int_]:
    rows, columns = linear_sum_assignment(
        -np.asarray(source_descriptors, dtype=float)
        @ np.asarray(target_descriptors, dtype=float).T
    )
    if not np.array_equal(rows, np.arange(rows.size)):
        raise ValueError("descriptor assignment did not cover source vertices")
    return columns.astype(int)


def _invert_permutation(permutation: NDArray[np.integer]) -> NDArray[np.int_]:
    current = np.asarray(permutation, dtype=int)
    inverse = np.empty_like(current)
    inverse[current] = np.arange(current.size)
    return inverse


def _select_triplet_vertices(
    phase: int,
    p_xy: NDArray[np.int_],
    p_yz: NDArray[np.int_],
    geodesics_x: NDArray[np.floating],
    geodesics_y: NDArray[np.floating],
    geodesics_z: NDArray[np.floating],
    count: int,
) -> tuple[NDArray[np.int_], NDArray[np.int_]]:
    if phase == 0:
        worst_xy = select_worst_vertices(p_xy, geodesics_x, geodesics_y, count)
        return worst_xy, p_xy[worst_xy]
    if phase == 1:
        worst_yz = select_worst_vertices(p_yz, geodesics_y, geodesics_z, count)
        return _invert_permutation(p_xy)[worst_yz], worst_yz
    if phase == 2:
        p_xz = p_yz[p_xy]
        worst_xy = select_worst_vertices(p_xz, geodesics_x, geodesics_z, count)
        return worst_xy, p_xy[worst_xy]
    raise ValueError("phase must be 0, 1, or 2")


def _write_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
