"""Kaiwu adapter for binary QUBO objectives.

The backend is Kaiwu's local classical simulated annealer.  No quantum or
remote solver is used here.
"""

from __future__ import annotations

from dataclasses import dataclass

import kaiwu as kw
import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class SolverResult:
    """The lowest-original-QUBO-energy candidate found by the backend."""

    bits: NDArray[np.int_]
    energy: float
    candidate_count: int


def _validate_qubo(
    linear: NDArray[np.floating], quadratic: NDArray[np.floating]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    linear_array = np.asarray(linear, dtype=float)
    quadratic_array = np.asarray(quadratic, dtype=float)
    if linear_array.ndim != 1:
        raise ValueError("linear coefficients must be one-dimensional")
    if quadratic_array.shape != (linear_array.size, linear_array.size):
        raise ValueError("quadratic coefficients must have shape (n, n)")
    if not np.all(np.isfinite(linear_array)) or not np.all(np.isfinite(quadratic_array)):
        raise ValueError("QUBO coefficients must be finite")
    return linear_array, quadratic_array


def qubo_energy(
    linear: NDArray[np.floating], quadratic: NDArray[np.floating], x: NDArray[np.integer]
) -> float:
    """Evaluate an upper-triangular QUBO at a binary vector.

    ``linear`` supplies the diagonal terms.  ``quadratic[i, j]`` supplies the
    coefficient of ``x[i] * x[j]`` only for ``i < j``; diagonal and lower
    triangular entries are ignored.
    """

    linear_array, quadratic_array = _validate_qubo(linear, quadratic)
    bits = np.asarray(x, dtype=int)
    if bits.shape != linear_array.shape:
        raise ValueError("binary vector must have the same length as linear")
    if not np.all((bits == 0) | (bits == 1)):
        raise ValueError("binary vector entries must be 0 or 1")
    upper_quadratic = np.triu(quadratic_array, k=1)
    return float(linear_array @ bits + bits @ upper_quadratic @ bits)


def decode_reference_spins(spins: NDArray[np.integer]) -> NDArray[np.int_]:
    """Decode Kaiwu spins relative to the final auxiliary reference spin."""

    spin_array = np.asarray(spins, dtype=int)
    if spin_array.ndim == 1:
        spin_array = spin_array[np.newaxis, :]
    if spin_array.ndim != 2 or spin_array.shape[1] < 2:
        raise ValueError("spins must be a row or rows with a reference spin")
    if not np.all((spin_array == -1) | (spin_array == 1)):
        raise ValueError("spins must be -1 or 1")
    reference = spin_array[:, -1:]
    return ((spin_array[:, :-1] * reference + 1) // 2).astype(int)


class KaiwuSASolver:
    """Solve QUBOs with Kaiwu's local classical simulated annealer."""

    backend = "Kaiwu local classical SA"

    def __init__(self, reads: int, sweeps: int, seed: int) -> None:
        if reads < 1:
            raise ValueError("reads must be at least one")
        if sweeps < 1:
            raise ValueError("sweeps must be at least one")
        self.reads = reads
        self.sweeps = sweeps
        self.seed = seed

    def solve(
        self, linear: NDArray[np.floating], quadratic: NDArray[np.floating]
    ) -> SolverResult:
        """Return the Kaiwu candidate with the best original QUBO energy."""

        linear_array, quadratic_array = _validate_qubo(linear, quadratic)
        if linear_array.size == 0:
            raise ValueError("QUBO must contain at least one variable")

        qubo_matrix = np.triu(quadratic_array, k=1)
        qubo_matrix[np.diag_indices_from(qubo_matrix)] = linear_array
        ising_matrix, _ = kw.conversion.qubo_matrix_to_ising_matrix(qubo_matrix)
        optimizer = kw.classical.SimulatedAnnealingOptimizer(
            iterations_per_t=self.sweeps,
            size_limit=self.reads,
            rand_seed=self.seed,
        )
        candidate_bits = decode_reference_spins(optimizer.solve(ising_matrix))
        energies = np.array(
            [qubo_energy(linear_array, quadratic_array, bits) for bits in candidate_bits]
        )
        best_index = int(np.argmin(energies))
        return SolverResult(
            bits=candidate_bits[best_index].copy(),
            energy=float(energies[best_index]),
            candidate_count=int(candidate_bits.shape[0]),
        )
