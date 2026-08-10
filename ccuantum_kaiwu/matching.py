"""Pure matching primitives independent of the solver backend."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .metrics import _permutation, _validate_geodesics


def select_worst_vertices(
    correspondence: NDArray[np.integer],
    source_geodesics: NDArray[np.floating],
    target_geodesics: NDArray[np.floating],
    count: int,
) -> NDArray[np.int_]:
    """Select vertices with largest per-vertex pairwise metric distortion."""
    permutation = _permutation(correspondence)
    if isinstance(count, bool) or not isinstance(count, int):
        raise ValueError("count must be an integer")
    if count < 1 or count > permutation.size:
        raise ValueError("count must be between one and the vertex count")
    source, target = _validate_geodesics(
        source_geodesics, target_geodesics, permutation.size
    )
    distortion = np.abs(source - target[np.ix_(permutation, permutation)])
    scores = np.sum(distortion, axis=1)
    return np.argsort(-scores, kind="stable")[:count].astype(int)


def build_cycle_lists(
    worst_vertices: NDArray[np.integer], rng: np.random.Generator
) -> NDArray[np.int_]:
    """Construct the pair-cycle schedule used by the original implementation."""
    vertices = np.asarray(worst_vertices, dtype=int)
    if vertices.ndim != 1 or vertices.size < 2 or vertices.size % 2:
        raise ValueError("worst_vertices must be a one-dimensional even-sized vector")
    if np.unique(vertices).size != vertices.size:
        raise ValueError("worst_vertices must be unique")
    pairs = rng.permutation(vertices.reshape(-1, 2))
    schedule = np.empty((vertices.size - 1, pairs.shape[0], 2), dtype=int)
    schedule[0] = pairs
    current = pairs
    for index in range(1, vertices.size - 1):
        current = _next_cycles(current)
        schedule[index] = current
    return schedule


def _next_cycles(cycles: NDArray[np.integer]) -> NDArray[np.int_]:
    result = np.empty_like(cycles, dtype=int)
    result[0] = (cycles[0, 0], cycles[1, 1])
    if cycles.shape[0] == 2:
        result[1] = (cycles[0, 1], cycles[1, 0])
        return result
    result[1] = (cycles[0, 1], cycles[2, 1])
    for index in range(2, cycles.shape[0] - 1):
        result[index] = (cycles[index - 1, 0], cycles[index + 1, 1])
    result[-1] = (cycles[-2, 0], cycles[-1, 0])
    return result


def update_permutation(
    permutation: NDArray[np.integer],
    cycles: NDArray[np.integer],
    decisions: NDArray[np.integer],
) -> NDArray[np.int_]:
    """Apply selected binary cycles without mutating the supplied permutation."""
    current = _permutation(permutation)
    cycle_array = np.asarray(cycles, dtype=int)
    bits = np.asarray(decisions, dtype=int)
    if cycle_array.ndim != 2 or cycle_array.shape[1] < 2:
        raise ValueError("cycles must have shape (m, cycle_length) with cycle_length >= 2")
    if bits.shape != (cycle_array.shape[0],) or not np.all((bits == 0) | (bits == 1)):
        raise ValueError("decisions must be one binary value per cycle")
    if np.any(cycle_array < 0) or np.any(cycle_array >= current.size):
        raise ValueError("cycle vertices must index the permutation")
    updated = current.copy()
    for cycle, decision in zip(cycle_array, bits):
        if decision:
            updated[cycle] = current[np.roll(cycle, -1)]
    return updated


def build_combined_qubo(
    *,
    alpha_linear: NDArray[np.floating],
    beta_linear: NDArray[np.floating],
    alpha_quadratic: NDArray[np.floating],
    beta_quadratic: NDArray[np.floating],
    alpha_beta: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Combine original QUBO blocks into linear and strictly-upper terms."""
    alpha_bias = np.asarray(alpha_linear, dtype=float)
    beta_bias = np.asarray(beta_linear, dtype=float)
    alpha_block = np.asarray(alpha_quadratic, dtype=float)
    beta_block = np.asarray(beta_quadratic, dtype=float)
    cross = np.asarray(alpha_beta, dtype=float)
    alpha_size, beta_size = alpha_bias.size, beta_bias.size
    if (
        alpha_bias.ndim != 1
        or beta_bias.ndim != 1
        or alpha_block.shape != (alpha_size, alpha_size)
        or beta_block.shape != (beta_size, beta_size)
        or cross.shape != (alpha_size, beta_size)
    ):
        raise ValueError("QUBO block dimensions do not match their linear terms")
    linear = np.concatenate((alpha_bias, beta_bias)).astype(float, copy=True)
    quadratic = np.zeros((alpha_size + beta_size, alpha_size + beta_size), dtype=float)
    for row in range(alpha_size):
        for col in range(row + 1, alpha_size):
            quadratic[row, col] = alpha_block[row, col] + alpha_block[col, row]
    for row in range(beta_size):
        for col in range(row + 1, beta_size):
            quadratic[alpha_size + row, alpha_size + col] = (
                beta_block[row, col] + beta_block[col, row]
            )
    quadratic[:alpha_size, alpha_size:] = cross
    return linear, quadratic
