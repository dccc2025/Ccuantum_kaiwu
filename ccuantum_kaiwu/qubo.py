"""QUBO construction for the CCuantuMM cycle moves."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


_SIGNS = np.array([-1.0, 1.0, 1.0, -1.0])


def _cycle_indices(cycle: NDArray[np.integer], permutation: NDArray[np.integer]) -> NDArray[np.int_]:
    first, second = int(cycle[0]), int(cycle[1])
    return np.array(
        [[first, permutation[first]], [first, permutation[second]],
         [second, permutation[first]], [second, permutation[second]]],
        dtype=int,
    )


def _two_cycle_pair(first_cycle, second_cycle, permutation, source, target) -> float:
    first = _cycle_indices(first_cycle, permutation)
    second = _cycle_indices(second_cycle, permutation)
    value = 0.0
    for first_index, (source_first, target_first) in enumerate(first):
        for second_index, (source_second, target_second) in enumerate(second):
            value += _SIGNS[first_index] * _SIGNS[second_index] * abs(
                source[source_first, source_second] - target[target_first, target_second]
            )
    return value


def _two_base_cycle(cycle, permutation, source, target) -> float:
    indices = _cycle_indices(cycle, permutation)
    value = 0.0
    for source_index, target_index in enumerate(permutation):
        for cycle_index, (cycle_source, cycle_target) in enumerate(indices):
            value += _SIGNS[cycle_index] * abs(
                source[cycle_source, source_index] - target[cycle_target, target_index]
            )
            value += _SIGNS[cycle_index] * abs(
                source[source_index, cycle_source] - target[target_index, cycle_target]
            )
    return value


def build_two_shape_qubo(
    permutation: NDArray[np.integer],
    cycle_list: NDArray[np.integer],
    source_geodesics: NDArray[np.floating],
    target_geodesics: NDArray[np.floating],
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return original two-shape quadratic and linear QUBO terms."""
    cycles = np.asarray(cycle_list, dtype=int)
    current = np.asarray(permutation, dtype=int)
    dimension = cycles.shape[0]
    quadratic = np.zeros((dimension, dimension), dtype=float)
    linear = np.zeros(dimension, dtype=float)
    for row, first_cycle in enumerate(cycles):
        linear[row] = _two_base_cycle(
            first_cycle, current, source_geodesics, target_geodesics
        )
        for column, second_cycle in enumerate(cycles):
            quadratic[row, column] = _two_cycle_pair(
                first_cycle, second_cycle, current, source_geodesics, target_geodesics
            )
    return quadratic, linear


def _compose(first: NDArray[np.integer], second: NDArray[np.integer]) -> NDArray[np.int_]:
    return np.asarray(second, dtype=int)[np.asarray(first, dtype=int)]


def _p1cj(cycle, first, second) -> NDArray[np.int_]:
    left, right = int(cycle[0]), int(cycle[1])
    inverse = np.empty_like(first)
    inverse[first] = np.arange(first.size)
    return np.array(
        [[inverse[left], second[left]], [inverse[left], second[right]],
         [inverse[right], second[left]], [inverse[right], second[right]]],
        dtype=int,
    )


def _cip2(cycle, composed) -> NDArray[np.int_]:
    left, right = int(cycle[0]), int(cycle[1])
    return np.array(
        [[left, composed[left]], [left, composed[right]],
         [right, composed[left]], [right, composed[right]]],
        dtype=int,
    )


def _c1c2(first_cycle, second_cycle, first, second):
    second_left, second_right = int(second_cycle[0]), int(second_cycle[1])
    target_left, target_right = second[second_left], second[second_right]
    first_left, first_right = int(first_cycle[0]), int(first_cycle[1])
    mapped_left, mapped_right = first[first_left], first[first_right]
    coefficients = np.array(
        [[first_left, target_left], [first_left, target_right],
         [first_right, target_left], [first_right, target_right]],
        dtype=int,
    )
    if (mapped_left in (second_left, second_right)) and (mapped_right in (second_left, second_right)):
        signs = np.array([-2.0, 2.0, 2.0, -2.0])
    elif mapped_left == second_left:
        signs = np.array([1.0, -1.0, -1.0, 1.0])
    elif mapped_right == second_left:
        signs = _SIGNS.copy()
    elif mapped_left == second_right:
        signs = _SIGNS.copy()
    elif mapped_right == second_right:
        signs = np.array([1.0, -1.0, -1.0, 1.0])
    else:
        signs = np.zeros(4)
    return coefficients, signs


def _base_cycle_value(coefficients, signs, composed, source, target) -> float:
    value = 0.0
    for source_index, target_index in enumerate(composed):
        for coefficient, (cycle_source, cycle_target) in zip(signs, coefficients):
            value += coefficient * abs(source[cycle_source, source_index] - target[cycle_target, target_index])
            value += coefficient * abs(source[source_index, cycle_source] - target[target_index, cycle_target])
    return value


def _pair_value(first_coefficients, first_signs, second_coefficients, second_signs, source, target, symmetric=False) -> float:
    value = 0.0
    for first_sign, (source_first, target_first) in zip(first_signs, first_coefficients):
        for second_sign, (source_second, target_second) in zip(second_signs, second_coefficients):
            value += first_sign * second_sign * abs(
                source[source_first, source_second] - target[target_first, target_second]
            )
            if symmetric:
                value += first_sign * second_sign * abs(
                    source[source_second, source_first] - target[target_second, target_first]
                )
    return value


def build_three_shape_qubo(
    first_permutation: NDArray[np.integer],
    second_permutation: NDArray[np.integer],
    first_cycles: NDArray[np.integer],
    second_cycles: NDArray[np.integer],
    source_geodesics: NDArray[np.floating],
    target_geodesics: NDArray[np.floating],
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64],
    NDArray[np.float64], NDArray[np.float64],
]:
    """Return original alpha, beta, and cross terms for the three-shape QUBO."""
    first = np.asarray(first_permutation, dtype=int)
    second = np.asarray(second_permutation, dtype=int)
    composed = _compose(first, second)
    alpha_cycles = np.asarray(first_cycles, dtype=int)
    beta_cycles = np.asarray(second_cycles, dtype=int)
    alpha_size, beta_size = alpha_cycles.shape[0], beta_cycles.shape[0]
    alpha_bias = np.zeros(alpha_size)
    beta_bias = np.zeros(beta_size)
    alpha_block = np.zeros((alpha_size, alpha_size))
    beta_block = np.zeros((beta_size, beta_size))
    cross = np.zeros((alpha_size, beta_size))
    alpha_cip2 = [_cip2(cycle, composed) for cycle in alpha_cycles]
    beta_p1cj = [_p1cj(cycle, first, second) for cycle in beta_cycles]
    for alpha_index, alpha_cycle in enumerate(alpha_cycles):
        alpha_coefficients = alpha_cip2[alpha_index]
        alpha_bias[alpha_index] = _base_cycle_value(
            alpha_coefficients, _SIGNS, composed, source_geodesics, target_geodesics
        )
        for second_alpha_index in range(alpha_size):
            alpha_block[alpha_index, second_alpha_index] = _pair_value(
                alpha_coefficients, _SIGNS, alpha_cip2[second_alpha_index], _SIGNS,
                source_geodesics, target_geodesics,
            )
        for beta_index, beta_cycle in enumerate(beta_cycles):
            beta_coefficients = beta_p1cj[beta_index]
            mixed_coefficients, mixed_signs = _c1c2(alpha_cycle, beta_cycle, first, second)
            cross[alpha_index, beta_index] = (
                _pair_value(beta_coefficients, _SIGNS, alpha_coefficients, _SIGNS, source_geodesics, target_geodesics)
                + _pair_value(alpha_coefficients, _SIGNS, beta_coefficients, _SIGNS, source_geodesics, target_geodesics)
                + _base_cycle_value(mixed_coefficients, mixed_signs, composed, source_geodesics, target_geodesics)
                + _pair_value(mixed_coefficients, mixed_signs, alpha_coefficients, _SIGNS, source_geodesics, target_geodesics, symmetric=True)
                + _pair_value(mixed_coefficients, mixed_signs, beta_coefficients, _SIGNS, source_geodesics, target_geodesics, symmetric=True)
                + _pair_value(mixed_coefficients, mixed_signs, mixed_coefficients, mixed_signs, source_geodesics, target_geodesics)
            )
    for beta_index, beta_coefficients in enumerate(beta_p1cj):
        beta_bias[beta_index] = _base_cycle_value(
            beta_coefficients, _SIGNS, composed, source_geodesics, target_geodesics
        )
        for second_beta_index in range(beta_size):
            beta_block[beta_index, second_beta_index] = _pair_value(
                beta_coefficients, _SIGNS, beta_p1cj[second_beta_index], _SIGNS,
                source_geodesics, target_geodesics,
            )
    return alpha_bias, beta_bias, alpha_block, beta_block, cross
