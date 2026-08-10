"""Metrics for FAUST correspondence quality."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def _permutation(correspondence: NDArray[np.integer]) -> NDArray[np.int_]:
    array = np.asarray(correspondence, dtype=int)
    if array.ndim == 1:
        permutation = array
    elif array.ndim == 2 and array.shape[1] == 2:
        order = np.argsort(array[:, 0], kind="stable")
        expected = np.arange(array.shape[0])
        if not np.array_equal(array[order, 0], expected):
            raise ValueError("correspondence rows must contain every source vertex once")
        permutation = array[order, 1]
    else:
        raise ValueError("correspondence must be a permutation vector or an (n, 2) array")
    if permutation.size == 0:
        raise ValueError("correspondence must not be empty")
    if np.any(permutation < 0) or not np.array_equal(
        np.sort(permutation), np.arange(permutation.size)
    ):
        raise ValueError("correspondence must be a permutation")
    return permutation


def _validate_geodesics(
    source_geodesics: NDArray[np.floating], target_geodesics: NDArray[np.floating], n: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    source = np.asarray(source_geodesics, dtype=float)
    target = np.asarray(target_geodesics, dtype=float)
    if source.shape != (n, n) or target.shape != (n, n):
        raise ValueError("geodesic matrices must both have shape (n, n)")
    return source, target


def correspondence_energy(
    correspondence: NDArray[np.integer],
    source_geodesics: NDArray[np.floating],
    target_geodesics: NDArray[np.floating],
) -> float:
    """Return the original pairwise distortion score for a correspondence."""
    permutation = _permutation(correspondence)
    source, target = _validate_geodesics(
        source_geodesics, target_geodesics, permutation.size
    )
    difference = np.abs(source - target[np.ix_(permutation, permutation)])
    return float(np.sum(np.triu(difference, k=1)) * 2.0)


def geodesic_errors(
    correspondence: NDArray[np.integer], target_geodesics: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Return normalized ground-truth geodesic error per source vertex."""
    permutation = _permutation(correspondence)
    target = np.asarray(target_geodesics, dtype=float)
    if target.shape != (permutation.size, permutation.size):
        raise ValueError("target geodesics must have shape (n, n)")
    maximum = float(np.max(target))
    if maximum <= 0.0:
        raise ValueError("target geodesics must have a positive maximum")
    return target[permutation, np.arange(permutation.size)] / maximum


def pck_curve(
    normalized_errors: NDArray[np.floating], thresholds: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Return standard PCK percentages at each normalized threshold."""
    errors = np.asarray(normalized_errors, dtype=float)
    bins = np.asarray(thresholds, dtype=float)
    if errors.ndim != 1 or errors.size == 0:
        raise ValueError("normalized_errors must be a non-empty vector")
    if bins.ndim != 1 or bins.size == 0 or np.any(np.diff(bins) < 0):
        raise ValueError("thresholds must be a non-empty sorted vector")
    return np.array(
        [100.0 * np.mean(errors <= threshold) for threshold in bins], dtype=float
    )


def legacy_pck_curve(
    normalized_errors: NDArray[np.floating], bins: NDArray[np.floating]
) -> NDArray[np.float64]:
    """Reproduce the original interval-bin PCK convention for old comparisons.

    The legacy helper assigns errors to ``[bins[i], bins[i + 1])`` before
    accumulating and normalizing to 100.  New experiments should use
    :func:`pck_curve`, whose threshold semantics are conventional and retain
    errors beyond the last reported threshold.
    """
    errors = np.asarray(normalized_errors, dtype=float)
    edges = np.asarray(bins, dtype=float)
    if errors.ndim != 1 or errors.size == 0:
        raise ValueError("normalized_errors must be a non-empty vector")
    if edges.ndim != 1 or edges.size == 0 or np.any(np.diff(edges) < 0):
        raise ValueError("bins must be a non-empty sorted vector")
    counts = np.zeros(edges.size, dtype=float)
    for index in range(edges.size - 1):
        counts[index] = np.count_nonzero(
            (errors >= edges[index]) & (errors < edges[index + 1])
        )
    cumulative = np.cumsum(counts)
    if cumulative[-1] == 0.0:
        return cumulative
    return 100.0 * cumulative / cumulative[-1]
