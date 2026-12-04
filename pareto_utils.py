"""Composition constraints, rounding and Pareto hypervolume utilities."""

import numpy as np


HV_REFERENCE = (100.0, 0.0)
COMPOSITION_SUM_TOLERANCE = 0.001
COMPOSITION_SUM_EPSILON = 1e-7  # Float32 accumulation at the inclusive endpoints.


def composition_sum_constraint(composition):
    """Signed violation in fraction units; <= 0 accepts 99.9%-100.1%."""
    total = np.asarray(composition, dtype=float).sum(axis=-1)
    return np.abs(total - 1.0) - COMPOSITION_SUM_TOLERANCE - COMPOSITION_SUM_EPSILON


def composition_sum_feasible(composition):
    return composition_sum_constraint(composition) <= 0


def round_predictions(values):
    """Round generated objective values, leaving measured labels untouched."""
    return np.round(np.asarray(values, dtype=float), 1)


def round_compositions(physical, element_count=8):
    """Round percentage compositions to 0.1%; retain process precision."""
    values = np.asarray(physical, dtype=float).copy()
    values[..., :element_count] = np.round(values[..., :element_count] * 100.0, 1) / 100.0
    return values


def dominates(a, b):
    """Minimize hysteresis and maximize positive enthalpy magnitude."""
    return (a[0] <= b[0] and a[1] >= b[1]) and (a[0] < b[0] or a[1] > b[1])


def hypervolume_2d(points, reference=HV_REFERENCE):
    """Exact area for minimum hysteresis and maximum enthalpy magnitude.

    The reference uses physical coordinates: high hysteresis, low enthalpy.
    """
    values = np.asarray(points, dtype=float).reshape(-1, 2)
    reference = np.asarray(reference, dtype=float)
    if reference.shape != (2,) or not np.isfinite(reference).all():
        raise ValueError("HV reference must contain two finite values")
    if not np.isfinite(values).all():
        raise ValueError("HV objectives must be finite")
    values = values * np.array([1.0, -1.0])
    reference = reference * np.array([1.0, -1.0])
    values = values[np.all(values < reference, axis=1)]
    previous_y = reference[1]
    area = 0.0
    # Sorting also handles dominated points and duplicates without double counting.
    for x, y in values[np.argsort(values[:, 0])]:
        if y < previous_y:
            area += (reference[0] - x) * (previous_y - y)
            previous_y = y
    return float(area)


def hvi_values(initial_actual, candidates):
    """Absolute improvement against measured initial labels; never normalized."""
    initial = np.asarray(initial_actual, dtype=float).reshape(-1, 2)
    candidates = round_predictions(candidates).reshape(-1, 2)
    initial_hv = hypervolume_2d(initial)
    union_hv = hypervolume_2d(np.vstack([initial, candidates]))
    return {
        "hv_initial": initial_hv,
        "hv_union": union_hv,
        "hv_improvement": union_hv - initial_hv,
    }
