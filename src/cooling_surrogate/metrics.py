# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Per-case errors against the solver, and the intervals reported around them."""

from __future__ import annotations

from typing import Any

import numpy as np

from . import physics
from .data import Split
from .model import Prediction


def errors(pred: Prediction, truth: Split) -> dict[str, np.ndarray]:
    """One value per case."""
    case = physics.Case.from_params(truth.inputs)
    diff = pred.field - truth.field
    return {
        "t_cool_rel_error": np.abs(pred.t_cool - truth.t_cool) / truth.t_cool,
        "field_rmse_k": np.sqrt(np.mean(diff**2, axis=(1, 2))),
        "field_max_error_k": np.abs(diff).max(axis=(1, 2)),
        "heat_error_frac": np.abs(pred.heat - truth.heat).max(axis=1) / physics.removable_heat(case),
    }


def p95(values: np.ndarray, axis: int | None = None) -> np.ndarray:
    return np.asarray(np.percentile(values, 95, axis=axis))


def bootstrap(values: np.ndarray, stat: str, n_boot: int, seed: int, level: float = 0.95) -> dict[str, float]:
    """Point estimate and percentile-bootstrap interval of the mean or the 95th percentile."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    if stat == "mean":
        boots = np.mean(values[idx], axis=1)
        point = float(np.mean(values))
    elif stat == "p95":
        boots = p95(values[idx], axis=1)
        point = float(p95(values))
    else:
        raise ValueError(f"unknown bootstrap statistic {stat!r}")
    alpha = (1.0 - level) / 2.0
    return {
        "value": point,
        "low": float(np.quantile(boots, alpha)),
        "high": float(np.quantile(boots, 1.0 - alpha)),
    }


def summarise(errs: dict[str, np.ndarray], n_boot: int, seed: int) -> dict[str, Any]:
    return {
        "n": len(errs["t_cool_rel_error"]),
        "t_cool_rel_error_mean": bootstrap(errs["t_cool_rel_error"], "mean", n_boot, seed),
        "t_cool_rel_error_p95": bootstrap(errs["t_cool_rel_error"], "p95", n_boot, seed),
        "field_rmse_k_mean": bootstrap(errs["field_rmse_k"], "mean", n_boot, seed),
        "field_max_error_k_p95": bootstrap(errs["field_max_error_k"], "p95", n_boot, seed),
        "heat_error_frac_mean": bootstrap(errs["heat_error_frac"], "mean", n_boot, seed),
    }
