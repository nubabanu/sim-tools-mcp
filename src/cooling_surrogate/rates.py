# SPDX-License-Identifier: Apache-2.0
# Copyright (c) 2026 Zuhal Karadavut

"""Interval for a violation rate. Kept free of the model stack so a recorded gate can be re-judged."""

from __future__ import annotations

import numpy as np
from scipy.stats import norm


def wilson(failures: int, n: int, level: float = 0.95) -> dict[str, float | int]:
    """Wilson score interval for a rate (here: the share of cases that violate a check)."""
    z = float(norm.ppf(1.0 - (1.0 - level) / 2.0))
    p = failures / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"value": p, "low": float(max(0.0, centre - half)), "high": float(min(1.0, centre + half)), "n": n}
