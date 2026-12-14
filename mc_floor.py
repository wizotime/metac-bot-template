"""Minimum probability per option for multiple-choice forecasts (approved 2026-12-14).

Every option in the FINAL multiple-choice forecast gets at least about
MC_MIN_PROB (default 0.04). Options below the floor are raised to the floor and
the excess mass is taken proportionally from the options above it, so the
probabilities still sum to 1 and every option stays >= floor afterwards.
Forecasts where every option is already >= floor are left unchanged.

With many options the floor shrinks automatically: floor = min(MC_MIN_PROB, 0.5 / n).
Set MC_MIN_PROB=0 to turn the floor off.
"""
from __future__ import annotations

import logging
import os

logger = logging.getLogger(__name__)

DEFAULT_MC_MIN_PROB = 0.04
MAX_TOTAL_FLOOR_MASS = 0.5


def mc_min_prob_from_env() -> float:
    raw = os.getenv("MC_MIN_PROB", str(DEFAULT_MC_MIN_PROB))
    try:
        val = float(raw)
    except (TypeError, ValueError):
        logger.warning(f"Invalid MC_MIN_PROB={raw!r}; using {DEFAULT_MC_MIN_PROB}")
        return DEFAULT_MC_MIN_PROB
    if not 0.0 <= val < 1.0:
        logger.warning(f"MC_MIN_PROB={raw!r} out of range [0, 1); using {DEFAULT_MC_MIN_PROB}")
        return DEFAULT_MC_MIN_PROB
    return val


def effective_mc_floor(n: int, floor: float) -> float:
    if n <= 0:
        return 0.0
    return max(0.0, min(float(floor), MAX_TOTAL_FLOOR_MASS / n))


def apply_mc_floor(probs: dict[str, float], floor: float) -> dict[str, float]:
    """Return a copy of probs with every option >= effective floor and sum 1."""
    n = len(probs)
    if n == 0:
        return dict(probs)
    f = effective_mc_floor(n, floor)
    p = {k: max(0.0, float(v)) for k, v in probs.items()}
    total = sum(p.values())
    p = {k: v / total for k, v in p.items()} if total > 0 else {k: 1.0 / n for k in p}
    if f <= 0 or all(v >= f - 1e-12 for v in p.values()):
        return p

    fixed: set[str] = set()
    for _ in range(n + 1):
        low = {k for k in p if k not in fixed and p[k] < f - 1e-15}
        if not low:
            break
        fixed |= low
        for k in low:
            p[k] = f
        free = [k for k in p if k not in fixed]
        remaining = 1.0 - f * len(fixed)
        s = sum(p[k] for k in free)
        if not free:
            break
        if s <= 0:
            for k in free:
                p[k] = remaining / len(free)
        else:
            for k in free:
                p[k] = p[k] * remaining / s
    # floating point clean-up
    diff = 1.0 - sum(p.values())
    if abs(diff) > 0:
        top = max(p, key=p.get)
        p[top] += diff
    return p
