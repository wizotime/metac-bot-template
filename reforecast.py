"""Weekly (or cadence) reforecasts of questions this bot already forecasted.

All OFF unless REFORECAST_ENABLED=1. Age and close-time are read from the
Metaculus question object (my_forecasts.latest.start_time via
timestamp_of_my_last_forecast, scheduled_close_time via close_time) — never
from local state.

Env flags:

REFORECAST_ENABLED=1           Turn on selection of due reforecasts.
REFORECAST_AGE_DAYS=7          Minimum age of our last forecast.
REFORECAST_MIN_HOURS_TO_CLOSE=48  Skip if the question closes sooner than this.
REFORECAST_MAX_PER_RUN=2       Cap due reforecasts per tournament per run.
REFORECAST_BUDGET_SHARE=0.85   Skip reforecasts once month spend >= share * cap.
                               New (never forecasted) questions are not gated.

Note on FutureEval / MiniBench: those questions almost always close (and lock
the spot score) about 3 hours after opening, so a 7-day rule will rarely select
any. Market Pulse keeps its own shorter cadence; the Cup already reforecasts
every 2 days in a separate workflow.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

logger = logging.getLogger(__name__)


def _env_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


def _env_float(name: str, default: float) -> float:
    val = os.getenv(name)
    if val is None or val.strip() == "":
        return default
    try:
        return float(val)
    except ValueError:
        logger.warning(f"Invalid float for {name}={val!r}; using {default}")
        return default


def _env_int(name: str, default: int) -> int:
    return int(_env_float(name, float(default)))


@dataclass(frozen=True)
class ReforecastConfig:
    enabled: bool = False
    age_days: float = 7.0
    min_hours_to_close: float = 48.0
    max_per_run: int = 2
    budget_share: float = 0.85

    @classmethod
    def from_env(cls) -> "ReforecastConfig":
        d = cls()
        return cls(
            enabled=_env_bool("REFORECAST_ENABLED", d.enabled),
            age_days=max(0.0, _env_float("REFORECAST_AGE_DAYS", d.age_days)),
            min_hours_to_close=max(
                0.0, _env_float("REFORECAST_MIN_HOURS_TO_CLOSE", d.min_hours_to_close)
            ),
            max_per_run=max(0, _env_int("REFORECAST_MAX_PER_RUN", d.max_per_run)),
            budget_share=min(
                1.0, max(0.0, _env_float("REFORECAST_BUDGET_SHARE", d.budget_share))
            ),
        )


def _aware(dt: datetime | None) -> datetime | None:
    if dt is None:
        return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt


def last_forecast_time(question: Any) -> datetime | None:
    """Our most recent forecast time from the Metaculus API payload."""
    try:
        ts = question.timestamp_of_my_last_forecast
    except Exception:
        ts = None
    if ts is not None:
        return _aware(ts)
    # Fallback if the helper property raises or is missing
    try:
        raw = question.api_json["question"]["my_forecasts"]["latest"]["start_time"]
        if raw is None:
            return None
        if isinstance(raw, (int, float)):
            return datetime.fromtimestamp(float(raw), tz=timezone.utc)
        return _aware(datetime.fromisoformat(str(raw).replace("Z", "+00:00")))
    except Exception:
        return None


def is_reforecast_due(
    question: Any,
    now: datetime,
    age_days: float,
    min_hours_to_close: float,
) -> bool:
    """True if we already forecasted, the last forecast is old enough, and
    the question is still open with enough time left until close."""
    if not getattr(question, "already_forecasted", False):
        return False
    last = last_forecast_time(question)
    if last is None:
        return False
    now = _aware(now) or now
    if now - last < timedelta(days=age_days):
        return False
    close = _aware(getattr(question, "close_time", None))
    if close is not None and close - now < timedelta(hours=min_hours_to_close):
        return False
    return True


def budget_allows_reforecasts(
    month_spend: float, monthly_cap: float, cfg: ReforecastConfig
) -> bool:
    if monthly_cap <= 0:
        return False
    return month_spend < cfg.budget_share * monthly_cap


def select_questions(
    questions: list[Any],
    cfg: ReforecastConfig,
    month_spend: float,
    monthly_cap: float,
    now: datetime,
    age_days: float | None = None,
    min_hours_to_close: float | None = None,
    max_per_run: int | None = None,
) -> tuple[list[Any], list[Any], str]:
    """Split into new questions (always kept) and due reforecasts (capped, budget-gated).

    Returns (new_questions, reforecasts, reason). reason is a short log line.
    """
    new = [q for q in questions if not getattr(q, "already_forecasted", False)]
    already = [q for q in questions if getattr(q, "already_forecasted", False)]
    if not cfg.enabled:
        return new, [], "reforecasts disabled"
    if not budget_allows_reforecasts(month_spend, monthly_cap, cfg):
        return (
            new,
            [],
            f"reforecasts skipped: month spend ${month_spend:.4f} >= "
            f"{cfg.budget_share:.0%} of cap ${monthly_cap:.2f}",
        )
    age = cfg.age_days if age_days is None else age_days
    min_h = cfg.min_hours_to_close if min_hours_to_close is None else min_hours_to_close
    cap_n = cfg.max_per_run if max_per_run is None else max_per_run
    due = [q for q in already if is_reforecast_due(q, now, age, min_h)]
    due.sort(key=lambda q: last_forecast_time(q) or datetime.min.replace(tzinfo=timezone.utc))
    chosen = due[: max(0, cap_n)]
    reason = (
        f"{len(new)} new, {len(due)} due for reforecast "
        f"(age>={age}d, >={min_h}h to close), taking {len(chosen)} (max {cap_n})"
    )
    return new, chosen, reason
