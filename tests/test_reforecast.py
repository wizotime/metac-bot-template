"""Offline tests for weekly reforecasts and the sharper research prompt."""
import os
import sys
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import reforecast as rf
from reforecast import ReforecastConfig, select_questions, is_reforecast_due, last_forecast_time


NOW = datetime(2026, 12, 3, 18, 0, tzinfo=timezone.utc)


def _q(forecasted=True, last=None, close=None, url="https://example.org/q/1"):
    api = {}
    if last is not None:
        ts = last.timestamp() if hasattr(last, "timestamp") else float(last)
        api = {"question": {"my_forecasts": {"latest": {"start_time": ts}}}}
    return SimpleNamespace(
        already_forecasted=forecasted,
        close_time=close,
        api_json=api,
        page_url=url,
        timestamp_of_my_last_forecast=last,
    )


def test_defaults_off(monkeypatch):
    for k in list(os.environ):
        if k.startswith("REFORECAST_"):
            monkeypatch.delenv(k, raising=False)
    cfg = ReforecastConfig.from_env()
    assert cfg.enabled is False
    assert cfg.age_days == 7
    assert cfg.min_hours_to_close == 48
    assert cfg.max_per_run == 2
    assert cfg.budget_share == 0.85


def test_env_parsing(monkeypatch):
    monkeypatch.setenv("REFORECAST_ENABLED", "yes")
    monkeypatch.setenv("REFORECAST_AGE_DAYS", "10")
    monkeypatch.setenv("REFORECAST_MIN_HOURS_TO_CLOSE", "24")
    monkeypatch.setenv("REFORECAST_MAX_PER_RUN", "3")
    monkeypatch.setenv("REFORECAST_BUDGET_SHARE", "0.9")
    cfg = ReforecastConfig.from_env()
    assert cfg.enabled and cfg.age_days == 10 and cfg.min_hours_to_close == 24
    assert cfg.max_per_run == 3 and cfg.budget_share == 0.9
    monkeypatch.setenv("REFORECAST_MAX_PER_RUN", "bogus")
    assert ReforecastConfig.from_env().max_per_run == 2  # default on invalid


def test_age_and_close_window():
    cfg_age, cfg_close = 7, 48
    old = NOW - timedelta(days=8)
    recent = NOW - timedelta(days=6)
    close_ok = NOW + timedelta(days=5)
    close_soon = NOW + timedelta(hours=12)
    already_closed = NOW - timedelta(hours=1)
    assert is_reforecast_due(_q(True, old, close_ok), NOW, cfg_age, cfg_close)
    assert not is_reforecast_due(_q(True, recent, close_ok), NOW, cfg_age, cfg_close)
    assert not is_reforecast_due(_q(True, old, close_soon), NOW, cfg_age, cfg_close)
    assert not is_reforecast_due(_q(True, old, already_closed), NOW, cfg_age, cfg_close)
    assert not is_reforecast_due(_q(False, None, close_ok), NOW, cfg_age, cfg_close)
    assert not is_reforecast_due(_q(True, None, close_ok), NOW, cfg_age, cfg_close)
    # no close time -> allowed
    assert is_reforecast_due(_q(True, old, None), NOW, cfg_age, cfg_close)
    # exactly 7 days old counts
    assert is_reforecast_due(_q(True, NOW - timedelta(days=7), close_ok), NOW, cfg_age, cfg_close)


def test_last_forecast_time_from_api_fallback():
    ts = NOW - timedelta(days=10)
    q = _q(True, last=ts)
    q.timestamp_of_my_last_forecast = None  # property failed
    # fallback via api_json
    got = last_forecast_time(q)
    assert abs((got - ts).total_seconds()) < 1


def test_select_new_always_kept_reforecasts_capped():
    cfg = ReforecastConfig(enabled=True, max_per_run=2, budget_share=0.85)
    close = NOW + timedelta(days=10)
    new = [_q(False, None, close, url="new1"), _q(False, None, close, url="new2")]
    old = [
        _q(True, NOW - timedelta(days=20), close, url="old20"),
        _q(True, NOW - timedelta(days=15), close, url="old15"),
        _q(True, NOW - timedelta(days=8), close, url="old8"),
        _q(True, NOW - timedelta(days=3), close, url="recent"),
    ]
    n, r, reason = select_questions(new + old, cfg, month_spend=1.0, monthly_cap=14.0, now=NOW)
    assert [q.page_url for q in n] == ["new1", "new2"]
    assert [q.page_url for q in r] == ["old20", "old15"]  # oldest first, cap 2
    assert "taking 2" in reason and "3 due" in reason


def test_select_budget_gate_skips_reforecasts_keeps_new():
    cfg = ReforecastConfig(enabled=True, max_per_run=5, budget_share=0.85)
    close = NOW + timedelta(days=10)
    new = [_q(False, None, close, url="new")]
    old = [_q(True, NOW - timedelta(days=10), close, url="old")]
    # 0.85 * 14 = 11.9
    n, r, reason = select_questions(new + old, cfg, month_spend=11.9, monthly_cap=14.0, now=NOW)
    assert [q.page_url for q in n] == ["new"] and r == []
    assert "skipped" in reason
    n, r, _ = select_questions(new + old, cfg, month_spend=11.89, monthly_cap=14.0, now=NOW)
    assert [q.page_url for q in r] == ["old"]


def test_select_disabled_returns_only_new():
    cfg = ReforecastConfig(enabled=False)
    close = NOW + timedelta(days=10)
    n, r, reason = select_questions(
        [_q(False, None, close, url="new"), _q(True, NOW - timedelta(days=30), close, url="old")],
        cfg, 0.0, 14.0, NOW,
    )
    assert [q.page_url for q in n] == ["new"] and r == [] and "disabled" in reason


def test_market_pulse_shorter_cadence_override():
    cfg = ReforecastConfig(enabled=True, age_days=7, max_per_run=10_000)
    close = NOW + timedelta(days=10)
    mid = _q(True, NOW - timedelta(hours=80), close, url="80h")
    fresh = _q(True, NOW - timedelta(hours=20), close, url="20h")
    n, r, _ = select_questions(
        [mid, fresh], cfg, 0.0, 14.0, NOW, age_days=71 / 24.0, max_per_run=10_000
    )
    assert [q.page_url for q in r] == ["80h"]


# ------------------------------------------------------------- prompts

def test_research_and_forecast_prompts_include_new_checks():
    pytest.importorskip("forecasting_tools")
    import main
    from forecasting_tools import BinaryQuestion, MultipleChoiceQuestion, NumericQuestion

    q = BinaryQuestion(
        question_text="Will X happen before 2026-12-31?",
        page_url="https://example.org/q/10",
        resolution_criteria="Resolves Yes if X occurs.",
        fine_print="Side cases count.",
        close_time=NOW + timedelta(days=20),
        scheduled_resolution_time=NOW + timedelta(days=30),
    )
    prompt = main.FallTemplateBot2026._get_research_prompt(q, "gemini/gemini-3.8-flash")
    for phrase in (
        "last 7 days",
        "Alternative paths",
        "status quo",
        "time left",
        "Scheduled close",
    ):
        assert phrase.lower() in prompt.lower() or phrase in prompt
    # compact: the added instruction block should stay modest
    assert prompt.count("\n") < 80

    # forecast prompts mention the same points (constructed by calling the run_* would
    # need an LLM; check the source strings instead)
    src = open(os.path.join(os.path.dirname(os.path.dirname(__file__)), "main.py")).read()
    assert "news from the last 7 days" in src
    assert "alternative paths to Yes" in src
    assert "whether the remaining time is enough" in src
    # second flash as a "Gegenposition" was not approved
    assert "Gegenposition" not in src and "steelman the opposite" not in src.lower()
