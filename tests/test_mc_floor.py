"""Offline tests for the multiple-choice minimum probability floor (mc_floor.py)."""
import asyncio
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import mc_floor
from mc_floor import apply_mc_floor, effective_mc_floor, mc_min_prob_from_env


def _d(vals):
    return {f"o{i}": v for i, v in enumerate(vals)}


def test_example_raises_small_options_and_sums_to_one():
    out = apply_mc_floor(_d([0.83, 0.15, 0.018, 0.002]), 0.04)
    vals = list(out.values())
    assert sum(vals) == pytest.approx(1.0)
    assert all(v >= 0.04 - 1e-12 for v in vals)
    assert vals[2] == pytest.approx(0.04) and vals[3] == pytest.approx(0.04)
    # the two large options keep their ratio
    assert vals[0] / vals[1] == pytest.approx(0.83 / 0.15)


def test_unchanged_when_all_above_floor():
    src = _d([0.5, 0.3, 0.2])
    assert apply_mc_floor(src, 0.04) == pytest.approx(src)


def test_iterative_when_raising_pushes_another_below():
    # after lifting 0.0 and renormalizing, 0.045 would drop below 0.04 -> also lifted
    out = apply_mc_floor(_d([0.90, 0.055, 0.045, 0.0]), 0.04)
    vals = list(out.values())
    assert sum(vals) == pytest.approx(1.0)
    assert all(v >= 0.04 - 1e-12 for v in vals)


def test_many_options_reduce_floor():
    n = 20
    assert effective_mc_floor(n, 0.04) == pytest.approx(0.025)
    vals = [0.0] * n
    vals[0] = 1.0
    out = list(apply_mc_floor(_d(vals), 0.04).values())
    assert sum(out) == pytest.approx(1.0)
    assert all(v >= 0.025 - 1e-12 for v in out)


def test_floor_zero_disables():
    src = _d([0.99, 0.01])
    assert apply_mc_floor(src, 0.0) == pytest.approx(src)


def test_env(monkeypatch):
    monkeypatch.delenv("MC_MIN_PROB", raising=False)
    assert mc_min_prob_from_env() == 0.04
    monkeypatch.setenv("MC_MIN_PROB", "0.03")
    assert mc_min_prob_from_env() == 0.03
    monkeypatch.setenv("MC_MIN_PROB", "0")
    assert mc_min_prob_from_env() == 0.0
    monkeypatch.setenv("MC_MIN_PROB", "bogus")
    assert mc_min_prob_from_env() == 0.04
    monkeypatch.setenv("MC_MIN_PROB", "1.5")
    assert mc_min_prob_from_env() == 0.04


def test_bot_aggregate_applies_floor_to_final_mc(monkeypatch):
    from forecasting_tools import PredictedOption, PredictedOptionList
    from forecasting_tools.data_models.questions import MultipleChoiceQuestion
    import main

    monkeypatch.delenv("MC_MIN_PROB", raising=False)
    q = MultipleChoiceQuestion(id_of_post=1, id_of_question=1, question_text="t?", options=["A", "B", "C", "D"])

    def pol(vals):
        return PredictedOptionList(
            predicted_options=[PredictedOption(option_name=n, probability=v) for n, v in zip("ABCD", vals)]
        )

    bot = main.FallTemplateBot2026(predictions_per_research_report=2)
    preds = [pol([0.80, 0.17, 0.02, 0.01]), pol([0.86, 0.12, 0.01, 0.01])]
    out = asyncio.run(bot._aggregate_predictions(preds, q))
    vals = [o.probability for o in out.predicted_options]
    assert sum(vals) == pytest.approx(1.0, abs=1e-6)
    assert all(v >= 0.04 - 1e-9 for v in vals)
