"""Offline tests for skipping questions that are already closed to forecasting (HTTP 405)."""
import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import closed_questions as cq
from closed_questions import (
    QuestionClosedToForecasting,
    drop_closed_question_errors,
    install_closed_question_handling,
    is_closed_question_exception,
)

CLOSED_MSG = (
    "HTTPError. Url: https://www.metaculus.com/api/questions/forecast/. Status code: 405. "
    "Response reason: Method Not Allowed. Response text: "
    '{"error":"Question 47337 is already closed to forecasting !"}. '
    "Response JSON: {'error': 'Question 47337 is already closed to forecasting !'}."
)
OTHER_405_MSG = (
    "HTTPError. Url: https://www.metaculus.com/api/questions/forecast/. Status code: 405. "
    "Response reason: Method Not Allowed. Response text: something else"
)


class FakeClient:
    base_url = "https://www.metaculus.com/api"
    timeout = 5

    def __init__(self, errors):
        self.errors = list(errors)
        self.calls = 0

    def _get_auth_headers(self):
        return {"headers": {}}

    def _post_question_prediction(self, question_id, payload):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)


def _install(client, open_status=None, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(cq, "question_is_open", lambda c, q: open_status)
    sleeps = []
    install_closed_question_handling(client, sleep=sleeps.append)
    return sleeps


def test_closed_405_raises_without_retry(monkeypatch):
    c = FakeClient([requests.exceptions.HTTPError(CLOSED_MSG)] * 5)
    sleeps = _install(c, None, monkeypatch)
    with pytest.raises(QuestionClosedToForecasting):
        c._post_question_prediction(47337, {})
    assert c.calls == 1
    assert sleeps == []


def test_other_405_is_still_retried_and_raised(monkeypatch):
    c = FakeClient([requests.exceptions.HTTPError(OTHER_405_MSG)] * 5)
    sleeps = _install(c, None, monkeypatch)
    with pytest.raises(requests.exceptions.HTTPError):
        c._post_question_prediction(1, {})
    assert c.calls == 4  # 1 + 3 retries, like the library
    assert len(sleeps) == 3


def test_transient_error_then_success(monkeypatch):
    c = FakeClient([requests.exceptions.ConnectionError("boom")])
    _install(c, None, monkeypatch)
    assert c._post_question_prediction(1, {}) is None
    assert c.calls == 2


def test_precheck_not_open_skips_post(monkeypatch):
    c = FakeClient([])
    _install(c, False, monkeypatch)
    with pytest.raises(QuestionClosedToForecasting):
        c._post_question_prediction(47337, {})
    assert c.calls == 0


def test_precheck_open_submits(monkeypatch):
    c = FakeClient([])
    _install(c, True, monkeypatch)
    c._post_question_prediction(1, {})
    assert c.calls == 1


def test_drop_closed_errors_keeps_real_errors():
    closed = RuntimeError(
        "Error while processing question url: 'https://www.metaculus.com/questions/47086': "
        f"HTTPError - {CLOSED_MSG}"
    )
    closed.__cause__ = QuestionClosedToForecasting(CLOSED_MSG)
    other = RuntimeError(f"Error while processing question url: 'x': HTTPError - {OTHER_405_MSG}")
    ok = object()
    out = drop_closed_question_errors([ok, closed, other, QuestionClosedToForecasting("closed")])
    assert out == [ok, other]
    assert is_closed_question_exception(closed)
    assert not is_closed_question_exception(other)


def test_summary_does_not_raise_after_dropping_closed():
    from forecasting_tools import ForecastBot

    closed = RuntimeError(f"Error: HTTPError - {CLOSED_MSG}")
    reports = drop_closed_question_errors([closed])
    ForecastBot.log_report_summary(reports)  # must not raise
    with pytest.raises(RuntimeError):
        ForecastBot.log_report_summary([closed])


def test_real_client_method_is_wrapped(monkeypatch):
    from forecasting_tools import MetaculusClient

    monkeypatch.setattr(cq, "question_is_open", lambda c, q: True)
    client = MetaculusClient()
    install_closed_question_handling(client, sleep=lambda s: None)
    assert getattr(client._post_question_prediction, "_closed_question_wrapper", False)
    # calling the library's raw POST is still possible (signature unchanged)
    raw = MetaculusClient._post_question_prediction.__wrapped__
    assert raw.__name__ == "_post_question_prediction"
