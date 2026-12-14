"""Skip questions that Metaculus reports as already closed to forecasting (HTTP 405).

forecasting_tools retries every failed POST to /api/questions/forecast/ 3 times and
then raises, which made the whole run exit 1 when a question closed between
fetching and submitting (e.g. question 47337 / post 47086 on 2026-12-14).

We wrap the bot's own MetaculusClient instance (the library itself is not patched):
- optionally re-check that the question is still open right before submitting,
- call the undecorated POST, retrying transient errors like the library does,
  but raise QuestionClosedToForecasting immediately (no retry) for the
  "already closed to forecasting" 405.
At the end of the run those exceptions are removed from the report list with a
warning, so they do not count as errors. Other HTTP errors stay errors.
"""
from __future__ import annotations

import logging
import random
import time

import requests

logger = logging.getLogger(__name__)

CLOSED_MARKER = "already closed to forecasting"


class QuestionClosedToForecasting(Exception):
    """The question closed before our forecast could be submitted."""


def _error_text(exc: BaseException) -> str:
    parts = [str(exc)]
    resp = getattr(exc, "response", None)
    if resp is not None:
        try:
            parts.append(resp.text or "")
        except Exception:
            pass
    return " ".join(parts).lower()


def is_closed_to_forecasting_error(exc: BaseException) -> bool:
    """True for HTTP 405 whose body says the question is already closed to forecasting."""
    resp = getattr(exc, "response", None)
    status = getattr(resp, "status_code", None)
    text = _error_text(exc)
    if CLOSED_MARKER in text and (status == 405 or "405" in text or status is None):
        return True
    return False


def _chain(exc: BaseException):
    seen = set()
    stack = [exc]
    while stack:
        e = stack.pop()
        if e is None or id(e) in seen:
            continue
        seen.add(id(e))
        yield e
        stack.extend([e.__cause__, e.__context__])
        if isinstance(e, BaseExceptionGroup):
            stack.extend(e.exceptions)


def is_closed_question_exception(exc: BaseException) -> bool:
    for e in _chain(exc):
        if isinstance(e, QuestionClosedToForecasting):
            return True
        if CLOSED_MARKER in str(e).lower() and "405" in str(e):
            return True
    return False


def drop_closed_question_errors(reports: list) -> list:
    """Remove closed-question exceptions from a forecast_questions result (with a warning)."""
    kept = []
    for r in reports:
        if isinstance(r, BaseException) and is_closed_question_exception(r):
            logger.warning(f"Skipped question that was already closed to forecasting (not an error): {r}")
            continue
        kept.append(r)
    return kept


def question_is_open(client, question_id: int) -> bool | None:
    """Re-fetch the question status. None if the check itself failed (then just submit)."""
    try:
        url = f"{client.base_url}/questions/{question_id}/"
        resp = requests.get(url, **client._get_auth_headers(), timeout=client.timeout)
        if resp.status_code != 200:
            return None
        status = resp.json().get("status")
        if status is None:
            return None
        return status == "open"
    except Exception as e:  # never block a submission because the check failed
        logger.info(f"Open-status check for question {question_id} failed ({e}); submitting anyway.")
        return None


def install_closed_question_handling(
    client,
    check_open_before_submit: bool = True,
    max_retries: int = 3,
    initial_delay: float = 2.5,
    sleep=time.sleep,
) -> None:
    """Wrap client._post_question_prediction on this instance."""
    current = client._post_question_prediction
    if getattr(current, "_closed_question_wrapper", False):
        return
    raw = getattr(current, "__wrapped__", None)
    if raw is None:  # no retry decorator found: use the current method as is
        raw_call = lambda qid, payload: current(qid, payload)
    else:
        raw_call = lambda qid, payload: raw(client, qid, payload)

    def post(question_id: int, forecast_payload: dict) -> None:
        if check_open_before_submit and question_is_open(client, question_id) is False:
            logger.warning(
                f"Question {question_id} is no longer open; skipping submission (already closed to forecasting)."
            )
            raise QuestionClosedToForecasting(
                f"Question {question_id} is already closed to forecasting (status check before submit)"
            )
        retries = 0
        delay = initial_delay
        while True:
            try:
                return raw_call(question_id, forecast_payload)
            except requests.exceptions.RequestException as e:
                if is_closed_to_forecasting_error(e):
                    logger.warning(
                        f"Question {question_id} is already closed to forecasting (HTTP 405); "
                        "skipping without retry."
                    )
                    raise QuestionClosedToForecasting(str(e)) from e
                retries += 1
                if retries > max_retries:
                    raise
                sleep_time = min(delay * random.uniform(1, 8.0), 75.0)
                logger.warning(
                    f"Retry {retries}/{max_retries} for _post_question_prediction after "
                    f"{sleep_time:.1f}s. Error: {e}"
                )
                sleep(sleep_time)
                delay *= 3

    post._closed_question_wrapper = True  # type: ignore[attr-defined]
    client._post_question_prediction = post
