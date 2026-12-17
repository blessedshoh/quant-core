"""The backtest history in memory and its top-up from the bonds site's cache."""

import asyncio
import dataclasses
import json
import logging
import time
from datetime import date, datetime, timedelta
from urllib.error import URLError

import pytest

pytest.importorskip("fastapi", reason='install with: pip install -e ".[api]"')
pytest.importorskip("backtestlab", reason="install backtestlab: pip install -e ../backtestlab")
import numpy as np  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from api import backtest_history as bh  # noqa: E402
from api import main  # noqa: E402
from backtestlab.market import MarketHistory  # noqa: E402
from backtestlab.storage import bundled_history  # noqa: E402

FULL = bundled_history()
REAL_FETCH = bh._fetch
LABELS = ["3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr", "20 Yr", "30 Yr"]


def truncated(n: int) -> MarketHistory:
    """The bundled history's first n days; the last row's next-day return is nan by contract."""
    cut = {name: getattr(FULL, name)[:n].copy() for name in ("yields", "total", "carry_roll", "rates", "dv01", "funding")}
    for name in ("total", "carry_roll", "rates", "dv01"):
        cut[name][-1] = np.nan
    return dataclasses.replace(FULL, days=FULL.days[:n], **cut)


def body_for(first: int, last: int) -> bytes:
    """A bonds /history.json body made of the bundled rows first..last-1 (percent yields)."""
    rows = [[None if np.isnan(v) else float(v) for v in FULL.yields[i]] + [None, None] for i in range(first, last)]
    return json.dumps(
        {"day": FULL.days[last - 1].isoformat(), "years": 1, "from": FULL.days[first].isoformat(),
         "tenors": LABELS, "days": [d.isoformat() for d in FULL.days[first:last]], "yields": rows}
    ).encode()


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(bh, "_history", truncated(300))
    monkeypatch.setattr(bh, "_last_begin", None)
    monkeypatch.setattr(bh, "_task", None)

    def no_network(_url):
        raise AssertionError("a test reached for the real network")

    monkeypatch.setattr(bh, "_fetch", no_network)


def test_top_up_appends_new_days():
    seen = []

    def fetch(url):
        seen.append(url)
        return body_for(290, 303)  # includes the stored last day (index 299)

    before = bh.current()
    assert len(before.days) == 300
    asyncio.run(bh.refresh(fetch, today=FULL.days[302] + timedelta(days=1)))
    after = bh.current()
    assert len(after.days) == 303
    assert after.days == FULL.days[:303]
    assert seen == [f"{bh.BONDS_HISTORY_URL}?years=1"]
    # R3: equal to the bundled rows up to the second-to-last day; the last next-day return is nan.
    np.testing.assert_array_equal(after.total[:302], FULL.total[:302])
    assert np.isnan(after.total[302]).all()
    assert before is not after and len(before.days) == 300  # a request holding the old one stays consistent


@pytest.mark.parametrize(
    "bad",
    [
        pytest.param(URLError("down"), id="urlerror"),
        pytest.param(b"<html>not json", id="junk"),
        pytest.param(b'{"tenors": [], "yields": []}', id="no-days"),
        pytest.param(b"[1, 2]", id="not-an-object"),
        pytest.param(TimeoutError("slow"), id="timeout"),
    ],
)
def test_start_up_survives_a_dead_source(bad, monkeypatch, caplog):
    calls = []

    def fetch(url):
        calls.append(url)
        if isinstance(bad, Exception):
            raise bad
        return bad

    class FixedNow:
        @staticmethod
        def now(tz):
            return datetime.combine(FULL.days[-1] + timedelta(days=2), datetime.min.time(), tzinfo=tz)

    monkeypatch.setattr(bh, "datetime", FixedNow)  # the start-up refresh asks for today's date
    monkeypatch.setattr(bh, "_history", FULL)
    monkeypatch.setattr(bh, "_fetch", fetch)
    keep = bh.current()
    with caplog.at_level(logging.INFO, logger=bh.__name__), TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
        deadline = time.monotonic() + 10
        while bh.running_task() is not None and time.monotonic() < deadline:
            time.sleep(0.01)  # let the start-up refresh finish before the lifespan can cancel it
        assert bh.running_task() is None
    assert len(calls) == 1  # the stub really was called, once
    assert bh.current() is keep
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and "failed" in messages[0]
    assert not any(text in messages[0] for text in ("<html>", "[1, 2]", "junk", "tenors"))


def test_a_failed_refresh_is_logged_on_one_line(caplog):
    def fetch(_url):
        raise URLError("down")

    keep = bh.current()
    with caplog.at_level(logging.INFO, logger=bh.__name__):
        asyncio.run(bh.refresh(fetch, today=FULL.days[299] + timedelta(days=5)))
    assert bh.current() is keep
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1 and "years=1" in lines[0] and "down" in lines[0]


def test_health_answers_while_the_source_hangs(monkeypatch):
    import threading

    release = threading.Event()

    def slow(_url):
        release.wait(20)
        raise URLError("late")

    monkeypatch.setattr(bh, "_fetch", slow)
    started = time.monotonic()
    try:
        with TestClient(main.app) as client:
            assert client.get("/health").status_code == 200
            assert time.monotonic() - started < 5
            release.set()
    finally:
        release.set()


@pytest.mark.parametrize(
    ("gap_days", "years"),
    [(1, 1), (10, 1), (364, 1), (400, 2), (365 * 2 + 100, 5), (365 * 3, 5), (365 * 9, 10)],
)
def test_window_choice(gap_days, years):
    today = date(2026, 12, 13)
    last = today - timedelta(days=gap_days)
    assert bh.choose_years(last, today) == years


def test_window_choice_edges():
    today = date(2026, 12, 13)
    # the window must start on or before the stored last day itself
    assert bh.choose_years(date(2025, 12, 13), today) == 1  # the window starts on the stored last day
    assert bh.choose_years(date(2025, 12, 12), today) == 2  # one day short of last: the window must include it
    assert bh.choose_years(date(2016, 12, 13), today) == 10
    assert bh.choose_years(date(2016, 12, 12), today) is None  # 10 years and a day: nothing fetched
    assert bh.choose_years(today - timedelta(days=365 * 10 + 5), today) is None
    assert bh.choose_years(date(2024, 2, 28), date(2028, 2, 29)) == 5  # 29 Feb steps back to 28 Feb


@pytest.mark.parametrize(("gap_years", "years"), [(10 / 365, 1), (400 / 365, 2), (3, 5)])
def test_refresh_fetches_the_chosen_window(gap_years, years):
    today = FULL.days[299] + timedelta(days=round(gap_years * 365))
    seen = []

    def fetch(url):
        seen.append(url)
        raise URLError("stop here")

    asyncio.run(bh.refresh(fetch, today=today))
    assert seen == [f"{bh.BONDS_HISTORY_URL}?years={years}"]


def test_a_body_that_leaves_a_hole_keeps_the_history_and_logs_once(caplog):
    keep = bh.current()
    seen = []

    def fetch(url):
        seen.append(url)
        return body_for(310, 315)  # starts weeks after the stored last day: a hole

    with caplog.at_level(logging.INFO, logger=bh.__name__):
        asyncio.run(bh.refresh(fetch, today=FULL.days[314] + timedelta(days=1)))
    assert len(seen) == 1
    assert bh.current() is keep and len(keep.days) == 300
    messages = [r.getMessage() for r in caplog.records]
    assert len(messages) == 1 and "failed" in messages[0] and "PayloadError" in messages[0]
    # the continuity refusal says why: the body's span and the stored last day it must include
    assert f"({FULL.days[310]}..{FULL.days[314]}) must include the stored last day {FULL.days[299]}" in messages[0]


def test_a_body_whose_overlap_day_differs_is_refused(caplog):
    keep = bh.current()
    body = json.loads(body_for(299, 303))
    body["yields"][0][5] += 0.01
    with caplog.at_level(logging.INFO, logger=bh.__name__):
        asyncio.run(bh.refresh(lambda _url: json.dumps(body).encode(), today=FULL.days[302] + timedelta(days=1)))
    assert bh.current() is keep
    assert len(caplog.records) == 1
    message = caplog.records[0].getMessage()
    assert f"differs from the stored history on {FULL.days[299]} at tenor '5 Yr'" in message
    assert f"stored {FULL.yields[299, 5]:g}, received {FULL.yields[299, 5] + 0.01:g}" in message


def test_other_body_refusals_log_only_their_type(caplog):
    """A malformed body's message may quote the body, so only the error's type is logged."""
    keep = bh.current()
    body = json.loads(body_for(299, 303))
    body["yields"][1][5] = "visitor text 12345"
    with caplog.at_level(logging.INFO, logger=bh.__name__):
        asyncio.run(bh.refresh(lambda _url: json.dumps(body).encode(), today=FULL.days[302] + timedelta(days=1)))
    assert bh.current() is keep
    message = caplog.records[0].getMessage()
    assert ", PayloadError; keeping" in message
    assert "visitor text" not in message and "12345" not in message and "yields" not in message


@pytest.mark.parametrize(
    "text",
    [
        "field 'days' (2026-12-01..2026-12-05) must include the stored last day 2026-11-20, "
        "so the new days follow on without a gap and 'quoted body'",
        "field 'yields' differs from the stored history on 2026-12-01 at tenor 'x<script>': stored 4.5, received 4.6",
        "field 'yields' differs from the stored history on 2026-12-01 at tenor '5 Yr': stored 4.5, received abc",
    ],
)
def test_a_continuity_lookalike_with_anything_else_logs_only_its_type(text):
    from backtestlab.service import PayloadError

    assert bh._reason(PayloadError(text)) == "PayloadError"


def test_the_throttle_runs_on_the_wall_clock():
    """Wall time runs on while a Fly machine is suspended; a monotonic clock may stand still."""
    assert bh._clock is time.time


def test_a_trickling_response_is_cut_off(monkeypatch):
    clock = [0.0]

    class Slow:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, _n):
            clock[0] += 8.0
            return b"x"

    monkeypatch.setattr(bh.urllib.request, "urlopen", lambda *_a, **_k: Slow())
    monkeypatch.setattr(bh.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(bh, "_fetch", REAL_FETCH)
    with pytest.raises(TimeoutError):
        bh._fetch("https://example.invalid/history.json")
    assert clock[0] <= 40.0


def test_an_oversized_response_is_refused(monkeypatch):
    class Big:
        def __enter__(self):
            return self

        def __exit__(self, *_):
            return False

        def read(self, n):
            return b"x" * n

    monkeypatch.setattr(bh.urllib.request, "urlopen", lambda *_a, **_k: Big())
    monkeypatch.setattr(bh, "_fetch", REAL_FETCH)
    with pytest.raises(ValueError, match="longer than"):
        bh._fetch("https://example.invalid/history.json")


def test_a_gap_of_eleven_years_fetches_nothing_and_logs(caplog):
    def fetch(_url):
        raise AssertionError("must not fetch")

    keep = bh.current()
    with caplog.at_level(logging.INFO, logger=bh.__name__):
        asyncio.run(bh.refresh(fetch, today=keep.days[-1] + timedelta(days=365 * 11)))
    assert bh.current() is keep
    assert len(caplog.records) == 1
    assert "gap" in caplog.records[0].getMessage()


def test_refresh_is_throttled(monkeypatch):
    started = []
    now = [1000.0]

    async def slow_refresh(fetch=None, today=None):
        started.append(now[0])
        bh._last_begin = now[0]

    monkeypatch.setattr(bh, "refresh", slow_refresh)
    monkeypatch.setattr(bh, "_clock", lambda: now[0])

    async def scenario():
        bh.maybe_refresh()
        bh.maybe_refresh()
        await asyncio.sleep(0)
        await asyncio.sleep(0)
        assert len(started) == 1
        now[0] += 5 * 3600
        bh.maybe_refresh()
        await asyncio.sleep(0)
        assert len(started) == 1
        now[0] += 2 * 3600
        bh.maybe_refresh()
        await asyncio.sleep(0)
        assert len(started) == 2

    asyncio.run(scenario())


def test_no_second_refresh_while_one_runs(monkeypatch):
    count = []
    now = [0.0]

    async def long_refresh(fetch=None, today=None):
        count.append(1)
        bh._last_begin = now[0]
        await asyncio.sleep(0.05)

    monkeypatch.setattr(bh, "refresh", long_refresh)
    monkeypatch.setattr(bh, "_clock", lambda: now[0])

    async def scenario():
        bh.maybe_refresh()
        await asyncio.sleep(0.01)
        now[0] += 7 * 3600  # past the throttle, but the first is still running
        bh.maybe_refresh()
        await asyncio.sleep(0.1)
        assert len(count) == 1

    asyncio.run(scenario())


def test_first_load_happens_once_under_a_race(monkeypatch):
    import threading

    monkeypatch.setattr(bh, "_history", None)
    calls = []
    real = bh.bundled_history

    def counting():
        calls.append(1)
        return real()

    monkeypatch.setattr(bh, "bundled_history", counting)
    results = []
    threads = [threading.Thread(target=lambda: results.append(bh.current())) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(calls) == 1
    assert all(r is results[0] for r in results)
