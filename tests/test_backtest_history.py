"""The backtest history in memory and its top-up from the bonds site's cache."""

import asyncio
import dataclasses
import json
import logging
from datetime import date, timedelta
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
        return body_for(290, 303)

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
    def fetch(_url):
        if isinstance(bad, Exception):
            raise bad
        return bad

    monkeypatch.setattr(bh, "_fetch", fetch)
    keep = bh.current()
    with caplog.at_level(logging.INFO, logger=bh.__name__), TestClient(main.app) as client:
        assert client.get("/health").status_code == 200
    assert bh.current() is keep
    assert not any("junk" in r.getMessage() or "<html>" in r.getMessage() for r in caplog.records)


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
    import time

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
    # the window must start on or before the day after the stored last day
    assert bh.choose_years(date(2025, 12, 12), today) == 1  # starts 2025-12-13 == last + 1
    assert bh.choose_years(date(2025, 12, 11), today) == 2  # one day too far for 1 year
    assert bh.choose_years(today - timedelta(days=365 * 10 + 5), today) is None
    assert bh.choose_years(date(2016, 12, 13), today) == 10
    assert bh.choose_years(date(2016, 12, 12), today) == 10  # starts 2016-12-13 == last + 1
    assert bh.choose_years(date(2016, 12, 11), today) is None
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
