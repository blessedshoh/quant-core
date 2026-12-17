"""The /backtest routes: backtestlab's JSON service behind the existing API."""

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("fastapi", reason='install with: pip install -e ".[api]"')
pytest.importorskip("backtestlab", reason="install backtestlab: pip install -e ../backtestlab")
from fastapi.testclient import TestClient  # noqa: E402

from api import backtest, main  # noqa: E402
from api.backtest_history import current  # noqa: E402
from backtestlab.service import RunTimeout, handle  # noqa: E402

client = TestClient(main.app)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """A run starts a background top-up; here it finds the source down and keeps the bundled history."""
    from api import backtest_history

    def down(_url):
        raise OSError("no network in tests")

    monkeypatch.setattr(backtest_history, "_fetch", down)
    monkeypatch.setattr(backtest_history, "_last_begin", None)

RUN = {
    "formula": "rank(carry + rolldown)",
    "tenors": ["2 Yr", "5 Yr", "10 Yr"],
    "hedge": "parallel",
    "costBp": 0.5,
    "delay": 1,
    "split": "2010-01-01",
    "attempts": {"count": 0, "sharpes": []},
}
CHECK = {"formula": "rank(carry + rolldown)"}


def _wire(value):
    return json.loads(json.dumps(value))


def test_language_and_check_answer_with_the_service_values():
    assert client.get("/backtest/language").json() == _wire(handle("language", {}, current()))
    assert client.post("/backtest/check", json=CHECK).json() == _wire(handle("check", CHECK, current()))


def test_run_answers_with_the_service_values():
    response = client.post("/backtest/run", json=RUN)
    assert response.status_code == 200
    assert response.json() == _wire(handle("run", RUN, current()))


def test_run_is_served_gzip_compressed():
    response = client.post("/backtest/run", json=RUN, headers={"Accept-Encoding": "gzip"})
    assert response.status_code == 200
    assert response.headers["content-encoding"] == "gzip"


def test_bad_payload_is_422_with_the_service_message():
    bad = {"formula": 5}
    expected = None
    try:
        handle("check", bad, current())
    except ValueError as error:
        expected = str(error)
    assert expected
    response = client.post("/backtest/check", json=bad)
    assert response.status_code == 422
    assert response.json()["detail"] == expected


def test_not_json_or_not_an_object_is_422():
    assert client.post("/backtest/check", content=b"{nope").status_code == 422
    assert client.post("/backtest/check", json=[1, 2]).status_code == 422


def test_unknown_route_is_404():
    assert client.post("/backtest/nope", json={}).status_code == 404
    assert client.get("/backtest/nope").status_code == 404


def test_body_over_the_cap_is_413():
    big = {"formula": "x" * (backtest.MAX_BODY_BYTES + 1)}
    assert client.post("/backtest/check", json=big).status_code == 413


def test_run_is_post_and_language_is_get():
    assert client.get("/backtest/run").status_code == 405
    assert client.post("/backtest/language", json={}).status_code == 405


def test_second_run_waits_then_is_busy(monkeypatch):
    monkeypatch.setattr(backtest, "SLOT_SECONDS", 0.2)
    monkeypatch.setattr(backtest, "RUN_SECONDS", 5)
    monkeypatch.setattr(backtest, "handle", lambda route, payload, market, deadline=None: (time.sleep(1.0), {"ok": True})[1])
    with ThreadPoolExecutor(2) as pool:
        first = pool.submit(client.post, "/backtest/run", json=RUN)
        time.sleep(0.2)
        second = pool.submit(client.post, "/backtest/run", json=RUN)
        codes = sorted([first.result().status_code, second.result().status_code])
        busy = second.result() if second.result().status_code == 503 else first.result()
    assert codes == [200, 503]
    assert "try again" in busy.json()["detail"]


def test_slow_run_is_503(monkeypatch):
    monkeypatch.setattr(backtest, "RUN_SECONDS", 0.1)
    monkeypatch.setattr(backtest, "handle", lambda route, payload, market, deadline=None: (time.sleep(0.5), {})[1])
    response = client.post("/backtest/run", json=RUN)
    assert response.status_code == 503
    assert "took longer" in response.json()["detail"]
    time.sleep(0.6)  # let the worker thread finish so the slot is free for later tests


def test_timed_out_run_keeps_the_slot_until_its_thread_ends(monkeypatch):
    release = threading.Event()
    monkeypatch.setattr(backtest, "RUN_SECONDS", 0.1)
    monkeypatch.setattr(backtest, "SLOT_SECONDS", 0.2)
    monkeypatch.setattr(backtest, "handle", lambda route, payload, market, deadline=None: (release.wait(10), {"ok": True})[1])
    try:
        assert client.post("/backtest/run", json=RUN).status_code == 503  # timed out; thread still running
        busy = client.post("/backtest/run", json=RUN)
        assert busy.status_code == 503 and "try again" in busy.json()["detail"]
    finally:
        release.set()
    deadline = time.time() + 5
    while time.time() < deadline:
        monkeypatch.setattr(backtest, "RUN_SECONDS", 5)
        if client.post("/backtest/run", json=RUN).status_code == 200:
            break
        time.sleep(0.05)
    else:
        pytest.fail("the slot never freed after the thread ended")


def test_check_and_language_skip_the_slot(monkeypatch):
    monkeypatch.setattr(backtest, "SLOT_SECONDS", 0.05)
    assert backtest._slot.acquire(blocking=False)
    try:
        assert client.get("/backtest/language").status_code == 200
        assert client.post("/backtest/check", json=CHECK).status_code == 200
    finally:
        backtest._slot.release()


@pytest.mark.parametrize("url", ["/backtest/check", "/backtest/run", "/fixed-income/basics"])
@pytest.mark.parametrize("body", [b"\xff\xfe{", b"[" * 60000], ids=["not-utf8", "too-deep"])
def test_unparseable_bodies_are_422_on_both_routers(url, body):
    assert client.post(url, content=body).status_code == 422


def test_run_ending_in_422_frees_the_slot():
    bad = {**RUN, "formula": 5}
    assert client.post("/backtest/run", json=bad).status_code == 422
    assert backtest._slot.acquire(blocking=False)
    backtest._slot.release()


def test_both_503s_carry_retry_after(monkeypatch):
    monkeypatch.setattr(backtest, "RUN_SECONDS", 0.05)
    monkeypatch.setattr(backtest, "handle", lambda route, payload, market, deadline=None: (time.sleep(0.4), {})[1])
    slow = client.post("/backtest/run", json=RUN)
    assert slow.status_code == 503 and slow.headers["retry-after"]
    monkeypatch.setattr(backtest, "SLOT_SECONDS", 0.05)
    busy = client.post("/backtest/run", json=RUN)
    assert busy.status_code == 503 and busy.headers["retry-after"]
    time.sleep(0.5)


def test_a_run_the_library_stops_is_503_and_frees_the_slot_at_once(monkeypatch):
    seen = []

    def stopped(route, payload, market, deadline=None):
        seen.append(deadline - time.monotonic())
        raise RunTimeout("the run passed its time limit by 0.10 s and was stopped")

    monkeypatch.setattr(backtest, "handle", stopped)
    response = client.post("/backtest/run", json=RUN)
    assert response.status_code == 503
    assert response.json()["detail"] == f"the run took longer than {backtest.RUN_SECONDS:g} s"
    assert response.headers["retry-after"] == "5"
    assert 0 < seen[0] <= backtest.RUN_SECONDS  # handle got a monotonic deadline RUN_SECONDS away
    assert backtest._slot.acquire(blocking=False)  # free now, not after RUN_SECONDS
    backtest._slot.release()


def test_a_heavy_run_stops_at_its_deadline(monkeypatch):
    """The real library stops a run that would take about a minute, and the slot is free after."""
    monkeypatch.setattr(backtest, "RUN_SECONDS", 1.0)
    heavy = "+".join(f"ts_rank({f},{2520 - k})" for k, f in enumerate(("yield", "carry", "rolldown", "slope", "level", "curvature")))
    payload = {**RUN, "formula": heavy, "tenors": ["3 Mo", "6 Mo", "1 Yr", "2 Yr", "3 Yr", "5 Yr", "7 Yr", "10 Yr"], "hedge": "parallel_slope"}
    started = time.monotonic()
    response = client.post("/backtest/run", json=payload)
    assert response.status_code == 503 and "took longer" in response.json()["detail"]
    end = time.monotonic() + 10
    while not backtest._slot.acquire(blocking=False):
        assert time.monotonic() < end, "the slot never freed"
        time.sleep(0.05)
    backtest._slot.release()
    assert time.monotonic() - started < 10  # stopped by the library, not left running for a minute
