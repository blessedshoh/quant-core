"""The history the backtest lab runs on: the bundled one in memory, topped up from the bonds site.

``current()`` is the history every request uses. It starts as the bundled history and is
replaced, never mutated, by ``refresh``: the module-level reference is assigned once, after
``backtestlab.service.top_up`` has succeeded, so a request that took ``current()`` keeps a
consistent history. ``refresh`` fetches the bonds site's cached ``/history.json`` (a window of
1, 2, 5 or 10 years ending on its latest stored day), logs one line with the outcome, and on
any failure keeps what it has. It runs as a background task: from the app's lifespan at
start-up, and from ``maybe_refresh`` (called by the ``run`` route) at most every 6 hours.
Nothing here waits for the network on a request's path.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

from backtestlab.market import MarketHistory
from backtestlab.service import top_up
from backtestlab.storage import bundled_history

log = logging.getLogger(__name__)

BONDS_HISTORY_URL = "https://bonds.blessedshoh.dev/history.json"
WINDOW_YEARS = (1, 2, 5, 10)
FETCH_SECONDS = 20.0
REFRESH_EVERY_SECONDS = 6 * 3600.0
MAX_BODY_BYTES = 8_000_000
USER_AGENT = "blessedshoh-api"

_history: MarketHistory | None = None
_load_lock = threading.Lock()
_last_begin: float | None = None  # when the last refresh began, on _clock
_task: asyncio.Task[None] | None = None  # kept so a running refresh is not garbage-collected
_clock: Callable[[], float] = time.monotonic  # tests replace it


def current() -> MarketHistory:
    """The history every run uses. Loaded once (under a lock), then replaced only by ``refresh``."""
    global _history
    history = _history
    if history is None:
        with _load_lock:
            if _history is None:
                _history = bundled_history()
            history = _history
    return history


def window_start(day: date, years: int) -> date:
    """The same month and day ``years`` earlier; 29 February becomes the 28th in a common year (as the bonds site does)."""
    try:
        return day.replace(year=day.year - years)
    except ValueError:
        return day.replace(year=day.year - years, day=28)


def choose_years(last: date, today: date) -> int | None:
    """The smallest of 1, 2, 5, 10 whose window, ending today, starts on or before the day after ``last``.

    The bonds site's window ends on its latest stored day (about today) and reaches ``years``
    back. None when even 10 years does not reach the day after ``last``.
    """
    need = last + timedelta(days=1)
    for years in WINDOW_YEARS:
        if window_start(today, years) <= need:
            return years
    return None


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})  # noqa: S310
    with urllib.request.urlopen(request, timeout=FETCH_SECONDS) as response:  # noqa: S310
        body: bytes = response.read(MAX_BODY_BYTES + 1)
    if len(body) > MAX_BODY_BYTES:
        msg = f"the history body is longer than {MAX_BODY_BYTES} bytes"
        raise ValueError(msg)
    return body


def _extend(fetch: Callable[[str], bytes], url: str, market: MarketHistory) -> MarketHistory:
    return top_up(market, json.loads(fetch(url)))


async def refresh(fetch: Callable[[str], bytes] | None = None, today: date | None = None) -> None:
    """Top the history up from the bonds site; log the outcome on one line and keep the old history on any error."""
    global _history, _last_begin
    _last_begin = _clock()
    fetch = _fetch if fetch is None else fetch
    today = datetime.now(UTC).date() if today is None else today
    market = current()
    last = market.days[-1]
    gap = (today - last).days
    years = choose_years(last, today)
    if gap <= 0:
        log.info("history top-up: last day %s, gap %d days, nothing to fetch", last, gap)
        return
    if years is None:
        log.warning("history top-up: last day %s, gap %d days is more than 10 years, nothing fetched", last, gap)
        return
    url = f"{BONDS_HISTORY_URL}?years={years}"
    try:
        extended = await asyncio.to_thread(_extend, fetch, url, market)
    except Exception as error:  # noqa: BLE001  any failure keeps the stored history
        reason = " ".join(str(error).split())[:200]
        log.warning("history top-up failed: gap %d days, years=%d, %s: %s; keeping %s", gap, years, type(error).__name__, reason, last)
        return
    _history = extended
    log.info("history top-up: gap %d days, years=%d, added %d days, now ends %s", gap, years, len(extended.days) - len(market.days), extended.days[-1])


def maybe_refresh(fetch: Callable[[str], bytes] | None = None, today: date | None = None) -> None:
    """Start ``refresh`` in the background if none is running and the last began over 6 hours ago. Never awaits."""
    global _task
    if _task is not None and not _task.done():
        return
    if _last_begin is not None and _clock() - _last_begin <= REFRESH_EVERY_SECONDS:
        return
    try:
        _task = asyncio.get_running_loop().create_task(refresh(fetch, today))
    except RuntimeError:
        return  # no event loop here: nothing to start on


def running_task() -> asyncio.Task[None] | None:
    """The refresh task if one is still running, for the app's shutdown to cancel."""
    return _task if _task is not None and not _task.done() else None
