"""The history the backtest lab runs on: the bundled one in memory, topped up from the bonds site.

``current()`` is the history every request uses. It starts as the bundled history and is
replaced, never mutated, by ``refresh``: the module-level reference is assigned once, after
``backtestlab.service.top_up`` has succeeded, so a request that took ``current()`` keeps a
consistent history. ``refresh`` fetches the bonds site's cached ``/history.json`` (a window of
1, 2, 5 or 10 years ending on its latest stored day), logs one line with the outcome, and on
any failure keeps what it has. It runs as a background task: from the app's lifespan at
start-up, and from ``maybe_refresh`` (called by the ``run`` route) at most every 6 hours.
The 6 hours are measured on the wall clock (``time.time``), which keeps running while the
Fly machine is suspended; a monotonic clock may not, and a suspended process can live for
weeks. Nothing here waits for the network on a request's path.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
import time
import urllib.request
from collections.abc import Callable
from datetime import UTC, date, datetime, timedelta

from backtestlab.market import MarketHistory
from backtestlab.service import PayloadError, top_up
from backtestlab.storage import bundled_history

log = logging.getLogger(__name__)

BONDS_HISTORY_URL = "https://bonds.blessedshoh.dev/history.json"
WINDOW_YEARS = (1, 2, 5, 10)
FETCH_SECONDS = 20.0
REFRESH_EVERY_SECONDS = 6 * 3600.0
MAX_BODY_BYTES = 8_000_000
_CHUNK_BYTES = 64_000
USER_AGENT = "blessedshoh-api"

_history: MarketHistory | None = None
_load_lock = threading.Lock()
_last_begin: float | None = None  # when the last refresh began, on _clock
_task: asyncio.Task[None] | None = None  # kept so a running refresh is not garbage-collected
# Wall time, not monotonic: it runs on across a machine suspend, so the throttle ends 6 hours
# after the last refresh by the calendar. Tests replace it.
_clock: Callable[[], float] = time.time

# The two refusals of top_up's continuity check (backtestlab.service._require_overlap). They
# hold only dates, a universe tenor label and yields printed as numbers, so their text may be
# logged; matched whole, so a message that carries anything else logs only its type.
_DAY = r"[0-9]{4}-[0-9]{2}-[0-9]{2}"
_YIELD = r"-?[0-9]+(?:\.[0-9]+)?(?:e[+-]?[0-9]+)?"
_TENOR = r"(?:3 Mo|6 Mo|1 Yr|2 Yr|3 Yr|5 Yr|7 Yr|10 Yr)"
_CONTINUITY = (
    re.compile(
        rf"field 'days' \((?:{_DAY}\.\.{_DAY}|no days)\) must include the stored last day {_DAY}, "
        r"so the new days follow on without a gap"
    ),
    re.compile(
        rf"field 'yields' differs from the stored history on {_DAY} at tenor '{_TENOR}': "
        rf"stored {_YIELD}, received (?:{_YIELD}|null)"
    ),
)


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
    """The smallest of 1, 2, 5, 10 whose window, ending today, starts on or before ``last``.

    The bonds site's window ends on its latest stored day (about today) and reaches ``years``
    back, so a window that starts on or before ``last`` includes the stored last day: the
    overlap ``top_up`` needs to know the new days follow on. None when even 10 years does
    not reach ``last``.
    """
    for years in WINDOW_YEARS:
        if window_start(today, years) <= last:
            return years
    return None


def _fetch(url: str) -> bytes:
    """GET ``url``; the whole fetch (connect and body) must end within FETCH_SECONDS, and fit MAX_BODY_BYTES."""
    deadline = time.monotonic() + FETCH_SECONDS
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(request, timeout=FETCH_SECONDS) as response:
        chunks: list[bytes] = []
        size = 0
        while chunk := response.read(_CHUNK_BYTES):
            size += len(chunk)
            if size > MAX_BODY_BYTES:
                msg = f"the history body is longer than {MAX_BODY_BYTES} bytes"
                raise ValueError(msg)
            if time.monotonic() > deadline:
                msg = f"the history body did not arrive within {FETCH_SECONDS:g} s"
                raise TimeoutError(msg)
            chunks.append(chunk)
    return b"".join(chunks)


def _extend(fetch: Callable[[str], bytes], url: str, market: MarketHistory) -> MarketHistory:
    return top_up(market, json.loads(fetch(url)))


def _reason(error: Exception) -> str:
    """The error's type, plus its text for network errors and continuity refusals only.

    Other messages may quote the body, so they are not logged. A continuity refusal (the body
    leaves a hole after the stored last day, or disagrees with it) holds only a date, a tenor
    label and numbers, and it is what explains a stalled ``lastDay``.
    """
    if isinstance(error, OSError):
        return f"{type(error).__name__}: {' '.join(str(error).split())[:100]}"
    if isinstance(error, PayloadError) and any(p.fullmatch(str(error)) for p in _CONTINUITY):
        return f"{type(error).__name__}: {error}"
    return type(error).__name__


async def refresh(fetch: Callable[[str], bytes] | None = None, today: date | None = None) -> None:
    """Top the history up from the bonds site; one log line per outcome, the old history kept on any error."""
    global _history, _last_begin
    _last_begin = _clock()
    gap: int | None = None
    years: int | None = None
    try:
        fetch = _fetch if fetch is None else fetch
        today = datetime.now(UTC).date() if today is None else today
        market = current()
        last = market.days[-1]
        gap = (today - last).days
        if gap <= 0:
            log.info("history top-up: last day %s, gap %d days, nothing to fetch", last, gap)
            return
        years = choose_years(last, today)
        if years is None:
            log.warning("history top-up: last day %s, gap %d days is more than 10 years, nothing fetched", last, gap)
            return
        extended = await asyncio.to_thread(_extend, fetch, f"{BONDS_HISTORY_URL}?years={years}", market)
    except Exception as error:  # any failure keeps the stored history
        log.warning("history top-up failed: gap %s days, years=%s, %s; keeping the stored history", gap, years, _reason(error))
        return
    _history = extended
    log.info(
        "history top-up: gap %d days, years=%d, added %d days, now ends %s",
        gap, years, len(extended.days) - len(market.days), extended.days[-1],
    )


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
