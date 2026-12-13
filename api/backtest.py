"""The backtest lab's routes: backtestlab's JSON service behind the existing API.

All the work happens in backtestlab (``backtestlab.service.handle``), which turns a JSON
payload into the library's explicit objects and back and computes nothing itself. This
router checks the request's size and shape, runs the call off the event loop, and maps the
service's named errors to HTTP 422.

A ``run`` takes seconds of CPU and the machine is small, so runs are serialised: one at a
time, a waiting request gives up after ``SLOT_SECONDS`` (503), and a run that passes
``RUN_SECONDS`` is answered with 503. Python cannot stop a thread, so a timed-out run keeps
going in the background; the slot is released only by the thread's own done-callback, so a
new run never overlaps it. ``check`` and ``language`` are cheap and skip the slot.
"""

from __future__ import annotations

import asyncio
import json
import threading
from concurrent.futures import Future, ThreadPoolExecutor

from fastapi import APIRouter, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from api.backtest_history import current
from backtestlab.service import ROUTES, PayloadError, handle

MAX_BODY_BYTES = 64_000
SLOT_SECONDS = 10.0
RUN_SECONDS = 40.0
_POLL_SECONDS = 0.02

router = APIRouter(prefix="/backtest", tags=["backtest"])

# One slot for the whole process. A threading lock (not asyncio.Semaphore) because the thread
# that finishes the run releases it directly, from outside the event loop.
_slot = threading.Lock()
# One worker: runs are serialised anyway, and the default pool stays free for other routes.
_runner = ThreadPoolExecutor(max_workers=1, thread_name_prefix="backtest-run")


def _too_large(cap: int) -> HTTPException:
    return HTTPException(status_code=413, detail=f"request body over {cap:,} bytes")


async def _capped_body(request: Request, cap: int) -> bytes:
    """Read the body, refusing it from its declared length or as soon as it passes the cap."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > cap:
        raise _too_large(cap)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > cap:
            raise _too_large(cap)
    return bytes(body)


async def _payload(request: Request) -> dict:
    body = await _capped_body(request, MAX_BODY_BYTES)
    try:
        payload = json.loads(body)
    except json.JSONDecodeError as error:
        raise HTTPException(status_code=422, detail=f"request body is not JSON: {error}") from error
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="request body must be a JSON object")
    return payload


async def _acquire_slot() -> None:
    """Wait up to SLOT_SECONDS for the single run slot, or answer 503."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + SLOT_SECONDS
    while not _slot.acquire(blocking=False):
        if loop.time() >= deadline:
            raise HTTPException(status_code=503, detail="another run is in progress; try again in a few seconds")
        await asyncio.sleep(_POLL_SECONDS)


def _run_in_slot(route: str, payload: dict) -> Future:
    """Start the run in the worker; the slot is released when the thread really finishes."""
    try:
        future = _runner.submit(lambda: handle(route, payload, current()))
    except BaseException:
        _slot.release()
        raise
    future.add_done_callback(lambda _done: _slot.release())
    return future


async def _serve(route: str, payload: dict) -> dict:
    try:
        if route != "run":
            return dict(await run_in_threadpool(handle, route, payload, current()))
        await _acquire_slot()
        wrapped = asyncio.wrap_future(_run_in_slot(route, payload))
        try:
            # shield: a timeout or a client that went away must not touch the running thread.
            result = await asyncio.wait_for(asyncio.shield(wrapped), RUN_SECONDS)
        except asyncio.TimeoutError as error:
            wrapped.add_done_callback(lambda done: done.cancelled() or done.exception())  # mark retrieved
            raise HTTPException(status_code=503, detail=f"the run took longer than {RUN_SECONDS:g} s") from error
        return dict(result)
    except (PayloadError, ValueError) as error:
        raise HTTPException(status_code=422, detail=str(error)) from error


@router.get("/language")
async def language() -> dict:
    """The formula language: functions, names, examples, tutorial steps. Cheap, no slot."""
    return await _serve("language", {})


@router.post("/{route}")
async def backtest(route: str, request: Request) -> dict:
    """Check a formula or run a backtest."""
    if route not in ROUTES:
        raise HTTPException(status_code=404, detail=f"unknown route {route!r}; this API serves: {', '.join(ROUTES)}")
    if route == "language":
        raise HTTPException(status_code=405, detail="use GET for /backtest/language", headers={"Allow": "GET"})
    return await _serve(route, await _payload(request))
