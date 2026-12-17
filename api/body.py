"""Reading a request body: a byte cap, then one JSON object. Shared by the lab routers."""

from __future__ import annotations

import json

from fastapi import HTTPException, Request


def too_large(cap: int) -> HTTPException:
    return HTTPException(status_code=413, detail=f"request body over {cap:,} bytes")


async def capped_body(request: Request, cap: int) -> bytes:
    """Read the body, refusing it from its declared length or as soon as it passes the cap."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > cap:
        raise too_large(cap)
    body = bytearray()
    async for chunk in request.stream():
        body += chunk
        if len(body) > cap:
            raise too_large(cap)
    return bytes(body)


async def json_object(request: Request, cap: int) -> dict:
    """The body as a JSON object, or 413 over the cap and 422 for anything that is not one."""
    body = await capped_body(request, cap)
    try:
        payload = json.loads(body)
    except (ValueError, RecursionError) as error:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise HTTPException(status_code=422, detail=f"request body is not JSON: {error}") from error
    if not isinstance(payload, dict):
        raise HTTPException(status_code=422, detail="request body must be a JSON object")
    return payload
