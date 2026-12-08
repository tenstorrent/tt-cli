# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The gateway's HTTP side: one ASGI app in front of every routed model.

A generic passthrough rather than a handler per endpoint. Any request under
/v1 names its model in the body; the gateway looks that up in the route table,
swaps in the id the model's own server expects, and forwards the same method
and path. The response comes back as the server sent it, streamed, so
whatever the model servers speak under /v1 works without the gateway knowing
about it.

The gateway has no authentication of its own. A caller's Authorization header
is forwarded untouched.

Request bodies are buffered in memory, up to a cap, so the model can be read
out of them. That is a shortcut of this first version: an upload is held in
full before it is forwarded.

The upstream timeouts and the mapping of transport failures to 502/504 follow
tt-studio's model proxy (`post_audio_for_transcription`, Apache-2.0)."""

from __future__ import annotations

import json
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect, Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route as HttpRoute

from .table import RouteTable

MAX_BODY_BYTES = 200 * 1024 * 1024
# A model can take minutes over one response (long audio, a slow first token),
# so the read timeout is generous; an unreachable server fails fast.
CONNECT_TIMEOUT_S = 10.0
READ_TIMEOUT_S = 900.0

# Not forwarded in either direction: they describe one connection, not the
# message (RFC 9110 §7.6.1). Host and Content-Length are set again by httpx for
# the upstream request, whose body may differ in length from the caller's.
_HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade",
}
_NOT_FORWARDED = _HOP_BY_HOP | {"host", "content-length"}
# The body is relayed byte for byte, so the headers that say how to read it go
# with it. Nothing else of the upstream's is the caller's business.
_RESPONSE_HEADERS = ("content-type", "content-encoding")
# A proxy between the gateway and the caller must not hold a token stream back.
_NO_BUFFERING = {"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}


def new_client() -> httpx.AsyncClient:
    """The one upstream client a gateway shares between requests."""
    return httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=CONNECT_TIMEOUT_S, read=READ_TIMEOUT_S, write=READ_TIMEOUT_S, pool=None
        ),
        # Model servers are on this machine: never send them through a proxy the
        # environment configures.
        trust_env=False,
    )


def create_app(
    table: RouteTable,
    client: httpx.AsyncClient,
    *,
    max_body_bytes: int = MAX_BODY_BYTES,
) -> Starlette:
    """The gateway app. The caller owns `client` and closes it."""

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok", "models": len(_model_names(table))})

    async def models(request: Request) -> Response:
        data = [
            {"id": name, "object": "model", "created": 0, "owned_by": "tenstorrent"}
            for name in _model_names(table)
        ]
        return JSONResponse({"object": "list", "data": data})

    async def forward(request: Request) -> Response:
        try:
            body = await _read_body(request, max_body_bytes)
        except ClientDisconnect:
            return Response(status_code=499)
        if body is None:
            return _error(
                413,
                f"The request body is larger than this gateway accepts "
                f"({max_body_bytes} bytes).",
                code="request_too_large",
            )
        model, rewrite = _model_in(request, body)
        if model is None:
            return _error(
                400,
                "The request does not name a model. Set `model` to one of the ids "
                "GET /v1/models lists.",
                param="model",
                code="model_required",
            )
        route = table.resolve(model)
        if route is None:
            return _error(
                404,
                f"The model `{model}` does not exist or is not being served.",
                param="model",
                code="model_not_found",
            )
        headers = [
            (name, value)
            for name, value in request.headers.items()
            if name.lower() not in _NOT_FORWARDED
        ]
        if "accept-encoding" not in request.headers:
            # httpx would otherwise ask for gzip on its own account, and the
            # caller would get a compressed body it never offered to take.
            headers.append(("accept-encoding", "identity"))
        upstream_request = client.build_request(
            request.method,
            f"{route.base_url}/{request.path_params['path']}",
            params=request.query_params.multi_items(),
            headers=headers,
            content=rewrite(route.served_id),
        )
        try:
            upstream = await client.send(upstream_request, stream=True)
        except httpx.TimeoutException as exc:
            status = 502 if isinstance(exc, httpx.ConnectTimeout) else 504
            return _error(
                status,
                f"The server for `{route.name}` did not answer in time.",
                error_type="upstream_error",
                code="upstream_timeout",
            )
        except httpx.RequestError as exc:
            return _error(
                502,
                f"Could not reach the server for `{route.name}`: {exc}",
                error_type="upstream_error",
                code="upstream_unreachable",
            )
        relayed = {
            name: upstream.headers[name] for name in _RESPONSE_HEADERS if name in upstream.headers
        }
        return StreamingResponse(
            upstream.aiter_raw(),
            status_code=upstream.status_code,
            headers={**relayed, **_NO_BUFFERING},
            background=BackgroundTask(upstream.aclose),
        )

    return Starlette(
        routes=[
            HttpRoute("/health", health, methods=["GET"]),
            HttpRoute("/v1/models", models, methods=["GET"]),
            HttpRoute(
                "/v1/{path:path}",
                forward,
                methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
            ),
        ]
    )


def _model_names(table: RouteTable) -> list[str]:
    """Each routed model once, however many servers run it."""
    return list(dict.fromkeys(route.name for route in table.routes()))


def _error(
    status: int,
    message: str,
    *,
    error_type: str = "invalid_request_error",
    param: str | None = None,
    code: str | None = None,
) -> JSONResponse:
    """An error in the shape OpenAI clients parse."""
    return JSONResponse(
        {"error": {"message": message, "type": error_type, "param": param, "code": code}},
        status_code=status,
    )


async def _read_body(request: Request, limit: int) -> bytes | None:
    """The whole request body, or None once it passes `limit`."""
    declared = request.headers.get("content-length", "")
    if declared.isdigit() and int(declared) > limit:
        return None
    chunks: list[bytes] = []
    size = 0
    async for chunk in request.stream():
        size += len(chunk)
        if size > limit:
            return None
        chunks.append(chunk)
    return b"".join(chunks)


def _model_in(request: Request, body: bytes) -> tuple[str | None, Any]:
    """The model a request names, and a function giving the body with that
    model replaced by another id. (None, _) when it names none."""
    try:
        doc = json.loads(body)
    except ValueError:
        return None, None
    if not isinstance(doc, dict) or not isinstance(doc.get("model"), str) or not doc["model"]:
        return None, None
    return doc["model"], lambda served_id: json.dumps({**doc, "model": served_id}).encode()
