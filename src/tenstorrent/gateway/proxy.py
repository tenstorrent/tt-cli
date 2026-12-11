# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The gateway's HTTP side: one ASGI app in front of every routed model.

A generic passthrough rather than a handler per endpoint. Any request under
/v1 names its model in the body (a JSON field, or a form field for an upload);
the gateway looks that up in the route table,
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
tt-studio's model proxy (`post_audio_for_transcription`), and the relay loop
with its mid-stream error event follows `stream_openai_passthrough`; both are
Apache-2.0."""

from __future__ import annotations

import json
import re
from email.message import Message
from typing import Any, Callable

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
    status: Callable[[], dict] | None = None,
) -> Starlette:
    """The gateway app. The caller owns `client` and closes it.

    `status` supplies the document GET /status answers with: what the process
    running the gateway knows beyond the route table (whether it is advertised,
    above all), for `tt advertise status` in another process to read."""

    async def health(request: Request) -> Response:
        return JSONResponse({"status": "ok", "models": len(_model_names(table))})

    async def gateway_status(request: Request) -> Response:
        return JSONResponse({"status": "ok", **(status() if status is not None else {})})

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
            _relay(upstream),
            status_code=upstream.status_code,
            headers={**relayed, **_NO_BUFFERING},
            background=BackgroundTask(upstream.aclose),
        )

    return Starlette(
        routes=[
            HttpRoute("/health", health, methods=["GET"]),
            HttpRoute("/status", gateway_status, methods=["GET"]),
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


async def _relay(upstream: httpx.Response):
    """The upstream's body as it arrives, chunk for chunk.

    Once the status line has gone out, a failure can no longer change it. An
    event stream gets a final error event, so an OpenAI client reports the
    failure instead of treating a cut-off stream as a finished answer; any
    other body just ends short of its length."""
    try:
        async for chunk in upstream.aiter_raw():
            yield chunk
    except httpx.RequestError as exc:
        if upstream.headers.get("content-type", "").startswith("text/event-stream"):
            error = {
                "message": f"The model server stopped responding mid-stream: {exc}",
                "type": "upstream_error",
                "param": None,
                "code": "upstream_interrupted",
            }
            yield f"data: {json.dumps({'error': error})}\n\n".encode()


_FORM_FIELD_NAME = re.compile(rb'[;\s]name="([^"]*)"', re.IGNORECASE)


def _multipart_boundary(content_type: str) -> bytes | None:
    header = Message()
    header["content-type"] = content_type
    if header.get_content_type() != "multipart/form-data":
        return None
    boundary = header.get_param("boundary")
    return boundary.encode() if isinstance(boundary, str) and boundary else None


def _form_field(body: bytes, boundary: bytes, field: str) -> tuple[int, int] | None:
    """Where the value of a plain (non-file) form field sits in a multipart
    body, as a [start, end) byte range. None when the form has no such field.

    The body is walked part by part rather than parsed into objects: only one
    short value is wanted, and everything else (an audio file, usually) is
    forwarded untouched."""
    delimiter = b"--" + boundary
    start = body.find(delimiter)
    while start != -1:
        headers_at = start + len(delimiter)
        if body.startswith(b"--", headers_at):  # the closing delimiter
            return None
        value_at = body.find(b"\r\n\r\n", headers_at)
        if value_at == -1:
            return None
        value_at += 4
        following = body.find(b"\r\n" + delimiter, value_at)
        if following == -1:
            return None
        for line in body[headers_at:value_at].split(b"\r\n"):
            if not line.lower().startswith(b"content-disposition:"):
                continue
            name = _FORM_FIELD_NAME.search(line)
            if name and name.group(1) == field.encode() and b"filename" not in line.lower():
                return value_at, following
        start = following + 2
    return None


def _model_in(request: Request, body: bytes) -> tuple[str | None, Any]:
    """The model a request names, and a function giving the body with that
    model replaced by another id. (None, _) when it names none."""
    boundary = _multipart_boundary(request.headers.get("content-type", ""))
    if boundary is not None:
        span = _form_field(body, boundary, "model")
        model = body[span[0] : span[1]].decode(errors="replace").strip() if span else ""
        if not model:
            return None, None
        return model, lambda served_id: body[: span[0]] + served_id.encode() + body[span[1] :]
    try:
        doc = json.loads(body)
    except ValueError:
        return None, None
    if not isinstance(doc, dict) or not isinstance(doc.get("model"), str) or not doc["model"]:
        return None, None
    return doc["model"], lambda served_id: json.dumps({**doc, "model": served_id}).encode()
