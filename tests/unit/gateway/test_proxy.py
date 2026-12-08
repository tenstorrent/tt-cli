# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The gateway's HTTP app, driven in-process against a fake model server."""

from __future__ import annotations

import asyncio
import json

import pytest

pytest.importorskip("starlette", reason="needs the gateway extra")

import httpx
from starlette.applications import Starlette
from starlette.responses import JSONResponse, StreamingResponse
from starlette.routing import Route as HttpRoute

from tenstorrent.gateway.proxy import _form_field, _multipart_boundary, create_app
from tenstorrent.gateway.table import RouteTable
from tenstorrent.models.served import ServedModel

CHAT = "http://chat.upstream/v1"
OTHER = "http://other.upstream/v1"


def served(name, base_url, served_id):
    return ServedModel(
        name=name, backend="inference-server", container="c", container_id="abc",
        image="img:1", port=20000, base_url=base_url, status="running",
        health="healthy", started_at=None, uptime_s=None, profile=None,
        served_id=served_id,
    )


def table_of(*rows) -> RouteTable:
    table = RouteTable(task_for=lambda row: None)
    table.update(rows)
    return table


class Upstream:
    """A fake model server: records what reached it and echoes it back."""

    def __init__(self):
        self.requests: list[dict] = []
        self.app = Starlette(
            routes=[
                HttpRoute("/v1/chat/completions", self.chat, methods=["POST"]),
                HttpRoute("/v1/broken", self.broken, methods=["POST"]),
                HttpRoute("/v1/stream", self.stream, methods=["POST"]),
                HttpRoute("/v1/audio/transcriptions", self.transcribe, methods=["POST"]),
            ]
        )

    async def _record(self, request):
        body = await request.body()
        seen = {
            "host": request.url.hostname,
            "path": request.url.path,
            "query": str(request.query_params),
            "headers": dict(request.headers),
            "body": body,
        }
        self.requests.append(seen)
        return seen

    async def chat(self, request):
        seen = await self._record(request)
        model = json.loads(seen["body"])["model"]
        return JSONResponse({"object": "chat.completion", "model": model, "host": seen["host"]})

    async def broken(self, request):
        await self._record(request)
        return JSONResponse({"detail": "the model fell over"}, status_code=500)


    async def stream(self, request):
        await self._record(request)

        async def events():
            for token in ("Hel", "lo"):
                yield f"data: {json.dumps({'choices': [{'delta': {'content': token}}]})}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    async def transcribe(self, request):
        seen = await self._record(request)
        return JSONResponse({"text": "hello", "bytes": len(seen["body"])})


def call(table, method, path, *, upstream=None, transport=None, **kwargs) -> httpx.Response:
    """One request through a gateway whose upstream client reaches `upstream`."""

    async def run():
        to_models = transport or httpx.ASGITransport(app=(upstream or Upstream()).app)
        async with httpx.AsyncClient(transport=to_models) as upstream_client:
            gateway = create_app(table, upstream_client, max_body_bytes=1024)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway), base_url="http://gateway"
            ) as caller:
                return await caller.request(method, path, **kwargs)

    return asyncio.run(run())


def chat(model="Qwen3-32B", **extra):
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **extra}


# -- the gateway's own endpoints --------------------------------------------------------
def test_health_counts_the_routed_models():
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "GET", "/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "models": 1}
    assert call(RouteTable(), "GET", "/health").json()["models"] == 0


def test_status_serves_what_the_gateway_process_reports():
    async def run(status):
        async with httpx.AsyncClient() as upstream_client:
            gateway = create_app(RouteTable(), upstream_client, status=status)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=gateway), base_url="http://gateway"
            ) as caller:
                return (await caller.get("/status")).json()

    reported = {"mdns": None, "models": [{"name": "Qwen3-32B"}]}
    assert asyncio.run(run(lambda: reported)) == {"status": "ok", **reported}
    assert asyncio.run(run(None)) == {"status": "ok"}


def test_models_lists_each_friendly_name_once():
    table = table_of(
        served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"),
        served("Qwen3-32B", OTHER, "Qwen/Qwen3-32B"),
        served("whisper-large-v3", "http://audio.upstream/v1", "openai/whisper-large-v3"),
    )
    doc = call(table, "GET", "/v1/models").json()
    assert doc["object"] == "list"
    assert [model["id"] for model in doc["data"]] == ["Qwen3-32B", "whisper-large-v3"]
    assert all(model["object"] == "model" for model in doc["data"])


# -- routing a JSON request -------------------------------------------------------------
def test_a_json_request_reaches_its_model_under_the_served_id():
    upstream = Upstream()
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(
        table, "POST", "/v1/chat/completions?trace=1", upstream=upstream,
        json=chat(temperature=0.2), headers={"Authorization": "Bearer caller-key"},
    )
    assert response.status_code == 200
    assert response.json()["model"] == "Qwen/Qwen3-32B"
    [seen] = upstream.requests
    assert (seen["host"], seen["path"], seen["query"]) == (
        "chat.upstream", "/v1/chat/completions", "trace=1"
    )
    # Everything but the model id is the caller's request.
    assert json.loads(seen["body"]) == chat("Qwen/Qwen3-32B", temperature=0.2)
    assert seen["headers"]["authorization"] == "Bearer caller-key"
    assert seen["headers"]["content-length"] == str(len(seen["body"]))


def test_the_response_is_marked_as_not_to_be_buffered():
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "POST", "/v1/chat/completions", json=chat())
    assert response.headers["content-type"] == "application/json"
    assert response.headers["cache-control"] == "no-cache"
    assert response.headers["x-accel-buffering"] == "no"


def test_the_same_model_on_two_servers_is_used_in_turn():
    upstream = Upstream()
    table = table_of(
        served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"), served("Qwen3-32B", OTHER, "Qwen/Qwen3-32B")
    )
    hosts = [
        call(table, "POST", "/v1/chat/completions", upstream=upstream, json=chat()).json()["host"]
        for _ in range(3)
    ]
    assert hosts == ["chat.upstream", "other.upstream", "chat.upstream"]


# -- errors -----------------------------------------------------------------------------
@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"json": {"messages": []}},
        {"json": {"model": ""}},
        {"json": {"model": 7}},
        {"json": ["not", "an", "object"]},
        {"content": b"not json", "headers": {"Content-Type": "application/json"}},
        {},
    ],
)
def test_a_request_that_names_no_model_is_a_400(request_kwargs):
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "POST", "/v1/chat/completions", **request_kwargs)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["type"] == "invalid_request_error"
    assert error["param"] == "model"


def test_an_unknown_model_is_a_404_model_not_found():
    upstream = Upstream()
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "POST", "/v1/chat/completions", upstream=upstream, json=chat("gpt-4o"))
    assert response.status_code == 404
    error = response.json()["error"]
    assert error["code"] == "model_not_found"
    assert "gpt-4o" in error["message"]
    assert upstream.requests == []


def test_an_upstream_error_is_passed_through_as_it_is():
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "POST", "/v1/broken", json=chat())
    assert response.status_code == 500
    assert response.json() == {"detail": "the model fell over"}


def test_a_path_the_upstream_does_not_have_is_its_404_not_ours():
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "POST", "/v1/no/such/endpoint", json=chat())
    assert response.status_code == 404
    assert "error" not in response.text


def test_an_unreachable_upstream_is_a_502():
    def refuse(request):
        raise httpx.ConnectError("All connection attempts failed", request=request)

    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(
        table, "POST", "/v1/chat/completions", transport=httpx.MockTransport(refuse), json=chat()
    )
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "upstream_unreachable"
    assert "Qwen3-32B" in error["message"]


def test_an_upstream_that_never_answers_is_a_504():
    def stall(request):
        raise httpx.ReadTimeout("timed out", request=request)

    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(
        table, "POST", "/v1/chat/completions", transport=httpx.MockTransport(stall), json=chat()
    )
    assert response.status_code == 504
    assert response.json()["error"]["code"] == "upstream_timeout"


def test_a_body_over_the_cap_is_refused_before_it_is_forwarded():
    upstream = Upstream()
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(
        table, "POST", "/v1/chat/completions", upstream=upstream,
        json=chat(padding="x" * 2048),
    )
    assert response.status_code == 413
    assert response.json()["error"]["code"] == "request_too_large"
    assert upstream.requests == []


# -- streaming --------------------------------------------------------------------------
def test_an_event_stream_is_relayed_unmodified():
    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(table, "POST", "/v1/stream", json=chat(stream=True))
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.text == (
        'data: {"choices": [{"delta": {"content": "Hel"}}]}\n\n'
        'data: {"choices": [{"delta": {"content": "lo"}}]}\n\n'
        "data: [DONE]\n\n"
    )


class _DyingStream(httpx.AsyncByteStream):
    async def __aiter__(self):
        yield b'data: {"choices": []}\n\n'
        raise httpx.ReadError("connection reset")


@pytest.mark.parametrize(
    ("content_type", "ends_with_error"),
    [("text/event-stream; charset=utf-8", True), ("application/octet-stream", False)],
)
def test_an_upstream_that_dies_mid_stream_ends_an_event_stream_with_an_error(
    content_type, ends_with_error
):
    def die(request):
        return httpx.Response(200, headers={"content-type": content_type}, stream=_DyingStream())

    table = table_of(served("Qwen3-32B", CHAT, "Qwen/Qwen3-32B"))
    response = call(
        table, "POST", "/v1/stream", transport=httpx.MockTransport(die), json=chat(stream=True)
    )
    assert response.status_code == 200
    first, _, rest = response.text.partition("\n\n")
    assert first == 'data: {"choices": []}'
    if ends_with_error:
        error = json.loads(rest.removeprefix("data: "))["error"]
        assert error["code"] == "upstream_interrupted"
        assert "connection reset" in error["message"]
    else:
        assert rest == ""


# -- multipart uploads ------------------------------------------------------------------
AUDIO = bytes(range(256)) + b"\r\n--not-the-boundary\r\n"


def _form(*parts: bytes, boundary=b"XyZ") -> bytes:
    return b"".join(b"--" + boundary + b"\r\n" + part + b"\r\n" for part in parts) + (
        b"--" + boundary + b"--\r\n"
    )


def _upload(model: bytes | None) -> bytes:
    parts = [
        b'Content-Disposition: form-data; name="file"; filename="clip.wav"\r\n'
        b"Content-Type: audio/wav\r\n\r\n" + AUDIO,
        b'Content-Disposition: form-data; name="language"\r\n\r\nen',
    ]
    if model is not None:
        parts.insert(1, b'Content-Disposition: form-data; name="model"\r\n\r\n' + model)
    return _form(*parts)


UPLOAD_HEADERS = {"Content-Type": "multipart/form-data; boundary=XyZ"}


def test_an_upload_is_routed_by_its_model_form_field():
    upstream = Upstream()
    table = table_of(served("whisper-large-v3", CHAT, "openai/whisper-large-v3"))
    response = call(
        table, "POST", "/v1/audio/transcriptions", upstream=upstream,
        content=_upload(b"Whisper-Large-V3"), headers=UPLOAD_HEADERS,
    )
    assert response.status_code == 200
    assert response.json()["text"] == "hello"
    [seen] = upstream.requests
    # The served id replaced the friendly name; every other byte is the upload.
    assert seen["body"] == _upload(b"openai/whisper-large-v3")
    assert seen["headers"]["content-type"] == UPLOAD_HEADERS["Content-Type"]
    assert seen["headers"]["content-length"] == str(len(seen["body"]))


@pytest.mark.parametrize("model", [None, b"", b"  "])
def test_an_upload_without_a_model_field_is_a_400(model):
    table = table_of(served("whisper-large-v3", CHAT, "openai/whisper-large-v3"))
    response = call(
        table, "POST", "/v1/audio/transcriptions",
        content=_upload(model), headers=UPLOAD_HEADERS,
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "model"


def test_form_field_finds_only_the_plain_field_of_that_name():
    body = _form(
        b'Content-Disposition: form-data; name="file"; filename="model"\r\n\r\nRIFF',
        b'Content-Disposition: form-data; name="model_extra"\r\n\r\nno',
        b'content-disposition: form-data; name="model"\r\n\r\nwhisper',
    )
    start, end = _form_field(body, b"XyZ", "model")
    assert body[start:end] == b"whisper"
    assert _form_field(body, b"XyZ", "language") is None
    assert _form_field(b"", b"XyZ", "model") is None
    assert _form_field(body[: start + 3], b"XyZ", "model") is None  # cut off mid-value


def test_multipart_boundary_is_read_from_the_content_type():
    assert _multipart_boundary('multipart/form-data; boundary="a b"') == b"a b"
    assert _multipart_boundary("Multipart/Form-Data; boundary=abc") == b"abc"
    assert _multipart_boundary("multipart/form-data") is None
    assert _multipart_boundary("application/json") is None
    assert _multipart_boundary("") is None
