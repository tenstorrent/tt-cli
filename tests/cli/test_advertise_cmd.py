# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt advertise`: the command around the gateway. The gateway's parts have
their own unit tests; here it is registration, the guards before start-up, the
status probe, and one real foreground run stopped with Ctrl-C."""

from __future__ import annotations

import importlib.util
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest

from tenstorrent.cli import app
from tenstorrent.commands import advertise
from tenstorrent.errors import ExitCode
from tenstorrent.gateway.table import Route

needs_extra = pytest.mark.skipif(
    any(importlib.util.find_spec(name) is None for name in advertise.GATEWAY_EXTRA),
    reason="needs the gateway extra",
)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def test_advertise_is_listed_as_experimental_and_unauthenticated(runner, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    [listed] = [
        line for line in runner.invoke(app, ["--help"]).output.splitlines()
        if line.strip("│ ").startswith("advertise")
    ]
    assert "Experimental" in listed
    assert "No authentication" in listed
    result = runner.invoke(app, ["advertise", "--help"])
    assert result.exit_code == 0
    assert "start" in result.output and "status" in result.output


# -- start: guards ----------------------------------------------------------------------
def test_start_without_the_extra_prints_the_install_command(runner, monkeypatch):
    real_find_spec = importlib.util.find_spec
    monkeypatch.setattr(
        importlib.util,
        "find_spec",
        lambda name, *a: None if name in ("uvicorn", "zeroconf") else real_find_spec(name, *a),
    )
    result = runner.invoke(app, ["advertise", "start"])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert "tenstorrent[gateway]" in result.output
    assert "uvicorn, zeroconf" in result.output


@needs_extra
def test_start_on_a_port_already_in_use_says_so(runner):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        result = runner.invoke(
            app, ["advertise", "start", "--host", "127.0.0.1", "--port", str(port)]
        )
    assert result.exit_code == ExitCode.ERROR
    assert f"Cannot listen on 127.0.0.1:{port}" in result.output
    assert "--port" in result.output


# -- the routing line -------------------------------------------------------------------
def _route(name, task, port=20000):
    return Route(name, name, f"http://127.0.0.1:{port}/v1", "inference-server", task)


def test_routing_line_names_each_model_once_with_its_kind():
    line = advertise._routing_line([
        _route("Qwen3-32B", "text-generation"),
        _route("Qwen3-32B", "text-generation", 20001),
        _route("whisper-large-v3", "automatic-speech-recognition", 20002),
        _route("someone/their-bundle", None, 20003),
    ])
    assert line == (
        "Routing 3 models: Qwen3-32B (chat), whisper-large-v3 (transcription), "
        "someone/their-bundle"
    )
    assert advertise._routing_line([_route("Qwen3-32B", "text-generation")]) == (
        "Routing 1 model: Qwen3-32B (chat)"
    )
    assert advertise._routing_line([]).startswith("Routing no models")


# -- status -----------------------------------------------------------------------------
def _records(*tokens):
    from tenstorrent.gateway.mdns import Records

    txt = {"txtvers": "1", **({"protocols": ",".join(tokens)} if tokens else {})}
    return Records(
        instance="Tenstorrent Local AI Server", host="quietbox-tenstorrent", port=21000, txt=txt, subtypes=()
    )


ROUTES = [
    _route("Qwen3-32B", "text-generation"),
    _route("Qwen3-32B", "text-generation", 20001),
    _route("whisper-large-v3", "automatic-speech-recognition", 20002),
    _route("someone/their-bundle", None, 20003),
    _route("mochi", "text-to-video", 20004),
]


def test_status_doc_lists_each_model_once_with_its_place_in_the_mdns_record():
    doc = advertise._status_doc(ROUTES, _records("chat-completions", "transcriptions"))
    assert doc["mdns"] == {
        "instance": "Tenstorrent Local AI Server",
        "host": "quietbox-tenstorrent.local",
        "service_type": "_ai-gateway._tcp",
        "protocols": ["chat-completions", "transcriptions"],
    }
    assert doc["models"][0] == {
        "name": "Qwen3-32B", "served_id": "Qwen3-32B", "task": "text-generation",
        "servers": 2, "protocol": "chat-completions", "advertised": True,
    }
    assert [(m["name"], m["protocol"], m["advertised"]) for m in doc["models"][1:]] == [
        ("whisper-large-v3", "transcriptions", True),
        # Routed, but nothing in the record says so: no known task, or a task
        # with no protocol.
        ("someone/their-bundle", None, False),
        ("mochi", None, False),
    ]


def test_status_doc_without_mdns_advertises_nothing():
    doc = advertise._status_doc(ROUTES, None)
    assert doc["mdns"] is None
    assert not any(model["advertised"] for model in doc["models"])
    # What it would be advertised under is still known.
    assert doc["models"][0]["protocol"] == "chat-completions"


def test_status_doc_does_not_claim_a_protocol_the_record_has_not_caught_up_with():
    doc = advertise._status_doc(ROUTES, _records("chat-completions"))
    assert [m["advertised"] for m in doc["models"][:2]] == [True, False]
    assert advertise._status_doc([], _records())["mdns"]["protocols"] == []


def _status_body(routes, announced) -> dict:
    return {"status": "ok", **advertise._status_doc(routes, announced)}


@pytest.fixture
def status_server():
    """A stand-in gateway answering GET /status with whatever the test sets."""
    reply = {
        "status": 200,
        "body": _status_body(ROUTES, _records("chat-completions", "transcriptions")),
    }

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            payload = json.dumps(reply["body"]).encode()
            self.send_response(reply["status"] if self.path == "/status" else 404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield server.server_address[1], reply
    server.shutdown()
    server.server_close()


@pytest.fixture
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")


def _row(output: str, model: str) -> list[str]:
    """The cells of the table row for `model`."""
    [line] = [line for line in output.splitlines() if model in line]
    return [cell.strip() for cell in line.strip().strip("│").split("│")]


def test_status_lists_the_models_and_how_each_is_advertised(runner, status_server, wide_terminal):
    port, _ = status_server
    result = runner.invoke(app, ["advertise", "status", "--port", str(port)])
    assert result.exit_code == 0
    assert f"Gateway running at http://127.0.0.1:{port}/v1, routing 4 models" in result.output
    assert 'Advertised over mDNS as "Tenstorrent Local AI Server" (_ai-gateway._tcp)' in result.output
    assert _row(result.output, "Qwen3-32B") == ["Qwen3-32B", "chat", "2", "chat-completions"]
    assert _row(result.output, "whisper-large-v3") == [
        "whisper-large-v3", "transcription", "1", "transcriptions",
    ]
    assert _row(result.output, "their-bundle") == ["someone/their-bundle", "—", "1", "—"]
    assert _row(result.output, "mochi") == ["mochi", "video", "1", "—"]


def test_status_says_when_the_gateway_is_not_advertised(runner, status_server, wide_terminal):
    port, reply = status_server
    reply["body"] = _status_body(ROUTES, None)
    result = runner.invoke(app, ["advertise", "status", "--port", str(port)])
    assert result.exit_code == 0
    assert "Not advertised over mDNS" in result.output
    assert _row(result.output, "Qwen3-32B") == ["Qwen3-32B", "chat", "2", "—"]


def test_status_with_nothing_routed_is_still_a_running_gateway(runner, status_server):
    port, reply = status_server
    reply["body"] = _status_body([], _records())
    result = runner.invoke(app, ["advertise", "status", "--port", str(port)])
    assert result.exit_code == 0
    assert "routing 0 models" in result.output
    assert 'Advertised over mDNS as "Tenstorrent Local AI Server"' in result.output


def test_status_json(runner, status_server):
    port, reply = status_server
    result = runner.invoke(app, ["advertise", "status", "--port", str(port), "--json"])
    assert json.loads(result.output) == {
        "running": True,
        "base_url": f"http://127.0.0.1:{port}/v1",
        "mdns": reply["body"]["mdns"],
        "models": reply["body"]["models"],
    }


def test_status_with_nothing_listening_is_an_error_with_a_next_step(runner):
    result = runner.invoke(app, ["advertise", "status", "--port", str(free_port())])
    assert result.exit_code == ExitCode.ERROR
    assert "No gateway answered" in result.output
    assert "tt advertise start" in result.output


@pytest.mark.parametrize(
    "reply", [{"status": 404, "body": {}}, {"status": 200, "body": {"unrelated": True}}]
)
def test_status_against_something_that_is_not_a_gateway_is_an_error(
    runner, status_server, reply
):
    port, current = status_server
    current.update(reply)
    result = runner.invoke(app, ["advertise", "status", "--port", str(port)])
    assert result.exit_code == ExitCode.ERROR
    assert "No gateway answered" in result.output


# -- start: one real run ----------------------------------------------------------------
@needs_extra
def test_start_serves_until_ctrl_c_and_exits_cleanly(tmp_path):
    """The real process on a real socket: it comes up, says it is open, answers
    /health and /v1/models, and Ctrl-C ends it with exit 0. No mDNS, no models."""
    # An empty PATH: no docker, so the listing is bare-metal servers only, and
    # the isolated dirs hold none. The default endpoint may still be probed, so
    # the model count is not asserted.
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "tenstorrent", "advertise", "start",
         "--host", "127.0.0.1", "--port", str(port), "--no-mdns"],
        env={**os.environ, "PATH": str(empty_bin)},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
    )
    try:
        health = None
        deadline = time.monotonic() + 30
        while health is None and time.monotonic() < deadline and process.poll() is None:
            try:
                health = httpx.get(f"http://127.0.0.1:{port}/health", timeout=1, trust_env=False)
            except httpx.HTTPError:
                time.sleep(0.1)
        assert health is not None, process.communicate(timeout=5)[0]
        assert health.json()["status"] == "ok"
        listed = httpx.get(f"http://127.0.0.1:{port}/v1/models", timeout=5, trust_env=False)
        assert listed.json()["object"] == "list"
        status = httpx.get(f"http://127.0.0.1:{port}/status", timeout=5, trust_env=False).json()
        assert status["mdns"] is None  # --no-mdns
        assert isinstance(status["models"], list)
        process.send_signal(signal.SIGINT)
        output = process.communicate(timeout=20)[0]
    finally:
        if process.poll() is None:
            process.kill()
    assert process.returncode == 0, output
    assert f"Gateway listening on http://127.0.0.1:{port}/v1 (no authentication)" in output
    assert "Advertising" not in output
    assert "Gateway stopped." in output


@needs_extra
def test_start_json_prints_the_start_up_facts_once(tmp_path):
    empty_bin = tmp_path / "empty-bin"
    empty_bin.mkdir()
    port = free_port()
    process = subprocess.Popen(
        [sys.executable, "-m", "tenstorrent", "advertise", "start", "--json",
         "--host", "127.0.0.1", "--port", str(port), "--no-mdns"],
        env={**os.environ, "PATH": str(empty_bin)},
        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True,
    )
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline and process.poll() is None:
            try:
                httpx.get(f"http://127.0.0.1:{port}/health", timeout=1, trust_env=False)
                break
            except httpx.HTTPError:
                time.sleep(0.1)
        process.send_signal(signal.SIGINT)
        stdout = process.communicate(timeout=20)[0]
    finally:
        if process.poll() is None:
            process.kill()
    assert process.returncode == 0
    doc = json.loads(stdout)
    assert doc["base_url"] == f"http://127.0.0.1:{port}/v1"
    assert doc["authentication"] is False
    assert doc["advertised_as"] is None
    assert isinstance(doc["models"], list)
