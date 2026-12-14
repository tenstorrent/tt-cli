# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Application usage events (telemetry/app_events.py): same consent, same shape rules,
and — the point — events the drain actually sends."""

from __future__ import annotations

import json
import uuid
from datetime import datetime

import pytest

from tenstorrent.cli import app
from tenstorrent.config.paths import get_paths
from tenstorrent.config.store import ConfigStore
from tenstorrent.errors import TTError
from tenstorrent.telemetry import session as session_module
from tenstorrent.telemetry.app_events import (
    APP_EVENT_BASE_PROPERTIES,
    MAX_PROPERTIES,
    build_app_event,
    record_app_event,
)
from tenstorrent.telemetry.drain import build_batch
from tenstorrent.telemetry.spool import Spool
from tenstorrent.telemetry.state import TelemetryState

pytestmark = pytest.mark.fakes_only


@pytest.fixture
def spooling(monkeypatch):
    """Opted in, async mode, an endpoint nobody serves, no hand-off."""
    monkeypatch.delenv("TT_TELEMETRY_DISABLED", raising=False)
    monkeypatch.delenv("DO_NOT_TRACK", raising=False)
    monkeypatch.setenv("TT_TELEMETRY_ENDPOINT", "http://127.0.0.1:1/batch/")
    monkeypatch.setenv("TT_TELEMETRY_POSTHOG_KEY", "phc_test_key")
    monkeypatch.setattr(session_module, "spawn_drainer", lambda *a, **k: False)
    ConfigStore(get_paths()).set("telemetry.enabled", True)
    return Spool(get_paths())


def _record(**kw):
    paths = get_paths()
    return record_app_event(paths, ConfigStore(paths), **kw)



def test_an_app_event_is_what_the_drain_sends(spooling):
    result = _record(app="studio", event="plugin_bound", app_version="2.0.0-alpha.1",
                     properties={"plugin": "com.tenstorrent.chat", "model": "meta-llama/Llama-3.1-8B"})
    assert result.recorded and result.status == "recorded" and result.dropped == ()
    lines = Spool(get_paths()).take()
    batch = build_batch(lines)
    assert len(batch) == 1, "the drain must keep app events, not skip them"
    event = batch[0]
    assert event["event"] == "studio_plugin_bound"
    uuid.UUID(event["uuid"])
    assert event["distinct_id"] == TelemetryState(get_paths()).instance_id()
    assert datetime.fromisoformat(event["timestamp"]).tzinfo is not None
    props = event["properties"]
    assert props["plugin"] == "com.tenstorrent.chat"
    assert props["model"] == "meta-llama/Llama-3.1-8B"
    assert props["app"] == "studio" and props["app_version"] == "2.0.0-alpha.1"
    assert props["$geoip_disable"] is True
    assert set(props) - {"plugin", "model"} <= APP_EVENT_BASE_PROPERTIES


@pytest.mark.parametrize("value", [
    "model failed to boot", "/home/someone/models", "~/x", ".env", "a:b", "me@example.com",
    "C:\\x", "https://example.com", "x" * 200, float("nan"), None, [1], {"a": 1},
])
def test_unsafe_values_are_dropped_entirely(spooling, value):
    result = _record(app="studio", event="error", properties={"reason": value, "status": 503})
    assert result.dropped == ("reason",)
    props = build_batch(Spool(get_paths()).take())[0]["properties"]
    assert "reason" not in props and props["status"] == 503


def test_names_that_collide_or_are_not_slugs_are_dropped(spooling):
    result = _record(app="studio", event="x_event",
                     properties={"tt_version": "9.9.9", "$set": "x", "Bad Name": 1, "ok": True})
    assert set(result.dropped) == {"tt_version", "$set", "Bad Name"}


def test_at_most_max_properties(spooling):
    many = {f"p{i}": i for i in range(MAX_PROPERTIES + 3)}
    result = _record(app="studio", event="many", properties=many)
    assert len(result.dropped) == 3


@pytest.mark.parametrize("kw", [
    {"app": "Studio", "event": "x_y"}, {"app": "studio", "event": "Bad-Event"},
    {"app": "s", "event": "x_y"}, {"app": "studio", "event": "x_y", "app_version": "latest build"},
])
def test_bad_app_event_or_version_is_a_caller_error(kw):
    with pytest.raises(TTError) as err:
        build_app_event(properties={}, instance_id="i", **kw)
    assert err.value.reason == "telemetry.app_event.invalid"


def test_not_opted_in_records_nothing_and_discards_the_spool(spooling):
    _record(app="studio", event="first")
    assert Spool(get_paths()).stats().events == 1
    ConfigStore(get_paths()).set("telemetry.enabled", False)
    result = _record(app="studio", event="second")
    assert not result.recorded and result.status == "opted_out"
    assert Spool(get_paths()).stats().events == 0


def test_do_not_track_wins_over_consent(spooling, monkeypatch):
    monkeypatch.setenv("DO_NOT_TRACK", "1")
    assert _record(app="studio", event="x_y").status == "opted_out"


def test_kill_switch_skips_without_discarding(spooling, monkeypatch):
    _record(app="studio", event="first")
    monkeypatch.setenv("TT_TELEMETRY_DISABLED", "1")
    assert _record(app="studio", event="second").status == "disabled"
    assert Spool(get_paths()).stats().events == 1


def test_no_endpoint_means_nothing_accumulates(spooling, monkeypatch):
    monkeypatch.delenv("TT_TELEMETRY_ENDPOINT")
    monkeypatch.delenv("TT_TELEMETRY_POSTHOG_KEY")
    monkeypatch.setattr(session_module, "resolve_endpoint", lambda config: ("", ""))
    assert _record(app="studio", event="x_y").status == "no_destination"
    assert Spool(get_paths()).stats().events == 0


def test_an_opted_out_install_gets_no_id_file(monkeypatch):
    monkeypatch.delenv("TT_TELEMETRY_DISABLED", raising=False)
    _record(app="studio", event="x_y")
    assert not get_paths().telemetry_file.exists()


def test_a_ready_spool_is_handed_to_the_uploader(spooling, monkeypatch):
    calls = []
    monkeypatch.setattr(session_module, "spawn_drainer", lambda spool, **k: calls.append(spool) or True)
    for i in range(25):
        _record(app="studio", event="tick", properties={"n": i})
    assert calls, "crossing the threshold must hand off, as a tt command would"


def test_cli_records_from_stdin_and_reports_drops(runner, spooling):
    result = runner.invoke(app, ["self", "record-event", "studio", "plugin_bound", "--json",
                                 "--app-version", "2.0.0"],
                           input=json.dumps({"plugin": "com.tenstorrent.chat", "prompt": "free text here"}))
    assert result.exit_code == 0, result.output
    body = json.loads(result.stdout)
    assert body == {"recorded": True, "status": "recorded", "dropped": ["prompt"]}
    lines = Spool(get_paths()).take()
    names = [json.loads(line)["event"] for line in lines]
    assert names == ["studio_plugin_bound"], "the carrier command must not add a tt_command event"


def test_cli_rejects_a_bad_event_name(runner, spooling):
    result = runner.invoke(app, ["self", "record-event", "studio", "Bad Name", "--json"], input="{}")
    assert result.exit_code != 0
