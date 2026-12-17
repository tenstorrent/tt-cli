# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The gateway's route table: which rows are routable, how a model name
resolves, and how long a vanished server keeps its route."""

from __future__ import annotations

import asyncio

from tenstorrent.gateway.table import Route, RouteTable, catalog_task, refresh_forever
from tenstorrent.models.served import ServedModel


def served(name="Qwen3-32B", port=20000, *, health="healthy", served_id="Qwen/Qwen3-32B", **kw):
    fields = dict(
        name=name,
        backend="inference-server",
        container=f"tt-inference-server-{port}",
        container_id="abcdef123456",
        image="img:1",
        port=port,
        base_url=f"http://127.0.0.1:{port}/v1" if port else None,
        status="running",
        health=health,
        started_at=None,
        uptime_s=None,
        profile=None,
        served_id=served_id,
    )
    return ServedModel(**{**fields, **kw})


def table_of(*rows) -> RouteTable:
    table = RouteTable(task_for=lambda row: None)
    table.update(rows)
    return table


# -- which rows are routed --------------------------------------------------------------
def test_only_healthy_rows_with_a_url_are_routed():
    table = table_of(
        served("up", 20000),
        served("loading", 20001, health="starting", served_id=None),
        served("stopped", 20002, health="stopped", status="exited"),
        served("unprobed", 20003, health="unknown"),
        served("no-port", None),
    )
    assert [route.name for route in table.routes()] == ["up"]


def test_a_route_carries_what_the_proxy_needs():
    table = RouteTable(task_for=lambda row: "text-generation")
    table.update([served()])
    assert table.routes() == [
        Route(
            name="Qwen3-32B",
            served_id="Qwen/Qwen3-32B",
            base_url="http://127.0.0.1:20000/v1",
            backend="inference-server",
            task="text-generation",
        )
    ]


def test_update_reports_whether_the_routes_changed():
    table = RouteTable(task_for=lambda row: None)
    assert table.update([served()]) is True
    assert table.update([served()]) is False
    assert table.update([served(), served("whisper", 20001, served_id="w")]) is True


# -- name resolution --------------------------------------------------------------------
def test_resolves_the_friendly_name_and_the_served_id_in_any_case():
    table = table_of(served())
    for asked in ("Qwen3-32B", "qwen3-32b", "Qwen/Qwen3-32B", "QWEN/QWEN3-32B"):
        assert table.resolve(asked).base_url == "http://127.0.0.1:20000/v1"


def test_an_unknown_model_resolves_to_nothing():
    table = table_of(served())
    assert table.resolve("Qwen3") is None
    assert RouteTable().resolve("Qwen3-32B") is None


def test_the_same_model_served_twice_takes_turns():
    table = table_of(served(port=20000), served(port=20001), served("other", 20002, served_id="o"))
    ports = [table.resolve("Qwen3-32B").base_url for _ in range(4)]
    assert ports == [
        "http://127.0.0.1:20000/v1",
        "http://127.0.0.1:20001/v1",
        "http://127.0.0.1:20000/v1",
        "http://127.0.0.1:20001/v1",
    ]


# -- removal debounce -------------------------------------------------------------------
def test_a_missing_server_keeps_its_route_for_one_refresh():
    table = table_of(served())
    assert table.update([]) is False
    assert table.resolve("Qwen3-32B") is not None
    assert table.update([]) is True
    assert table.resolve("Qwen3-32B") is None


def test_a_server_that_comes_back_starts_its_grace_again():
    table = table_of(served())
    table.update([])
    table.update([served()])
    table.update([])
    assert table.resolve("Qwen3-32B") is not None


def test_a_server_that_stops_answering_counts_as_missing():
    table = table_of(served())
    restarting = served(health="starting", served_id=None)
    table.update([restarting])
    assert table.resolve("Qwen3-32B") is not None
    table.update([restarting])
    assert table.resolve("Qwen3-32B") is None


def test_a_port_now_serving_another_model_is_rerouted_at_once():
    table = table_of(served())
    assert table.update([served("whisper", 20000, served_id="openai/whisper")]) is True
    assert table.resolve("Qwen3-32B") is None
    assert table.resolve("whisper").served_id == "openai/whisper"


# -- task -------------------------------------------------------------------------------
def test_catalog_task_reads_the_bundled_catalog():
    assert catalog_task(served("distil-large-v3")) == "automatic-speech-recognition"
    # By the id the server reports, when the row's name is not a catalog name.
    assert (
        catalog_task(served("some-container", served_id="distil-whisper/distil-large-v3"))
        == "automatic-speech-recognition"
    )


def test_a_model_the_catalog_does_not_know_has_no_task_and_is_still_routed():
    row = served("someone/their-bundle", served_id="their-bundle")
    assert catalog_task(row) is None
    table = RouteTable()
    table.update([row])
    assert table.resolve("their-bundle").task is None


# -- refresh loop -----------------------------------------------------------------------
def test_refresh_loop_updates_the_table_and_survives_a_failed_listing():
    table = RouteTable(task_for=lambda row: None)
    listings = iter([[served()], RuntimeError("docker went away"), [served()], [], []])
    changes, errors = [], []

    def list_rows():
        listing = next(listings, [])
        if isinstance(listing, Exception):
            raise listing
        return listing

    async def on_change():
        changes.append([route.name for route in table.routes()])

    async def run():
        task = asyncio.create_task(
            refresh_forever(
                table, list_rows, on_change=on_change, on_error=errors.append, interval_s=0
            )
        )
        while len(changes) < 2:
            await asyncio.sleep(0.01)
        task.cancel()

    asyncio.run(asyncio.wait_for(run(), timeout=10))
    # Routed, kept through the failed listing, removed after two empty ones.
    assert changes == [["Qwen3-32B"], []]
    assert [str(exc) for exc in errors] == ["docker went away"]
