# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""What the gateway announces for a given route table, and when it re-announces.
Nothing here sends multicast: registration goes through a fake registrar."""

from __future__ import annotations

import asyncio

import pytest

from tenstorrent.gateway.mdns import (
    MAX_TXT_BYTES,
    SERVICE_TYPE,
    Emitter,
    build_records,
    instance_id,
    is_lan_address,
    txt_size,
)
from tenstorrent.gateway.table import Route


def route(name, task, port=20000):
    return Route(
        name=name, served_id=name, base_url=f"http://127.0.0.1:{port}/v1",
        backend="inference-server", task=task,
    )


CHAT = route("Qwen3-32B", "text-generation")
VISION = route("Qwen3-VL", "image-text-to-text", 20001)
WHISPER = route("whisper-large-v3", "automatic-speech-recognition", 20002)
SPEECH = route("speecht5", "text-to-speech", 20003)
IMAGE = route("sdxl", "text-to-image", 20004)
EMBED = route("bge-m3", "feature-extraction", 20005)
VIDEO = route("mochi", "text-to-video", 20006)
BUNDLE = route("someone/their-bundle", None, 20007)
EVERYTHING = [CHAT, VISION, WHISPER, SPEECH, IMAGE, EMBED, VIDEO, BUNDLE]


def records(routes, **kw):
    identity = {"port": 21000, "hostname": "quietbox", "instance_id": "8F3B00AA"}
    return build_records(routes, **{**identity, **kw})


# -- records ----------------------------------------------------------------------------
def test_service_type_is_the_drafts():
    assert SERVICE_TYPE == "_ai-gateway._tcp"


def test_one_instance_with_a_readable_name_on_the_gateway_port():
    built = records([CHAT])
    assert built.instance == "Tenstorrent Local AI Server"
    assert built.port == 21000
    # The same on every machine; the host name is what differs.
    assert records([CHAT], hostname="otherbox").instance == built.instance
    assert len(built.instance.encode()) <= 63


def test_the_srv_target_is_a_host_name_of_the_gateways_own():
    built = records([CHAT])
    assert built.host == "quietbox-tenstorrent"
    assert built.host != "quietbox"  # that name is the machine's own responder's
    long = records([CHAT], hostname="h" * 80).host
    assert len(long.encode()) == 63 and long.endswith("-tenstorrent")


def test_txt_carries_the_drafts_keys_in_packing_order():
    assert records([CHAT, WHISPER]).txt == {
        "txtvers": "1",
        "path": "/v1",
        "tls": "0",
        "auth": "0",
        "protocols": "chat-completions,transcriptions",
        "product": "tt-cli",
        "id": "8F3B00AA",
    }
    assert list(records([CHAT]).txt)[:4] == ["txtvers", "path", "tls", "auth"]


def test_txt_never_names_the_host_or_port():
    txt = records(EVERYTHING).txt
    assert not {"host", "port", "address", "url"} & set(txt)
    assert not any("21000" in value or "quietbox" in value for value in txt.values())
    assert "quietbox" not in records(EVERYTHING).instance


def test_txt_stays_within_the_drafts_limits():
    txt = records(EVERYTHING).txt
    assert all(len(key) <= 9 for key in txt)
    assert all(value and value.isascii() and value.isprintable() for value in txt.values())
    assert txt_size(txt) <= MAX_TXT_BYTES


def test_protocols_and_subtypes_are_the_union_of_the_routed_tasks():
    built = records(EVERYTHING)
    # Two chat models give one token; video and an unknown task give none.
    assert built.txt["protocols"] == "chat-completions,audio,images,transcriptions,embeddings"
    assert built.subtypes == (
        "_chat-completions", "_audio", "_images", "_transcriptions", "_embeddings",
    )


def test_the_order_models_come_up_in_does_not_change_the_record():
    assert records([WHISPER, CHAT]) == records([CHAT, WHISPER])


@pytest.mark.parametrize("routes", [[], [BUNDLE], [VIDEO]])
def test_with_no_known_protocol_the_optional_key_is_left_out(routes):
    built = records(routes)
    assert "protocols" not in built.txt  # the draft forbids an empty value
    assert built.subtypes == ()
    assert built.txt["auth"] == "0" and built.txt["tls"] == "0"


# -- instance id ------------------------------------------------------------------------
def test_instance_id_is_stable_short_and_not_the_machine_id(tmp_path):
    machine_id = tmp_path / "machine-id"
    machine_id.write_text("0123456789abcdef0123456789abcdef\n")
    first = instance_id(machine_id)
    assert first == instance_id(machine_id)
    assert len(first) == 8 and first.isalnum()
    assert first.lower() not in machine_id.read_text()
    machine_id.write_text("fedcba9876543210fedcba9876543210\n")
    assert instance_id(machine_id) != first


def test_instance_id_without_a_machine_id_falls_back_to_the_hostname(tmp_path):
    missing = instance_id(tmp_path / "absent")
    assert len(missing) == 8
    assert missing == instance_id(tmp_path / "absent")


# -- which addresses are announced ------------------------------------------------------
@pytest.mark.parametrize(
    ("interface", "address", "expected"),
    [
        ("enp5s0", "192.168.1.20", True),
        ("wlan0", "10.0.0.7", True),
        ("lo", "127.0.0.1", False),
        ("docker0", "172.17.0.1", False),
        ("br-4f2a9c", "172.18.0.1", False),
        ("veth12ab", "172.18.0.3", False),
        ("virbr0", "192.168.122.1", False),
        ("enp5s0", "169.254.10.2", False),
        ("enp5s0", "fe80::1", False),
        ("enp5s0", "not-an-address", False),
    ],
)
def test_only_addresses_a_lan_client_can_reach_are_announced(interface, address, expected):
    assert is_lan_address(interface, address) is expected


# -- emitter ----------------------------------------------------------------------------
class FakeRegistrar:
    def __init__(self, rename_to=None):
        self.calls: list[tuple] = []
        self.rename_to = rename_to

    async def register(self, records):
        self.calls.append(("register", records.txt.get("protocols")))
        return self.rename_to or records.instance

    async def update(self, records):
        self.calls.append(("update", records.txt.get("protocols")))

    async def unregister(self):
        self.calls.append(("unregister",))


def emit(steps):
    """Run `steps(emitter)` and return what reached the registrar."""
    registrar = FakeRegistrar()
    emitter = Emitter(registrar, port=21000, hostname="quietbox", instance_id="8F3B00AA")
    asyncio.run(steps(emitter))
    return registrar.calls


def test_the_gateway_is_announced_even_with_nothing_routed():
    async def steps(emitter):
        assert await emitter.sync([]) is True

    assert emit(steps) == [("register", None)]


def test_it_re_announces_only_when_the_protocols_change():
    async def steps(emitter):
        assert await emitter.sync([CHAT]) is True
        assert await emitter.sync([CHAT, VISION]) is False  # another chat model
        assert await emitter.sync([CHAT, VISION, WHISPER]) is True
        assert await emitter.sync([CHAT, WHISPER]) is False
        assert await emitter.sync([CHAT]) is True  # the last transcription model left

    assert emit(steps) == [
        ("register", "chat-completions"),
        ("update", "chat-completions,transcriptions"),
        ("update", "chat-completions"),
    ]


def test_close_unregisters_once_so_a_goodbye_is_sent():
    async def steps(emitter):
        await emitter.sync([CHAT])
        await emitter.close()
        await emitter.close()

    assert emit(steps) == [("register", "chat-completions"), ("unregister",)]


def test_announced_is_what_is_on_the_network():
    async def steps(emitter):
        assert emitter.announced is None
        await emitter.sync([CHAT])
        assert emitter.announced == emitter.records([CHAT])
        await emitter.sync([CHAT, WHISPER])
        assert emitter.announced.txt["protocols"] == "chat-completions,transcriptions"
        await emitter.close()
        assert emitter.announced is None

    emit(steps)


def test_a_name_already_taken_is_reported_as_registered_and_not_re_announced():
    registrar = FakeRegistrar(rename_to="Tenstorrent Local AI Server-2")
    emitter = Emitter(registrar, port=21000, hostname="quietbox", instance_id="8F3B00AA")

    async def steps():
        await emitter.sync([CHAT])
        assert emitter.announced.instance == "Tenstorrent Local AI Server-2"
        # The rename is not a difference to act on: nothing more is sent.
        assert await emitter.sync([CHAT]) is False
        await emitter.sync([CHAT, WHISPER])
        assert emitter.announced.instance == "Tenstorrent Local AI Server-2"

    asyncio.run(steps())
    assert registrar.calls == [
        ("register", "chat-completions"),
        ("update", "chat-completions,transcriptions"),
    ]


def test_close_before_anything_was_announced_sends_nothing():
    async def steps(emitter):
        await emitter.close()

    assert emit(steps) == []
