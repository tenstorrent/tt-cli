# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Announce the gateway on the LAN: DNS-SD records for `_ai-gateway._tcp`.

Every string that comes from the discovery draft
(draft-su-ai-gateway-discovery-01) lives in this module. The route table knows
nothing about service types, so advertising under a second type later means a
second emitter, not a change to the table.

Two halves:

* `build_records` is a pure function from the routed models to what should be
  announced: one instance, its TXT keys and its subtypes.
* `Emitter` keeps a `Registrar` in step with those records. The real registrar
  speaks mDNS through python-zeroconf; tests use a fake, so nothing in the
  suite sends multicast.

What the draft fixes, as read from the -01 text:

* TXT keys are `key=value`, keys at most 9 characters, values printable ASCII
  and never empty. `txtvers`, `path`, `tls` and `auth` are required, and `tls`
  and `auth` are `0` or `1` (not `none`/`true`). The gateway is plain HTTP and
  has no authentication, so both are `0`.
* `protocols` is a comma-separated list of tokens, and each token is also a
  subtype (`_<token>._sub._ai-gateway._tcp`). Clients must ignore tokens and
  subtypes they do not know, which is what lets the two provisional names
  below exist.
* The port comes from the SRV record only, and an optional key is left out
  rather than sent empty.
"""

from __future__ import annotations

import hashlib
import ipaddress
import socket
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Protocol

from .table import Route

SERVICE_TYPE = "_ai-gateway._tcp"
TXT_VERSION = "1"
API_PATH = "/v1"
PRODUCT = "tt-cli"
# The gateway's SRV record points at `<hostname>-tenstorrent.local.`, a host
# name of its own, not `<hostname>.local.`: that name belongs to the machine's
# mDNS responder (Avahi publishes it), and a second responder answering for it
# is a conflict waiting to happen. The registrar publishes the address records
# for the gateway's name itself.
HOST_SUFFIX = "-tenstorrent"
# Whole-record limit from the draft, counting each string's length byte.
MAX_TXT_BYTES = 400

# A route's task (Hugging Face pipeline tag) as the draft's protocol token.
# `audio` is the draft's name for speech synthesis. It defines no token for
# transcription or embeddings, so those two are provisional names of ours.
# Video and classification models are not served under /v1 and add nothing.
_PROTOCOL_BY_TASK = {
    "text-generation": "chat-completions",
    "image-text-to-text": "chat-completions",
    "text-to-speech": "audio",
    "text-to-image": "images",
    "automatic-speech-recognition": "transcriptions",
    "feature-extraction": "embeddings",
}
# The order tokens are announced in: the draft's own, then the provisional.
_PROTOCOL_ORDER = ("chat-completions", "audio", "images", "transcriptions", "embeddings")

# Interfaces a LAN client can never reach the gateway through: loopback and the
# bridges container runtimes and VMs create.
_INTERNAL_INTERFACES = ("lo", "docker", "br-", "veth", "virbr", "podman", "cni", "flannel")


@dataclass(frozen=True)
class Records:
    """What one gateway announces. Which addresses the host name resolves to
    is the registrar's concern."""

    instance: str  # the instance label, e.g. "tt-quietbox"
    host: str  # SRV target label, e.g. "quietbox-tenstorrent" (.local)
    port: int  # SRV port: the gateway's
    txt: dict[str, str]  # in the order the draft packs them, txtvers first
    subtypes: tuple[str, ...]  # "_chat-completions", ... one per protocol


def protocol_for(task: str | None) -> str | None:
    """The protocol token a model with this task is advertised under, if any."""
    return _PROTOCOL_BY_TASK.get(task or "")


def protocols(routes: Iterable[Route]) -> list[str]:
    """The protocol tokens the routed models add up to."""
    found = {protocol_for(route.task) for route in routes}
    return [token for token in _PROTOCOL_ORDER if token in found]


def build_records(
    routes: Iterable[Route], *, port: int, hostname: str, instance_id: str
) -> Records:
    tokens = protocols(routes)
    txt = {"txtvers": TXT_VERSION, "path": API_PATH, "tls": "0", "auth": "0"}
    if tokens:
        txt["protocols"] = ",".join(tokens)
    txt["product"] = PRODUCT
    txt["id"] = instance_id
    return Records(
        instance=_label(f"tt-{hostname}"),
        host=_label(hostname, suffix=HOST_SUFFIX),
        port=port,
        txt=txt,
        subtypes=tuple(f"_{token}" for token in tokens),
    )


def _label(text: str, *, suffix: str = "") -> str:
    """One DNS label: at most 63 bytes, the suffix kept whole."""
    room = 63 - len(suffix.encode())
    return text.encode()[:room].decode(errors="ignore") + suffix


def txt_size(txt: dict[str, str]) -> int:
    """The TXT record's size on the wire: each `key=value` plus a length byte."""
    return sum(1 + len(f"{key}={value}".encode()) for key, value in txt.items())


def short_hostname() -> str:
    return socket.gethostname().split(".")[0] or "localhost"


def instance_id(machine_id_path: Path = Path("/etc/machine-id")) -> str:
    """A short id that stays the same across restarts of this machine's gateway.

    Derived from the machine id but not the machine id itself, which systemd
    asks applications not to expose. The draft wants a short non-cryptographic
    token that clients must not treat as identity; this is only that."""
    try:
        seed = machine_id_path.read_text().strip()
    except OSError:
        seed = ""
    seed = seed or short_hostname()
    return hashlib.sha256(f"tt-cli-gateway:{seed}".encode()).hexdigest()[:8].upper()


def is_lan_address(interface: str, address: str) -> bool:
    """Whether a LAN client could reach the gateway at this interface address."""
    if interface.startswith(_INTERNAL_INTERFACES):
        return False
    try:
        ip = ipaddress.ip_address(address)
    except ValueError:
        return False
    return ip.version == 4 and not (ip.is_loopback or ip.is_link_local or ip.is_unspecified)


def lan_addresses(host: str) -> list[str]:
    """The IPv4 addresses to announce for a gateway bound to `host`.

    Bound to every interface, that is each address a LAN client could use.
    Bound to one address, it is that address. Empty for a loopback-only
    gateway, which the draft says must not be advertised."""
    import ifaddr

    found = [
        str(ip.ip)
        for adapter in ifaddr.get_adapters()
        for ip in adapter.ips
        if isinstance(ip.ip, str) and is_lan_address(adapter.name, ip.ip)
    ]
    if host in ("0.0.0.0", "::", ""):
        return found
    return [address for address in found if address == host]


class Registrar(Protocol):
    """Puts records on the network and takes them off again."""

    async def register(self, records: Records) -> None: ...

    async def update(self, records: Records) -> None: ...

    async def unregister(self) -> None: ...


class ZeroconfRegistrar:
    """The real registrar: mDNS through python-zeroconf, on the given addresses.

    It does not publish `records.subtypes`. python-zeroconf (0.154) registers a
    service instance under exactly one type: registering the same instance
    again under a subtype is refused as a duplicate name, and an instance
    registered under a subtype is no longer found by a browse of the plain
    type. So clients find the gateway by browsing `_ai-gateway._tcp` and read
    what it serves from the `protocols` key. Publishing the subtypes needs a
    registrar that can (Avahi over D-Bus, for one); the records already carry
    them."""

    def __init__(self, addresses: list[str]) -> None:
        self._addresses = addresses
        self._zeroconf = None
        self._info = None

    # TODO: two machines with the same hostname collide. Both use the instance
    # name `tt-<hostname>` and the SRV target `<hostname>-tenstorrent.local.`:
    #
    # * The second to register is refused (NonUniqueNameException, whose
    #   message is empty) and its gateway runs unadvertised.
    # * Zeroconf's allow_name_change would rename the instance (`-2`) but
    #   leaves the SRV target alone, and it does not probe host names at all:
    #   a lookup of the shared SRV target returns both machines'
    #   addresses, so a client can reach the wrong gateway.
    #
    # The fix is to probe before registering: resolve the SRV target
    # (zeroconf.AddressResolver answers within its timeout when the name is
    # taken, and not at all when it is free), take the first free
    # `<hostname>-tenstorrent-N`, and use the same suffix for the instance name. Appending
    # the TXT `id` instead is not enough: machines cloned from one image share
    # a machine id, so the id collides exactly when the hostname does.
    def _service_info(self, records: Records):
        from zeroconf import ServiceInfo

        return ServiceInfo(
            f"{SERVICE_TYPE}.local.",
            f"{records.instance}.{SERVICE_TYPE}.local.",
            port=records.port,
            properties=records.txt,
            server=f"{records.host}.local.",
            parsed_addresses=self._addresses,
        )

    async def register(self, records: Records) -> None:
        from zeroconf import IPVersion
        from zeroconf.asyncio import AsyncZeroconf

        self._zeroconf = AsyncZeroconf(interfaces=self._addresses, ip_version=IPVersion.V4Only)
        self._info = self._service_info(records)
        await _sent(self._zeroconf.async_register_service(self._info))

    async def update(self, records: Records) -> None:
        self._info = self._service_info(records)
        await _sent(self._zeroconf.async_update_service(self._info))

    async def unregister(self) -> None:
        if self._zeroconf is None:
            return
        zeroconf, self._zeroconf = self._zeroconf, None
        try:
            # Sends the goodbye, so browsers drop the gateway at once instead
            # of waiting for the record to expire.
            await _sent(zeroconf.async_unregister_service(self._info))
        finally:
            await zeroconf.async_close()


async def _sent(call) -> None:
    """Wait until zeroconf has put a change on the network.

    Its async_*_service calls only start the broadcast and hand back the task
    doing it. Without the second await, closing straight after unregistering
    cancels the goodbye before it is sent."""
    await (await call)


class Emitter:
    """Keeps what is announced in step with the route table."""

    def __init__(
        self, registrar: Registrar, *, port: int, hostname: str, instance_id: str
    ) -> None:
        self._registrar = registrar
        self._identity = {"port": port, "hostname": hostname, "instance_id": instance_id}
        self._announced: Records | None = None

    @property
    def announced(self) -> Records | None:
        """What is on the network right now; None before the first sync and
        after close."""
        return self._announced

    def records(self, routes: Iterable[Route]) -> Records:
        return build_records(routes, **self._identity)

    async def sync(self, routes: Iterable[Route]) -> bool:
        """Announce the gateway, or re-announce it when the protocols it offers
        changed. True when anything was sent: a model coming or going within a
        protocol that is still offered changes nothing on the network."""
        records = self.records(routes)
        if records == self._announced:
            return False
        if self._announced is None:
            await self._registrar.register(records)
        else:
            await self._registrar.update(records)
        self._announced = records
        return True

    async def close(self) -> None:
        if self._announced is not None:
            self._announced = None
            await self._registrar.unregister()
