# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""v6 thin bundle servers: run.sh on the host, not in a container.

tt-model's `serve` records each server's PID in the bundle's install directory
while it runs; this reads that back, the way `tt-model ps` does.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from ...modelhub import bundles
from . import chips

#: The PID file tt-model's `serve` keeps in a thin bundle's install while its server runs.
SERVE_PID_FILE = ".serve.pid"


@dataclass(frozen=True)
class BundleServer:
    """A thin bundle's server running on this host."""

    repo_id: str
    pid: int
    port: int | None
    devices: list[int] | None
    started_at: float  # epoch seconds


def running_servers() -> list[BundleServer]:
    """Thin bundles being served right now."""
    servers = []
    for key, entry in bundles.installed_bundles().items():
        repo_id = str(entry.get("repo_id") or key)
        install = bundles.install_root(entry)
        if install is None or not bundles.is_thin_entry(repo_id, entry):
            continue
        server = _bundle_server(repo_id, install)
        if server is not None:
            servers.append(server)
    return servers


def server_for(name: str) -> BundleServer | None:
    """The running thin server `name` refers to: its bundle id, or the model id it
    serves (its weights repo), which is what `tt model check` and the API show."""
    wanted = name.lower()
    for server in running_servers():
        served = bundles.weights_repo(server.repo_id) or ""
        if wanted in (server.repo_id.lower(), served.lower()):
            return server
    return None


def held_chips() -> set[int]:
    """Chips held by the thin bundle servers running now."""
    return {chip for server in running_servers() for chip in server.devices or ()}


def _bundle_server(repo_id: str, install: Path) -> BundleServer | None:
    """The live server whose PID `install` records, or None. A PID reused by an
    unrelated process does not count: its command line must name the install."""
    try:
        pid = int((install / SERVE_PID_FILE).read_text().strip())
        proc = Path(f"/proc/{pid}")
        argv = (proc / "cmdline").read_bytes().decode(errors="replace").split("\0")
        started_at = proc.stat().st_mtime
    except (OSError, ValueError):
        return None
    if str(install) not in " ".join(argv):
        return None
    return BundleServer(
        repo_id=repo_id,
        pid=pid,
        port=last_port(argv),
        # What it has open; before it opens the device, what it was granted.
        devices=sorted(chips.held_by_process(pid)) or _visible_devices(proc),
        started_at=started_at,
    )


def last_port(args: list[str]) -> int | None:
    """The last `--port N` / `--port=N` in a command line (argparse is last-wins)."""
    found = None
    for i, arg in enumerate(args):
        if arg == "--port" and i + 1 < len(args):
            value = args[i + 1]
        elif arg.startswith("--port="):
            value = arg.split("=", 1)[1]
        else:
            continue
        if value.isdigit():
            found = int(value)
    return found


def _visible_devices(proc: Path) -> list[int] | None:
    """The chips a server was given, from its TT_VISIBLE_DEVICES; None when unset."""
    try:
        environ = (proc / "environ").read_bytes().decode(errors="replace").split("\0")
    except OSError:
        return None
    env = dict(item.split("=", 1) for item in environ if "=" in item)
    raw = env.get("TT_VISIBLE_DEVICES", env.get("TT_METAL_VISIBLE_DEVICES"))
    if not raw:
        return None
    ids = [part.strip() for part in raw.split(",")]
    return sorted(int(i) for i in ids if i.isdigit()) or None
