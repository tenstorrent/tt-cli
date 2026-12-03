# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Running JupyterLab on this machine: what `tt launch jupyter` and `tt bio` share.

A notebook is not like the other things under `tt launch`. The chat clients are
pointed at a model tt is already serving; a notebook is useful with no model at
all, it is reached in a browser rather than in this terminal, and the browser is
usually not on the same machine. So three things that every caller needs are
settled here, once:

* **tt's tools are on PATH.** A cell that runs `!tt-bio predict ...` or `tt
  status` has to find them, and tt's tool directory is not on the PATH of the
  shell that started tt. Nothing else puts it there, so a notebook written by tt
  would fail on its own first cell.
* **The URL opens the notebook, not the Launcher.** tt knows which file it wants
  read, and `/lab/tree/<file>` opens that file. The token is tt's own, made here
  and handed to the server in its environment, so the URL can be printed before
  the server is up rather than fished out of its log afterwards.
* **Over SSH, the `ssh -L` line is printed.** `http://localhost:8888` is useless
  on the machine the person is actually sitting at. This prints the command that
  makes it true, with the port already filled in.

Stopping and listing go through Jupyter's own `jupyter server list` and
`jupyter server stop`, the way the Hermes adapter uses Hermes' CLI: a server
tt started looks exactly like one started by hand, and either can stop the other.
"""

from __future__ import annotations

import json
import os
import secrets
import socket
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PORT = 8888
# Jupyter's own environment variable for the token. Set here so the URL is known
# before the server starts: the alternative is parsing it back out of
# `jupyter server list` once it is up, which cannot be printed beforehand.
TOKEN_ENV = "JUPYTER_TOKEN"


@dataclass(frozen=True)
class Server:
    """One running notebook server, as `jupyter server list --json` reports it."""

    port: int
    root_dir: str
    token: str = ""
    pid: int | None = None

    def url(self, notebook: str | None = None) -> str:
        return url_for(self.port, self.token, notebook)


def url_for(port: int, token: str = "", notebook: str | None = None) -> str:
    """Where to point a browser. With a notebook, straight at that file: JupyterLab
    opens the Launcher otherwise, and someone sent there has to know which of the
    files in the directory they were meant to open."""
    where = f"/lab/tree/{notebook}" if notebook else "/lab"
    return f"http://localhost:{port}{where}" + (f"?token={token}" if token else "")


def new_token() -> str:
    # 128 bits, the same as the container adapter's: enough that nobody guesses it,
    # short enough that the URL carrying it fits on a terminal line.
    return secrets.token_hex(16)


def lab_argv(
    executable: str,
    *,
    port: int,
    directory: Path | str,
    notebook: str | None = None,
    browser: bool,
) -> list[str]:
    """The command that starts the server."""
    argv = [
        str(executable),
        "lab",
        f"--notebook-dir={directory}",
        f"--port={port}",
    ]
    if notebook:
        # Where a browser lands, whether tt opened it or the person followed the URL.
        argv.append(f"--ServerApp.default_url=/lab/tree/{notebook}")
    if not browser:
        argv.append("--no-browser")
    return argv


def has_display() -> bool:
    """Whether a browser on this machine could show anything. The same test
    `tt report` uses."""
    return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))


def ssh_target(environ: dict[str, str] | None = None) -> str:
    """`user@host` as the person's own machine would spell this one.

    The address is the one their ssh came in on (`SSH_CONNECTION`'s third field),
    because that is the one that will work in an `ssh -L` typed back there; this
    machine's own idea of its name often will not resolve from outside.
    """
    environ = os.environ if environ is None else environ
    connection = environ.get("SSH_CONNECTION", "").split()
    host = connection[2] if len(connection) >= 3 else socket.gethostname()
    user = environ.get("USER") or environ.get("LOGNAME") or ""
    return f"{user}@{host}" if user else host


def directions(
    url: str,
    port: int,
    *,
    display: bool | None = None,
    target: str | None = None,
) -> list[str]:
    """What to tell the person: the URL, and over SSH how to reach it."""
    lines = [f"Notebook: {url}"]
    if display if display is not None else has_display():
        return lines
    return lines + [
        "",
        "There is no display here, so open it from your own machine:",
        f"  ssh -N -L {port}:localhost:{port} {target or ssh_target()}",
        "and then follow the URL above in your browser.",
    ]


def with_tools_on_path(environ: dict[str, str], tool_bin_dir: Path | str) -> dict[str, str]:
    """`environ` with tt's tool directory on PATH, so a cell can call tt's tools by
    name. First, deliberately: a notebook run through tt should get the tt-bio tt
    installed and pinned, not another one further along the path."""
    directory = str(tool_bin_dir)
    path = environ.get("PATH", os.defpath)
    parts = path.split(os.pathsep)
    if parts and parts[0] == directory:
        return dict(environ)
    return {**environ, "PATH": os.pathsep.join([directory, *(p for p in parts if p)])}


def running(executable: str | None, runner) -> list[Server]:
    """Every notebook server this machine is running, tt's and anyone else's.

    `jupyter server list` reads the runtime directory rather than asking a daemon,
    so it sees servers started by hand as well. Nothing is reported when Jupyter
    is not installed, which is the same answer as "none running" for every caller.
    """
    if executable is None:
        return []
    result = runner.capture([executable, "server", "list", "--json"], check=False, tool="jupyter")
    if result.returncode != 0:
        return []
    servers = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue  # a warning, not a server
        try:
            row = json.loads(line)
            servers.append(
                Server(
                    port=int(row["port"]),
                    root_dir=str(row.get("root_dir", "")),
                    token=str(row.get("token", "")),
                    pid=int(row["pid"]) if row.get("pid") else None,
                )
            )
        except (ValueError, KeyError):
            continue
    return servers


def stop(executable: str, runner, port: int) -> None:
    """Ask the server on `port` to shut down. Jupyter's own command, so it is the
    orderly shutdown a notebook expects: kernels are stopped and files are saved."""
    runner.stream([executable, "server", "stop", str(port)], tool="jupyter")
