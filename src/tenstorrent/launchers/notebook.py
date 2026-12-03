# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Running JupyterLab on this machine: what `tt launch jupyter` and `tt bio` share.

A notebook is not like the other things under `tt launch`. The chat clients are
pointed at a model tt is already serving; a notebook is useful with no model at
all, it is reached in a browser rather than in this terminal, and the browser is
usually not on the same machine. So three things that every caller needs are
settled here, once:

* **tt and its tools are on PATH.** A cell that runs `!tt-bio predict ...` or
  `tt bio status` has to find them, and tt's tool directory is not on the PATH of
  the shell that started tt. Nothing else puts it there, so a notebook written by
  tt would fail on its own first cell. `tt` itself goes on too, so a notebook can
  run the command that wrote it even when something started tt by its full path.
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
import sys
from dataclasses import dataclass
from pathlib import Path

import platformdirs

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
    # The 192 bits Jupyter gives itself when it makes its own
    # (`jupyter_server/auth/identity.py`, `hexlify(os.urandom(24))`). tt replaces that
    # token rather than reading it back, and replacing it with a shorter one would be
    # a downgrade nobody asked for. The URL carrying it is printed with soft_wrap, so
    # its length costs nothing.
    return secrets.token_hex(24)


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
    """Whether a browser on this machine could show anything.

    The same two variables `tt report` reads before it opens a file (its own
    `_has_display`), written out again rather than imported: a launcher reaching into
    a command module for one line of environment is the worse of the two.
    """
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


def tt_dir() -> Path:
    """Where the `tt` now running lives. Its own interpreter's script directory, not
    `argv[0]`, which is whatever the caller typed and may be a relative path or a name
    resolved off a PATH the notebook will not have."""
    return Path(sys.executable).parent


def with_tools_on_path(environ: dict[str, str], *directories: Path | str) -> dict[str, str]:
    """`environ` with tt's directories on PATH, so a cell can call tt and its tools by
    name.

    First, and in the order given: a notebook run through tt should get the tt-bio tt
    installed and pinned, not another one further along the path. `tt` itself is in
    the second of them -- usually on the person's PATH already, since they just typed
    it, but not when something started tt by its full path, and a notebook that cannot
    run the command that wrote it is no better than one that cannot find `tt-bio`.
    """
    wanted = [str(one) for one in directories]
    parts = [p for p in environ.get("PATH", os.defpath).split(os.pathsep) if p]
    if parts[: len(wanted)] == wanted:
        return dict(environ)
    rest = [p for p in parts if p not in wanted]
    return {**environ, "PATH": os.pathsep.join([*wanted, *rest])}


def choose_port(port: int, *, pinned: bool, executable: str | None, runner, warn) -> int:
    """The port the server will actually listen on.

    tt prints the URL and the `ssh -L` line before the server starts, so it has to
    know the port first. `jupyter lab --port=N` does not stop when N is taken -- it
    walks up to fifty ports of its own accord and mentions it in a banner nobody reads
    -- and a tunnel built from the port tt printed would then connect to nothing. So
    tt picks the free port itself and passes it, leaving Jupyter's retry nothing to do.

    The rule is `tt serve`'s for a web port (`base.free_web_port`): a port the user
    named is theirs, busy or not, and tt says so rather than quietly using another.
    """
    from ..backends.serving.boot import pick_free_port, port_is_free  # import cycle
    from ..errors import ExitCode, TTError

    if port_is_free(port):
        return port
    held = next((one for one in running(executable, runner) if one.port == port), None)
    whose = f", by a notebook rooted at {held.root_dir}" if held else ""
    if pinned:
        raise TTError(
            f"Port {port} is already in use{whose}.",
            why="A notebook server needs a port of its own, and this one was asked "
            "for by name.",
            next_step="Name a free one with `--port`, or stop what is on this one "
            "(`tt launch stop jupyter` stops a notebook server).",
            exit_code=ExitCode.UNSUPPORTED,
            reason="launch.jupyter.port_taken",
            details={"port": port},
        )
    moved = pick_free_port(port)
    if moved is None:
        raise TTError(
            f"Port {port} is in use{whose}, and so is every port above it.",
            why="A notebook server needs a port of its own.",
            next_step="Free one, or name another with `--port`.",
            exit_code=ExitCode.UNSUPPORTED,
            reason="launch.jupyter.no_port",
            details={"port": port},
        )
    warn(f"Port {port} is in use{whose}; using {moved} instead.")
    return moved


def beside(binary: Path | str, tools_dir: Path, tool: str) -> Path | None:
    """The `jupyter` in the same environment as `binary`, or None.

    Two places, because `uv tool install --with` puts a package *in* the tool's venv
    without linking its entry points into UV_TOOL_BIN_DIR: only the tool's own command
    is symlinked there, while `jupyter` stays in the venv's own bin. So the managed
    layout is checked explicitly, and "beside the binary" covers one resolved through
    `TT_TOOL_BIN_<TOOL>` or a config override, where the user owns the environment.
    """
    candidates = [Path(binary).parent / "jupyter", Path(tools_dir) / tool / "bin" / "jupyter"]
    return next((path for path in candidates if path.exists()), None)


def runtime_dir() -> Path:
    """Where Jupyter leaves a file per running server.

    `jupyter_core.paths.jupyter_runtime_dir()` worked out again here, because tt
    cannot import it: jupyter_core lives in a venv of tt's own making, or in tt-bio's,
    and tt is not running in either. Both branches of `running()` have to agree about
    this directory -- if they do not, tt sees a server when it has a Jupyter to ask
    and calls the machine idle when it does not, which is the failure the fallback
    exists to prevent. Checked against jupyter_core 5.9.1.
    """
    moved = os.environ.get("JUPYTER_RUNTIME_DIR")
    if moved:
        return Path(moved)
    return _data_dir() / "runtime"


def _data_dir() -> Path:
    """`jupyter_core.paths.jupyter_data_dir()`, in the same order it decides."""
    named = os.environ.get("JUPYTER_DATA_DIR")
    if named:
        return Path(named)
    if os.environ.get("JUPYTER_PLATFORM_DIRS", "").lower() not in ("", "0", "false", "no"):
        # jupyter_core's own opt-in (`use_platform_dirs`), off by default.
        return Path(platformdirs.user_data_dir("jupyter", appauthor=False))
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Jupyter"
    if sys.platform == "win32":
        appdata = os.environ.get("APPDATA")
        if appdata:
            return Path(appdata) / "jupyter"
        return _xdg_data_home() / "jupyter"
    return _xdg_data_home() / "jupyter"


def _xdg_data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")


def _alive(pid: int | None) -> bool:
    if pid is None:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # someone else's, but running
    return True


def from_runtime() -> list[Server]:
    """The running servers, read straight out of the runtime directory.

    This is what `jupyter server list` does, and it is how tt answers when there is
    no Jupyter it can run: `tt bio` opens a notebook with the one inside tt-bio's
    environment, and tt should not report that as "nothing running" merely because
    it has not installed a Jupyter of its own. A file whose process is gone is one
    Jupyter did not get to clean up, so the pid is checked. It is left where it is:
    Jupyter deletes a stale one itself when it next looks, and a listing that writes
    in someone's runtime directory is not a listing.
    """
    try:
        files = sorted(runtime_dir().glob("jpserver-*.json"))
    except OSError:
        return []
    servers = []
    for path in files:
        try:
            one = _server_from(json.loads(path.read_text()))
        except (OSError, ValueError, KeyError):
            continue
        if _alive(one.pid):
            servers.append(one)
    return sorted(servers, key=lambda s: s.port)


def _server_from(row: dict) -> Server:
    """One server out of the JSON Jupyter writes. Raises on anything else."""
    return Server(
        port=int(row["port"]),
        root_dir=str(row.get("root_dir", "")),
        token=str(row.get("token", "")),
        pid=int(row["pid"]) if row.get("pid") else None,
    )


def running(executable: str | None, runner) -> list[Server]:
    """Every notebook server this machine is running, tt's and anyone else's.

    `jupyter server list` reads the runtime directory rather than asking a daemon,
    so it sees servers started by hand as well. With no Jupyter to ask, tt reads
    that directory itself rather than claiming nothing is running.
    """
    if executable is None:
        return from_runtime()
    result = runner.capture([executable, "server", "list", "--json"], check=False, tool="jupyter")
    if result.returncode != 0:
        # tt's Jupyter would not run. The servers are still there, and the directory
        # it reads is one tt can read too: better a second opinion than reporting an
        # idle machine because a subprocess failed.
        return from_runtime()
    servers = []
    for line in result.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue  # a warning, not a server
        try:
            servers.append(_server_from(json.loads(line)))
        except (ValueError, KeyError):
            continue
    return sorted(servers, key=lambda server: server.port)


def stop(executable: str, runner, port: int) -> None:
    """Ask the server on `port` to shut down. Jupyter's own command, so it is the
    orderly shutdown a notebook expects: kernels are stopped and files are saved."""
    runner.stream([executable, "server", "stop", str(port)], tool="jupyter")
