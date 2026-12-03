# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""JupyterLab, running on the host.

The odd one out under `tt launch`, in three ways, each of them deliberate:

* **It needs no served model.** Every other adapter here points a client at a
  model tt is already serving and will not start without one. A notebook is
  worth opening with nothing served at all, so `tt launch jupyter` has its own
  command (`commands/launch.py`) rather than the shared connect path. When a
  model *is* being served, the notebook is told where it is, which costs nothing
  and saves looking it up.
* **tt installs it.** `tt launch` otherwise drives software you already have. The
  exception is stated here because tt writes the notebook it opens: `tt bio`
  ships a starter notebook, and a first-run experience that begins with "first
  install JupyterLab yourself" is not one. It is a pinned `uv` tool of about
  190 MB on disk (`tools/supplement.toml`), fetched on first use, not a system
  change.
* **It runs on the host, not in a container.** A notebook that is going to drive
  a Tenstorrent card has to be in the environment that can: tt-bio's interpreter,
  which can `import tt_bio`, and the chips themselves. A container launcher
  cannot hand either over.
* **It reserves no chips.** `tt bio` leases the chips nothing else is holding and
  writes them into the notebook it seeds, because that notebook is going to fold
  in its next cell. This one is a notebook: most of them never open a card, and an
  idle one holding all four would starve `tt serve` and every fold on the box for
  as long as somebody leaves a tab open. So a cell here takes its chances like any
  other program -- `tt bio status` says which are free, and `tt bio notebook` is
  the command for a notebook that means to use them.

Which Jupyter runs is therefore the caller's to choose: `tt launch jupyter` uses
tt's own, and `tt bio` passes the one inside tt-bio's environment, so a cell can
import `tt_bio` and fold. Both end up at the same `jupyter lab`, and both are
listed and stopped by the same commands, because Jupyter's own `server list` and
`server stop` are what tt asks (`launchers/notebook.py`).
"""

from __future__ import annotations

import shutil

from ...errors import ExitCode, TTError
from .. import notebook
from ..base import LaunchEnv, LaunchOptions, Preparation, RunningModel

TOOL = "jupyterlab"  # the tool entry in supplement.toml
# tt-bio's entry, whose environment carries a jupyter of its own (`deps`).
BIO_TOOL = "tt-bio"


class Jupyter:
    id = "jupyter"
    binaries = ("jupyter",)
    install_hint = "Run `tt launch jupyter`, which installs it (about 190 MB)."
    requires_tool_calling = False
    # tt stays in the foreground as the server's parent, the way `jupyter lab`
    # itself does: Ctrl-C stops the notebook. It is still a web service, so
    # `tt launch list` and `tt launch stop jupyter` work on it from any terminal.
    hands_over_terminal = True
    # The only adapter that does not need a model. `commands/launch.py` reads this.
    needs_model = False
    # Neither of the two words the other adapters use: it holds this terminal like a
    # terminal client, and is read in a browser like a web service.
    kind = "notebook"
    # `tt launch list` says "installs on use" rather than "needs jupyter": tt
    # fetches it, so its absence is not something the person has to fix first.
    installs_itself = True
    # ...and asks `service_state` for the status column. Only here, because here the
    # service *is* the client: a notebook server that is not running is a client that
    # is not running. Hermes also has a `service_state` -- `tt launch stop` asks it --
    # but what it answers about is Hermes' optional dashboard, so a listing that read
    # it would call Hermes "stopped" while `tt launch hermes` works perfectly.
    service_is_the_client = True

    def target(self) -> str:
        return "JupyterLab on this machine"

    def locate(self, appctx) -> str | None:
        """A Jupyter tt can run: its own, else tt-bio's, else any on PATH.

        Never installs. This is what `tt launch list` and `tt launch stop` ask, and
        neither should set 190 MB downloading because someone listed their clients.

        tt-bio's is second because of who gets here: on a box where the only notebook
        anyone has opened came from `tt bio`, tt has no `jupyterlab` tool of its own
        and never will -- supplement.toml keeps it off a machine that only folds. Then
        `tt launch stop jupyter` would have no way to stop the one server running on
        the machine, which is the one case the command exists for.
        """
        try:
            return str(appctx.registry.resolve(TOOL))
        except TTError:
            pass  # tt has not installed it; tt-bio's environment may still have one
        try:
            beside = notebook.beside(
                appctx.registry.resolve(BIO_TOOL), appctx.paths.tools_dir, BIO_TOOL
            )
        except TTError:
            beside = None  # no tt-bio either
        if beside is not None:
            return str(beside)
        return shutil.which("jupyter")

    def service_state(self, executable: str | None, runner) -> str:
        """running / stopped, for `tt launch list` and `tt launch stop`.

        Like Hermes, this is about any notebook server on the machine and not only
        one tt started: `jupyter server list` reads the runtime directory, so a
        server someone started by hand is one tt can see and stop. With no Jupyter
        of tt's own there is still an answer — a `tt bio` notebook is running on
        tt-bio's — so this reads that directory rather than saying it cannot tell.
        """
        return "running" if notebook.running(executable, runner) else "stopped"

    def stop(self, env: LaunchEnv) -> None:
        """Stop the running server. With more than one, say which is which rather
        than guess: they are someone's open notebooks."""
        servers = notebook.running(env.executable, env.runner)
        if servers and env.executable is None:
            # Seen in the runtime directory, and there is no Jupyter on this machine
            # that tt can find -- not its own, not tt-bio's, none on PATH. Whatever
            # started this one has one; so does the terminal it is holding.
            raise TTError(
                f"A notebook server is running on port {servers[0].port}, but tt has "
                "no Jupyter of its own to stop it with.",
                why="tt can see the server in Jupyter's runtime directory, and found "
                "no `jupyter` on this machine to ask it to shut down.",
                next_step="Stop it with Ctrl-C in the terminal it is running in. "
                "Installing another Jupyter would not help: `tt launch jupyter` "
                "starts a second server rather than stopping this one.",
                exit_code=ExitCode.TOOL_MISSING,
                reason="launch.jupyter.no_executable",
                details={"ports": [server.port for server in servers]},
            )
        if len(servers) > 1:
            listed = "\n".join(
                f"  {server.port}   {server.root_dir}" for server in servers
            )
            raise TTError(
                f"{len(servers)} notebook servers are running.",
                why="tt will not guess which of them you meant to stop.",
                # The command is spelled with the path tt resolved, not the bare name:
                # tt's tool directory is not on anyone's PATH, so `jupyter server stop`
                # on its own is `command not found` for the user this is written for.
                # Once, on its own line, so the one long thing here stays copyable.
                next_step=f"Running now:\n{listed}\n"
                "Stop one by its port, with the Jupyter tt found:\n"
                f"  {env.executable} server stop <port>",
                exit_code=ExitCode.USAGE,
                reason="launch.jupyter.many_servers",
                details={"ports": [server.port for server in servers]},
            )
        if servers:
            notebook.stop(env.executable, env.runner, servers[0].port)

    def disconnect_plan(self, executable: str | None, runner) -> str | None:
        """Nothing is written to anyone's config, so there is never anything to undo."""
        return None

    def disconnect(self, env: LaunchEnv) -> None:
        pass

    # -- the shared connect path does not drive this adapter ---------------------
    # `tt launch jupyter` is its own command, because a notebook takes a directory
    # and a port of its own and needs no served model. These are here so the
    # adapter still satisfies the Launcher protocol that `tt launch list` walks.
    def plan(
        self,
        model: RunningModel,
        options: LaunchOptions,
        *,
        executable: str | None,
        runner,
    ) -> Preparation:
        raise NotImplementedError("tt launch jupyter has its own command")

    def apply(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        raise NotImplementedError("tt launch jupyter has its own command")

    def handoff(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        raise NotImplementedError("tt launch jupyter has its own command")
