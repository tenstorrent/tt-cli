# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt host ...`: what a command implemented outside tt-cli asks tt.

Hidden, and for programs: an adapter such as tt-bio-adapter (`tools/adapter.py`) is
started with what tt knew at that moment, and calls these for what has to be
asked or done afterwards.

    tt host chips                          the chips and which are free, now (JSON)
    tt host tool <name> [--ensure|--install]
                                           where a tool is; install it at the pin (JSON)
    tt host notebook --jupyter <exe> ...   open a notebook with tt's launcher

The first two always print one JSON document on stdout and exit 0. A failure is
the document's `error`, in `TTError.to_dict()`'s shape, so that the adapter can
raise it as its own error; progress (an install) goes to stderr as it always
does. None of them is counted as a command or followed by an update notice: the
command the user ran is the one that called them.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import typer

from ..context import get_app_context
from ..errors import TTError, render_error
from ..launchers import notebook
from ..tools import adapter

host_app = typer.Typer(help="For tools tt starts, not for people.", no_args_is_help=True)


@host_app.command("chips")
def chips(ctx: typer.Context) -> None:
    typer.echo(json.dumps(adapter.chips_document(get_app_context(ctx))))


@host_app.command("tool")
def tool(
    ctx: typer.Context,
    name: str = typer.Argument(..., help="The tool, as supplement.toml names it."),
    ensure: bool = typer.Option(False, "--ensure", help="Install it if missing or behind."),
    install: bool = typer.Option(False, "--install", help="Install it at the pin again."),
    offline: bool = typer.Option(False, "--offline", help="Never touch the network."),
) -> None:
    appctx = get_app_context(ctx)
    action = "install" if install else "ensure" if ensure else None
    doc = adapter.tool_document(
        appctx, name, action=action, offline=offline or appctx.offline
    )
    # The install drew on stderr. Let go of the terminal before the answer.
    appctx.output.release_ui()
    typer.echo(json.dumps(doc))


@host_app.command("notebook")
def open_notebook(
    ctx: typer.Context,
    jupyter: str = typer.Option(..., "--jupyter", help="The `jupyter` to run."),
    directory: str = typer.Option(..., "--dir", help="Where the notebooks are."),
    name: str = typer.Option(None, "--notebook", help="The file to open, in that directory."),
    port: int = typer.Option(None, "--port", min=1, max=65535),
    no_browser: bool = typer.Option(False, "--no-browser"),
    note: str = typer.Option(None, "--note", help="A line to print before the URL."),
) -> None:
    """Start JupyterLab from an environment the caller owns, the way `tt launch
    jupyter` starts tt's: tt and its tools on PATH, the port settled before the
    URL is printed, tt's own token, and the `ssh -L` line when there is no display.
    Becomes the server."""
    appctx = get_app_context(ctx)
    try:
        # `tt` itself, and tt's tool directory, on the notebook's PATH: a cell that
        # runs `tt bio ...` has to find them, and nothing else puts them there.
        env = notebook.with_tools_on_path(
            dict(os.environ), appctx.paths.tool_bin_dir, notebook.tt_dir()
        )
        # What the adapter was told about this moment is not true of a cell run later.
        # Out of this process too: the hand-off starts from `os.environ` and lays
        # `env` over it.
        for adapter_var in (adapter.BIO.host_env, adapter.BIO.result_env):
            env.pop(adapter_var, None)
            os.environ.pop(adapter_var, None)
        # The port before the URL: `jupyter lab` moves to another one when this is
        # taken and says so in a banner, which would leave the URL and the `ssh -L`
        # line pointing at nothing.
        port = notebook.choose_port(
            port or notebook.DEFAULT_PORT,
            pinned=port is not None,
            executable=jupyter,
            runner=appctx.runner,
            warn=appctx.output.warn,
        )
    except TTError as err:
        render_error(err, appctx.output)
        raise typer.Exit(int(err.exit_code)) from err
    env[notebook.TOKEN_ENV] = notebook.new_token()
    url = notebook.url_for(port, env[notebook.TOKEN_ENV], name)
    browser = not no_browser and notebook.has_display()
    if note:
        appctx.output.ui.note(note)
    # soft_wrap: rich crops a long line rather than folding it, and a URL missing its
    # last characters is a token that does not work. `display=browser`, so someone who
    # asked for no browser is told how to reach it from their own machine.
    for line in notebook.directions(url, port, display=browser):
        appctx.output.status(line, soft_wrap=True)
    argv = notebook.lab_argv(
        jupyter, port=port, directory=Path(directory), notebook=name, browser=browser
    )
    appctx.runner.exec_tty(argv, env=env)
