# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio` — biomolecular prediction, design and embeddings (tt-bio).

The command is implemented in tt-bio-adapter, a package of its own that tt installs
on first use (`tools/supplement.toml`). What is here is the group itself, so that
`tt --help` and `tt bio --help` list it on a machine that has installed nothing,
and the hand-over: every command is passed on as typed, with what only tt knows
(which chips a container holds, where tt-bio is) in the host document
(`tools/adapter.py`). Options and their help are the adapter's.
"""

from __future__ import annotations

import typer

from typer.core import TyperCommand

from ..cli import handle_tt_errors
from ..context import get_app_context
from ..errors import TTError, render_error
from ..tools import adapter

# Everything after the command's name belongs to the adapter, `--help` included.
PASSTHROUGH = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "help_option_names": [],
}
_HELP_FLAGS = ("--help", "-h", "--help-all")

_SHORT_HELP = "Protein folding, binder design, docking, affinity and embeddings (tt-bio)."

bio_app = typer.Typer(
    help=(
        f"{_SHORT_HELP}\n\n"
        "New here? Run [bold]tt bio start[/bold]. It installs tt-bio, then opens a "
        "notebook that folds a small protein on this machine and draws the result.\n\n"
        "Staying in the terminal? [bold]tt bio example[/bold] writes the input files "
        "the commands below ask for, so there is something to fold.\n\n"
        "To fold many targets, give [bold]tt bio predict[/bold] a directory: every "
        "target in it is folded, spread across all the chips nothing else is using.\n\n"
        "[bold]tt bio <command> --help[/bold] lists a command's options. They are "
        "tt-bio's own, so they can be listed once tt-bio is installed."
    ),
    short_help=_SHORT_HELP,
    no_args_is_help=True,
)

# The commands and the line `tt bio --help` shows for each, by panel, in the order a
# new user needs them. The adapter has the same list; this copy is what lets the
# page be printed before the adapter is installed.
COMMANDS = {
    "Start here": {
        "start": "Open a notebook that folds a protein, on chips nothing else is holding.",
        "example": "Write example inputs, ready to fold.",
    },
    "Run a model": {
        "predict": "Fold a structure, or a directory of them across every free chip.",
        "design": "Design binders against a target.",
        "affinity": "Protein-ligand binding affinity without folding (Nesso-1).",
        "dock": "Dock a small molecule into a receptor and rank the poses (DiffDock-L).",
        "embed": "Protein language-model embeddings (ESMC).",
        "saprot": "Structure-aware embeddings and variant-effect scoring (SaProt).",
    },
    "This machine": {
        "status": "Which chips a run would get, and whether tt-bio and its compiler "
        "are in place.",
        "preflight": "Can this machine run a model right now?",
        "weights": "List, download or prune model weights.",
        "msa": "Download the offline MSA database.",
        "install-deps": "Set up the compiler tt-bio's kernels need. No sudo, nothing "
        "system-wide.",
    },
    "More": {
        "score": "Interface scores of a fold you already have.",
        "controller": "Run a persistent controller so models stay resident between calls.",
        "run": "Run a tt-bio command that `tt bio` does not have by name.",
    },
}


def _is_a_question(name: str, args: list[str]) -> bool:
    """Whether this is a request for help rather than a use of the command: a help
    flag, or `tt bio run` with nothing after it, which lists tt-bio's commands."""
    return any(flag in args for flag in _HELP_FLAGS) or (
        name == "run" and not [arg for arg in args if arg != "--"]
    )


class _AsTyped(TyperCommand):
    """A command that keeps its arguments as they were typed.

    Parsing drops the first `--`, and the adapter parses what it is given again:
    without that `--`, `tt bio predict x.yaml -- --json` would have its `--json`
    read as tt's option there instead of passed on as tt-bio's."""

    def parse_args(self, ctx, args):
        ctx.meta[_TYPED] = list(args)
        return super().parse_args(ctx, args)


_TYPED = "tt.bio.typed"


def _register(name: str, panel: str, summary: str) -> None:
    @handle_tt_errors
    def _use(ctx: typer.Context) -> None:
        adapter.hand_over(get_app_context(ctx), adapter.BIO, [name, *ctx.meta[_TYPED]])

    def _command(ctx: typer.Context) -> None:
        typed = ctx.meta.setdefault(_TYPED, list(ctx.args))
        if not _is_a_question(name, typed):
            _use(ctx)
            return
        # Outside `handle_tt_errors` on purpose, the way Typer's own `--help` is: a
        # question about a command is not a use of it, so it is not counted as one
        # in the usage statistics and no update notice follows it.
        appctx = get_app_context(ctx)
        try:
            code, _reason = adapter.run(appctx, adapter.BIO, [name, *typed])
        except TTError as err:
            render_error(err, appctx.output)
            raise typer.Exit(int(err.exit_code)) from err
        if code:
            raise typer.Exit(code)

    bio_app.command(
        name,
        cls=_AsTyped,
        context_settings=PASSTHROUGH,
        no_args_is_help=False,
        help=summary,
        rich_help_panel=panel,
        # `tt bio run` reads as taking a command, which it does.
        **({"options_metavar": "COMMAND [ARGS]..."} if name == "run" else {}),
    )(_command)


for _panel, _commands in COMMANDS.items():
    for _name, _summary in _commands.items():
        _register(_name, _panel, _summary)
