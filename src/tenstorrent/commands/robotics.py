# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt robotics` — TT-Robotics, through its own `tt-robotics` command.

TT-Robotics serves robot policies on this machine's chips, checks and benchmarks
them, trains, simulates, validates datasets, and ships a reference app. It is its
own CLI, and tt neither reimplements nor lists any of it: every argument after
`robotics` (`--help`, `--version` and `--` included) is handed to `tt-robotics`
unchanged with `exec_tty`, so its help has one source, its exit code is the
command's exit code, and a verb TT-Robotics adds works here the day it ships.

What tt adds:

* the install: TT-Robotics is a lazy uv tool, installed at its pin on first use
  under the registry's per-tool lock, so two first uses install it once, and said
  in one line first, so the wait before the first help is not a silent pause;
* tt's own pieces, in the environment (`_env`): the tt-model tt pins (TT-Robotics
  serves stacks with it, and the one on PATH may not be the pinned one), the `tt`
  that is running, tt's Hugging Face cache and token, and `TT_ROBOTICS_FRONTEND=tt`
  so TT-Robotics' hints name `tt robotics` commands.
"""

from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import typer
from typer.core import TyperCommand

from ..cli import handle_tt_errors
from ..context import AppContext, get_app_context
from ..modelhub.hub import hf_home_dir, hf_token
from ..tools.registry import env_var_for

TOOL = "tt-robotics"

# Said before the install, so the first `tt robotics …` is not a long pause before any
# help. The size is the installed tool at the pin, its simulator and the CPU build of
# torch included (re-measure when the pin moves).
FIRST_USE = "Installing TT-Robotics for its first use (once per version, about 2 GB on disk)…"


class Verbatim(TyperCommand):
    """A command that parses nothing: every token after its name is TT-Robotics'.

    `ignore_unknown_options` alone is not enough, because click still consumes
    `--help` and `--`, and `tt robotics demo run -- …` must reach TT-Robotics as typed.
    """

    def parse_args(self, ctx, args):
        ctx.args = list(args)
        return []


def _tt_binary() -> str | None:
    """The `tt` that is running: the entry point beside this interpreter (uv tool,
    pipx and venv installs all put it there), else the one on PATH."""
    beside = Path(sys.executable).parent / "tt"
    return str(beside) if beside.is_file() else shutil.which("tt")


def _env(appctx: AppContext) -> dict[str, str]:
    """What every forwarded run gets on top of the caller's environment.

    A TT_ROBOTICS_* value or HF_TOKEN the user exported wins. HF_HOME is
    hf_home_dir(), the cache every `tt serve` path uses (it already honours an
    exported HF_HOME unless tt's config names another), so a stack TT-Robotics
    serves and a model `tt serve` serves share one copy of the weights.
    """
    env: dict[str, str] = {"TT_ROBOTICS_FRONTEND": "tt"}
    if not os.environ.get("TT_ROBOTICS_TT_MODEL"):
        # ensure, not resolve: on a box where tt never installed its tt-model,
        # TT-Robotics would otherwise fall back to whatever tt-model is on PATH.
        env["TT_ROBOTICS_TT_MODEL"] = str(appctx.registry.ensure("tt-model", offline=appctx.offline))
    tt = _tt_binary()
    if tt:
        env["TT_ROBOTICS_TT"] = tt
    token = hf_token(appctx.config)
    if token:
        env["HF_TOKEN"] = token[0]
    env = {key: value for key, value in env.items() if not os.environ.get(key)}
    env["HF_HOME"] = str(hf_home_dir(appctx.config))
    return env


def _will_install(appctx: AppContext) -> bool:
    """What registry.ensure(TOOL) is about to decide: install, unless an env or config
    override names a binary or TT-Robotics is already installed at its pin."""
    registry = appctx.registry
    if os.environ.get(env_var_for(TOOL)) or appctx.config.get(f"tools.override.{TOOL}"):
        return False
    done = registry.state.get(TOOL)
    return not (done and done.path.exists() and done.version == registry.spec(TOOL).golden_version)


@handle_tt_errors
def robotics(ctx: typer.Context) -> None:
    """Robot policies on Tenstorrent: serve, check, bench, train, simulate (TT-Robotics)."""
    appctx = get_app_context(ctx)
    if _will_install(appctx):
        appctx.output.ui.note(FIRST_USE)
    # Another tt may be installing TT-Robotics (at its own pin, mid-upgrade): run what it
    # installs rather than force a second install over the venv it is about to run.
    binary = appctx.registry.ensure(TOOL, offline=appctx.offline, reuse_concurrent=True)
    appctx.runner.exec_tty([str(binary), *ctx.args], env=_env(appctx))
