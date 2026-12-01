# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt tacit` — Tacit (teach a robot by showing it), through its own `tacit` CLI.

Tacit turns a video of an expert into a skill, a lesson and a robot policy, with
the models it serves on this box's chips. It ships its own `tacit` command with
its own subcommands, flags and progress output, and this does not reimplement
any of it: each top-level verb is handed the terminal with `exec_tty`, and
everything after the verb is forwarded verbatim, so a Tacit release that adds a
subcommand or a flag works here the day it ships. A top-level verb this version
of tt does not list still reaches Tacit through `tt tacit exec <verb> …`.

What tt adds:

* the install: Tacit is a lazy uv tool, installed at its pin on first use;
* the environment every run gets (`_env`): where Tacit keeps its state, the
  tt-model tt itself uses, tt's Hugging Face cache and token, and a hint that
  Tacit was reached through tt, so its next-step lines say `tt tacit …`;
* `tt tacit status`, which tt answers itself: the chips containers hold, merged
  with `tacit status --json` when Tacit is installed. It never installs anything.

`up` and `down` are deliberately not forwarded: `tt launch tacit` is the front
door, because it checks the board before Tacit serves anything.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import typer

from ..backends.serving import chips
from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import AppContext, get_app_context
from ..errors import ExitCode, TTError
from ..modelhub.hub import hf_home_dir, hf_token

TOOL = "tacit"

# Unknown options belong to Tacit, not to tt: the wrapper must not go stale every
# time Tacit adds a flag. The same contract `tt bio` and `tt serve` use.
PASSTHROUGH = {"allow_extra_args": True, "ignore_unknown_options": True}

tacit_app = typer.Typer(
    help="Teach a robot by showing it: Tacit's pipeline on this box.",
    no_args_is_help=True,
)

#: Tacit's top-level verbs that tt forwards, in the order `--help` lists them.
#: Tacit's contract tests check that every one of these exists in `tacit`.
FORWARDED = (
    ("run", "Run every stage on a video or a skill: skill, task, dataset, train, eval."),
    ("skill", "Turn a video of an expert into a skill; list, show and verify skills."),
    ("task", "Make a simulated task from a skill, and check it."),
    ("dataset", "Build or inspect a robot-training dataset."),
    ("train", "Train a robot policy on a dataset."),
    ("eval", "Evaluate a policy, the scripted expert or GR00T in simulation."),
    ("export", "Export a dataset, policy or skill (LeRobot, MCAP, ONNX, ...)."),
    ("deploy", "Serve a trained policy, check it, soak it."),
    ("sim", "Serve or check the simulator bridge."),
    ("jobs", "List Tacit's jobs."),
    ("logs", "Show or follow a job's log."),
    ("cancel", "Cancel a running job."),
    ("lesson", "Lessons: show, translate."),
    ("audit", "Compare a worker's run with the expert's."),
    ("open", "Open the Tacit web app, or print its address."),
    ("setup", "Fetch the sample videos and the models Tacit runs on the CPU."),
)

#: Tacit verbs that tt answers with a pointer instead of forwarding: starting and
#: stopping the app and its models goes through `tt launch`, which checks the
#: board first. `tt tacit exec <verb>` still reaches them, with the same environment.
FRONT_DOOR = {
    "up": "tt launch tacit",
    "down": "tt launch stop tacit",
}

#: How long `tt tacit status` waits for `tacit status --json`. Tacit's own probes
#: time out after 2 s each (its contract), so this only guards against a hang.
STATUS_TIMEOUT_S = 30


def _env(appctx: AppContext) -> dict[str, str]:
    """What every forwarded run gets, on top of the caller's own environment.

    A value the user exported wins (setdefault), except HF_HOME: that is
    hf_home_dir(), the cache every `tt serve` path uses, which already honours an
    exported HF_HOME unless tt's config names another, so Tacit's models and tt's
    share one copy of the weights. TACIT_TT_MODEL is set only when tt-model is
    already installed: forwarding a command must never install it.
    """
    wanted = {
        "TACIT_HOME": str(Path.home() / ".tacit"),
        "TACIT_FRONTEND": "tt",
        "PYTHONUNBUFFERED": "1",
    }
    try:
        wanted["TACIT_TT_MODEL"] = str(appctx.registry.resolve("tt-model"))
    except TTError:
        pass
    token = hf_token(appctx.config)
    if token:
        wanted["HF_TOKEN"] = token[0]
    env = {key: value for key, value in wanted.items() if not os.environ.get(key)}
    env["HF_HOME"] = str(hf_home_dir(appctx.config))
    return env


def _runtime() -> str | None:
    """docker or podman, or None: no runtime means no containers holding chips."""
    return shutil.which("docker") or shutil.which("podman")


def _tacit_status(appctx: AppContext, binary: Path) -> tuple[dict | None, str | None]:
    """(`tacit status --json`, None), or (None, why it could not be read).
    Never raises: a Tacit that cannot answer is something to report, and the
    chips are still worth showing."""
    try:
        result = appctx.runner.capture(
            [str(binary), "status", "--json"],
            env={**os.environ, **_env(appctx)},
            tool=TOOL,
            check=False,
            timeout=STATUS_TIMEOUT_S,
        )
    except TTError as err:  # it could not be run, or it hung past the timeout
        return None, err.what
    if result.returncode != 0:
        lines = (result.stderr or result.stdout).strip().splitlines()
        return None, lines[-1] if lines else f"tacit status exited {result.returncode}"
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return None, "tacit status --json did not print JSON"
    return (data, None) if isinstance(data, dict) else (None, "tacit status --json: not an object")


@tacit_app.command("status")
@handle_tt_errors
def status(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Is Tacit installed and running, and what each chip is serving.

    Answered by tt itself and never installs anything: the chips running containers
    hold, merged with `tacit status --json` when Tacit is installed.
    """
    from rich.table import Table

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)

    spec = appctx.registry.spec(TOOL)
    try:
        binary: Path | None = appctx.registry.resolve(TOOL)
    except TTError:
        binary = None

    ids = chips.all_ids()
    runtime = _runtime()
    held = chips.claimed(appctx.runner, runtime, ids) if runtime and ids else None
    tacit, problem = _tacit_status(appctx, binary) if binary else (None, None)
    payload = {
        "tacit": {
            "installed": binary is not None,
            "path": str(binary) if binary else None,
            "pinned_version": spec.golden_version,
        },
        "chips": {
            "present": ids,
            "held": None if held is None else sorted(held),
            "free": None if held is None else [c for c in ids if c not in held],
        },
        "status": tacit,
        "status_error": problem,
    }

    def render(data: dict) -> Table:
        table = Table(title="tt tacit", show_header=False)
        table.add_column("", style="bold")
        table.add_column("", overflow="fold")
        info, chip, state = data["tacit"], data["chips"], data["status"]
        if not info["installed"]:
            pin = (info["pinned_version"] or "")[:7]
            table.add_row("tacit", f"not installed (pinned {pin}; `tt launch tacit` installs it)")
        else:
            version = (state or {}).get("version")
            table.add_row("tacit", f"{version or 'installed'} at {info['path']}")
        if state:
            table.add_row("home", str(state.get("home") or "—"))
            app = state.get("app") or {}
            table.add_row(
                "app",
                f"running at {app.get('url')} (pid {app.get('pid')})"
                if app.get("running")
                else "not running (`tt launch tacit` starts it)",
            )
            groups = state.get("groups") or []
            ready = sum(1 for g in groups if g.get("state") == "ready")
            recipe = f"{state.get('recipe') or '—'} · {ready} of {len(groups)} groups ready"
            if state.get("degraded"):  # an optional group is not ready; the rest is
                recipe += " · degraded"
            table.add_row("recipe", recipe)
            for group in groups:
                where = ", ".join(str(c) for c in group.get("chips") or []) or "—"
                state_text = str(group.get("state") or "—")
                if group.get("blocked_by"):
                    state_text += f" (by {group['blocked_by']})"
                if group.get("optional"):
                    state_text += " (optional)"
                table.add_row(f"chip {where}", f"{group.get('name')}  {state_text}")
        elif data["status_error"]:
            table.add_row("status", f"unavailable: {data['status_error']}")
        if chip["free"] is None:
            table.add_row("chips", ", ".join(map(str, chip["present"])) or "none")
        else:
            table.add_row("chips free", ", ".join(map(str, chip["free"])) or "none")
            table.add_row("chips held", ", ".join(map(str, chip["held"])) or "none")
        return table

    appctx.output.emit(payload, renderer=render)


def _hand_off(ctx: typer.Context, argv: list[str]) -> None:
    """Resolve Tacit (installing it at the pin on first use) and replace this process."""
    appctx = get_app_context(ctx)
    binary = appctx.registry.ensure(TOOL, offline=appctx.offline)
    appctx.runner.exec_tty([str(binary), *argv], env=_env(appctx))


def _forwarded(verb: str, summary: str):
    """Register one forwarded verb. Declared in a loop because every one is the
    same few lines, and a typo in the fifteenth is a silent wrong command."""

    @tacit_app.command(
        verb,
        context_settings=PASSTHROUGH,
        add_help_option=False,
        help=f"{summary}\n\nArguments and options are passed to `tacit {verb}`.",
    )
    @handle_tt_errors
    def _command(ctx: typer.Context) -> None:
        _hand_off(ctx, [verb, *ctx.args])

    return _command


for _verb, _summary in FORWARDED:
    _forwarded(_verb, _summary)


def _front_door(verb: str, command: str):
    """A Tacit verb that tt points elsewhere instead of forwarding."""

    @tacit_app.command(verb, context_settings=PASSTHROUGH, hidden=True, add_help_option=False)
    @handle_tt_errors
    def _command(ctx: typer.Context) -> None:
        raise TTError(
            f"`tt tacit {verb}` is `{command}`.",
            why="Starting and stopping Tacit's models goes through `tt launch`, which "
            "checks that the chips are free before anything is served.",
            next_step=f"Run `{command}`, or `tt tacit exec {verb}` to call Tacit directly.",
            exit_code=ExitCode.USAGE,
        )

    return _command


for _verb, _command_line in FRONT_DOOR.items():
    _front_door(_verb, _command_line)


@tacit_app.command("exec", context_settings=PASSTHROUGH, no_args_is_help=True)
@handle_tt_errors
def exec_(ctx: typer.Context) -> None:
    """Run any other `tacit` command, forwarded verbatim.

    The escape hatch: a Tacit command this version of tt does not list by name
    still reaches it, with the same environment, so a new Tacit verb is never
    gated on a tt release.
    """
    # no_args_is_help means bare `tt tacit exec` has printed help and exited.
    _hand_off(ctx, list(ctx.args))
