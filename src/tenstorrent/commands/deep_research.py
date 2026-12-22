# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt deep-research`: install, start and stop tt-deep-research, which serves its own models.

A use case rather than a `tt launch` client: launchers connect to models that are already
served, and this one serves its recipe's models itself (through `ttdr up`).
"""

from __future__ import annotations

import shlex
import sys

import typer
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .._compat import confirm, prompt
from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import get_app_context
from ..deep_research import (
    TOOL,
    DeepResearch,
    installed,
    llm_of,
    running_bundles,
    serves,
)
from ..errors import ExitCode, TTError
from ..launchers.base import RunningModel
from ..modelhub.hub import hf_home_dir

deep_research_app = typer.Typer(
    help="Run tt-deep-research: an agent that searches the web and your documents and "
    "writes cited reports, on models it serves itself.",
    no_args_is_help=True,
)
APP = DeepResearch()
# Shown with the picker when nothing is serving: picking a recipe starts it without asking again.
SERVE_NOTE = (
    "Starting a recipe serves its models first: about 20 minutes from cold, "
    "plus the first download. Its disk is what a first start downloads and builds."
)


def _stdin_isatty() -> bool:
    """Test seam: CliRunner replaces sys.stdin, so tests patch this, not isatty."""
    return sys.stdin.isatty()


def _stdout_isatty() -> bool:
    return sys.stdout.isatty()


def _context(ctx: typer.Context, **flags):
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(**flags)
    return appctx


def _interactive(appctx) -> bool:
    return not (appctx.output.json_mode or appctx.output.quiet) and _stdin_isatty()


def _ensure(appctx) -> str:
    """`ttdr`, installed at its pin first if needed."""
    return str(appctx.registry.ensure(TOOL, offline=appctx.offline))


def _ask(appctx, question: str, *, yes: bool) -> None:
    """Confirm before starting containers or serving models; without a terminal, --yes
    is required rather than assumed."""
    if yes:
        return
    if not _interactive(appctx):
        raise TTError(
            "Refusing to make changes without confirmation.",
            why="stdin is not a terminal (or --json/--quiet is in effect), so there "
            "is no way to ask.",
            next_step="Re-run with --yes once you have checked `--dry-run`.",
            exit_code=ExitCode.USAGE,
        )
    if not confirm(f"{question}. Continue?"):
        raise TTError("Nothing was changed.", exit_code=ExitCode.OK)


@deep_research_app.command("start")
@handle_tt_errors
def start(
    ctx: typer.Context,
    recipe: str = typer.Option(
        None,
        "--recipe",
        help="Recipe to start, by name (default: the one whose models tt is serving, "
        "else the default).",
    ),
    aiq: bool = typer.Option(
        False,
        "--aiq",
        help="Also run AI-Q's own harness beside Deep Agents (its UI on :3001).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be done, and change nothing."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Install tt-deep-research, serve its recipe's models and start the app."""
    appctx = _context(ctx, json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    # Its recipes come from the app itself, so a real run installs it first.
    executable = installed(appctx.registry) if dry_run else _ensure(appctx)
    if executable is None:
        appctx.output.status(
            f"{TOOL} is not installed yet; `tt deep-research start` installs it, "
            "then picks a recipe."
        )
        appctx.output.emit({"tool": APP.id, "installed": False}, renderer=lambda _: None)
        return
    recipes = APP.recipes(executable, appctx.runner)
    bundles = running_bundles(appctx)
    if recipe is None and not (yes or dry_run) and _interactive(appctx):
        rows = APP.listed(recipes)
        running = {r["name"] for r in APP.running_recipes(recipes, bundles)}
        if len(running) > 1:  # several fit what is serving: which one
            recipe = _pick_recipe(appctx, [r for r in rows if r["recipe"] in running], optional=False)
            yes = True
        # Nothing running: a choice when one can start; otherwise choose() says what to stop.
        elif not running and APP.can_start(recipes, bundles):
            recipe = _pick_recipe(appctx, rows, optional=False, note=SERVE_NOTE)
            yes = True
    _start(appctx, executable, recipes, bundles, recipe, aiq=aiq, yes=yes, dry_run=dry_run)


@deep_research_app.command("stop")
@handle_tt_errors
def stop(
    ctx: typer.Context,
    keep_models: bool = typer.Option(
        False, "--keep-models", help="Stop only the app; leave its models serving."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Stop the app and the models it serves (`ttdr down`), keeping its data."""
    appctx = _context(ctx, json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    # Never installed just to find out it is not running.
    executable = installed(appctx.registry)
    running = APP.is_running(appctx.runner)
    if running is None:
        raise _no_docker()
    if not running and not keep_models:  # its models may outlive the app
        running = bool(APP.model_bundles(running_bundles(appctx), executable, appctx.runner))
    if not running:
        appctx.output.status(f"{TOOL} app is not running.")
    else:
        # `ttdr down` reports each step itself.
        APP.stop(executable or _ensure(appctx), appctx.runner, keep_models=keep_models)
    appctx.output.emit({"tool": APP.id, "stopped": running}, renderer=lambda _: None)


@deep_research_app.command("recipes")
@handle_tt_errors
def recipes(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Show every recipe and what it serves; on a terminal, pick one to start."""
    appctx = _context(ctx, json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    executable = _ensure(appctx)
    listed = APP.recipes(executable, appctx.runner)
    rows = APP.listed(listed)
    if not (_interactive(appctx) and _stdout_isatty()):  # the table is data when redirected
        appctx.output.emit(rows, renderer=_recipes_renderer)
        return
    bundles = running_bundles(appctx)
    note = None if APP.running_recipes(listed, bundles) else SERVE_NOTE
    recipe = _pick_recipe(appctx, rows, optional=True, note=note)
    if recipe is not None:  # picking one is the yes
        _start(appctx, executable, listed, bundles, recipe, aiq=False, yes=True, dry_run=False)


@deep_research_app.command("status")
@handle_tt_errors
def status(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Whether the app is running, where, and which recipe's models are serving."""
    appctx = _context(ctx, json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    executable = installed(appctx.registry)
    bundles = running_bundles(appctx)
    listed = APP.recipes(executable, appctx.runner) if executable and bundles else []
    serving = APP.running_recipes(listed, bundles)
    running = APP.is_running(appctx.runner)
    payload = {
        "tool": APP.id,
        "installed": executable is not None,
        "running": running,
        "url": APP.url() if running else None,
        "recipe": serving[0]["name"] if len(serving) == 1 else None,
        "bundles": [b for b in bundles if any(b in r["bundles"] for r in listed)],
    }
    appctx.output.emit(payload, renderer=_status_renderer)


def _start(
    appctx,
    executable: str,
    recipes: list[dict],
    bundles: list[str],
    wanted: str | None,
    *,
    aiq: bool,
    yes: bool,
    dry_run: bool,
) -> None:
    choice = APP.choose(recipes, wanted, bundles)
    llm = llm_of(choice.recipe)
    # When `ttdr up` serves the models, they are not there to ask yet.
    target = (
        RunningModel(served_id=llm["model"], base_url=llm["url"])
        if choice.serves_models
        else APP.served_llm(choice.recipe)
    )
    plan = APP.plan(
        choice.recipe["path"],
        serves_models=choice.serves_models,
        disk_gb=choice.recipe.get("disk_gb"),
        aiq=aiq,
        hf_home=hf_home_dir(appctx.config),
        executable=executable,
        runner=appctx.runner,
    )
    if not dry_run:
        if plan.consent:
            _ask(appctx, plan.consent, yes=yes)
        try:
            APP.start(plan, appctx.runner)
        except KeyboardInterrupt:
            if choice.serves_models:
                appctx.output.status(
                    "Its models keep booting in their containers; "
                    "`tt deep-research stop` stops them."
                )
            raise
    rows = {"serves": serves(choice.recipe)}
    if choice.serves_models:
        rows["serve"] = "ttdr up serves the models"
        if choice.recipe.get("disk_gb"):
            rows["disk"] = f"up to {choice.recipe['disk_gb']} GB on a first start"
    payload = {
        "tool": APP.id,
        "model": target.served_id,
        "base_url": target.base_url,
        "url": plan.url if dry_run else APP.url(),  # `ttdr up` may have moved the UI's port
        "env": plan.env,
        "steps": plan.steps,
        "applied": not dry_run,
        **rows,
        **plan.rows,
    }
    # `ttdr up` reports its own progress and where the app is; --json still gets the payload.
    appctx.output.emit(payload, renderer=_renderer if dry_run else lambda _: None)
    if not dry_run and not plan.steps:
        appctx.output.status(f"deep-research is already running at {plan.url}")


def _no_docker() -> TTError:
    return TTError(
        "Docker did not answer, so tt can't tell whether deep-research is running.",
        next_step="Check that `docker ps` works, then re-run.",
        exit_code=ExitCode.TOOL_FAILED,
        details={"tool": APP.id},
    )


def _pick_recipe(appctx, rows: list[dict], *, optional: bool, note: str | None = None) -> str | None:
    """Ask which recipe to start. With `optional`, Enter starts none (None); otherwise
    Enter takes the default recipe. Picking is the yes, so `note` says what it starts."""
    appctx.output.status_console.print(_recipes_renderer(rows, numbered=True))
    if note:
        appctx.output.status(note)
    names = [row["recipe"] for row in rows]

    def parse(value: str) -> str | None:
        text = value.strip()
        if optional and not text:
            return None
        if text.isdecimal() and 1 <= int(text) <= len(names):
            return names[int(text) - 1]
        raise typer.BadParameter(f"enter a number from 1 to {len(names)}")

    default = "" if optional else str(
        next((i for i, row in enumerate(rows, start=1) if row["default"]), 1)
    )
    question = "Start which recipe (Enter for none)" if optional else "Start which recipe"
    # err=True keeps the prompt on stderr: stdout stays the command's own output.
    return prompt(question, default=default, show_default=not optional, value_proc=parse, err=True)


def _recipes_renderer(rows: list[dict], *, numbered: bool = False) -> Table:
    table = Table(title="deep-research recipes", show_header=True, header_style="bold")
    columns = ("recipe", "serves", "disk", "about")
    for column in ("#", *columns) if numbered else columns:
        table.add_column(column, overflow="fold")
    for i, row in enumerate(rows, start=1):
        cells = [row[column] for column in columns]
        table.add_row(*([str(i), *cells] if numbered else cells))
    return table


def _renderer(payload: dict) -> Group:
    table = Table(title="tt deep-research — would start", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value", overflow="fold")
    table.add_row("model", payload["model"])
    table.add_row("endpoint", payload["base_url"])
    for key in ("serve", "recipe", "serves", "disk", "app"):
        if payload.get(key):
            table.add_row(key, payload[key])
    table.add_row("open", payload["url"])
    for key, value in payload["env"].items():
        table.add_row(key, value)
    body = [table]
    if payload["steps"]:
        body.append(Text("\ncommands:", style="bold"))
        body += [
            Text(" ".join(shlex.quote(a) for a in step), style="dim") for step in payload["steps"]
        ]
    return Group(*body)


def _status_renderer(payload: dict) -> Table:
    table = Table(title="tt deep-research", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value", overflow="fold")
    app = "stopped" if payload["running"] is False else f"running at {payload['url']}"
    if payload["running"] is None:
        app = "unknown: Docker did not answer"
    table.add_row("app", app)
    models = payload["recipe"] or "no recipe serving"
    if not payload["recipe"] and payload["bundles"]:
        models = f"part of a recipe: {', '.join(payload['bundles'])}"
    table.add_row("models", models)
    table.add_row("installed", "yes" if payload["installed"] else "no (installs on first start)")
    return table
