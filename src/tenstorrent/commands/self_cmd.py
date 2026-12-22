# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt self` — the CLI itself: upgrade it, inspect and remove its managed tools, telemetry."""

from __future__ import annotations

import dataclasses

import typer
from rich.table import Table

from ..channel import Channel
from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import get_app_context
from ..errors import ExitCode, TTError
from ..tools.registry import disk_footprint, short_version
from ..ui.format import fmt_bytes

self_app = typer.Typer(
    help="Manage the tt CLI itself: upgrade it, inspect and remove its managed tools, telemetry.",
    no_args_is_help=True,
)


@self_app.command("tools")
@handle_tt_errors
def tools_status(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Show managed tools: golden pin, installed version, resolution source."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    registry = appctx.registry
    rows = registry.status()

    def render(data: dict) -> Table:
        table = Table(title=f"Managed tools ({data['manifest_origin']})")
        for column in ("tool", "kind", "golden", "installed", "source", "path"):
            table.add_column(column)
        for row in data["tools"]:
            table.add_row(
                row["name"],
                row["kind"],
                row["golden_version"],
                row["installed_version"] or "—",
                row["source"],
                row["path"] or "—",
            )
        return table

    appctx.output.emit(
        {
            "manifest_origin": registry.manifest.origin,
            "tools": [dataclasses.asdict(r) for r in rows],
        },
        renderer=render,
    )


@self_app.command("remove-tool")
@handle_tt_errors
def remove_tool(
    ctx: typer.Context,
    name: str = typer.Argument(
        ..., help="The tool as `tt self tools` names it, e.g. tt-robotics."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Say what would be removed and how much space it frees."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Remove a tool tt installed, and the uv cache it came from, to free its disk space.

    tt installs it again when a command needs it: `tt robotics` for tt-robotics,
    `tt update` for the rest. A tool that is running is left in place."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    registry = appctx.registry
    spec = registry.spec(name)  # an unknown name is a CONFIG error naming `tt self tools`
    if spec.kind != "uv-tool":
        raise TTError(
            f"tt removes only the tools it installs with uv; {name} is a {spec.kind} tool.",
            exit_code=ExitCode.UNSUPPORTED,
            reason="tool.remove_unsupported_kind",
        )
    installed = registry.state.get(name)
    venv = registry.uv_tool_venv(name)
    cache = registry.paths.tool_uv_cache(name)
    if venv is None and installed is not None and not dry_run:
        registry.state.forget(name)  # a record whose files are already gone
    # The venv and the uv cache tt installed it from (its files are hardlinks into
    # it); without a venv, a cache an install that did not finish left behind.
    trees = [path for path in (venv, cache) if path is not None and path.is_dir()]
    if not trees:
        appctx.output.emit(
            {"tool": name, "installed": False, "removed": False, "dry_run": dry_run,
             "freed_bytes": 0, "kept_bytes": 0},
            renderer=lambda d: f"tt has not installed {name} here; nothing to remove.",
        )
        return
    registry.refuse_in_use(name)
    freed, kept = disk_footprint(trees)
    if not dry_run:
        registry.remove(name)

    version = short_version(installed.version) if venv is not None else ""

    def render(_data: dict) -> str:
        freeing = f"freeing {fmt_bytes(freed)}"
        if venv is None:
            verb = "would remove" if dry_run else "removed"
            text = (
                f"tt has not installed {name} here; {verb} the uv cache an unfinished "
                f"install left ({cache}), {freeing}."
            )
        elif dry_run:
            text = f"Would remove {name} {version} ({venv}), {freeing}."
        else:
            text = (
                f"Removed {name} {version}, {freeing}. "
                "tt installs it again when a command needs it."
            )
        if kept:
            # A tool an older tt installed from uv's own cache, which tt does not touch.
            text += (
                f"\nAnother {fmt_bytes(kept)} {'would stay' if dry_run else 'stays'} on disk: "
                "uv's own cache holds the same files, and tt leaves that cache alone "
                "(`uv cache clean` empties it)."
            )
        return text

    appctx.output.emit(
        {
            "tool": name,
            "installed": venv is not None,
            "version": installed.version if venv is not None else None,
            "path": str(venv) if venv is not None else None,
            "cache": str(cache) if cache in trees else None,
            "removed": not dry_run,
            "dry_run": dry_run,
            "freed_bytes": freed,
            "kept_bytes": kept,
        },
        renderer=render,
    )


@self_app.command("telemetry-id")
@handle_tt_errors
def telemetry_id(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Print this install's anonymous telemetry id.

    A random UUID generated on first use, never derived from hardware or accounts. It is
    the `distinct_id` on every event this install sends; delete `telemetry.toml` in the
    data directory to rotate it.
    """
    from ..telemetry.state import TelemetryState

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    appctx.output.emit(
        {"distinct_id": TelemetryState(appctx.paths).instance_id()},
        renderer=lambda data: data["distinct_id"],
    )


# Deliberately NOT wrapped in @handle_tt_errors. The decorator records a usage event and
# calls session.flush() on the way out, so a decorated drainer would spool an event for
# every upload and could hand off to another drainer — a feedback loop. This command is
# the one leaf in the CLI that must stay invisible to telemetry.
@self_app.command("send-telemetry")
def send_telemetry(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Upload spooled usage events, then exit. Normally launched detached by `tt` itself.

    Run it by hand to force delivery (or to see why delivery is failing) — the same
    process a command would have spawned, with its result printed instead of discarded.
    """
    from ..telemetry.drain import drain

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, verbose=verbose, no_color=no_color)
    result = drain(appctx.paths, appctx.config)
    appctx.output.emit(
        {"status": result.status, "events": result.events, "detail": result.detail},
        renderer=lambda data: (
            f"telemetry: {data['status']}"
            + (f" ({data['events']} event(s))" if data["events"] else "")
            + (f" — {data['detail']}" if data["detail"] else "")
        ),
    )
    # Always exit 0: a failed upload is not a CLI failure (the batch stays spooled and
    # the next drain retries it), and the status above already says what happened.


# Not wrapped in @handle_tt_errors, like send-telemetry: recording an app's event must
# not also record a tt_command event for the call that carried it.
@self_app.command("record-event", hidden=True)
def record_event(
    ctx: typer.Context,
    app_name: str = typer.Argument(..., metavar="APP", help="Application slug, e.g. studio."),
    event: str = typer.Argument(..., help="Event slug; sent as <APP>_<EVENT>."),
    app_version: str = typer.Option(None, "--app-version", help="The application's version."),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Record one usage event for an application built on tt (see telemetry/app_events.py).

    Properties are a JSON object on stdin (optional). Consent, kill switches and the
    property rules are tt's; the result says whether it was recorded and what was dropped.
    """
    import json as _json
    import sys

    from ..telemetry.app_events import record_app_event

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    raw = "" if sys.stdin is None or sys.stdin.isatty() else sys.stdin.read()
    try:
        properties = _json.loads(raw) if raw.strip() else {}
    except ValueError:
        raise typer.BadParameter("stdin must be a JSON object of properties") from None
    try:
        result = record_app_event(appctx.paths, appctx.config, app=app_name, event=event,
                                  properties=properties, app_version=app_version)
    except TTError as err:
        appctx.output.emit({"error": err.to_dict()}, renderer=lambda d: f"error: {err.what}")
        raise typer.Exit(int(err.exit_code)) from None
    appctx.output.emit(
        {"recorded": result.recorded, "status": result.status, "dropped": list(result.dropped)},
        renderer=lambda d: f"telemetry: {d['status']}" + (f" (dropped {', '.join(d['dropped'])})" if d["dropped"] else ""),
    )


@self_app.command("update")
@handle_tt_errors
def self_update(
    ctx: typer.Context,
    check: bool = typer.Option(
        False, "--check", help="Only report whether a newer tt exists; change nothing."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Upgrade without asking (required when not on a TTY)."
    ),
    channel: Channel | None = typer.Option(
        None,
        "--channel",
        case_sensitive=False,
        help="Switch to this release channel and install its newest release; it is saved in config.",
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Upgrade tt itself to the newest release on its channel. Works where tt owns its
    environment (a `uv tool` or pipx install, or a venv with nothing else in it); in a
    shared venv it prints the exact command instead, so you can review what else would
    change."""
    from ..selfupdate.update import run_self_update

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    result = run_self_update(appctx, check_only=check, yes=yes, channel=channel)

    def render(data: dict) -> str:
        from ..selfupdate.check import is_newer

        status = data["status"]
        switched = f" Now on the {data['channel']} channel." if data.get("channel_changed") else ""
        if status == "up-to-date":
            where = "" if data["channel"] == Channel.STABLE.value else " on the beta channel"
            return f"tt {data['current']} is the newest release{where}.{switched}"
        if status == "available":
            if not is_newer(data["latest"], data["current"]):
                return (
                    f"Switching to the {data['channel']} channel installs tt {data['latest']} "
                    f"(you have {data['current']}). To switch: {data['hint']}"
                )
            return (
                f"tt {data['latest']} is available (you have {data['current']}). "
                f"To upgrade: {data['hint']}"
            )
        if status == "declined":
            return "Left as is."
        if status == "switched":
            return f"tt switched to the {data['channel']} channel: {data['from']} → {data['to']}."
        return f"tt upgraded: {data['from']} → {data['to']}.{switched}"

    appctx.output.emit(result, renderer=render)


# Deliberately NOT wrapped in @handle_tt_errors, for the same reason as send-telemetry:
# it runs detached in the background, so an event for it would count a check as usage,
# and the decorator's own after-command hook could spawn another check.
@self_app.command("check-update")
def check_update(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Refresh the cached "newest tt release" lookup and print it. Normally launched
    detached by `tt` itself once a day; run it by hand to see what the check found."""
    from .. import features
    from ..channel import current_channel
    from ..selfupdate.check import run_check

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, verbose=verbose, no_color=no_color)
    # skip_if_busy: several commands finishing during one slow lookup may each have
    # spawned a check; the flock lets exactly one of them do the work.
    result = run_check(appctx.paths, channel=current_channel(appctx.config), skip_if_busy=True)
    if not result.busy and features.enabled("update-nudge"):
        # Beta channel: the same check also fetches the newest tested set and records
        # whether anything is behind, which is what the after-command nudge reads.
        from ..selfupdate import status

        problem = status.refresh(appctx, offline=appctx.offline)
        if problem:
            appctx.output.debug(f"update check: tested set not refreshed: {problem}")
    appctx.output.emit(
        {
            "current": result.current,
            "latest": result.latest,
            "newer": result.newer,
            "source": result.source,
            "channel": result.channel.value,
            "error": result.error,
            "busy": result.busy,
        },
        renderer=lambda data: (
            "update check: another check is already running"
            if data["busy"]
            else f"update check: latest {data['latest'] or 'unknown'} (running {data['current']})"
            + (f" — {data['error']}" if data["error"] else "")
        ),
    )
