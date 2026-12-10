# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt secrets` — API keys and service credentials, kept in OpenBao that tt runs.

The command layer over `tenstorrent.secrets`. Two rules shape it:

- A secret *value* never travels through argv (it would land in shell history and
  `ps`): `put` reads it from stdin or a hidden prompt, and `get` prints it only when
  asked to with --reveal.
- Nothing here is recorded by telemetry beyond the command path and which flags were
  set: no `secrets` entry exists in telemetry/attributes.py's value allowlist, so a
  key name, prefix or identity name never leaves the machine.
"""

from __future__ import annotations

import getpass
import sys
from typing import Annotated, Optional

import typer
from rich.table import Table
from rich.text import Text

from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import AppContext, get_app_context
from ..errors import ExitCode, TTError
from ..secrets import DEFAULT_ALIAS, DEFAULT_PERIOD, SecretsManager, SecretsStatus

secrets_app = typer.Typer(
    # Not "[experimental]": the help renderer reads square brackets as markup
    # and drops them.
    help="Experimental: secrets (API keys, service tokens) kept in OpenBao, which tt "
    "runs and unseals. The command and library may change.",
    no_args_is_help=True,
)
identity_app = typer.Typer(
    help="Tokens for services, each limited to its own path prefixes.",
    no_args_is_help=True,
)
secrets_app.add_typer(identity_app, name="identity")

KeyArg = Annotated[
    str,
    typer.Argument(
        help="Secret path inside the store, e.g. tt-studio/plugins/com.example/api_key.",
        show_default=False,
    ),
]


def _setup(ctx: typer.Context, json_mode: bool, quiet: bool, verbose: bool,
           no_color: bool) -> tuple[AppContext, SecretsManager]:
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    return appctx, SecretsManager.from_context(appctx)


def _status_payload(status: SecretsStatus) -> dict:
    return {
        "backend": status.backend,
        "address": status.address,
        "image": status.image,
        "version": status.version,
        "container": status.container,
        "runtime": status.runtime,
        "installed": status.installed,
        "running": status.running,
        "reachable": status.reachable,
        "initialized": status.initialized,
        "sealed": status.sealed,
        "ready": status.ready,
        "networks": list(status.networks),
        "data_dir": str(status.data_dir),
        "has_keys": status.has_keys,
    }


def _yes_no(value: object) -> str:
    if value is None:
        return "unknown"
    return "yes" if value else "no"


def _status_table(payload: dict) -> Table:
    state = "ready" if payload["ready"] else "not ready"
    table = Table(title=f"Secrets ({payload['backend']}): {state}", show_header=False)
    table.add_column("field", style="muted")
    table.add_column("value", overflow="fold")
    rows = [
        ("Address", payload["address"]),
        ("Version", payload["version"] or "—"),
        ("Image", payload["image"]),
        ("Container", f"{payload['container']} "
                      f"({'running' if payload['running'] else 'present, stopped' if payload['installed'] else 'not created'})"),
        ("Initialised", _yes_no(payload["initialized"])),
        ("Sealed", _yes_no(payload["sealed"])),
        ("Networks", ", ".join(payload["networks"]) or "—"),
        ("Data", payload["data_dir"]),
    ]
    for name, value in rows:
        table.add_row(name, Text(str(value)))
    return table


@secrets_app.command("status")
@handle_tt_errors
def status(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Show whether OpenBao is installed, running, initialised and unsealed."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    current = manager.status()
    appctx.output.emit(_status_payload(current), renderer=_status_table)
    if not current.ready and not appctx.output.json_mode:
        hint = (
            "Not set up yet: `tt secrets init` starts it."
            if not current.installed
            else "`tt secrets init` starts and unseals it."
        )
        appctx.output.ui.note(hint)


@secrets_app.command("init")
@handle_tt_errors
def init(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
    network: Annotated[
        Optional[str],
        typer.Option("--network", help="Also attach OpenBao to this Docker network "
                     "(default: the secrets.network setting)."),
    ] = None,
    alias: Annotated[
        str,
        typer.Option("--alias", help="Name OpenBao answers to on that network."),
    ] = DEFAULT_ALIAS,
) -> None:
    """Install, start, initialise and unseal OpenBao. Safe to re-run."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    ui = appctx.output.ui
    with ui.step("Starting OpenBao") as step:
        result = manager.ensure_running(network=network, alias=alias)
        if not result.actions:
            step.skip("already running")
        elif result.status.version:
            step.detail(result.status.version)
    if ui.show_detail():
        for action in result.actions:
            ui.milestone(action)
    payload = {"actions": list(result.actions), "status": _status_payload(result.status)}

    def render(data: dict) -> Text:
        st = data["status"]
        name = f"OpenBao {st['version']}" if st["version"] else "OpenBao"
        return Text(f"{name} is ready at {st['address']}")

    appctx.output.emit(payload, renderer=render, soft_wrap=True)


def _stdin_isatty() -> bool:
    """Test seam: CliRunner swaps sys.stdin, so tests patch this, not isatty."""
    try:
        return sys.stdin.isatty()
    except (AttributeError, ValueError):
        return False


def _read_value(appctx: AppContext, key: str) -> str:
    """The value from stdin when piped, else from a hidden prompt. Never from argv."""
    if not _stdin_isatty():
        value = sys.stdin.read()
        # One trailing newline is how `echo` and editors end a file; it is not data.
        if value.endswith("\r\n"):
            value = value[:-2]
        elif value.endswith("\n"):
            value = value[:-1]
    else:
        with appctx.output.ui.prompting():
            value = getpass.getpass(f"Value for {key} (input hidden): ", stream=sys.stderr)
    if value == "":
        raise TTError(
            "No value was given.",
            why="tt read an empty value from stdin or the prompt.",
            next_step=f"Pipe it in: `printf %s \"$VALUE\" | tt secrets put {key}`, or run "
            "it at a terminal to be prompted.",
            exit_code=ExitCode.USAGE,
            reason="secrets.value.empty",
        )
    return value


@secrets_app.command("put")
@handle_tt_errors
def put(
    ctx: typer.Context,
    key: KeyArg,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Store a secret. The value comes from stdin or a hidden prompt, never argv."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    from ..secrets import validate_path

    validate_path(key)  # before prompting for a value that would then be refused
    with manager.client() as client:
        client.put(key, _read_value(appctx, key))
    appctx.output.emit({"key": key, "stored": True}, renderer=lambda d: Text(f"Stored {d['key']}"))


@secrets_app.command("get")
@handle_tt_errors
def get(
    ctx: typer.Context,
    key: KeyArg,
    reveal: Annotated[
        bool,
        typer.Option("--reveal", help="Print the value itself (on stdout, or as `value` in --json)."),
    ] = False,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Check a secret exists; print its value only with --reveal."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    with manager.client() as client:
        value = client.get(key) if reveal else None
        found = value is not None if reveal else client.exists(key)
    if not found:
        raise TTError(
            f"No secret at {key!r}.",
            next_step="`tt secrets ls` lists what is stored.",
            exit_code=ExitCode.ERROR,
            reason="secrets.not_found",
        )
    payload: dict = {"key": key, "exists": True}
    if reveal:
        payload["value"] = value
        appctx.output.emit(payload, renderer=lambda d: Text(d["value"]), soft_wrap=True)
        return
    appctx.output.emit(payload, renderer=lambda d: Text(f"{d['key']} is set"))
    if not appctx.output.json_mode:
        appctx.output.ui.note("Its value stays hidden; pass --reveal to print it.")


@secrets_app.command("rm")
@handle_tt_errors
def rm(
    ctx: typer.Context,
    key: KeyArg,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Delete a secret and all of its versions."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    with manager.client() as client:
        existed = client.exists(key)
        if existed:
            client.delete(key)
    appctx.output.emit(
        {"key": key, "deleted": existed},
        renderer=lambda d: Text(f"Deleted {d['key']}" if d["deleted"] else f"{d['key']} was not set"),
    )


@secrets_app.command("ls")
@handle_tt_errors
def ls(
    ctx: typer.Context,
    prefix: Annotated[str, typer.Argument(help="Folder to list (default: the top).")] = "",
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """List secret names under PREFIX; a trailing / marks a folder."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    prefix = prefix.strip("/")
    with manager.client() as client:
        keys = client.list(prefix)
    if not keys and not appctx.output.json_mode:
        appctx.output.ui.note(f"Nothing stored under {prefix or 'the top level'}.")
    appctx.output.emit(
        {"prefix": prefix, "keys": keys},
        renderer=lambda d: Text("\n".join(d["keys"])) if d["keys"] else None,
        page=True,
    )


@identity_app.command("create")
@handle_tt_errors
def identity_create(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Identity name, e.g. tt-studio-core.", show_default=False)],
    prefix: Annotated[
        list[str],
        typer.Option("--prefix", "-p", help="Path prefix this identity may use (repeatable).",
                     show_default=False),
    ],
    period: Annotated[
        str,
        typer.Option("--period", help="Token period: unused for this long, the token expires."),
    ] = DEFAULT_PERIOD,
    replace: Annotated[
        bool,
        typer.Option("--replace", help="Re-issue for an existing identity; its old tokens are revoked."),
    ] = False,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Issue a token limited to PREFIX. It is printed once; store it now."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    identity = manager.create_identity(name, prefix, period=period, replace=replace)
    payload = {
        "name": identity.name,
        "policy": identity.policy,
        "prefixes": list(identity.prefixes),
        "period": identity.period,
        "accessor": identity.accessor,
        "token": identity.token,
    }
    # The token alone on stdout, so `TOKEN=$(tt secrets identity create …)` works; the
    # explanation goes to stderr.
    appctx.output.emit(payload, renderer=lambda d: Text(d["token"]), soft_wrap=True)
    ui = appctx.output.ui
    ui.note(f"Identity {identity.name} may use: {', '.join(identity.prefixes)}")
    ui.alert("This token is shown once. Store it now, e.g. in a 0600 file.")


@identity_app.command("revoke")
@handle_tt_errors
def identity_revoke(
    ctx: typer.Context,
    name: Annotated[str, typer.Argument(help="Identity name.", show_default=False)],
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Revoke an identity's tokens and delete its policy."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    revoked = manager.revoke_identity(name)
    appctx.output.emit(
        {"name": name, "revoked_tokens": revoked},
        renderer=lambda d: Text(f"Revoked {d['name']} ({d['revoked_tokens']} token(s))"),
    )


@identity_app.command("ls")
@handle_tt_errors
def identity_ls(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """List identities and the prefixes each may use."""
    appctx, manager = _setup(ctx, json_mode, quiet, verbose, no_color)
    identities = manager.list_identities()
    payload = [{"name": i.name, "policy": i.policy, "prefixes": list(i.prefixes)} for i in identities]

    def render(rows: list) -> Table | None:
        if not rows:
            return None
        table = Table()
        table.add_column("Identity")
        table.add_column("Prefixes")
        for row in rows:
            table.add_row(Text(row["name"]), Text(", ".join(row["prefixes"])))
        return table

    if not payload and not appctx.output.json_mode:
        appctx.output.ui.note("No identities yet: `tt secrets identity create NAME --prefix P`.")
    appctx.output.emit(payload, renderer=render)
