# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt robotics`: one place for robot policies and their supporting models.

A robotics developer should not have to hunt through the flags of the general
commands. This group is its own experience, and it shares the `tt model list`
backend so the two commands can never disagree about the same bundle.
"""

from __future__ import annotations

import typer
from rich.table import Table

from ..cli import (
    JsonFlag,
    NoColorFlag,
    QuietFlag,
    VerboseFlag,
    handle_tt_errors,
)
from ..context import get_app_context
from .model import (
    _add_columns,
    _cached_cell,
    _community_rows,
    _detect_device,
    _hardware_cell,
    _validate_hardware,
)

# The Hub pipeline_tag that marks a bundle as a robot policy.
ROBOTICS_TAG = "robotics"

robotics_app = typer.Typer(
    help=(
        "Robot policies and the models that run beside them. "
        "In the order a developer uses them: `list` (available now) to see what "
        "runs on this machine; then `serve`, `spec`, `check` and `bench` to run "
        "and measure one policy; `status`, `stop` and `logs` to manage what is "
        "running; and `demo` to start the Tacit reference stack. "
        "Only `list` is available today."
    ),
    no_args_is_help=True,
)

_CAPTION = (
    "A ✓ in the verified column means Tenstorrent has verified the bundle; "
    "— means it is a community bundle that has not been verified."
)


def _robotics_table(payload: dict, *, hardware: str | None, detected: bool) -> Table:
    title = "Robotics models"
    if hardware:
        title += f" for {hardware}"
        if detected:
            title += " (detected — `tt robotics list --all` for every device)"
    table = Table(title=title, caption=_CAPTION, caption_justify="left")
    _add_columns(table, ("name", "hardware", "weights", "verified"))
    if not payload["models"]:
        table.caption = "No robotics models found for this machine. Try --all."
    for row in payload["models"]:
        table.add_row(
            row["name"],
            _hardware_cell(row, hardware),
            _cached_cell(row),
            "✓" if row["verified"] else "—",
        )
    return table


@robotics_app.command("list")
@handle_tt_errors
def list_robotics(
    ctx: typer.Context,
    cached: bool = typer.Option(False, "--cached", help="Only models present on disk."),
    all_devices: bool = typer.Option(
        False, "--all", help="Every robotics model on every device, not just this machine's."
    ),
    hardware: str = typer.Option(
        None,
        "--hw",
        help="Filter to a device config (e.g. p300x2); skips auto-detection.",
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """List the robot policies that run on this machine.

    Same listing as `tt model list`, narrowed to bundles the Hub tags as
    `robotics`. Unverified community bundles are included and marked, since
    most robotics bundles are not yet verified. Serve one with `tt serve <name>`."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    detected = not hardware and not all_devices
    device = (
        _validate_hardware(hardware)
        if hardware
        else (None if all_devices else _detect_device(appctx))
    )
    rows = [
        r
        for r in _community_rows(appctx, cached=cached, hardware=device, include_unverified=True)
        if r.get("pipeline_tag") == ROBOTICS_TAG
    ]
    rows.sort(key=lambda r: (r["name"].lower(), r["source"]))
    appctx.output.emit(
        {"device": device, "scope": "community", "models": rows},
        renderer=lambda payload: _robotics_table(payload, hardware=device, detected=detected),
        page=True,
    )
