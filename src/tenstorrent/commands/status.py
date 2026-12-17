# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt status`: what on this system is behind the newest tested set."""

from __future__ import annotations

import typer

from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import get_app_context
from ..selfupdate import status as software


@handle_tt_errors
def status(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Show what is behind the newest tested versions: tt, firmware, driver and tools.

    Reads what the last update check found; it does not go online. `tt update --check`
    looks now, and `tt update` installs."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    appctx.output.emit(software.payload(appctx), renderer=software.render)
