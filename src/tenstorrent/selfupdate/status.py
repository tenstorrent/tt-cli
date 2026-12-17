# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""What is behind: tt, the firmware, the kernel driver and the tools tt installed, each
against the newest tested ("golden") set tt knows. Local reads only: what the last
update check recorded, sysfs, and tt's own install records. No subprocess, no network.

Part of the "update-nudge" beta feature: import it behind features.enabled().
"""

from __future__ import annotations

import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rich.console import Group
from rich.table import Table
from rich.text import Text

from .. import __version__
from ..channel import current_channel
from .check import INTERVAL_KEY, UpdateState, check_enabled, is_newer
from .layout import detect_layout

# Where the driver publishes its version and each chip's firmware. Tests point it at
# a made-up tree.
SYSFS_ENV = "TT_SYSFS_ROOT"
_GIT_SHA = re.compile(r"[0-9a-f]{40}")
_TIME_FORMAT = "%Y-%m-%dT%H:%M:%SZ"


def _sysfs(*parts: str) -> Path:
    return Path(os.environ.get(SYSFS_ENV) or "/sys").joinpath(*parts)


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip() or None
    except OSError:
        return None


def _row(component: str, installed: str | None, available: str | None, behind: bool) -> dict:
    return {
        "component": component,
        "installed": installed,
        "available": available or None,
        "behind": bool(behind),
    }


def _firmware_row(target: str | None) -> dict | None:
    """The oldest firmware on any chip, against the tested one. None without chips."""
    from ..commands.update import FirmwareSemVer, is_any_fw_semver_higher

    chips = sorted(
        version
        for version in (
            FirmwareSemVer.parse(_read(path))
            for path in _sysfs("class", "tenstorrent").glob("*/tt_fw_bundle_ver")
        )
        if version is not None
    )
    if not chips:
        return None
    oldest = chips[0]
    shown = f"{oldest.major}.{oldest.minor}.{oldest.patch}" + (f".{oldest.build}" if oldest.build else "")
    return _row("firmware", shown, target, is_any_fw_semver_higher(FirmwareSemVer.parse(target), chips))


def components(appctx: Any, plan: Any = None) -> list[dict]:
    """One row per thing `tt update` can move, with `installed`, `available` and
    `behind`. Unknown on either side is never behind, and a tool tt has not installed
    has no row, so a new machine is not nagged about what nobody asked for."""
    manifest = appctx.registry.manifest
    rows: list[dict] = []
    # tt has a row only where `tt self update` is the way to upgrade it: not in a
    # dev checkout, and not where a system package manager owns it.
    if detect_layout().notice_applies:
        state = UpdateState(appctx.paths)
        channel = current_channel(appctx.config)
        rows.append(
            _row(
                "tt",
                __version__,
                state.cached_latest(__version__, channel=channel),
                bool(state.pending(__version__, channel=channel)),
            )
        )
    firmware = _firmware_row(manifest.firmware)
    if firmware:
        rows.append(firmware)
    kmd = _read(_sysfs("module", "tenstorrent", "version"))
    if kmd:
        rows.append(_row("kmd", kmd, manifest.system.get("kmd"), is_newer(manifest.system.get("kmd"), kmd)))
    if plan is None:
        from ..backends.installer import InstallerBackend

        plan = InstallerBackend(appctx.registry, appctx.runner, appctx.paths, appctx.output).plan()
    for item in plan.items:
        if item.action in ("upgrade", "up-to-date"):
            rows.append(_row(item.name, item.current, item.target, item.action == "upgrade" and bool(item.target)))
    return rows


def refresh(appctx: Any, *, offline: bool = False) -> str | None:
    """Fetch the newest tested set if tt may, then record whether anything is behind
    for the after-command nudge. Returns why the set was not fetched, else None."""
    from ..backends.installer import InstallerBackend

    backend = InstallerBackend(appctx.registry, appctx.runner, appctx.paths, appctx.output)
    problem = backend.latest_blocked(offline=offline)
    if problem is None:
        try:
            backend.refresh_latest()
        except Exception as exc:
            problem = f"{type(exc).__name__}: {exc}"
    UpdateState(appctx.paths).update(behind=any(row["behind"] for row in components(appctx)))
    return problem


def payload(appctx: Any) -> dict:
    """The `tt status --json` document."""
    rows = components(appctx)
    checked = UpdateState(appctx.paths).load().get("checked_at")
    return {
        "behind": any(row["behind"] for row in rows),
        "tested_set": appctx.registry.manifest.golden_loaded_tag,
        "checked_at": (
            datetime.fromtimestamp(checked, timezone.utc).strftime(_TIME_FORMAT)
            if isinstance(checked, (int, float))
            else None
        ),
        "reminders": str(appctx.config.get(INTERVAL_KEY)) if check_enabled(appctx.config) else "off",
        "components": rows,
    }


def _short(version: str | None) -> str:
    """A version for a table cell: a git commit is cut to seven characters."""
    if not version:
        return "—"
    return version[:7] if _GIT_SHA.fullmatch(version) else version


def _ago(checked_at: str | None) -> str:
    if not checked_at:
        return "not checked yet"
    then = datetime.strptime(checked_at, _TIME_FORMAT).replace(tzinfo=timezone.utc)
    seconds = time.time() - then.timestamp()
    for size, unit in ((86400, "day"), (3600, "hour"), (60, "minute")):
        if seconds >= size:
            count = int(seconds // size)
            return f"checked {count} {unit}{'' if count == 1 else 's'} ago"
    return "checked just now"


def nudge_text(behind: list[dict]) -> str:
    """The one line printed after a command: the first three things that are behind."""
    shown = [f"{row['component']} {_short(row['installed'])} → {_short(row['available'])}" for row in behind[:3]]
    more = f", +{len(behind) - 3} more" if len(behind) > 3 else ""
    return "Update available: " + ", ".join(shown) + more


def render(data: dict) -> Group:
    table = Table(title="Software status")
    for column in ("component", "installed", "available", "status"):
        table.add_column(column)
    for row in data["components"]:
        if row["behind"]:
            state = "[warning]behind[/warning]"
        else:
            state = "[muted]up to date[/muted]" if row["available"] else "[muted]unknown[/muted]"
        table.add_row(row["component"], _short(row["installed"]), _short(row["available"]), state)
    tested = f"Tested set {data['tested_set']}" if data["tested_set"] else "Tested set unknown"
    footer = f"{tested} · {_ago(data['checked_at'])} · reminders {data['reminders']}"
    count = sum(row["behind"] for row in data["components"])
    if count:
        verdict = f"{count} component{' is' if count == 1 else 's are'} behind. Run `tt update` to install."
    elif data["checked_at"]:
        verdict = "Everything is up to date."
    else:
        verdict = "tt has not looked for updates yet. Run `tt update --check` to look now."
    return Group(table, Text(footer, style="dim"), Text(verdict))
