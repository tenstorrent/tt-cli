# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.
"""Usage events from applications built on tt (TT Studio, its plugins).

An application with its own usage events must not ship its own analytics stack, and
must not write tt's spool directly: the drain sends only events that carry tt's
install id, a uuid and a capture time, and silently drops anything else. This module is
the supported way in. It applies tt's consent and kill switches, builds the event the
way tt builds its own, and spools it for the same uploader.

    from tenstorrent.telemetry.app_events import record_app_event
    result = record_app_event(paths, config, app="studio", event="plugin_bound",
                              properties={"plugin": "com.tenstorrent.chat"})

The same anonymization policy as attributes.py applies, enforced here rather than
trusted to the caller:

- `app` and `event` are slugs; the PostHog event name is `<app>_<event>`.
- Property names are snake_case slugs and cannot collide with what tt stamps itself
  (`APP_EVENT_BASE_PROPERTIES`), nor start with `$`.
- Values are booleans, finite numbers, or short single-token strings. A string that
  could be a path, an address, a URL or free text (whitespace, `:`, `@`, `\\`, or a
  leading `/`, `~` or `.`) is **dropped entirely**, never truncated or hashed. Dropped
  names are reported back so the caller can see what didn't make it.
- Every event carries `$geoip_disable`, tt's version and coarse host facts, the app's
  name and version, and the install's random `distinct_id`. Nothing else.

The application is responsible for the *meaning* of what it sends (a closed set of
event names and values it owns); this module guarantees the *shape* can't leak.

`tt self record-event` exposes the same function to callers that can't import tt.
"""

from __future__ import annotations

import math
import os
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

from ..config.paths import Paths
from ..config.store import ConfigStore
from ..errors import ExitCode, TTError
from . import session as session_module
from .attributes import LIB_NAME, install_properties
from .spool import Spool
from .state import TelemetryState

_APP_RE = re.compile(r"^[a-z][a-z0-9-]{1,31}$")
_EVENT_RE = re.compile(r"^[a-z][a-z0-9_]{1,47}$")
_PROP_RE = re.compile(r"^[a-z][a-z0-9_]{0,39}$")
_VERSION_RE = re.compile(r"^[0-9][0-9A-Za-z.+-]{0,31}$")
# One token: starts with a letter or digit, then letters, digits and . _ / + -.
# No whitespace, `:`, `@` or `\`, so no path with a scheme, URL, email or prose fits.
_VALUE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/+-]{0,127}$")
MAX_PROPERTIES = 16

# What tt itself stamps on an app event. Closed, like EVENT_PROPERTY_NAMES.
APP_EVENT_BASE_PROPERTIES: frozenset[str] = frozenset(
    {"app", "app_version", "tt_version", "os_type", "os_arch", "python_version", "ci",
     "$lib", "$lib_version", "$geoip_disable"}
)


@dataclass(frozen=True)
class AppEventResult:
    recorded: bool
    # recorded | opted_out | disabled | no_destination | spool_full
    status: str
    dropped: tuple[str, ...] = field(default_factory=tuple)


def _invalid(what: str, why: str) -> TTError:
    return TTError(f"{what} is not valid.", why=why, exit_code=ExitCode.USAGE,
                   reason="telemetry.app_event.invalid")


def _clean_value(value: Any) -> Any:
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, str) and _VALUE_RE.match(value) and "//" not in value:
        return value
    return None


def build_app_event(
    *,
    app: str,
    event: str,
    properties: dict[str, Any] | None,
    instance_id: str,
    app_version: str | None = None,
) -> tuple[dict[str, Any], tuple[str, ...]]:
    """(event, dropped property names). Pure apart from the uuid and the clock.

    Raises TTError (USAGE) for a bad app, event name or version: those are programming
    errors in the caller, not data to drop quietly.
    """
    if not isinstance(app, str) or not _APP_RE.match(app):
        raise _invalid("App name", "Use 2-32 lowercase letters, digits or '-', starting with a letter.")
    if not isinstance(event, str) or not _EVENT_RE.match(event):
        raise _invalid("Event name", "Use 2-48 lowercase letters, digits or '_', starting with a letter.")
    if app_version is not None and (not isinstance(app_version, str) or not _VERSION_RE.match(app_version)):
        raise _invalid("App version", "Use a version like 2.0.0 or 2.0.0-alpha.1.")
    if properties is not None and not isinstance(properties, dict):
        raise _invalid("Properties", "Pass an object of name -> value.")

    kept: dict[str, Any] = {}
    dropped: list[str] = []
    for name, value in (properties or {}).items():
        shown = str(name)[:40]
        if (not isinstance(name, str) or not _PROP_RE.match(name) or name in APP_EVENT_BASE_PROPERTIES
                or len(kept) >= MAX_PROPERTIES):
            dropped.append(shown)
            continue
        clean = _clean_value(value)
        if clean is None:
            dropped.append(shown)
            continue
        kept[name] = clean

    props: dict[str, Any] = dict(kept)
    props.update(install_properties())
    props["app"] = app
    if app_version:
        props["app_version"] = app_version
    props["$lib"] = LIB_NAME
    props["$lib_version"] = props["tt_version"]
    # No location, not even country, exactly as for tt's own events.
    props["$geoip_disable"] = True
    return (
        {
            "event": f"{app}_{event}",
            "uuid": str(uuid.uuid4()),
            "distinct_id": instance_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "properties": props,
        },
        tuple(dropped),
    )


def record_app_event(
    paths: Paths,
    config: ConfigStore,
    *,
    app: str,
    event: str,
    properties: dict[str, Any] | None = None,
    app_version: str | None = None,
    hand_off: bool = True,
) -> AppEventResult:
    """Record one application event under tt's consent, if consent is in force.

    Gates, in tt's own order (session.TelemetrySession.create):
    - no durable opt-in (`telemetry.enabled` false, or DO_NOT_TRACK): nothing is
      recorded, and anything already spooled is discarded, as tt does on opt-out;
    - TT_TELEMETRY_DISABLED: nothing is recorded this time;
    - no endpoint + key and no TT_TELEMETRY_LOG_FILE: nowhere for it to go, so nothing
      accumulates on disk.

    With `hand_off`, a spool that has crossed tt's upload threshold is handed to a
    detached uploader, as a tt command would; the app need not run tt for its events to
    leave. Validation errors raise TTError; delivery problems never do.
    """
    # Validate before any gate, so a caller's bug shows up whatever the consent state.
    built, dropped = build_app_event(app=app, event=event, properties=properties,
                                     instance_id="", app_version=app_version)
    if session_module.opted_out(config):
        try:
            Spool(paths).discard()
        except Exception:
            pass
        return AppEventResult(False, "opted_out", dropped)
    if os.environ.get(session_module._DISABLE_ENV):
        return AppEventResult(False, "disabled", dropped)

    endpoint, token = session_module.resolve_endpoint(config)
    log_path = os.environ.get(session_module._LOG_FILE_ENV)
    if not (endpoint and token) and not log_path:
        return AppEventResult(False, "no_destination", dropped)
    # Only now, with consent and a destination, is the install id read (or created).
    built["distinct_id"] = TelemetryState(paths).instance_id()
    recorded = False
    spool: Spool | None = None
    if endpoint and token:
        spool = Spool(paths)
        recorded = bool(spool.append(built))
    if log_path:
        try:
            session_module._log_file_sink(log_path)(built)
            recorded = True
        except Exception:
            pass
    if hand_off and spool is not None:
        try:
            if spool.stats().ready_to_drain and not spool.drain_in_progress():
                session_module.spawn_drainer(spool)
        except Exception:
            pass
    # Not recorded here means the spool refused it (its size caps; see Spool.append).
    return AppEventResult(recorded, "recorded" if recorded else "spool_full", dropped)
