# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Typed configuration defaults and the commented first-run template.

DEFAULTS is the single source of truth for keys and fallback values; the template
mirrors it with human-facing comments (comments survive edits thanks to tomlkit).
"""

from __future__ import annotations

from typing import Any

DEFAULTS: dict[str, Any] = {
    "telemetry": {
        # Opt-in: nothing is collected or sent until the user says yes — via the
        # first-run prompt or `tt config set telemetry.enabled true`.
        "enabled": False,
        # PostHog batch capture endpoint (full URL). EU projects swap the host for
        # eu.i.posthog.com; a self-hosted PostHog uses its own host.
        "endpoint": "https://us.i.posthog.com/batch/",
        # PostHog write-only project key. Empty = telemetry stays inert (nothing sent).
        "posthog_project_key": "phc_kyqdAU5XuGgkcFtoLjj78rNXNnwoQ9KWj47eBs6TADRr",
        # "async" spools events to disk and uploads them from a detached process, so no
        # command ever waits on the network. "sync" posts in-process (slower, but an
        # event shows up in PostHog immediately) — for development.
        "flush_mode": "async",
    },
    "paths": {
        # Empty string = defer to the HuggingFace defaults / env vars.
        "hf_model_cache_directory": "",
        # Empty string = <cache_dir>/models (XDG cache).
        "tt_model_cache_directory": "",
        # Empty string = ~/data/tt-cache, the conventional location.
        "preloaded_volume_directory": "",
    },
    "tools": {
        "sudo_command": "sudo",
        "override": {},
    },
    "device": {
        "backend": "smi",
    },
    "update": {
        # Once a day, in a detached background process, look up the newest tt release
        # and mention it on the next interactive run. Off: never look.
        "check": True,
        "channel": "stable",
        # How often tt looks, and how often it reminds: "daily" or "weekly".
        "interval": "daily",
    },
    "output": {
        # Page listings taller than the terminal through less. Off: print them
        # straight out, like --no-pager / TT_NO_PAGER=1 on every run.
        "pager": True,
    },
    "agent": {
        # Where `tt agent` registers the Claude Code plugin marketplace from: a GitHub
        # `owner/repo`, a git URL, or a local checkout path (for plugin development).
        "marketplace_source": "tenstorrent/skills",
    },
    "secrets": {
        # The secrets store `tt secrets` manages. Only "openbao" exists today.
        "backend": "openbao",
        # Where OpenBao answers. The host port is published on this address only, so
        # the loopback default keeps it off the network.
        "address": "http://127.0.0.1:8200",
        # Empty string = the image pinned in tools/supplement.toml ([images.openbao]).
        "image": "",
        # Name of the container tt runs OpenBao in.
        "container": "tt-openbao",
        # Optional Docker network to also attach the container to, so other
        # containers (TT Studio) reach it by name. Empty = loopback port only.
        "network": "",
    },
}

TEMPLATE = """\
# Tenstorrent CLI configuration.
# Edit freely - comments are preserved. `tt config list` shows effective values and
# where each came from; `tt config set <dotted.key> <value>` edits a single key.
#
# Only the keys you want to override need to be here: anything missing (including
# settings added by a newer tt) falls back to its built-in default, and `tt config list`
# lists them all. When adding a key by hand, put it inside the right [table] - TOML
# assigns a key appended to the end of the file to the LAST table, not the one you meant.
# `tt config set` gets this right for you, and tt warns about keys it doesn't recognize.

[telemetry]
# Anonymous usage data helps us improve the developer experience. OPT-IN: nothing is
# collected or sent unless you enable it (tt asks once on first interactive use).
# What is collected: command names, exit codes, coarse OS info, and argument values
# only when they match a known list (e.g. catalog model names) - never free-form
# values, paths, or anything identifying.
# Details: https://github.com/tenstorrent/tt-cli/blob/main/TELEMETRY.md
# Opt in / out any time: tt config set telemetry.enabled true|false
enabled = false
# PostHog batch capture endpoint (full URL; EU projects use eu.i.posthog.com).
# Override per-run with TT_TELEMETRY_ENDPOINT; TT_TELEMETRY_DISABLED=1 turns it all off.
endpoint = "https://us.i.posthog.com/batch/"
# PostHog write-only project key. Empty = nothing is sent. Override with
# TT_TELEMETRY_POSTHOG_KEY.
posthog_project_key = "phc_kyqdAU5XuGgkcFtoLjj78rNXNnwoQ9KWj47eBs6TADRr"
# How events are delivered. "async" (default) appends each event to a local spool and
# uploads batches from a detached process, so no command waits on the network.
# "sync" posts in-process: slower per command, but events reach PostHog immediately,
# which is what you want when developing against scripts/posthog_sink.py.
# Override per-run with TT_TELEMETRY_FLUSH_MODE=sync. Set TT_TELEMETRY_LOG_FILE=<path>
# to also write every event to a file as JSON lines and see exactly what is sent.
flush_mode = "async"

[paths]
# HuggingFace cache root (HF_HOME semantics; weights land in <dir>/hub).
# Empty = HF_HOME env or ~/.cache/huggingface. `tt serve` mounts this same
# cache into the inference server, so pulled models are never re-downloaded.
hf_model_cache_directory = ""
# Directory for TT-compiled model artifacts. Empty = XDG cache dir.
tt_model_cache_directory = ""
# Root holding pre-seeded tt-inference-server volumes (weights + tt_metal_cache),
# laid out as <root>/volume_id_<impl>-<model>-v<version>. A volume is used only
# when the directory for that exact model, impl and version is present; otherwise
# the server falls back to its own docker volume as usual.
# Empty = ~/data/tt-cache, the conventional location.
preloaded_volume_directory = ""

[tools]
# Command used to elevate privileges (device reset, driver install).
# Set to "" to never use sudo.
sudo_command = "sudo"

# Per-tool binary overrides, e.g.:  tt-smi = "/usr/local/bin/tt-smi"
[tools.override]

[device]
# Device backend: "smi" delegates to tt-smi. A native backend will land later.
backend = "smi"

[update]
# Once a day tt looks up the newest release (a single request to PyPI, in a detached
# background process, carrying nothing but tt's version) and mentions it on your
# next interactive run. `tt self update` applies it where tt owns its environment.
# false = never look. Per-run: TT_NO_UPDATE_CHECK=1; --offline also skips it.
# On the beta channel the same check also fetches the newest tested versions of the
# firmware, driver and tools from GitHub, and tt offers to update when one is behind.
check = true
# Release channel: "stable", or "beta" for pre-releases and features still in beta.
# Switch with `tt self update --channel beta|stable`, which also installs the
# matching release.
channel = "stable"
# How often tt looks for updates and reminds you about them: "daily" or "weekly".
interval = "daily"

[output]
# Listings taller than the terminal (e.g. `tt model list`) open in less; press q to
# quit (Ctrl+C works too). false = always print straight out. Per-run: --no-pager or
# TT_NO_PAGER=1. Pick another pager with TT_PAGER or PAGER.
pager = true

[agent]
# Where `tt agent` gets the Tenstorrent Claude Code plugins from: a GitHub owner/repo,
# a git URL, or a local checkout path while developing plugins. The marketplace is
# registered with Claude Code under the name the repo declares (tenstorrent-skills).
# Per-run override: TT_AGENT_MARKETPLACE=<source>.
marketplace_source = "tenstorrent/skills"

[secrets]
# `tt secrets` keeps API keys and service credentials in OpenBao, which tt runs in a
# container and unseals itself. Details and threat model: docs/secrets.md.
# Backend: "openbao" is the only one today.
backend = "openbao"
# Where OpenBao answers (http only). tt publishes the container's port on exactly this
# host and port, so the loopback default is unreachable from other machines. Change
# the port if 8200 is taken: tt secrets init refuses to start on a busy port.
address = "http://127.0.0.1:8200"
# OpenBao image. Empty = the version pinned with this tt (tools/supplement.toml);
# set a full reference (e.g. "openbao/openbao:2.1.0") only to override that pin.
image = ""
# Container name. `tt secrets init` creates it with --restart unless-stopped and
# re-creates it when the image, address or data directory changes.
container = "tt-openbao"
# Docker network to also attach the container to (created if missing), with the
# alias "openbao", so containers on it reach http://openbao:8200. Empty = none.
network = ""
"""


# Keys that only accept a fixed set of values.
CHOICES: dict[str, tuple[str, ...]] = {
    "update.channel": ("stable", "beta"),
    "update.interval": ("daily", "weekly"),
}


def flatten(tree: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested mapping into dotted keys. Leaves empty tables out."""
    flat: dict[str, Any] = {}
    for key, value in tree.items():
        dotted = f"{prefix}{key}"
        if isinstance(value, dict):
            flat.update(flatten(value, f"{dotted}."))
        else:
            flat[dotted] = value
    return flat


def known_keys() -> list[str]:
    """Every documented dotted key, sorted. Excludes the dynamic tools.override.*
    namespace, which has no fixed key set (see is_known_key)."""
    return sorted(flatten(DEFAULTS))


def default_for(dotted_key: str) -> Any:
    """Return the default value for a dotted key. KeyError if unknown or a table."""
    node: Any = DEFAULTS
    for part in dotted_key.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted_key)
        node = node[part]
    if isinstance(node, dict):
        raise KeyError(dotted_key)
    return node


def is_known_key(dotted_key: str) -> bool:
    """A key is known if it has a static default, or lives under the dynamic
    tools.override table (per-tool binary paths have no fixed key set)."""
    parts = dotted_key.split(".")
    if parts[:2] == ["tools", "override"] and len(parts) == 3 and parts[2]:
        return True
    try:
        default_for(dotted_key)
        return True
    except KeyError:
        return False
