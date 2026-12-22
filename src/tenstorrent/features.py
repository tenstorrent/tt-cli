# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Feature flags: the one registry of experimental features and the rule for mounting them.

* `off`: hidden on every channel.
* `beta`: visible on the beta channel only.
* `stable`: visible everywhere. A convenience for running a feature from a checkout
  while developing it, or for graduating it in a release with a one-line change. A
  graduated feature then moves in with its peers (`cli._register_commands()`, or
  the registry it belongs to) and its entry here is deleted.

The team changes a state through a PR to `main`. A hidden feature's module is never
imported.

A feature is either a command `mount()` adds (give `loader`), or an entry in another
registry, such as a `tt launch` client, that the registry includes only when
`enabled(name)` (no `loader`). `command` is where it shows up under `tt` either way.
"""

from __future__ import annotations

import functools
import importlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import typer

from .channel import Channel


class FlagState(str, Enum):
    OFF = "off"
    BETA = "beta"
    STABLE = "stable"


@dataclass(frozen=True)
class Feature:
    name: str
    command: str  # path under `tt`, e.g. "research" or "model research"
    owner: str
    state: FlagState
    target: str  # release the feature is meant to graduate in
    loader: str | None = None  # "module:attribute" for the command function or Typer app
    panel: str | None = None
    # "module:attribute" for the click command class a command function needs, such as
    # a pass-through that parses nothing itself. Imported only when the feature mounts.
    command_class: str | None = None

    @property
    def parent(self) -> str:
        return self.command.rpartition(" ")[0]

    @property
    def leaf(self) -> str:
        return self.command.rpartition(" ")[2]


FEATURES: tuple[Feature, ...] = (
    Feature(
        name="deep-research",
        command="deep-research",
        owner="rnabeelTT",
        state=FlagState.BETA,
        target="1.4.0",
        loader="tenstorrent.commands.deep_research:deep_research_app",
        panel="Workloads",
    ),
    Feature(
        name="bio",
        command="bio",
        owner="ndalyTT",
        state=FlagState.BETA,
        target="1.4.0",
        loader="tenstorrent.commands.bio:bio_app",
        # cli.PANEL_WORKLOADS, spelled out: importing cli from here would be a cycle.
        panel="Workloads",
        # Its models are also rows of `tt model list`, which `tt serve` and the other
        # `tt model` commands take by name: modelhub/toolmodels.py checks enabled().
    ),
    Feature(
        name="robotics",
        command="robotics",
        owner="jashansinghTT",
        state=FlagState.BETA,
        target="1.4.0",
        loader="tenstorrent.commands.robotics:robotics",
        panel="Workloads",
        # Everything after `robotics`, --help included, is TT-Robotics' own: Verbatim
        # hands every token to it unparsed.
        command_class="tenstorrent.commands.robotics:Verbatim",
    ),
    # `tt status`, plus what enabled("update-nudge") gates: the newest golden set in
    # `tt update` (and its --check), and the "Update now?" nudge after a command.
    Feature(
        name="update-nudge",
        command="status",
        loader="tenstorrent.commands.status:status",
        owner="anirudTT",
        state=FlagState.BETA,
        target="1.4.0",
        panel="Software",
    ),
)


def is_visible(feature: Feature, channel: Channel) -> bool:
    if feature.state is FlagState.STABLE:
        return True
    return feature.state is FlagState.BETA and channel is Channel.BETA


@functools.cache
def startup_channel() -> Channel:
    """This process's channel, read once from config; stable if config can't be read."""
    from .channel import current_channel

    try:
        from .config.paths import get_paths
        from .config.store import ConfigStore

        return current_channel(ConfigStore(get_paths()))
    except Exception:
        return Channel.STABLE


def enabled(name: str) -> bool:
    """Whether the feature `name` is on for this process. Raises KeyError for a name
    not in FEATURES, so a typo fails loudly instead of hiding the feature."""
    feature = next((f for f in FEATURES if f.name == name), None)
    if feature is None:
        raise KeyError(name)
    return is_visible(feature, startup_channel())


def mount(
    groups: Mapping[str, typer.Typer],
    channel: Channel,
    features: Sequence[Feature] | None = None,
) -> None:
    """Register each visible feature on its parent group (keyed by command path, ""
    for the root)."""
    for feature in FEATURES if features is None else features:
        if feature.loader is None or not is_visible(feature, channel):
            continue
        parent = groups[feature.parent]
        target = _load(feature.loader)
        if isinstance(target, typer.Typer):
            parent.add_typer(target, name=feature.leaf, rich_help_panel=feature.panel)
        else:
            cls = _load(feature.command_class) if feature.command_class else None
            parent.command(feature.leaf, cls=cls, rich_help_panel=feature.panel)(target)


def _load(spec: str):
    module, _, attribute = spec.partition(":")
    return getattr(importlib.import_module(module), attribute)
