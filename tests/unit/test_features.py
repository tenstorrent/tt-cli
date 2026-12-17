# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Feature flags: mounting by channel, and the invariants every registry entry must hold."""

from __future__ import annotations

import importlib
import os
import subprocess
import sys

import pytest
import typer
from typer.testing import CliRunner

from tenstorrent import features as F
from tenstorrent.channel import Channel

LOADER = f"{__name__}:sample_command"
MISSING = "tenstorrent_missing_module:command"


def sample_command() -> None:
    typer.echo("sample ran")


def _feature(state: F.FlagState, *, command: str = "sample", loader: str = LOADER) -> F.Feature:
    return F.Feature(
        name="sample", command=command, loader=loader, owner="tt-cli", state=state, target="99.0.0"
    )


def _app(feature: F.Feature, channel: Channel) -> typer.Typer:
    root = typer.Typer()

    @root.callback()
    def callback() -> None:
        pass

    group = typer.Typer()
    root.add_typer(group, name="group")
    F.mount({"": root, "group": group}, channel, [feature])
    return root


@pytest.mark.parametrize(
    ("state", "channel", "visible"),
    [
        (F.FlagState.STABLE, Channel.STABLE, True),
        (F.FlagState.STABLE, Channel.BETA, True),
        (F.FlagState.BETA, Channel.BETA, True),
        (F.FlagState.BETA, Channel.STABLE, False),
        (F.FlagState.OFF, Channel.BETA, False),
        (F.FlagState.OFF, Channel.STABLE, False),
    ],
)
def test_visibility_by_state_and_channel(state, channel, visible):
    root = _app(_feature(state), channel)
    result = CliRunner().invoke(root, ["sample"])
    assert ("sample ran" in result.output) is visible
    assert result.exit_code == (0 if visible else 2)
    assert ("sample" in CliRunner().invoke(root, ["--help"]).output) is visible


@pytest.mark.parametrize("state", [F.FlagState.OFF, F.FlagState.BETA])
def test_hidden_features_are_never_imported(state):
    _app(_feature(state, loader=MISSING), Channel.STABLE)
    assert "tenstorrent_missing_module" not in sys.modules


def test_mounts_under_a_group():
    root = _app(_feature(F.FlagState.STABLE, command="group sample"), Channel.STABLE)
    assert "sample ran" in CliRunner().invoke(root, ["group", "sample"]).output


# -- registry invariants: these run against the real FEATURES ----------------------
def test_registry_entries_are_unique():
    names = [feature.name for feature in F.FEATURES]
    commands = [feature.command for feature in F.FEATURES]
    assert len(names) == len(set(names))
    assert len(commands) == len(set(commands))


def test_registry_loaders_resolve():
    import tenstorrent.cli  # noqa: F401 - a command module imports the root app, so the app goes first

    for feature in F.FEATURES:
        module, _, attribute = feature.loader.partition(":")
        assert hasattr(importlib.import_module(module), attribute), feature.name


def test_stable_startup_neither_lists_nor_imports_unreleased_features():
    """Fresh processes, so the app is mounted from the isolated (stable) config."""
    unreleased = [feature for feature in F.FEATURES if feature.state is not F.FlagState.STABLE]
    if not unreleased:
        return
    env = {**os.environ, "COLUMNS": "200"}
    modules = subprocess.run(
        [sys.executable, "-c", "import sys, tenstorrent.cli; print(*sys.modules)"],
        capture_output=True, text=True, check=True, env=env,
    ).stdout.split()
    help_text = subprocess.run(
        [sys.executable, "-m", "tenstorrent", "--help"],
        capture_output=True, text=True, check=True, env=env,
    ).stdout
    for feature in unreleased:
        assert feature.loader.partition(":")[0] not in modules, feature.name
        if not feature.parent:
            assert f" {feature.leaf} " not in help_text, feature.name
