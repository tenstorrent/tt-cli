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


class PassThrough(typer.core.TyperCommand):
    """A command class that hands every token to the command unparsed."""

    def parse_args(self, ctx, args):
        ctx.args = list(args)
        return []


def passthrough_command(ctx: typer.Context) -> None:
    typer.echo("got " + " ".join(ctx.args))


def test_a_feature_mounts_with_its_command_class():
    feature = F.Feature(
        name="sample", command="sample", owner="tt-cli", state=F.FlagState.STABLE, target="99.0.0",
        loader=f"{__name__}:passthrough_command", command_class=f"{__name__}:PassThrough",
    )
    result = CliRunner().invoke(_app(feature, Channel.STABLE), ["sample", "--help", "--", "x"])
    assert result.exit_code == 0
    assert "got --help -- x" in result.output


def test_a_hidden_features_command_class_is_never_imported():
    feature = F.Feature(
        name="sample", command="sample", owner="tt-cli", state=F.FlagState.BETA, target="99.0.0",
        loader=LOADER, command_class=MISSING,
    )
    _app(feature, Channel.STABLE)
    assert "tenstorrent_missing_module" not in sys.modules


def test_a_feature_without_a_loader_is_left_to_its_registry():
    root = _app(_feature(F.FlagState.STABLE, loader=None), Channel.STABLE)
    assert "sample" not in CliRunner().invoke(root, ["--help"]).output


@pytest.mark.parametrize(("channel", "on"), [(Channel.BETA, True), (Channel.STABLE, False)])
def test_enabled_follows_the_startup_channel(monkeypatch, channel, on):
    beta = _feature(F.FlagState.BETA)
    monkeypatch.setattr(F, "FEATURES", (beta,))
    monkeypatch.setattr(F, "startup_channel", lambda: channel)
    assert F.enabled("sample") is on


def test_enabled_rejects_an_unknown_name():
    with pytest.raises(KeyError):
        F.enabled("no-such-feature")


# -- registry invariants: these run against the real FEATURES ----------------------
def test_registry_entries_are_unique():
    names = [feature.name for feature in F.FEATURES]
    commands = [feature.command for feature in F.FEATURES]
    assert len(names) == len(set(names))
    assert len(commands) == len(set(commands))


def test_registry_loaders_resolve():
    import tenstorrent.cli  # noqa: F401 - a command module imports the root app, so the app goes first

    for feature in F.FEATURES:
        for spec in (feature.loader, feature.command_class):
            if spec is None:
                continue
            module, _, attribute = spec.partition(":")
            assert hasattr(importlib.import_module(module), attribute), feature.name


def _fresh_tt(*args: str, channel: Channel | None = None, tmp_path=None) -> str:
    """`tt --help` (or another command) in a new process, from the isolated config."""
    env = {**os.environ, "COLUMNS": "200"}
    if channel is not None:
        (tmp_path / "config.toml").write_text(f'[update]\nchannel = "{channel.value}"\n')
        env["TT_CONFIG_DIR"] = str(tmp_path)
    return subprocess.run(
        [sys.executable, "-m", "tenstorrent", *args],
        capture_output=True, text=True, check=True, env=env,
    ).stdout


def _listed(feature: F.Feature, help_text: str) -> bool:
    return any(line.split()[1:2] == [feature.leaf] for line in help_text.splitlines() if line.split())


def test_stable_startup_neither_lists_nor_imports_unreleased_features():
    """Fresh processes, so the app is mounted from the isolated (stable) config."""
    unreleased = [feature for feature in F.FEATURES if feature.state is not F.FlagState.STABLE]
    env = {**os.environ, "COLUMNS": "200"}
    modules = subprocess.run(
        [sys.executable, "-c", "import sys, tenstorrent.cli; print(*sys.modules)"],
        capture_output=True, text=True, check=True, env=env,
    ).stdout.split()
    for feature in unreleased:
        if feature.loader:
            assert feature.loader.partition(":")[0] not in modules, feature.name
        help_text = _fresh_tt(*feature.parent.split(), "--help")
        assert not _listed(feature, help_text), feature.name


def test_beta_startup_lists_beta_features(tmp_path):
    for feature in F.FEATURES:
        if feature.state is F.FlagState.BETA:
            help_text = _fresh_tt(*feature.parent.split(), "--help", channel=Channel.BETA, tmp_path=tmp_path)
            assert _listed(feature, help_text), feature.name
