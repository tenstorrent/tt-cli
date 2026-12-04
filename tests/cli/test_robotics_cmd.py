# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt robotics list`: filters on the robotics pipeline tag, shares the model-list backend."""

import json

import pytest

from tenstorrent.cli import app
from tenstorrent.modelhub.bundles import BundleInfo, _pipeline_tag


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")


@pytest.fixture(autouse=True)
def empty_hf_cache(monkeypatch):
    monkeypatch.setattr("tenstorrent.modelhub.catalog.scan_hf_cache", lambda: {})


GR00T = BundleInfo(
    name="nvidia-community/gr00t-n1.7-3b",
    kind="thin",
    engine="vllm",
    hardware=["p150", "p300"],
    verified=True,
    pipeline_tag="robotics",
)
XVLA = BundleInfo(
    name="someone/x-vla-0.9b",
    hardware=["p150"],
    verified=False,
    pipeline_tag="robotics",
)
LLM = BundleInfo(
    name="someone/chatty-8b",
    hardware=["p150"],
    verified=False,
    pipeline_tag="text-generation",
)
UNTAGGED = BundleInfo(name="someone/mystery", hardware=["p150"], verified=True)


@pytest.fixture(autouse=True)
def hub(monkeypatch):
    """Offline Hub: the verified listing has GR00T, an LLM and an untagged bundle;
    the unverified listing has X-VLA."""
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.search_community", lambda **kw: [GR00T, LLM, UNTAGGED]
    )
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_unverified", lambda **kw: [XVLA])
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_verified_copies", lambda **kw: [])


def _names(doc):
    return [m["name"] for m in doc["models"]]


def test_robotics_group_help_lists_the_planned_commands(runner):
    result = runner.invoke(app, ["robotics", "--help"])
    assert result.exit_code == 0
    for word in ("list", "serve", "spec", "check", "bench", "status", "stop", "logs", "demo"):
        assert word in result.output


def test_robotics_is_listed_in_the_root_help(runner):
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    assert "robotics" in result.output


def test_list_shows_only_robotics_models_verified_or_not(runner):
    result = runner.invoke(app, ["robotics", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output
    doc = json.loads(result.output)
    assert _names(doc) == ["nvidia-community/gr00t-n1.7-3b", "someone/x-vla-0.9b"]
    by_name = {m["name"]: m for m in doc["models"]}
    assert by_name["nvidia-community/gr00t-n1.7-3b"]["verified"] is True
    assert by_name["someone/x-vla-0.9b"]["verified"] is False
    assert all(m["pipeline_tag"] == "robotics" for m in doc["models"])


def test_table_marks_verified_and_unverified_differently(runner):
    result = runner.invoke(app, ["robotics", "list", "--all"])
    assert result.exit_code == 0
    lines = result.output.splitlines()
    gr00t = next(line for line in lines if "gr00t" in line)
    xvla = next(line for line in lines if "x-vla" in line)
    assert "✓" in gr00t and "✓" not in xvla
    assert "chatty" not in result.output and "mystery" not in result.output


def test_same_data_as_model_list_for_the_same_model(runner):
    robotics = json.loads(runner.invoke(app, ["robotics", "list", "--all", "--json"]).output)
    general = json.loads(
        runner.invoke(
            app, ["model", "list", "--all", "--community", "--include-unverified", "--json"]
        ).output
    )
    general_rows = {m["name"]: m for m in general["models"]}
    assert robotics["models"]
    for row in robotics["models"]:
        assert row == general_rows[row["name"]]


def test_empty_result_still_renders(runner, monkeypatch):
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", lambda **kw: [LLM])
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_unverified", lambda **kw: [])
    result = runner.invoke(app, ["robotics", "list", "--all"])
    assert result.exit_code == 0
    assert "No robotics models found" in result.output


@pytest.mark.parametrize(
    "raw, expected",
    [("robotics", "robotics"), (" Robotics ", "robotics"), ("", None), (None, None), (7, None)],
)
def test_pipeline_tag_is_normalised(raw, expected):
    assert _pipeline_tag(raw) == expected
