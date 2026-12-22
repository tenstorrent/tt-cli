# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The tt-bio models in tt's catalogue, and the commands handed to tt-bio-adapter.

tt lists them (from the adapter when it is installed, from a checked-in copy when
it is not) and hands `tt model <verb>` and `tt serve` for one of them over. What
those commands then do is tested in tt-bio-adapter.
"""

import json
import os
import subprocess
import sys

import pytest

from tenstorrent.cli import app
from tenstorrent.modelhub import toolmodels

pytestmark = pytest.mark.fakes_only

TEN = [
    "boltz2", "boltzgen", "esmc-300m", "esmc-600m", "esmc-6b", "esmfold2-fast",
    "nesso1", "saprot-1.3b", "saprot-35m", "saprot-650m",
]  # fmt: skip


def started(log) -> list[list[str]]:
    if not log.exists():
        return []
    return [json.loads(line)["argv"] for line in log.read_text().splitlines()]


def handed(log) -> tuple[str, str, dict]:
    """The one `host model <verb> <name> --options <json>` the adapter was given."""
    (argv,) = [argv for argv in started(log) if "model" in argv[:4] and "models" not in argv]
    at = argv.index("model")
    assert argv[at - 1] == "host" and argv[at + 3] == "--options"
    return argv[at + 1], argv[at + 2], json.loads(argv[at + 4])


# -- listing --------------------------------------------------------------------------
def test_a_machine_that_has_never_run_tt_bio_still_lists_the_models(runner, uv_bin):
    result = runner.invoke(app, ["model", "list", "--bio", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)["models"]
    assert sorted(row["name"] for row in rows) == TEN
    assert {row["source"] for row in rows} == {"tt-bio"}
    assert not uv_bin.exists(), "listing models installed the adapter"


def test_without_the_adapter_the_list_says_its_weights_column_is_incomplete(runner, uv_bin):
    """The scan of the Hugging Face cache misses weights kept elsewhere (boltz2's)
    and counts one repo of several (nesso1's). Until the adapter can be asked, say so."""
    result = runner.invoke(app, ["model", "list", "--bio"])
    assert result.exit_code == 0, result.output
    assert "weights column is incomplete" in " ".join(result.output.split())

    result = runner.invoke(app, ["model", "list", "--bio", "--json"])
    json.loads(result.stdout)  # still one document on stdout


def test_with_the_adapter_the_list_has_nothing_to_add(runner, bio_adapter, tmp_path, monkeypatch):
    doc = json.loads(toolmodels.SNAPSHOT.read_text())
    doc["models"] = [dict(doc["models"][0], cached=True, cache_size_bytes=5_800_000_000)]
    listing = tmp_path / "models.json"
    listing.write_text(json.dumps(doc))
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_MODELS", str(listing))
    result = runner.invoke(app, ["model", "list", "--bio"])
    assert result.exit_code == 0, result.output
    assert "weights column is incomplete" not in " ".join(result.output.split())


def test_the_checked_in_copy_says_nothing_about_the_disk():
    """It was written on another machine. `cached` unknown lets the scan stand."""
    for model in json.loads(toolmodels.SNAPSHOT.read_text())["models"]:
        assert model.get("cached") is None, model["name"]


def test_with_the_adapter_the_rows_are_the_adapters(runner, bio_adapter, tmp_path, monkeypatch):
    doc = json.loads(toolmodels.SNAPSHOT.read_text())
    doc["models"] = [dict(doc["models"][0], name="a-new-model")]
    listing = tmp_path / "models.json"
    listing.write_text(json.dumps(doc))
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_MODELS", str(listing))
    result = runner.invoke(app, ["model", "list", "--bio", "--json"])
    assert [row["name"] for row in json.loads(result.stdout)["models"]] == ["a-new-model"]


def test_an_adapter_that_answers_with_something_else_falls_back(bio_adapter, tmp_path, monkeypatch):
    garbage = tmp_path / "models.json"
    garbage.write_text("Traceback (most recent call last):")
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_MODELS", str(garbage))
    assert sorted(m["name"] for m in toolmodels.listing()["models"]) == TEN


def test_the_adapter_decides_whether_its_weights_are_all_here():
    source = toolmodels.ToolModelsSource()
    source._doc = {
        "models": [
            {"name": "whole", "hf_repo": "org/whole", "cached": True, "cache_size_bytes": 7},
            {"name": "partial", "hf_repo": "org/partial", "cached": False},
            {"name": "unasked", "hf_repo": "org/unasked", "cached": None},
        ]
    }
    scan = {"org/partial": 1, "org/unasked": 2, "other/model": 3}
    assert source.on_disk(scan) == {"org/whole": 7, "org/unasked": 2, "other/model": 3}
    assert scan == {"org/partial": 1, "org/unasked": 2, "other/model": 3}


def test_owns_reads_the_serving_paths_not_the_name():
    import dataclasses

    entries = {entry.name: entry for entry in toolmodels.ToolModelsSource().entries()}
    assert toolmodels.owns(entries["boltz2"])
    also = dataclasses.replace(entries["boltz2"], backends=["inference-server", "tt-bio"])
    assert not toolmodels.owns(also)


def test_info_is_answered_without_the_adapter(runner, uv_bin):
    result = runner.invoke(app, ["model", "info", "boltz2"])
    assert result.exit_code == 0, result.output
    assert "tt bio predict <input.yaml> --model boltz2" in result.output
    assert not uv_bin.exists()


# -- what is running ------------------------------------------------------------------
def test_ps_shows_what_the_adapter_is_serving(runner, bio_adapter, tmp_path, monkeypatch):
    rows = tmp_path / "served.json"
    rows.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "name": "boltz2",
                        "backend": "tt-bio",
                        "container": None,
                        "container_id": None,
                        "image": None,
                        "port": 8765,
                        "base_url": "http://127.0.0.1:8765",
                        "status": "running",
                        "health": "healthy",
                        "started_at": None,
                        "uptime_s": 12,
                        "profile": None,
                        "served_id": None,
                        "devices": [0],
                        "pid": 4242,
                        "a_field_a_newer_adapter_added": 1,
                    }
                ]
            }
        )
    )
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_SERVED", str(rows))
    (row,) = toolmodels.served_rows()
    assert (row.backend, row.name, row.port, row.pid) == ("tt-bio", "boltz2", 8765, 4242)
    result = runner.invoke(app, ["model", "ps", "--json"])
    assert result.exit_code == 0, result.output
    assert "boltz2" in result.stdout


def test_ps_without_the_adapter_has_no_such_rows_and_installs_nothing(runner, uv_bin, fake_docker):
    assert toolmodels.served_rows() == []
    assert runner.invoke(app, ["model", "ps"]).exit_code == 0
    assert not uv_bin.exists()


# -- handing a command over -----------------------------------------------------------
def test_serve_hands_the_model_and_what_was_asked_to_the_adapter(runner, bio_adapter):
    result = runner.invoke(
        app, ["serve", "boltz2", "--device", "p300x2", "--port", "9001", "--dry-run", "--", "--x"]
    )
    assert result.exit_code == 0, result.output
    verb, name, options = handed(bio_adapter)
    assert (verb, name) == ("serve", "boltz2")
    assert options["device"] == "p300x2" and options["device_chips"] == 4
    assert options["port"] == 9001
    assert options["dry_run"] is True
    assert options["extra_args"] == ["--x"]


@pytest.mark.parametrize(
    "argv, verb",
    [
        (["model", "pull", "boltz2"], "pull"),
        (["model", "stop", "boltz2"], "stop"),
        (["model", "logs", "boltz2", "--tail", "5"], "logs"),
        (["model", "rm", "boltz2", "--yes"], "rm"),
        (["model", "profiles", "boltz2"], "bundle-only"),
    ],
)
def test_each_model_verb_for_a_tt_bio_model_is_the_adapters(runner, bio_adapter, argv, verb):
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    assert handed(bio_adapter)[:2] == (verb, "boltz2")


def test_the_adapters_refusal_is_the_commands_exit_status(runner, bio_adapter, monkeypatch):
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", "2")
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_REASON", "bio.model.bundle_only")
    assert runner.invoke(app, ["model", "profiles", "boltz2"]).exit_code == 2


def test_a_failure_with_no_reason_is_not_drawn_by_tt_either(runner, bio_adapter, monkeypatch):
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", "5")
    result = runner.invoke(app, ["model", "stop", "boltz2"])
    assert result.exit_code == 5
    assert "error" not in result.output


@pytest.mark.parametrize("reason", [None, "bio.serve.not_running"])
def test_stopping_several_goes_on_past_one_the_adapter_could_not_stop(
    runner, bio_adapter, monkeypatch, reason
):
    """Each name is tried, the adapter's own words are the only account of each
    failure (no empty error box from tt), and the summary names what is left."""
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", "5")
    if reason:
        monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_REASON", reason)
    result = runner.invoke(app, ["model", "stop", "boltz2", "nesso1", "--profile", "x"])
    stops = [argv for argv in started(bio_adapter) if argv[:3] == ["host", "model", "stop"]]
    assert [argv[3] for argv in stops] == ["boltz2", "nesso1"]
    assert result.exit_code == 5
    assert result.output.count("error [") == 1
    assert "Could not stop boltz2, nesso1." in result.output


@pytest.mark.parametrize("status", [130, 143])
def test_stopping_several_ends_where_the_adapter_was_interrupted(
    runner, bio_adapter, monkeypatch, status
):
    monkeypatch.setenv("FAKE_TT_BIO_ADAPTER_EXIT", str(status))
    result = runner.invoke(app, ["model", "stop", "boltz2", "nesso1"])
    stops = [argv for argv in started(bio_adapter) if argv[:3] == ["host", "model", "stop"]]
    assert [argv[3] for argv in stops] == ["boltz2"]
    assert result.exit_code == status


def test_a_model_that_is_not_tt_bios_never_reaches_the_adapter(
    runner, bio_adapter, curated_catalog
):
    runner.invoke(app, ["model", "info", "no-such-model-anywhere"])
    assert [argv for argv in started(bio_adapter) if argv[:2] == ["host", "model"]] == []


# -- a beta feature -------------------------------------------------------------------
# The suite runs on the beta channel (conftest.py), so everything above is the beta
# channel. These start a new process each, for a tt that read its channel from config.
def _fresh_tt(tmp_path, channel: str, *args: str) -> subprocess.CompletedProcess:
    config = tmp_path / f"config-{channel}"
    config.mkdir(exist_ok=True)
    (config / "config.toml").write_text(f'[update]\nchannel = "{channel}"\n')
    env = {**os.environ, "TT_CONFIG_DIR": str(config), "COLUMNS": "200", "TT_NO_UPDATE_CHECK": "1"}
    return subprocess.run(
        [sys.executable, "-m", "tenstorrent", *args], capture_output=True, text=True, env=env
    )


@pytest.mark.parametrize(("channel", "on"), [("beta", True), ("stable", False)])
def test_the_models_are_listed_only_on_the_beta_channel(tmp_path, channel, on):
    listed = _fresh_tt(tmp_path, channel, "model", "list", "--catalog", "--all", "--json")
    assert listed.returncode == 0, listed.stderr
    names = {model["name"] for model in json.loads(listed.stdout)["models"]}
    assert (set(TEN) <= names) is on
    assert names.isdisjoint(TEN) is not on


def test_bio_only_on_the_stable_channel_says_where_tt_bio_is(tmp_path):
    refused = _fresh_tt(tmp_path, "stable", "model", "list", "--bio")
    assert refused.returncode == 2
    assert "beta feature" in refused.stderr
    assert "tt self update --channel beta" in refused.stderr


def test_a_tt_bio_model_is_unknown_on_the_stable_channel(tmp_path):
    for argv in (["serve", "boltz2"], ["model", "info", "boltz2"], ["model", "pull", "boltz2"]):
        refused = _fresh_tt(tmp_path, "stable", *argv)
        assert refused.returncode == 2, argv
        assert "Unknown model" in refused.stderr, argv
        # ... and, as `--bio` does, says where it is rather than "browse the list".
        assert "beta feature" in refused.stderr, argv
        assert "tt self update --channel beta" in refused.stderr, argv
        assert "tt model list" not in refused.stderr, argv


def test_a_typo_on_the_stable_channel_is_still_a_typo(tmp_path):
    refused = _fresh_tt(tmp_path, "stable", "model", "info", "boltz3")
    assert refused.returncode == 2
    assert "beta" not in refused.stderr
    assert "tt model list" in refused.stderr


@pytest.mark.parametrize(
    "argv",
    [["--help"], ["model", "list", "--help"], ["model", "info", "--help"],
     ["model", "pull", "--help"], ["serve", "--help"], ["launch", "jupyter", "--help"]],
)  # fmt: skip
def test_stable_help_does_not_describe_tt_bio(tmp_path, argv):
    stable = _fresh_tt(tmp_path, "stable", *argv)
    assert stable.returncode == 0, stable.stderr
    assert "bio" not in stable.stdout.lower()
    beta = _fresh_tt(tmp_path, "beta", *argv)
    assert "tt bio" in beta.stdout or " bio " in beta.stdout
