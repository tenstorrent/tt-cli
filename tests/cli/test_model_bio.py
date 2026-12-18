# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The tt-bio models seen through `tt model` and `tt serve` (DEVSTACK-672).

`tt model list` is where somebody looks to find out what a box can run, and the
bio models were not in it. These tests are about what a person finds now, and
about the two places the answer could mislead: a weights column that says a
model is ready when its first run would still download, and a `tt serve` that
tries rather than saying where to go.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tenstorrent.backends.bio import catalogue as bio
from tenstorrent.cli import app
from tenstorrent.errors import ExitCode

SMALL_SUPPORT = Path(__file__).parent.parent / "fakes" / "data" / "model_support_small.json"
SMALL_STUDIO = Path(__file__).parent.parent / "fakes" / "data" / "studio_models_small.json"


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "160")


@pytest.fixture(autouse=True)
def small_served_catalog(monkeypatch, tmp_path):
    """The served side pinned to the 4-model fixture, and both weight caches
    pointed somewhere empty. The tt-bio entries are left alone: they are what
    these tests are about."""
    monkeypatch.setenv("TT_MODEL_SUPPORT_PATH", str(SMALL_SUPPORT))
    monkeypatch.setenv("TT_STUDIO_MODELS_PATH", str(SMALL_STUDIO))
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path / "no-boltz"))
    monkeypatch.setattr("tenstorrent.modelhub.catalog.scan_hf_cache", lambda: {})


def _names(result) -> list[str]:
    return [model["name"] for model in json.loads(result.output)["models"]]


def _row(result, name) -> dict:
    return next(m for m in json.loads(result.output)["models"] if m["name"] == name)


# -- being found ----------------------------------------------------------------------
def test_the_bio_models_are_in_the_catalogue(runner):
    """The complaint the ticket opens with: `tt model list` did not mention them,
    with or without --all, so a user never learned the box could fold a protein."""
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output
    listed = _names(result)
    for model in bio.MODELS:
        assert model.name in listed, model.name


def test_they_say_where_they_came_from(runner):
    """`source` is the column that tells a reader to reach for `tt bio` rather than
    `tt serve`; it must not read as tt-inference-server's."""
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert _row(result, "boltz2")["source"] == "tt-bio"
    assert _row(result, "boltz2")["backends"] == ["tt-bio"]


@pytest.mark.parametrize("device", bio.DEVICES)
def test_every_board_tt_can_detect_sees_them(runner, device):
    """`tt model list` filters the catalogue by exact device membership, so a box
    whose tag is missing from an entry shows no bio models at all -- and the boxes
    these run on are every Wormhole and Blackhole one tt knows."""
    result = runner.invoke(app, ["model", "list", "--hw", device, "--json"])
    assert result.exit_code == 0, result.output
    assert "boltz2" in _names(result)


def test_grayskull_does_not_see_them(runner):
    """tt-bio runs on Blackhole and Wormhole. An e150 listing that offered a fold
    would be an invitation to an error."""
    result = runner.invoke(app, ["model", "list", "--hw", "e150", "--json"])
    assert result.exit_code == 0, result.output
    assert "boltz2" not in _names(result)


def test_the_kinds_they_are_filed_under_are_filterable(runner):
    result = runner.invoke(
        app, ["model", "list", "--all", "--type", "protein-structure", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert set(_names(result)) == {"boltz2", "esmfold2-fast"}


def test_every_kind_names_its_field(runner):
    """`embedding`, `structure` and `design` mean something else, or nothing, to a
    reader who is here to serve a model. Each tt-bio kind says protein or binding."""
    assert {m.model_type for m in bio.MODELS} == {
        "protein-structure",
        "protein-design",
        "binding-affinity",
        "protein-embedding",
    }


def test_a_served_kind_does_not_return_them(runner):
    """`--type embedding` is how somebody finds a text-embedding model to serve.
    A protein language model in that answer is one `tt serve` would refuse."""
    result = runner.invoke(app, ["model", "list", "--all", "--type", "embedding", "--json"])
    assert result.exit_code == 0, result.output
    assert not set(_names(result)) & set(bio.BY_NAME)


@pytest.mark.parametrize("spelling", ["protein_embedding", "Protein-Embedding"])
def test_a_kind_matches_however_it_is_spelled(runner, spelling):
    result = runner.invoke(app, ["model", "list", "--all", "--type", spelling, "--json"])
    assert result.exit_code == 0, result.output
    assert "esmc-600m" in _names(result)


def test_bio_lists_them_and_nothing_else(runner, monkeypatch):
    def boom(**kw):  # pragma: no cover - the Hub must not be reached
        raise AssertionError("the Hub was queried under --bio")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", boom)
    result = runner.invoke(app, ["model", "list", "--all", "--bio", "--json"])
    assert result.exit_code == 0, result.output
    assert set(_names(result)) == set(bio.BY_NAME)
    assert json.loads(result.output)["scope"] == "bio"


def test_bio_narrows_with_the_other_filters(runner):
    result = runner.invoke(
        app, ["model", "list", "--all", "--bio", "--type", "protein-design", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert _names(result) == ["boltzgen"]


@pytest.mark.parametrize("other", ["--community", "--include-unverified"])
def test_bio_refuses_the_community_flags(runner, other):
    result = runner.invoke(app, ["model", "list", "--bio", other])
    assert result.exit_code == ExitCode.USAGE
    assert "--bio" in result.output and other in " ".join(result.output.split())


def test_the_table_says_nothing_special_about_them(runner):
    """One table for every model: tt-bio is named as a source beside the others,
    and the caption carries no sentence that is only about its rows."""
    result = runner.invoke(app, ["model", "list", "--all"])
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert "HuggingFace/local community vs. tt-bio. profiles:" in said
    assert "controller" not in said


# -- the weights column ---------------------------------------------------------------
def test_a_model_whose_weights_are_all_here_says_so(runner, monkeypatch, tmp_path):
    esmc = bio.BY_NAME["esmc-6b"]
    monkeypatch.setattr(
        "tenstorrent.modelhub.catalog.scan_hf_cache", lambda: {esmc.hf_repo: 25_000_000_000}
    )
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert _row(result, "esmc-6b")["cached"] is True


def test_a_model_missing_a_repo_it_depends_on_does_not(runner, monkeypatch):
    """ESMFold2-Fast's own repo is 0.70 GiB and is not enough to fold with: the
    chemical-component dictionary is in ESMFold2's. A ✓ here would promise a run
    that starts with a download."""
    fast = bio.BY_NAME["esmfold2-fast"]
    monkeypatch.setattr(
        "tenstorrent.modelhub.catalog.scan_hf_cache", lambda: {fast.hf_repo: 700_000_000}
    )
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert _row(result, "esmfold2-fast")["cached"] is False


# -- `tt model info` ------------------------------------------------------------------
def test_info_names_the_command_that_runs_it(runner):
    """The ticket asks that an entry lead to running the model without the reader
    having to know `tt bio` exists."""
    result = runner.invoke(app, ["model", "info", "boltz2"])
    assert result.exit_code == 0, result.output
    assert "tt bio predict <input.yaml> --model boltz2" in result.output
    assert "tt bio example" in result.output


def test_info_does_not_leave_the_command_wrapped_mid_flag(runner, monkeypatch):
    """It goes under the table rather than in a cell, because a cell is half the
    terminal wide and a command broken across lines is one nobody can copy."""
    monkeypatch.setenv("COLUMNS", "80")
    result = runner.invoke(app, ["model", "info", "saprot-650m"])
    assert result.exit_code == 0, result.output
    assert bio.BY_NAME["saprot-650m"].command in result.output


def test_info_does_not_print_ten_identical_device_rows(runner):
    """Every board runs a tt-bio model the same way, so one row names them all."""
    result = runner.invoke(app, ["model", "info", "boltz2"])
    assert result.output.count("FUNCTIONAL") == 1


def test_info_says_it_is_not_servable_without_sounding_like_a_gap(runner):
    result = runner.invoke(app, ["model", "info", "nesso1"])
    assert "no — it runs as a command" in result.output


def test_info_says_how_a_served_one_is_served(runner):
    said = " ".join(runner.invoke(app, ["model", "info", "boltz2"]).output.split())
    assert "yes — `tt serve boltz2` starts tt-bio's controller" in said


# -- `tt serve` -----------------------------------------------------------------------
# Serving a tt-bio model is tests/cli/test_serve_bio.py. What stays here is the one
# model that is still not served, whatever path is asked for.
def test_serve_says_where_to_go_instead_of_trying(runner):
    result = runner.invoke(app, ["serve", "nesso1"])
    assert result.exit_code == ExitCode.UNSUPPORTED
    said = " ".join(result.output.split())
    assert "nesso1 is not a served model" in said
    assert "tt bio affinity <ligands/>" in said


@pytest.mark.parametrize("flag", ["--studio", "--model-manager"])
def test_serve_says_the_same_thing_whatever_path_was_asked_for(runner, flag):
    """"Not served through studio" would be a true sentence about the wrong thing:
    no backend serves this one, and the answer should not depend on the flag."""
    result = runner.invoke(app, ["serve", "nesso1", flag])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "not a served model" in " ".join(result.output.split())


def test_serving_a_real_model_still_works(runner, fake_docker, monkeypatch):
    """The guard is on the entry, not on the command: a served model must not have
    been caught by it."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--dry-run"])
    assert result.exit_code == 0, result.output


# -- `tt model pull` ------------------------------------------------------------------
def test_pull_hands_the_download_to_tt_bio(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, fake_bin
):
    """Not a Hugging Face snapshot: a model is several artifacts, two of them are
    stored outside the Hugging Face cache, and this path also puts the compiler
    tt-bio's kernels need in place."""
    bio_chips(4)
    result = runner.invoke(app, ["model", "pull", "boltz2"])
    assert result.exit_code == 0, result.output
    argv = bio_handoff["argv"]
    assert argv[1:] == ["weights", "--download", "boltz2"]
    assert argv[0].endswith("tt-bio")


def test_pull_says_the_first_one_installs_tt_bio_too(runner):
    """Several GB of it, before a byte of weights. `tt bio` installs the same copy
    on its own first run, so this is not an extra cost -- but a reader who came
    here from `tt model list` has not met `tt bio` yet, and "download a model" is
    not what they would call it."""
    result = runner.invoke(app, ["model", "pull", "--help"])
    said = " ".join(result.output.split())
    assert "installs tt-bio" in said
    assert "GB" in said


def test_pull_offline_says_why_it_cannot(runner):
    result = runner.invoke(app, ["model", "pull", "esmc-600m", "--offline"])
    assert result.exit_code == ExitCode.OFFLINE
    assert "needs the network" in " ".join(result.output.split())
