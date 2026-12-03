# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The tt-bio models as catalogue entries (backends/bio/catalogue.py).

Two things are worth pinning here and nowhere else: that the static table says
only things tt can stand behind, and that the weights column tells the truth
about models whose files are not where the rest of the catalogue looks.
"""

from __future__ import annotations

import pytest

from tenstorrent.backends.bio import catalogue as bio
from tenstorrent.cli import app  # noqa: F401  (registers the commands bio_app needs)
from tenstorrent.commands.bio import bio_app
from tenstorrent.modelhub import bundles


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A tt-bio weight cache root of our own, in place of `~/.boltz`."""
    root = tmp_path / "boltz"
    root.mkdir()
    monkeypatch.setenv("TT_BIO_CACHE", str(root))
    return root


def _fill(root, model):
    """Put every file `model` keeps in tt-bio's cache on disk."""
    for name in model.cache_paths:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 1024)


# -- the table ------------------------------------------------------------------------
def test_the_ticket_s_six_models_are_all_here():
    """DEVSTACK-672 names these. Every other tt-bio model is deliberately absent:
    each row here is a claim tt has checked, not a copy of tt-bio's model list."""
    names = {model.name for model in bio.MODELS}
    assert {"boltz2", "boltzgen", "esmfold2-fast", "nesso1"} <= names
    assert any(name.startswith("esmc-") for name in names)
    assert any(name.startswith("saprot-") for name in names)


def test_every_command_it_offers_is_one_tt_has():
    """The command in an entry is what `tt model info` tells a reader to run, so a
    name tt does not answer to would be a dead end at the end of a lookup."""
    known = {command.name for command in bio_app.registered_commands}
    for model in bio.MODELS:
        first, second, *_ = model.command.split()
        assert (first, second) == ("tt", "bio"), model.command
        assert model.command.split()[2] in known, model.command


def test_every_command_names_the_model_it_belongs_to():
    """Except where the command has only one model and does not take the flag --
    `tt bio affinity` is nesso1 and nothing else, and spelling it would be noise."""
    for model in bio.MODELS:
        if "--model" in model.command:
            assert model.command.endswith(f"--model {model.name}"), model.command
        else:
            assert model.name == "nesso1", model.name


def test_the_devices_are_tags_a_box_can_actually_report():
    """`tt model list` filters by exact membership, so a tag that is not one
    `_detect_device` returns is a row nobody ever sees."""
    from tenstorrent.backends.serving.inference_server import _BOARDS_TO_DEVICE

    detectable = set(_BOARDS_TO_DEVICE.values())
    assert set(bio.DEVICES) <= detectable
    # Grayskull is the one tt can detect and tt-bio does not run on.
    assert "e150" not in bio.DEVICES
    assert detectable - set(bio.DEVICES) == {"e150"}


def test_a_single_card_of_each_family_is_covered():
    """So the display collapses to "one Wormhole card or one Blackhole card"
    rather than listing a mesh (bundles.drop_superseded_hardware keeps the
    smallest tag per chip family)."""
    families = {bundles._hardware_chips(tag)[0] for tag in bio.DEVICES if tag != "t3k"}
    assert families == {"wormhole_b0", "blackhole"}


# -- the weights column ---------------------------------------------------------------
def test_a_model_in_tt_bios_own_cache_is_found_there(cache):
    """Boltz-2 is downloaded from Hugging Face and stored in `~/.boltz`, so a
    Hugging Face cache scan reports it missing while it sits on disk."""
    boltz2 = bio.BY_NAME["boltz2"]
    _fill(cache, boltz2)
    sizes = bio.resolved({})
    assert sizes[boltz2.hf_repo] == 1024 * len(boltz2.cache_paths)


def test_half_a_model_is_not_a_cached_model(cache):
    """The trunk without the affinity head is a fold that still downloads."""
    boltz2 = bio.BY_NAME["boltz2"]
    _fill(cache, boltz2)
    (cache / boltz2.cache_paths[1]).unlink()
    assert boltz2.hf_repo not in bio.resolved({})


def test_a_model_missing_a_repo_it_depends_on_is_not_cached(cache):
    """ESMFold2-Fast needs ESMFold2's chemical-component dictionary. With its own
    0.70 GiB and not that, the first fold still downloads -- and the row has to say
    so, or it is the one lie this column can tell."""
    fast = bio.BY_NAME["esmfold2-fast"]
    assert fast.also_needs
    assert fast.hf_repo not in bio.resolved({fast.hf_repo: 700})
    sizes = bio.resolved({fast.hf_repo: 700, **{repo: 390 for repo in fast.also_needs}})
    assert sizes[fast.hf_repo] == 700 + 390 * len(fast.also_needs)


def test_a_model_that_needs_only_its_own_repo_is_left_as_the_scan_found_it(cache):
    esmc = bio.BY_NAME["esmc-6b"]
    assert not esmc.also_needs and not esmc.cache_paths
    assert bio.resolved({esmc.hf_repo: 23})[esmc.hf_repo] == 23
    assert esmc.hf_repo not in bio.resolved({})


def test_other_repos_pass_through_untouched(cache):
    """Only the tt-bio names are rewritten: everything else is the Hugging Face
    scan's answer, which is what the rest of the catalogue is reading."""
    assert bio.resolved({"meta-llama/Llama-3.1-8B": 17})["meta-llama/Llama-3.1-8B"] == 17


def test_the_cache_root_follows_tt_bios_own_order(tmp_path, monkeypatch):
    monkeypatch.delenv("TT_BIO_CACHE", raising=False)
    monkeypatch.delenv("BOLTZ_CACHE", raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert bio.cache_root() == tmp_path / ".boltz"
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "b"))
    assert bio.cache_root() == tmp_path / "b"
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path / "t"))
    assert bio.cache_root() == tmp_path / "t"


def test_a_missing_cache_root_is_not_an_error(tmp_path, monkeypatch):
    """A box that has never run `tt bio` has no `~/.boltz`, and `tt model list`
    there is the whole reason these entries exist."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path / "never"))
    assert bio.resolved({}) == {}


# -- what counts as a tt-bio entry ----------------------------------------------------
def test_is_bio_reads_the_serving_paths_not_the_name():
    entries = {entry.name: entry for entry in bio.BioModelsSource().entries()}
    assert bio.is_bio(entries["boltz2"])
    import dataclasses

    also_served = dataclasses.replace(
        entries["boltz2"], backends=["inference-server", bio.BACKEND]
    )
    # The day one of these gains a container, `tt serve` should stop refusing it
    # without anyone having to remember to edit a name list.
    assert not bio.is_bio(also_served)


def test_the_entries_carry_no_serving_detail():
    """Nothing here should look like a container the catalogue could start."""
    for entry in bio.BioModelsSource().entries():
        assert entry.backends == [bio.BACKEND]
        assert entry.engines == [bio.ENGINE]
        assert entry.tt_model_id is None
        for support in entry.devices.values():
            assert support.docker_image is None
            assert support.serve_overrides is None
