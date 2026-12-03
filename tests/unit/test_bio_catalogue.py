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
    """Put every file `model` keeps in tt-bio's cache on disk, and the markers
    tt-bio writes for the directories it extracts."""
    for name in model.cache_files:
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x" * 1024)
    for name in model.cache_derived:
        (root / name).mkdir(parents=True, exist_ok=True)
        (root / f".complete-{name}").write_text("ok")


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
    # The files it names, and not the directory it extracts one of them into:
    # counting `mols` as well would double-count the 1.9 GB it came out of.
    assert sizes[boltz2.hf_repo] == 1024 * len(boltz2.cache_files)


def test_half_a_model_is_not_a_cached_model(cache):
    """The trunk without the affinity head is a fold that still downloads."""
    boltz2 = bio.BY_NAME["boltz2"]
    _fill(cache, boltz2)
    (cache / boltz2.cache_files[1]).unlink()
    assert boltz2.hf_repo not in bio.resolved({})


def test_a_directory_that_exists_is_not_a_model_that_is_there(cache):
    """tt-bio makes `boltzgen/` before it fills it, so an interrupted download
    leaves it behind. Keyed off the directory, the row read a confident `0 B`."""
    boltzgen = bio.BY_NAME["boltzgen"]
    (cache / "boltzgen").mkdir()
    assert boltzgen.hf_repo not in bio.resolved({})
    # ...and one of six checkpoints is not six either.
    (cache / boltzgen.cache_files[0]).write_bytes(b"x" * 1024)
    assert boltzgen.hf_repo not in bio.resolved({})


def test_an_extracted_directory_counts_only_once_tt_bio_says_it_verified(cache):
    """`mols` is 45,227 files tt-bio unpacks from `mols.tar`, and it writes
    `.complete-mols` only when the count checks out. tt reads that marker rather
    than recounting: a listing must not stat 45,227 paths, and a half-unpacked
    directory must not read as a model that is ready."""
    boltz2 = bio.BY_NAME["boltz2"]
    _fill(cache, boltz2)
    assert boltz2.hf_repo in bio.resolved({})
    (cache / ".complete-mols").unlink()
    assert boltz2.hf_repo not in bio.resolved({})


def test_a_relocated_cache_moves_the_hugging_face_half_too(tmp_path, monkeypatch):
    """`$TT_BIO_CACHE` sets tt-bio's hub cache to `<root>/hf` unless the user set
    HF_HOME or HF_HUB_CACHE (`tt_bio/weights.configure_hf_cache`). Reading the
    ordinary cache instead would tick every model on a box with nothing on it."""
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path / "elsewhere"))
    assert bio.hf_cache() == tmp_path / "elsewhere" / "hf"
    esmc = bio.BY_NAME["esmc-6b"]
    # What the ordinary scan found is not what tt-bio would read.
    assert esmc.hf_repo not in bio.resolved({esmc.hf_repo: 23}, {})
    assert bio.resolved({}, {esmc.hf_repo: 23})[esmc.hf_repo] == 23


def test_a_cache_the_user_placed_themselves_is_left_alone(tmp_path, monkeypatch):
    """tt-bio does not move the hub cache when the user has already said where it
    is, so neither does tt."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path / "elsewhere"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "mine"))
    assert bio.hf_cache() is None
    monkeypatch.delenv("HF_HOME")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "mine"))
    assert bio.hf_cache() is None


def test_boltz_cache_moves_only_the_flat_half(tmp_path, monkeypatch):
    """`$BOLTZ_CACHE` keeps its older meaning, and tt-bio reads the ordinary hub
    cache with it set."""
    monkeypatch.delenv("TT_BIO_CACHE", raising=False)
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("HF_HUB_CACHE", raising=False)
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path / "flat"))
    assert bio.cache_root() == tmp_path / "flat"
    assert bio.hf_cache() is None


def test_every_model_either_has_an_example_or_says_what_its_input_is():
    """`tt model info` ends with one or the other, and offering `tt bio example`
    for a model it writes nothing for is the last line a dead-ended user reads."""
    for model in bio.MODELS:
        assert model.has_example or model.input_note, model.name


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
    assert not esmc.also_needs and not esmc.cache_files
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
