# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The tt-bio models, as entries in `tt model list`.

`tt model list` is where somebody looks to find out what this box can run. Until
now the bio models were not there: they are reached only through `tt bio` and
chosen with `--model`, so the one surface built for browsing did not mention
them. This module is the bridge -- a `CatalogSource` (modelhub/catalog.py) whose
entries are ModelInfo like any other, so the filtering, the `--json` shape and
`tt model info` all work on them without a second code path.

**They are not served, and these entries do not pretend otherwise.** Every other
catalogue entry names a container tt can start. A bio model runs as a CLI
process on the host, under `tt bio`, and `tt serve` says so rather than trying
(`commands/serve.py`). That is why `backends` is `["tt-bio"]` and why each entry
carries the command that actually runs it.

**The table is static, and deliberately so.** Asking tt-bio costs 1.8 s -- all of
it importing tt-bio, measured on a QuietBox 2 -- which is twice what the whole
listing costs today, and it would only work on a box where tt-bio is already
installed. The one case this ticket exists for is the box where it is not: a
user who has never run `tt bio` should still see the models in `tt model list`.
So the facts that do not change between runs live here, pinned to the tt-bio
version in `tools/supplement.toml`, and the facts that do -- which weights are on
disk -- are read from disk directly, as the rest of the catalogue reads the
Hugging Face cache.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from ...models.model import DeviceSupport, ModelInfo

BACKEND = "tt-bio"  # ModelInfo.backends, and the `source` column's value
ENGINE = "tt-bio"  # ModelInfo.engines: no container, no vLLM, a host process

# Every device tt can detect (inference_server._BOARDS_TO_DEVICE) except e150:
# tt-bio runs on Blackhole and Wormhole, not Grayskull. The list is per board
# rather than per model because tt-bio draws no model-by-model line -- its README
# puts every structure model on a single 12 GiB Wormhole chip, and what differs
# between boards is how large a target fits, not which models run. `tt model
# list` filters by exact membership, so every tag a box can report has to be
# here for the row to show up on that box; the display collapses them again
# (bundles.drop_superseded_hardware) to the smallest board per chip family.
DEVICES = (
    "n150",
    "n150x4",
    "n300",
    "t3k",
    "p100",
    "p150",
    "p150x4",
    "p150x8",
    "p300",
    "p300x2",
)

# tt-bio's weight cache root, in its own order of preference (`tt bio weights
# --help`). `--cache` and the per-artifact `$TT_BIO_<ARTIFACT>` overrides are not
# read here: they are per-invocation, and a listing that honoured one would
# report a state no later command shares.
CACHE_ENV = ("TT_BIO_CACHE", "BOLTZ_CACHE")
CACHE_DEFAULT = ".boltz"


@dataclass(frozen=True)
class BioModel:
    """One tt-bio model, as `tt model list` needs to describe it."""

    name: str  # exactly what `tt bio ... --model` takes
    model_type: str  # ModelInfo.model_type, lowercase
    hf_repo: str  # where the model's own weights come from
    summary: str  # one line, for `tt model info`
    command: str  # the `tt bio` command that runs it
    # Other Hugging Face repos the model cannot run without: a chemical-component
    # dictionary, or a language model it reads sequences with. A model is only
    # "cached" when these are here too -- ESMFold2-Fast with its own 0.70 GiB and
    # not ESMFold2's dictionary is a model that downloads on first use, and a row
    # that said otherwise would be the one lie this column can tell.
    also_needs: tuple[str, ...] = ()
    # Weight files under tt-bio's cache root, for models whose checkpoints do not
    # live in the Hugging Face cache. Boltz-2 and BoltzGen keep theirs in
    # `~/.boltz`, upstream Boltz's own layout, so a Hugging Face cache scan reports
    # them missing when they are on disk. Empty for everything else.
    cache_paths: tuple[str, ...] = ()


# The models DEVSTACK-672 names, at every size `--model` accepts for them, with
# the sizes taken from `tt bio weights` on a box where they are present. Not the
# whole of tt-bio: Protenix, Mol-1, OpenFold3, RFD3/RFD4, PXDesign, OpenDDE and
# DiffDock are models tt-bio can run and this list does not claim, because the
# ticket names these and each entry here is a promise tt has checked. Adding one
# is a row in this table.
MODELS = (
    BioModel(
        name="boltz2",
        model_type="structure",
        hf_repo="moritztng/boltz-2",
        summary="Boltz-2: structure prediction with optional binding affinity.",
        command="tt bio predict <input.yaml> --model boltz2",
        cache_paths=("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols"),
    ),
    BioModel(
        name="boltzgen",
        model_type="design",
        hf_repo="moritztng/boltzgen",
        summary="BoltzGen: design binders against a target.",
        command="tt bio design <binder.yaml> --model boltzgen",
        cache_paths=("boltzgen",),
    ),
    BioModel(
        name="esmfold2-fast",
        model_type="structure",
        hf_repo="biohub/ESMFold2-Fast",
        summary="ESMFold2-Fast: single-sequence folding, no MSA to search.",
        command="tt bio predict <input.yaml> --model esmfold2-fast",
        # The chemical-component dictionary ships in the ESMFold2 repo, not this one.
        also_needs=("biohub/ESMFold2",),
    ),
    BioModel(
        name="nesso1",
        model_type="affinity",
        hf_repo="recursionpharma/nesso",
        summary="Nesso-1: protein-ligand binding affinity without folding.",
        command="tt bio affinity <ligands/>",
        # Nesso-1 reads sequences with ESM-2, which is a repo of its own and
        # four times the size of Nesso-1 itself.
        also_needs=("facebook/esm2_t33_650M_UR50D",),
    ),
    BioModel(
        name="esmc-300m",
        model_type="embedding",
        hf_repo="biohub/esmc-300m-2024-12",
        summary="ESMC 300M: protein language-model embeddings.",
        command="tt bio embed <input.fasta> --model esmc-300m",
    ),
    BioModel(
        name="esmc-600m",
        model_type="embedding",
        hf_repo="biohub/esmc-600m-2024-12",
        summary="ESMC 600M: protein language-model embeddings (the default).",
        command="tt bio embed <input.fasta> --model esmc-600m",
    ),
    BioModel(
        name="esmc-6b",
        model_type="embedding",
        hf_repo="biohub/ESMC-6B",
        summary="ESMC 6B: the largest ESMC, and what ESMFold2 reads sequences with.",
        command="tt bio embed <input.fasta> --model esmc-6b",
    ),
    BioModel(
        name="saprot-35m",
        model_type="embedding",
        hf_repo="westlake-repl/SaProt_35M_AF2",
        summary="SaProt 35M: structure-aware embeddings and variant-effect scoring.",
        command="tt bio saprot <input> --model saprot-35m",
    ),
    BioModel(
        name="saprot-650m",
        model_type="embedding",
        hf_repo="westlake-repl/SaProt_650M_AF2",
        summary="SaProt 650M: structure-aware embeddings (the default).",
        command="tt bio saprot <input> --model saprot-650m",
    ),
    BioModel(
        name="saprot-1.3b",
        model_type="embedding",
        hf_repo="westlake-repl/SaProt_1.3B_AF2",
        summary="SaProt 1.3B: the largest SaProt.",
        command="tt bio saprot <input> --model saprot-1.3b",
    ),
)

BY_NAME = {model.name: model for model in MODELS}


def is_bio(entry) -> bool:
    """Whether a catalogue entry is one of these. Reads `backends` rather than the
    name, so an entry that gained a second path would stop being bio-only here at
    the same moment `tt serve` learned to start it."""
    return list(getattr(entry, "backends", ())) == [BACKEND]


def cache_root() -> Path:
    """tt-bio's weight cache root, as tt-bio resolves it."""
    for name in CACHE_ENV:
        value = os.environ.get(name)
        if value:
            return Path(value)
    return Path.home() / CACHE_DEFAULT


def _size(path: Path) -> int:
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
        except OSError:  # vanished mid-walk, or unreadable
            continue
    return total


def resolved(hf_sizes: dict[str, int]) -> dict[str, int]:
    """`hf_sizes` with the truth about every tt-bio model written over it.

    Takes what `catalog.scan_hf_cache` found and returns the same shape, so
    `cached` and `cache_size_bytes` need no special case anywhere downstream.
    Two things change for a tt-bio model:

    * what counts — every repo and file the model needs, not just the one its
      `hf_repo` names, and all of them have to be there. Half of Boltz-2, or
      ESMFold2-Fast without ESMFold2's dictionary, is a first run that still
      downloads.
    * where to look — tt-bio keeps Boltz-2 and BoltzGen in its own cache root,
      so a Hugging Face scan reports them missing while they sit on disk.
    """
    sizes = dict(hf_sizes)
    root = cache_root()
    for model in MODELS:
        paths = [root / path for path in model.cache_paths]
        repos = [model.hf_repo, *model.also_needs] if not model.cache_paths else [
            *model.also_needs
        ]
        if all(path.exists() for path in paths) and all(repo in hf_sizes for repo in repos):
            sizes[model.hf_repo] = sum(_size(path) for path in paths) + sum(
                hf_sizes[repo] for repo in repos
            )
        else:
            # Not all there. Drop any partial Hugging Face entry under this name,
            # so the row reads the same as one that was never fetched at all.
            sizes.pop(model.hf_repo, None)
    return sizes


def _entry(model: BioModel) -> ModelInfo:
    support = DeviceSupport(engines=[ENGINE], status="FUNCTIONAL", supported=True)
    return ModelInfo(
        name=model.name,
        hf_repo=model.hf_repo,
        model_type=model.model_type,
        engines=[ENGINE],
        hardware=list(DEVICES),
        devices={device: support for device in DEVICES},
        backends=[BACKEND],
    )


class BioModelsSource:
    """The tt-bio models, as a catalogue source."""

    origin = "tt-bio model list"

    def entries(self) -> list[ModelInfo]:
        return [_entry(model) for model in MODELS]
