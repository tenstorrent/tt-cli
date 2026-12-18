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
    # Weight files under tt-bio's flat cache root, for models whose checkpoints do
    # not live in the Hugging Face cache: Boltz-2 and BoltzGen keep theirs in
    # `~/.boltz`, upstream Boltz's own layout, so a Hugging Face scan reports them
    # missing when they are on disk. Named one file at a time, never by the
    # directory holding them -- see `resolved`. Empty for everything else.
    cache_files: tuple[str, ...] = ()
    # Directories tt-bio extracts from one of those files, named without the
    # leading dot of the marker that proves them complete (`mols` -> `.complete-mols`).
    cache_derived: tuple[str, ...] = ()
    # Whether `tt bio example` writes an input this model can be run on. It writes
    # three -- a fold, a binder design, and ligands to score -- and nothing a
    # sequence-embedding model takes, so `tt model info esmc-600m` must not end by
    # offering one. A model without an example says what its input is instead;
    # a test holds every entry to one or the other.
    has_example: bool = False
    input_note: str = ""


# What `tt bio embed` and `tt bio saprot` take, for the models `tt bio example`
# writes nothing for. The wrap is deliberate: `tt model info` prints this under
# the table, where the second line is indented to sit under the first.
SEQUENCE_INPUT = (
    "a FASTA file, a directory of them, or one protein sequence typed\n"
    "  straight on the command line"
)

# The models DEVSTACK-672 names, at every size `--model` accepts for them, with
# the sizes taken from `tt bio weights` on a box where they are present. Not the
# whole of tt-bio: Protenix, Mol-1, OpenFold3, OpenBind, RF3, AF2-IG, RFD3/RFD4,
# PXDesign, OpenDDE and DiffDock are models tt-bio can run and this list does not
# claim, because the ticket names these and each entry here is a promise tt has
# checked. Adding one is a row in this table.
MODELS = (
    BioModel(
        name="boltz2",
        model_type="protein-structure",
        hf_repo="moritztng/boltz-2",
        summary="Boltz-2: structure prediction with optional binding affinity.",
        command="tt bio predict <input.yaml> --model boltz2",
        # mols.tar is what is downloaded; `mols` is what tt-bio extracts from it
        # and keeps beside it, and the tar is kept (no `discard_archive`), so the
        # tar's size is the honest one to show rather than counting 45,227 files.
        cache_files=("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar"),
        cache_derived=("mols",),
        has_example=True,
    ),
    BioModel(
        name="boltzgen",
        model_type="protein-design",
        hf_repo="moritztng/boltzgen",
        summary="BoltzGen: design binders against a target.",
        command="tt bio design <binder.yaml> --model boltzgen",
        # Six flat files under <cache>/boltzgen, as tt-bio's registry names them.
        cache_files=(
            "boltzgen/boltzgen1_diverse.ckpt",
            "boltzgen/boltzgen1_adherence.ckpt",
            "boltzgen/boltzgen1_ifold.ckpt",
            "boltzgen/boltz2_conf_final.ckpt",
            "boltzgen/boltz2_aff.ckpt",
            "boltzgen/mols.zip",
        ),
        has_example=True,
    ),
    BioModel(
        name="esmfold2-fast",
        model_type="protein-structure",
        hf_repo="biohub/ESMFold2-Fast",
        summary="ESMFold2-Fast: single-sequence folding, no MSA to search.",
        command="tt bio predict <input.yaml> --model esmfold2-fast",
        # The chemical-component dictionary ships in the ESMFold2 repo, not this one.
        also_needs=("biohub/ESMFold2",),
        has_example=True,
    ),
    BioModel(
        name="nesso1",
        model_type="binding-affinity",
        hf_repo="recursionpharma/nesso",
        summary="Nesso-1: protein-ligand binding affinity without folding.",
        command="tt bio affinity <ligands/>",
        # Nesso-1 reads sequences with ESM-2, which is a repo of its own and
        # four times the size of Nesso-1 itself.
        also_needs=("facebook/esm2_t33_650M_UR50D",),
        has_example=True,
    ),
    BioModel(
        name="esmc-300m",
        model_type="protein-embedding",
        hf_repo="biohub/esmc-300m-2024-12",
        summary="ESMC 300M: protein language-model embeddings.",
        command="tt bio embed <input.fasta> --model esmc-300m",
        input_note=SEQUENCE_INPUT,
    ),
    BioModel(
        name="esmc-600m",
        model_type="protein-embedding",
        hf_repo="biohub/esmc-600m-2024-12",
        summary="ESMC 600M: protein language-model embeddings (the default).",
        command="tt bio embed <input.fasta> --model esmc-600m",
        input_note=SEQUENCE_INPUT,
    ),
    BioModel(
        name="esmc-6b",
        model_type="protein-embedding",
        hf_repo="biohub/ESMC-6B",
        summary="ESMC 6B: the largest ESMC, and what ESMFold2 reads sequences with.",
        command="tt bio embed <input.fasta> --model esmc-6b",
        input_note=SEQUENCE_INPUT,
    ),
    BioModel(
        name="saprot-35m",
        model_type="protein-embedding",
        hf_repo="westlake-repl/SaProt_35M_AF2",
        summary="SaProt 35M: structure-aware embeddings and variant-effect scoring.",
        command="tt bio saprot <input> --model saprot-35m",
        input_note=SEQUENCE_INPUT,
    ),
    BioModel(
        name="saprot-650m",
        model_type="protein-embedding",
        hf_repo="westlake-repl/SaProt_650M_AF2",
        summary="SaProt 650M: structure-aware embeddings (the default).",
        command="tt bio saprot <input> --model saprot-650m",
        input_note=SEQUENCE_INPUT,
    ),
    BioModel(
        name="saprot-1.3b",
        model_type="protein-embedding",
        hf_repo="westlake-repl/SaProt_1.3B_AF2",
        summary="SaProt 1.3B: the largest SaProt.",
        command="tt bio saprot <input> --model saprot-1.3b",
        input_note=SEQUENCE_INPUT,
    ),
)

BY_NAME = {model.name: model for model in MODELS}


# The tt-bio commands whose work the controller `tt serve` starts has been seen to
# run (tt-bio docs/multi-host.md; tt-bio 0.49.0 on a QuietBox 2). The list is what
# was run, not what has a `--controller` option: `design` has one and is not here.
CONTROLLER_VERBS = frozenset({"predict", "embed", "saprot"})

# Why a command is not on that list, for the model that is refused. Re-check both
# when the tt-bio pin moves.
NOT_SERVED = {
    "affinity": "`tt bio affinity` has no `--controller` option, so there is no way "
    "to send its work to tt-bio's controller.",
    # Three attempts, 2026-12-07: a target given by relative path is not shipped to
    # the worker, and with an absolute path every shard fails with "the diffusion
    # trace needs a device opened with a trace region", `--no_diffusion_trace` or not.
    "design": "A BoltzGen design sent to tt-bio's controller fails in tt-bio 0.49.0: "
    "the controller's workers open their chip without the trace region the design "
    "needs.",
}


def verb(model: BioModel) -> str:
    """The `tt bio` subcommand that runs this model: `predict`, `embed`, ..."""
    return model.command.split()[2]


def served(model: BioModel) -> bool:
    """Whether `tt serve` can start something this model's command can use."""
    return verb(model) in CONTROLLER_VERBS


def why_not_served(model: BioModel) -> str:
    return NOT_SERVED.get(verb(model), "tt-bio's controller does not run it.")


def submit_command(model: BioModel, url: str) -> str:
    """The model's command, pointed at a controller."""
    return f"{model.command} --controller {url}"


def is_bio(entry) -> bool:
    """Whether a catalogue entry is one of these. Reads `backends` rather than the
    name, so an entry that gained a second path would stop being bio-only here at
    the same moment `tt serve` learned to start it."""
    return list(getattr(entry, "backends", ())) == [BACKEND]


def cache_root() -> Path:
    """tt-bio's flat weight cache root, as tt-bio resolves it (`weights.cache_root`)."""
    for name in CACHE_ENV:
        value = os.environ.get(name)
        if value:
            return Path(value).expanduser()
    return Path.home() / CACHE_DEFAULT


def hf_cache() -> Path | None:
    """The Hugging Face cache tt-bio reads, when that is not the ordinary one.

    `$TT_BIO_CACHE` moves *both* halves of tt-bio's cache: the flat root above, and
    the hub cache, which tt-bio defaults to `$TT_BIO_CACHE/hf` unless the user has
    set `HF_HOME` or `HF_HUB_CACHE` themselves (`tt_bio/weights.configure_hf_cache`,
    called from `tt_bio/__init__.py`). `$BOLTZ_CACHE` keeps its older meaning and
    moves only the flat half.

    Missing this is not a small error. A box with `TT_BIO_CACHE` set to a fresh
    directory has nothing downloaded, and a scan of the ordinary cache would tick
    every Hugging Face-backed model on it; a box where someone relocated the cache
    — which is what the variable is for — would show every one of them missing
    while tt-bio has them. None means "the ordinary one", already scanned.
    """
    root = os.environ.get("TT_BIO_CACHE")
    if not root or os.environ.get("HF_HUB_CACHE") or os.environ.get("HF_HOME"):
        return None
    return Path(root).expanduser() / "hf"


def resolved(hf_sizes: dict[str, int], bio_sizes: dict[str, int] | None = None) -> dict[str, int]:
    """`hf_sizes` with the truth about every tt-bio model written over it.

    Takes what `catalog.scan_hf_cache` found and returns the same shape, so
    `cached` and `cache_size_bytes` need no special case anywhere downstream.
    `bio_sizes` is a scan of the hub cache tt-bio itself reads (`hf_cache`), which
    is the same one unless `$TT_BIO_CACHE` moved it. Three things change for a
    tt-bio model:

    * **what counts** — every repo and file the model needs, not just the one its
      `hf_repo` names, and all of them have to be there. Half of Boltz-2, or
      ESMFold2-Fast without ESMFold2's dictionary, is a first run that still
      downloads.
    * **where to look** — tt-bio keeps Boltz-2's and BoltzGen's checkpoints in its
      own cache root, so a Hugging Face scan reports them missing while they sit
      on disk.
    * **what "there" means** — a named file that exists, never a directory that
      exists. tt-bio creates `boltzgen/` before it fills it, so a download stopped
      half way leaves the directory behind; a row keyed off that reads a confident
      ✓ 0 B for a model that is not there. For a directory tt-bio *extracts*, the
      evidence is tt-bio's own `.complete-<name>` marker, which it writes only once
      the extraction verifies (45,227 entries, for `mols`) — read rather than
      recounted, because a listing must not stat 45,227 paths.
    """
    bio_sizes = hf_sizes if bio_sizes is None else bio_sizes
    sizes = dict(hf_sizes)
    for model in MODELS:
        root = cache_root()
        files = [root / name for name in model.cache_files]
        markers = [root / f".complete-{name}" for name in model.cache_derived]
        # A model whose checkpoints are in the flat cache does not have its own
        # Hugging Face repo to find; the repos it reads alongside still count.
        repos = [*model.also_needs] if model.cache_files else [model.hf_repo, *model.also_needs]
        here = (
            all(path.is_file() for path in files)
            and all(marker.exists() for marker in markers)
            and all(repo in bio_sizes for repo in repos)
        )
        # Keyed by repo id, because that is what the rest of the catalogue reads.
        # No served model shares a repo id with a tt-bio model today; the day one
        # does, this overwrites its row -- which is the point where the override
        # should move to the model name and `cached` stop being a repo question.
        if here:
            sizes[model.hf_repo] = sum(path.stat().st_size for path in files) + sum(
                bio_sizes[repo] for repo in repos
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
