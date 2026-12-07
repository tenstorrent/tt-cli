# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The inputs `tt bio example` writes, and what each one is for.

A new user's first command comes from a blog post or the docs, and it names a
file: `tt bio predict target.yaml`. Nothing on a fresh machine has that file.
tt-bio's own examples live in its git repository, and someone who installed
through `tt bio` never cloned it, so the first command they type fails on a
missing file. These are the files, written by tt.

They are small, they are in the shapes tt-bio actually reads, and each one was
run on a QuietBox 2 before it was written down. An example that has not been run
is not an example, and one that runs but does not do what its comments say is
worse than none: `binder.yaml` gives its target as a structure file rather than
as a sequence for exactly that reason (the comment in it says why).

The three are meant to be run in order. The fold writes a structure, the design
reads it, and the screen stands alone.

**Where they come from.** The two protein sequences are public database records,
named by accession in the files (UniProt P0CG48 and P00760), and the three SMILES
strings are small molecules anyone can write down. The YAML around them is the
shape tt-bio documents, which is also the shape of its own MIT-licensed
`examples/`: `target.yaml` and tt-bio's `examples/ubq.yaml` say the same few
lines, because for one sequence there is only one way to say it.
"""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field
from pathlib import Path

README_NAME = "README.md"
# How tt knows a README is its own. A directory that someone else's README is in
# (`--dir .` in a project) keeps it: these files are the guest there.
README_MARK = "# tt bio examples"

# Human ubiquitin, UniProt P0CG48, residues 1-76. The same chain as PDB 1UBQ.
UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"

# Bovine cationic trypsin, UniProt P00760, the mature chain (residues 24-246).
TRYPSIN = (
    "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVEGNEQFISASKSIVHPS"
    "YNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLISGWGNTKSSGTSYPDVLKCLKAPILSDSSCKS"
    "AYPGQITSNMFCAGYLEGGKDSCQGDSGGPVVCSGKLQGIVSWGSGCAQKNKPGVYTKVCNYVSWIKQTIASN"
)

# The S1-pocket series: benzamidine is the textbook trypsin probe, and the two
# substituted ones are what a screen of near neighbours looks like.
LIGANDS = (
    ("benzamidine", "NC(=N)c1ccccc1", "the textbook trypsin probe"),
    ("4-aminobenzamidine", "NC(=N)c1ccc(N)cc1", "an amino group at the para position"),
    ("4-methylbenzamidine", "NC(=N)c1ccc(C)cc1", "a methyl group in the same place"),
)

# What the fold writes, and so what binder.yaml reads.
FOLD_OUTPUT = "boltz2_results_target/structures/target.cif"


TARGET_YAML = f"""\
# Fold one protein: human ubiquitin (UniProt P0CG48), 76 residues.
#
#   tt bio predict target.yaml
#
# Small, rigid and about as well studied as a protein gets, so it folds in a few
# seconds on one chip and the answer is one you can check: it should come back at
# pLDDT 0.9 or better, and match PDB 1UBQ.
#
# `msa: empty` folds the sequence on its own. Without it boltz2 looks for an
# alignment, and with no local database to search it sends this sequence to the
# public ColabFold server, which a first command should not do unasked. An
# alignment is worth having for a sequence less is known about than this one:
# `tt bio msa` downloads the database so the search is local.
#
# The structure lands in {FOLD_OUTPUT}, which binder.yaml reads.
version: 1
sequences:
  - protein:
      id: A
      sequence: {UBIQUITIN}
      msa: empty
"""


BINDER_YAML = f"""\
# Design a binder against the ubiquitin that target.yaml folded.
#
#   tt bio predict target.yaml                  # first: this writes the structure
#   tt bio design binder.yaml --num_designs 10
#
# The first entity is what BoltzGen designs. It is written as a length, 60 to 90
# residues, and not as a sequence, because the sequence is the answer.
#
# The second is the target, and it is given as a *file* rather than as a
# sequence. That is not a style choice. BoltzGen conditions a design on the
# target's shape, and it has a shape to condition on only for an entity read
# from a structure file: a target written out as a sequence is parsed into
# structure group 0, which leaves the distance mask between its tokens empty and
# multiplies that conditioning away (in tt-bio 0.49.0,
# boltzgen/data/featurizer.py and model/modules/trunk.py). Such a file runs, and
# quietly designs against nothing.
#
# Designs come back ranked, under ./binder/final_ranked_designs. `--num_designs`
# is how many, and tt-bio spreads them over every chip nothing else is holding.
entities:
  - protein:
      id: B
      sequence: 60..90
  - file:
      path: {FOLD_OUTPUT}
      include:
        - chain:
            id: A
"""


def _ligand_yaml(name: str, smiles: str, note: str) -> str:
    return f"""\
# Score {name} against trypsin -- {note}.
#
#   tt bio affinity ligands/
#
# Point `affinity` at this directory and every file in it is scored, spread over
# the chips nothing else is holding. Nesso-1 reads the sequence and the molecule
# and reports an affinity; nothing is folded, so a file takes seconds rather than
# minutes.
#
# The number to read in affinity.csv is `affinity_pred_value`: log10(IC50) in
# micromolar, so the lower one is the tighter binder. tt-bio's README is worth
# taking at its word that it is only meaningful between molecules already known
# to bind -- it ranks a series like this one, and does not tell you whether
# something binds at all.
#
# Trypsin is UniProt P00760, the mature chain. The three files here are a
# benzamidine series: the same molecule with one group changed, which is what
# the first round of a real screen looks like. There is no `msa:` key, unlike
# tt-bio's own trypsin example: Nesso-1 conditions on ESM-2 embeddings rather
# than an alignment, so it never searches for one -- nothing here reaches the
# network -- and it warns about every protein key it is going to drop.
version: 1
sequences:
  - protein:
      id: A
      sequence: {TRYPSIN}
  - ligand:
      id: B
      smiles: '{smiles}'
properties:
  - affinity:
      binder: B
"""


UBIQUITIN_NOTE = "Ubiquitin is UniProt P0CG48, the same chain as PDB 1UBQ."
TRYPSIN_NOTE = (
    "Trypsin is UniProt P00760, the mature chain, and the three ligands are a "
    "benzamidine series: the textbook probes of its S1 pocket."
)


@dataclass(frozen=True)
class Example:
    """One example: the files it is made of, and the command that uses them."""

    name: str
    summary: str
    command: str
    files: dict[str, str]
    listed: str  # how the file column of the README names it
    model: str  # the tt-bio model it runs, for `tt bio preflight`
    expect: str  # one clause: what it does and how long it takes
    provenance: tuple[str, ...]  # where its molecules come from, a sentence each
    after: str | None = None  # an example that has to have been run first

    @property
    def paths(self) -> list[str]:
        return list(self.files)


EXAMPLES: tuple[Example, ...] = (
    Example(
        name="target",
        summary="Fold one protein (ubiquitin, 76 residues).",
        command="tt bio predict target.yaml",
        files={"target.yaml": TARGET_YAML},
        listed="`target.yaml`",
        model="boltz2",
        expect="the fold takes about 20 seconds and should come back at pLDDT 0.9 or better",
        provenance=(UBIQUITIN_NOTE,),
    ),
    Example(
        name="binder",
        summary="Design binders against the folded target.",
        command="tt bio design binder.yaml --num_designs 10",
        files={"binder.yaml": BINDER_YAML},
        listed="`binder.yaml`",
        model="boltzgen",
        expect=(
            "ten designs take a minute or two, spread over every chip nothing "
            "else is holding"
        ),
        provenance=(UBIQUITIN_NOTE,),
        after="target",
    ),
    Example(
        name="ligands",
        summary="Score three ligands against trypsin.",
        command="tt bio affinity ligands/",
        files={
            f"ligands/{name}.yaml": _ligand_yaml(name, smiles, note)
            for name, smiles, note in LIGANDS
        },
        listed="`ligands/`",
        model="nesso1",
        expect="the three ligands score in well under a minute, in parallel",
        provenance=(TRYPSIN_NOTE,),
    ),
)

NAMES = tuple(example.name for example in EXAMPLES)

# Where `tt bio example` writes when nobody says otherwise. It makes its own
# directory rather than filling the one you are standing in, so every path
# anything quotes at a reader starts here -- the starter notebook's closing
# one-liner included, which is why this is a constant and not a literal in
# `commands/bio.py`.
DEFAULT_DIR = "tt-bio-example"


def chosen(names: list[str] | None) -> list[Example]:
    """The examples `names` asks for, in the order they are written. No names is
    all of them; an unknown name raises KeyError with that name."""
    if not names:
        return list(EXAMPLES)
    by_name = {example.name: example for example in EXAMPLES}
    for name in names:
        if name not in by_name:
            raise KeyError(name)
    # Each at most once, and in the order declared rather than the order typed, so
    # that the files land in the same places whatever the command line looked like.
    wanted = set(names)
    return [example for example in EXAMPLES if example.name in wanted]


def contents(examples: list[Example]) -> dict[str, str]:
    """What to write, as a path relative to the directory and its text. The README
    goes with any of them: it is how a reader finds out what the files are."""
    files: dict[str, str] = {}
    for example in examples:
        files.update(example.files)
    files[README_NAME] = readme(examples)
    return files


@dataclass(frozen=True)
class Result:
    """What `write` did.

    `stopped` is set when it could not finish, and `wrote` is then what did land.
    A half-written directory the caller said nothing about is one the next run
    reports as "kept", which would be a lie about where those files came from.
    """

    wrote: list[str]
    kept: list[str]
    # Kept even though `--force` was given: a README that is not tt's. Named
    # separately so the caller does not tell someone to use a flag they used.
    not_mine: list[str] = field(default_factory=list)
    stopped: str | None = None  # the file it could not write
    why: str | None = None  # the operating system's reason


def write(directory: Path, examples: list[Example], *, force: bool) -> Result:
    """Write the files into `directory`.

    A file that is already there is kept, not overwritten: the second thing anyone
    does with an example is edit it, and losing that to a re-run would be tt's
    fault. `--force` is the way to say otherwise.

    The README is the exception, in both directions. tt's own is rewritten every
    time, because it describes the files that are actually there and a stale one
    is worse than none. Anyone else's is never touched, not even with `--force`:
    a directory someone keeps a README in is theirs, and these files are the guest.
    """
    wrote: list[str] = []
    kept: list[str] = []
    not_mine: list[str] = []
    for relative, text in contents(examples).items():
        path = directory / relative
        if not _replaceable(path, relative, force=force):
            kept.append(relative)
            if force:
                not_mine.append(relative)
            continue
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text)
        except OSError as oops:
            return Result(wrote, kept, not_mine, stopped=relative, why=str(oops))
        wrote.append(relative)
    return Result(wrote, kept, not_mine)


def _replaceable(path: Path, relative: str, *, force: bool) -> bool:
    """Whether tt may write this file. The README's two rules are in `write`."""
    if not path.exists():
        return True
    if relative != README_NAME:
        return force
    try:
        return path.read_text().startswith(README_MARK)
    except OSError:
        return False  # unreadable, so certainly not tt's to replace


def readme(examples: list[Example]) -> str:
    """The README for the examples that were actually written.

    Built rather than stored, so that `tt bio example ligands` does not leave
    behind a page describing two files that are not there.
    """
    rows = "\n".join(f"| {e.listed} | `{e.command}` | {e.summary} |" for e in examples)
    expect = "\n".join(_wrapped(f"{e.expect}.", bullet=True) for e in examples)
    # Each model once, in the order the examples are written.
    models = " ".join(dict.fromkeys(e.model for e in examples))
    seen: list[str] = []
    for example in examples:
        seen += [note for note in example.provenance if note not in seen]
    return f"""\
{README_MARK}

{_wrapped(_opening(examples) + " Written by `tt bio example`; nothing here was "
          "downloaded, and nothing points at a file you do not have.")}

| File | Command | What it is |
| --- | --- | --- |
{rows}

Each file says in its own comments what it holds and what the options are.
{_order(examples)}
## What to expect

With the weights already fetched, on a machine whose chips are free:

{expect}

{_wrapped(f"The first run of each also fetches that model's weights, which is "
          f"some gigabytes: `tt bio preflight {models} --download` does it ahead "
          f"of time, and `tt bio weights` says what this machine already has.")}

## Where the molecules come from

{_wrapped("The sequences are public records. " + " ".join(seen)
          + " Edit any of it: these are starting points, not fixtures.")}
"""


def _opening(examples: list[Example]) -> str:
    """The first sentence, which has to be true for one example as well as three."""
    if len(examples) == 1:
        return "One input, and the command it is for."
    how_many = {2: "Two", 3: "Three"}.get(len(examples), str(len(examples)))
    return f"{how_many} inputs, each one a command that runs as it stands."


def _order(examples: list[Example]) -> str:
    """A line about which has to be run first, when both of a pair were written."""
    here = {example.name for example in examples}
    needs = [e for e in examples if e.after in here]
    if not needs:
        return ""
    said = ", and ".join(
        f"`{e.command.split()[2]}` reads the structure `{e.after}.yaml` wrote" for e in needs
    )
    return "\n" + _wrapped(f"Run them in the order above: {said}.") + "\n"


_CODE = re.compile(r"`[^`\n]+`")
_KEPT_SPACE = "\x00"


def _wrapped(text: str, *, bullet: bool = False) -> str:
    """A paragraph at the width the rest of these files are written to.

    The text is built from whichever examples were asked for, so where the lines
    fall is not something that can be typed in. Whatever is in backticks stays on
    one line, as it does in tt's help (`bio_help._block`): it is there to be
    copied, and half a command is not one.
    """
    whole = _CODE.sub(lambda code: code[0].replace(" ", _KEPT_SPACE), " ".join(text.split()))
    return textwrap.fill(
        whole,
        width=80,
        initial_indent="- " if bullet else "",
        subsequent_indent="  " if bullet else "",
        break_long_words=False,
        break_on_hyphens=False,  # `tt-bio` stays in one piece
    ).replace(_KEPT_SPACE, " ")
