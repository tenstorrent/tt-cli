# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio` — biomolecular prediction, design and embeddings, on chips nothing else holds.

tt-bio is its own CLI with its own live display, and this does not reimplement it:
flags tt does not itself read are forwarded verbatim, so a tt-bio release that adds
an option works here the day it ships, and the display on screen is tt-bio's own.
`--help` is forwarded for the same reason: the options are tt-bio's, so the help
that lists them is tt-bio's too, with what tt adds printed under it (`bio_help.py`).

tt stays on as tt-bio's parent while it runs (`backends/bio/session.py`). That is
what lets it speak when a run fails: a traceback is kept off the screen and
replaced by what went wrong and what to do (`backends/bio/failures.py`), and the
commands tt-bio suggests are respelled as the `tt bio` ones the user can type.

What tt adds is the one thing tt-bio cannot see for itself — **who else is using the
card**. tt-bio arbitrates device opens with an flock on a per-card lease file
(`tt_bio/device_lease.py`); tt-cli tracks chips through the devices a *container*
mounts (`backends/serving/chips.py`). Those are disjoint mechanisms: a model served
by `tt serve` holds chip 2 without ever taking tt-bio's lease, so an unguarded
`tt-bio predict` opens that chip underneath a running server.

So before handing over, tt computes the chips no container holds and passes them
both ways:

* ``TT_BIO_LEASE_CARDS=<free>`` — the *grant*. tt-bio refuses an open outside that
  set at its own device-open choke point, so a run that selects a card by discovery
  (which is how a four-card box went down upstream) is stopped by tt-bio itself
  rather than trusted to behave.
* ``--devices <free>``, in the spelling the command has (``--device_ids`` for the
  controller and its workers, ``--chips`` for training) — the advice tt-bio's
  scheduler places work with, for the commands that spread jobs over cards. A command
  that runs on one card gets the grant alone, and tt-bio picks a free card inside it;
  see ``_CHIP_FLAG``.

A chip tt could not check is never handed out: when the container runtime cannot be
reached the grant is simply not set and tt-bio behaves exactly as it does standalone.
When that is because the runtime refused the question (a user outside the `docker`
group) tt says so, before the run and in `tt bio status`: the protection the user
is counting on is off, and "no container runtime" would send them the wrong way.

One assumption is worth knowing. A chip id here is the number of its node under
``/dev/tenstorrent``, which is what a container mounts. tt-bio numbers the cards in
PCI order from 0, and that is the number ``--devices``, the grant and its lease files
carry. The two agree where the kernel numbered the nodes in PCI order, as on the
QuietBox 2 this was written on. tt-bio's own notes record machines where they do not
(a Galaxy, and one four-card box), and there tt would withhold the wrong chip: nothing
here maps one numbering onto the other.

The other thing tt owns is the compiler. tt-bio's kernels build only with the exact
SFPI release its ttnn wheel was made with, and the system-wide SFPI is the one
`tt update` moves. So before a run that opens a card tt makes sure its own copy of
that release is linked into tt-bio's environment (`backends/bio/compiler.py`), and
`tt bio install-deps` does the same on request, in place of tt-bio's installer that
changes the system package with sudo.
"""

from __future__ import annotations

import os
import re
import shlex
import shutil
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import typer

from ..backends.bio import catalogue, compiler, failures, session
from ..backends.bio.wording import UPSTREAM_COMMANDS, as_tt
from ..backends.serving import chips
from ..cli import NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import AppContext, get_app_context
from ..errors import ExitCode, TTError, render_error
from ..launchers import notebook as host_notebook  # aliased: `notebook` reads as a command here
from . import bio_example, bio_help

TOOL = "tt-bio"

# Unknown options belong to tt-bio, not to tt: the wrapper must not go stale every
# time upstream adds a flag. Same contract `tt serve` uses for bundle ids. That
# includes `--help`: with no help option of its own, a forwarded command receives it
# like any other flag and tt can answer with tt-bio's help instead of a stub.
PASSTHROUGH = {
    "allow_extra_args": True,
    "ignore_unknown_options": True,
    "help_option_names": [],
}
# `--help-all` is tt-bio's "every option, including the expert ones" (`train` has it).
_HELP_FLAGS = ("--help", "-h", "--help-all")

_SHORT_HELP = "Protein folding, binder design, docking, affinity and embeddings (tt-bio)."

bio_app = typer.Typer(
    help=(
        f"{_SHORT_HELP}\n\n"
        "New here? Run [bold]tt bio start[/bold]. It installs tt-bio, then opens a "
        "notebook that folds a small protein on this machine and draws the result.\n\n"
        "Staying in the terminal? [bold]tt bio example[/bold] writes the input files "
        "the commands below ask for, so there is something to fold.\n\n"
        "To fold many targets, give [bold]tt bio predict[/bold] a directory: every "
        "target in it is folded, spread across all the chips nothing else is using.\n\n"
        "[bold]tt bio <command> --help[/bold] lists a command's options. They are "
        "tt-bio's own, so they can be listed once tt-bio is installed."
    ),
    short_help=_SHORT_HELP,
    no_args_is_help=True,
)

# The panels of `tt bio --help`, in the order a new user needs them.
PANEL_START = "Start here"
PANEL_MODELS = "Run a model"
PANEL_MACHINE = "This machine"
PANEL_MORE = "More"

# The tt-bio commands `tt bio` has under their own name, with the line shown for each
# in `tt bio --help`. Every other tt-bio command is reached through `tt bio run`.
_FORWARDED = {
    "predict": "Fold a structure, or a directory of them across every free chip.",
    "design": "Design binders against a target.",
    "affinity": "Protein-ligand binding affinity without folding (Nesso-1).",
    "dock": "Dock a small molecule into a receptor and rank the poses (DiffDock-L).",
    "embed": "Protein language-model embeddings (ESMC).",
    "saprot": "Structure-aware embeddings and variant-effect scoring (SaProt).",
    "score": "Interface scores of a fold you already have.",
    "preflight": "Can this machine run a model right now?",
    "weights": "List, download or prune model weights.",
    "msa": "Download the offline MSA database.",
    "controller": "Run a persistent controller so models stay resident between calls.",
}
# What tt-bio's text is respelled against: these are `tt bio <name>`, the rest of
# tt-bio's commands are `tt bio run <name>`.
_NAMED = frozenset(_FORWARDED) | {"install-deps"}

# The commands that open a card, and how each is told which chips to use. tt-bio is not
# uniform here, and a flag a command does not have is a usage error there rather than a
# no-op, so the wrapper has to know the spelling (checked against tt-bio 0.49.0):
#
#   predict, design, affinity, dock   take `--devices` and spread their jobs over the
#       list, one process per card and never more cards than jobs. Two design models
#       are one process on one card and refuse a list: `_wants_one_card`.
#   controller, worker                only have `--device_ids`.
#   train                             has `--chips`: a bare number is a count, a comma
#       makes it a list of ids. See `_grant_training` for why tt names the chips.
#   gen                               the deprecated alias for BoltzGen's own CLI. Its
#       `run` step takes `--device_ids` and splits the designs over the list (and
#       reads `--devices` as a count). Its `execute` step is one pipeline on one card
#       and gets the grant alone: `_names_chips`.
#   embed, saprot                     take `--devices` too, but run on ONE card unless
#       told otherwise, because a card costs ~9 s of start-up. tt does not widen that.
#   warmup                            has no chip option at all.
#
# None means "the grant alone": since tt-bio 0.45.2 an open that names no card leases a
# single free card *inside its grant*, so the run stays off a held chip without a flag.
_CHIP_FLAG: dict[str, str | None] = {
    "predict": "--devices",
    "design": "--devices",
    "affinity": "--devices",
    "dock": "--devices",
    "controller": "--device_ids",
    "worker": "--device_ids",
    "train": "--chips",
    "gen": "--device_ids",
    "embed": None,
    "saprot": None,
    "warmup": None,
}
_DEVICE_COMMANDS = frozenset(_CHIP_FLAG)
# The commands tt passes no chip option that still have one, for a hint to name.
_OWN_CHIP_FLAG = {"embed": "--devices", "saprot": "--devices"}

# The design models that are one process on one card. tt-bio refuses a chip list for
# them ("runs on one card per process") unless the run is several designs, which it
# farms out one worker per card.
_ONE_CARD_DESIGN_MODELS = ("pxdesign", "rfd4")
# rfd4 options only a local process honours: with one of these even a many-design run
# stays on one card. `--save_trajectory_every` is the same when it is not zero.
_RFD4_LOCAL_ONLY = frozenset(
    {
        "--lora",
        "--tsr_k",
        "--partial",
        "--partial_t_backbone",
        "--partial_t_latent",
        "--couple_partial_t",
        "--inverse_folding",
    }
)
# `tt-bio train` spellings that answer and exit without opening a device. (Its
# `--help-all` is help, and is answered before this is asked: `_HELP_FLAGS`.)
_TRAIN_NO_DEVICE = frozenset({"--dry-run", "--show-recipe", "--list-objectives"})
# The commands tt-bio refuses when nothing follows them: each needs an input. Typed
# bare, one of these should get tt-bio's usage text, not a chip grant and a compiler.
_NEEDS_INPUT = frozenset({"predict", "design", "embed", "affinity", "dock", "saprot"})
# The steps of BoltzGen's CLI (`gen`) that open a card; configure, download, check and
# merge do not.
_GEN_DEVICE_STEPS = ("run", "execute")
# BoltzGen's CLI is argparse, which takes any unambiguous beginning of an option. These
# are the ones it reads as `--device_ids` (`--device` could also be `--devices`).
_GEN_ID_FLAGS = ("--device_ids", "--device_id", "--device_i", "--device_")

# On a Galaxy tt-bio trains rfd4 on this many chips as one Ethernet mesh, whether
# `--mesh` asks for it or the chip count merely matches: `_opens_the_mesh`.
_GALAXY_CHIPS = 32
_MESH_SIZES = frozenset({4, 8, 16, 32})

# Set to anything: hand the terminal to tt-bio outright, as tt did before it stayed
# on as the parent. Nothing is relayed, respelled or explained. For the day the
# relay itself is the suspect.
EXEC_ENV = "TT_BIO_EXEC"

# tt-bio reads its grant from this and refuses a leased open outside the set. Training
# is where the grant does not reach. A multi-chip run gives each rank a grant of its
# own, so there the ids tt names in `--chips` are what keeps the run off a held chip.
# A Galaxy mesh run opens every chip and takes no lease, so tt does not start one while
# a chip is held.
GRANT_ENV = "TT_BIO_LEASE_CARDS"


def _runtime() -> str | None:
    """docker or podman, or None. Unlike the serving backends this never raises:
    a host with no container runtime has no containers holding chips either, which
    is a perfectly good answer, not an error."""
    return shutil.which("docker") or shutil.which("podman")


@dataclass(frozen=True)
class _Check:
    """What tt could find out about who holds the chips.

    `free` is None when that could not be determined, and `problem` then says why:
    "no_chips", "no_runtime", or what `chips.unreadable_because` reports ("denied",
    "unreachable", "failed") with the runtime's own words in `said`.

    None and [] are different answers and the callers treat them differently: None
    leaves tt-bio unconstrained (we have nothing trustworthy to say), [] is a
    definite 'every chip is busy' and stops the run.
    """

    free: list[int] | None
    problem: str | None = None
    runtime: str | None = None
    said: str | None = None

    def to_dict(self) -> dict:
        return {"runtime": self.runtime, "problem": self.problem, "said": self.said}


def _check_chips(appctx: AppContext, ids: list[int] | None = None) -> _Check:
    ids = chips.all_ids() if ids is None else ids
    if not ids:
        return _Check(None, "no_chips")
    runtime = _runtime()
    if runtime is None:
        return _Check(None, "no_runtime")
    free_now = chips.free(appctx.runner, runtime, ids)
    if free_now is not None:
        return _Check(free_now, runtime=runtime)
    problem, said = chips.unreadable_because(appctx.runner, runtime)
    return _Check(None, problem, runtime, said or None)


# What a run on a chip a served model holds does with tt-bio 0.49.0: the open waits on
# tt-metal's lock, which the container shares with the host, and tt-bio's watchdog ends
# the wait at ten minutes. Measured on a QuietBox 2; the served model was not disturbed.
_COLLISION = (
    "A run that lands on a held chip can sit at 0% for ten minutes before tt-bio gives "
    "up on the chip."
)


def _unguarded_words(check: _Check, *, happened: bool = False) -> tuple[str, str | None]:
    """When the chips could not be checked: the few words for `tt bio status`, and
    the sentences that say what it costs and how to fix it (None when there is
    nothing to fix: a machine with no container runtime has no served model either).
    `happened` is for a run that has just paid that cost, which needs no telling
    what it looks like.
    """
    name = Path(check.runtime).name if check.runtime else "docker"
    cost = (
        "tt cannot see which chips a served model holds, so `tt bio` does not keep a "
        "run off them."
    )
    if not happened:
        cost = f"{cost} {_COLLISION}"
    if check.problem == "denied":
        fix = (
            " Add yourself to the `docker` group (`sudo usermod -aG docker $USER`), "
            "then log out and in again."
            if name == "docker"
            else f" `{name} ps` has to work for this user."
        )
        return f"unknown: {name} refused the query (permission denied)", cost + fix
    if check.problem == "unreachable":
        # A rootless Docker is a user service, and Podman has no daemon of its own:
        # what is not answering there is the socket its user service listens on.
        start = {
            "docker": "`sudo systemctl start docker` starts it, or `systemctl --user "
            "start docker` for a rootless install;",
            "podman": "`systemctl --user start podman.socket` starts the socket it "
            "talks to;",
        }.get(name, f"Starting the service behind `{name}` fixes it;")
        return (
            f"unknown: the {name} service is not answering",
            f"{cost} {start} `{name} ps` shows whether it answers now.",
        )
    if check.problem == "failed":
        said = f" It said: {check.said}" if check.said else ""
        return f"unknown: the {name} query failed", f"{cost}{said}"
    if check.problem == "no_chips":
        return "unknown (no Tenstorrent chip to ask about)", None
    return "unknown (no container runtime to ask)", None


def _flag_value(args: list[str], *flags: str) -> str | None:
    """The value the user gave for any of `flags`, or None.

    The last one, because that is the one click acts on when an option is repeated,
    and a script that appends an override relies on it. Both `--devices 0,1` and
    `--devices=0,1` are honoured, because tt-bio's click parser takes either and a
    wrapper that only understood one would silently drop the user's choice and
    substitute its own.
    """
    found = None
    for index, arg in enumerate(args):
        for flag in flags:
            if arg == flag and index + 1 < len(args):
                found = args[index + 1]
            elif arg.startswith(f"{flag}="):
                found = arg.split("=", 1)[1]
    return found


def _as_int(text: str | None) -> int | None:
    """`text` as the number tt-bio reads it as, or None where tt-bio refuses it.

    Python's `int()`, because that is what click, argparse and tt-bio's own parsing
    of a chip list call: `+2` and ` 2 ` are two, and neither `two` nor `²` is a number.
    """
    if text is None:
        return None
    try:
        return int(text)
    except ValueError:
        return None


def _requested_devices(command: str | None, args: list[str]) -> str | None:
    """The chip ids the user named, as they typed them, or None."""
    if command == "train":
        value = _flag_value(args, "--chips")
        return value if value is not None and "," in value else None
    if command == "gen":
        return _flag_value(args, *_GEN_ID_FLAGS)
    if command == "warmup":
        return None  # no chip option to read: tt-bio refuses one by name
    return _flag_value(args, "--devices", "--device_ids")


def _requested_count(command: str | None, args: list[str]) -> int | None:
    """How many chips the user asked for without naming them, or None for no limit.

    A count is not an id: `--num_devices 2` means two chips, and reading it as "chip 2"
    grants a card the run never opens. Zero is tt-bio's spelling of "all of them".
    Training's count is `_training_chips`: it has a default, and no "all of them".
    """
    count = _as_int(_flag_value(args, "--devices" if command == "gen" else "--num_devices"))
    return count if count is not None and count > 0 else None


def _training_chips(args: list[str]) -> int | None:
    """How many chips a training run takes when it names none: `--chips N`, else one.

    None when tt-bio refuses the value (`--chips 0`, `--chips two`). The run is then
    forwarded as typed, so that tt-bio's message is the one the user reads.
    """
    value = _flag_value(args, "--chips")
    if value is None:
        return 1
    count = _as_int(value)
    return count if count is not None and count > 0 else None


def _wants_one_card(command: str | None, args: list[str]) -> bool:
    """Whether this run is one process on one card, so that a chip list is refused.

    Mirrors `tt-bio design` for pxdesign and rfd4: one design (their default) or an
    rfd4 run only a local process can do opens exactly one card. Wrong in the safe
    direction when in doubt: one chip where several would have been taken is slower,
    several where one is required does not start.
    """
    if command != "design" or _flag_value(args, "--model") not in _ONE_CARD_DESIGN_MODELS:
        return False
    designs = _as_int(_flag_value(args, "--num_designs"))
    if designs is None or designs < 2:
        return True
    if _flag_value(args, "--model") != "rfd4":
        return False
    trajectory = _flag_value(args, "--save_trajectory_every")
    if trajectory is not None and _as_int(trajectory) != 0:
        return True
    return any(arg.split("=", 1)[0] in _RFD4_LOCAL_ONLY for arg in args)


def _opens_a_card(command: str, args: list[str]) -> bool:
    """Whether this invocation opens a card itself, and so needs a grant.

    These spellings of a device command do not: work submitted to a running controller
    (which is the process holding the chips, so "every chip is busy" is the normal
    state, not a reason to refuse), a CPU or GPU run, a controller with no workers of
    its own, a dock that only writes the seed conformer, the training flags that
    answer and exit, and the BoltzGen steps that only prepare or check. Nor does a
    command typed with nothing after it that needs an input (a usage error in
    tt-bio): that prints and exits. A request for help never gets this far: every
    command routes one around its usage event first (`_answer`).
    """
    if command not in _DEVICE_COMMANDS:
        return False
    if command == "gen" and (not args or args[0] not in _GEN_DEVICE_STEPS):
        return False
    if command in _NEEDS_INPUT and not args:
        return False
    # tt-bio tests the value for truth, so `--controller ""` (an unset variable in a
    # script) is a local run that opens cards, not a submission. BoltzGen's `execute`
    # accepts the option and never reads it: it opens a card whatever the value.
    submits = not (command == "gen" and args[0] == "execute")
    if submits and _flag_value(args, "--controller"):
        return False
    if _flag_value(args, "--accelerator") in ("cpu", "gpu"):
        return False
    if command == "controller" and "--no-local-workers" in args:
        return False
    if command == "dock" and "--no_model" in args:
        return False
    if command == "train" and any(arg.split("=", 1)[0] in _TRAIN_NO_DEVICE for arg in args):
        return False
    return True


def _names_chips(command: str | None, args: list[str]) -> bool:
    """Whether tt passes this run a chip option, or leaves it to pick inside its grant.

    BoltzGen's `execute` is the exception among the commands that have one. All it does
    with `--device_ids` is make every chip in the list visible to ttnn, which brings
    them all up and leases them all for a pipeline that computes on one.
    """
    if command is None or _CHIP_FLAG.get(command) is None:
        return False
    return command != "gen" or args[:1] == ["run"]


def _parse_ids(value: str) -> list[int] | None:
    """`0,2` → [0, 2], and training's `2,` → [2], read the way tt-bio reads them.

    None when it is not a list of chip ids. tt-bio refuses most such values, but not
    every one (BoltzGen's `execute` hands whatever it was given to ttnn, which also
    takes a PCI address), so the caller keeps the grant on.
    """
    ids = [_as_int(part) for part in value.split(",") if part.strip()]
    if not ids or any(chip is None for chip in ids):
        return None
    return [chip for chip in ids if chip is not None]


def _listed(ids: list[int]) -> str:
    return ",".join(str(chip) for chip in ids)


def _chip_argv(command: str | None, chosen: list[int]) -> list[str]:
    """The option that tells `command` to use exactly `chosen`, in its own spelling.
    Empty when the command has no chip option, or there is nothing to name."""
    flag = (_CHIP_FLAG.get(command) or _OWN_CHIP_FLAG.get(command)) if command else None
    if flag is None or not chosen:
        return []
    value = _listed(chosen)
    if command == "train" and len(chosen) == 1:
        # A bare number is a count there. The comma is what makes it an id.
        value += ","
    return [flag, value]


def _chip_word(ids: list[int]) -> str:
    return f"chip {ids[0]}" if len(ids) == 1 else f"chips {_listed(ids)}"


def _in_use(held: list[int]) -> str:
    return f"{_chip_word(held)} {'is' if len(held) == 1 else 'are'} in use"


def _who_has(held: list[int], leased: set[int]) -> str:
    """`held` and what kind of thing has each: "chip 2 is in use by a running container".

    tt knows two kinds of holder and they are freed differently: a container (a served
    model, usually) and another tt-bio run, which is whoever holds tt-bio's lease.
    """
    runs = [chip for chip in held if chip in leased]
    containers = [chip for chip in held if chip not in leased]
    if runs and containers:
        return (
            f"{_in_use(held)}: {_chip_word(containers)} by a running container, "
            f"{_chip_word(runs)} by another tt-bio run"
        )
    return f"{_in_use(held)} by {'another tt-bio run' if runs else 'a running container'}"


def _how_to_free(held: list[int], leased: set[int]) -> str:
    """What frees the chips in `held`, by the kind of thing holding them."""
    said = []
    if any(chip not in leased for chip in held):
        said.append(
            "`tt model ps` shows what is running, and `tt model stop <model>` frees its chips."
        )
    if any(chip in leased for chip in held):
        said.append(
            "A tt-bio run frees its chips when it ends; `tt bio status` shows which are free."
        )
    return " ".join(said)


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:] + "."


def _busy_error(
    held: list[int], free_now: list[int], *, instead: list[str] | None = None
) -> TTError:
    """A chip this run needs is in use. `instead` is a chip option that would run."""
    held = sorted(held)
    leased = chips.leased(held)
    if any(chip not in leased for chip in held):
        why = (
            "tt-bio opens a card directly, and a container that holds one does not take "
            "tt-bio's lease, so this run would collide with it instead of waiting for it."
        )
    else:
        why = (
            "tt-bio waits for a chip another run has open (two minutes, unless "
            "`TT_BIO_LEASE_TIMEOUT` says otherwise) and then gives up, so tt does not "
            "start a run on one."
        )
    next_step = _how_to_free(held, leased)
    if instead:
        chosen = "a free chip" if "," not in instead[-1].rstrip(",") else "free chips"
        next_step += f" Or re-run on {chosen}: `{' '.join(instead)}`."
    return TTError(
        _sentence(_who_has(held, leased)),
        why=why,
        next_step=next_step,
        exit_code=ExitCode.TOOL_FAILED,
        reason="bio.device.in_use",
        details={"held": held, "held_by_tt_bio": sorted(leased), "free": free_now},
    )


def _no_such_chip_error(missing: list[int], present: list[int]) -> TTError:
    """The user named a chip this machine does not have. Not "in use": nothing has it."""
    there = f"it has {_chip_word(present)}" if present else "it has none"
    missing = sorted(set(missing))
    return TTError(
        f"There {'is' if len(missing) == 1 else 'are'} no {_chip_word(missing)} on this "
        f"machine: {there}.",
        next_step="`tt bio status` shows the chips and which are free.",
        exit_code=ExitCode.USAGE,
        reason="bio.device.no_such_chip",
        details={"missing": missing, "present": present},
    )


def _instead(
    command: str | None, args: list[str], wanted: list[int], free_now: list[int]
) -> list[str]:
    """The chip option for the same run on chips that are free.

    As many chips as were asked for, keeping the ones that are free: a hint that
    changed the size of the run would change the run (a one-card embed into a
    fan-out, a two-chip training into a three-chip one), and a one-card design is
    refused a list. Fewer when fewer are free.
    """
    size = 1 if _wants_one_card(command, args) else len(set(wanted))
    keep = [chip for chip in dict.fromkeys(wanted) if chip in free_now]
    rest = [chip for chip in free_now if chip not in keep]
    return _chip_argv(command, sorted((keep + rest)[:size]))


def _free_count(free_now: list[int]) -> str:
    return f"{len(free_now)} {'is' if len(free_now) == 1 else 'are'} free"


def _too_few_error(count: int, free_now: list[int], present: list[int]) -> TTError:
    """A training run asked for more chips than are free. Not shrunk: see below."""
    held = [chip for chip in present if chip not in free_now]
    leased = chips.leased(held)
    details = {"asked": count, "free": free_now, "held": held}
    if count > len(present):
        fits = f"Re-run with `--chips {len(present)}` or fewer."
        if held:
            # Naming the machine's size here would point at a count refused next.
            fits = (
                f"{_sentence(_free_count(free_now) + ' now (' + _in_use(held) + ')')} "
                f"Re-run with `--chips {len(free_now)}`"
                + (" or fewer." if len(free_now) > 1 else ".")
            )
        return TTError(
            f"This training run asks for {count} chips and this machine has {len(present)}.",
            next_step=fits,
            exit_code=ExitCode.USAGE,
            reason="bio.device.too_few",
            details=details,
        )
    return TTError(
        f"This training run asks for {count} chips and {_free_count(free_now)}: "
        f"{_in_use(held)}.",
        why="Training on fewer chips is a different run (the batch is one sample per chip "
        "unless `--global-batch` fixes it), so tt does not shrink it.",
        next_step=f"{_how_to_free(held, leased)} Or train on the free "
        f"chip{'s' if len(free_now) > 1 else ''}: `{' '.join(_chip_argv('train', free_now))}`.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="bio.device.too_few",
        details=details,
    )


def _opens_the_mesh(args: list[str], size: int | None, present: list[int]) -> bool:
    """Whether tt-bio runs this training as a Galaxy mesh.

    A mesh run opens the whole mesh, whatever `--chips` names, and takes no lease
    (`tt_bio/train/mesh_dp.py`), so neither the ids tt passes nor the grant keeps it
    off a chip in use. `--mesh` asks for one. On a Galaxy tt-bio also picks one itself
    for an rfd4 run whose size is a mesh's (`rfd4_tier0.resolve_execution`), unless the
    run is told not to keep its state on the device. Read from tt-bio 0.49.0's source:
    there was no Galaxy to try it on.
    """
    if _flag_value(args, "--mesh") is not None:
        return True
    return (
        len(present) >= _GALAXY_CHIPS
        and size in _MESH_SIZES
        and _flag_value(args, "--model") == "rfd4"
        and "--no-resident" not in args
        and _flag_value(args, "--optimizer") != "adamw"
    )


def _mesh_error(args: list[str], held: list[int]) -> TTError:
    """A Galaxy mesh training run cannot be kept off the chips that are in use."""
    leased = chips.leased(held)
    next_step = _how_to_free(held, leased)
    if _flag_value(args, "--mesh") is None:
        next_step += (
            " With `--no-resident` or `--optimizer adamw` tt-bio trains one process per "
            "chip instead, and tt can name chips that are free."
        )
    return TTError(
        f"This training run is a mesh run, which opens every chip, and {_who_has(held, leased)}.",
        why="tt-bio opens the whole Galaxy mesh for it, whichever chips `--chips` names, "
        "and without the lease that would keep it off a chip in use.",
        next_step=next_step,
        exit_code=ExitCode.TOOL_FAILED,
        reason="bio.device.in_use",
        details={"held": held, "held_by_tt_bio": sorted(leased), "mesh": True},
    )


def _chips_note(
    chosen: list[int],
    free_now: list[int],
    present: list[int],
    *,
    count: int | None = None,
    picks_one: bool = False,
    session: bool = False,
) -> str:
    """The line that says which chips a run was given, and why not the others."""
    listed = _listed(chosen)
    if session:
        text = f"Chip{'s' if len(chosen) > 1 else ''} for this notebook: {listed}"
    elif len(chosen) == 1:
        text = f"Running on chip {listed}"
    elif picks_one:
        # tt-bio picks inside the grant; saying it runs on all of them would be wrong.
        text = f"Running on one of chips {listed}"
    else:
        # A list for tt-bio to place jobs on. It uses as many as it has jobs.
        text = f"Chips for this run: {listed}"
    held = [chip for chip in present if chip not in free_now]
    why = _in_use(held) if held else ""
    if count is not None and len(chosen) < count:
        if not held:
            why = f"this machine has {len(present)}, not the {count} asked for"
        elif count > len(present):
            why = (
                f"{len(chosen)} of the {count} asked for; this machine has "
                f"{len(present)} and {why}"
            )
        else:
            why = f"{len(chosen)} of the {count} asked for; {why}"
    return f"{text} — {why}." if why else f"{text}."


def _grant_training(
    appctx: AppContext, args: list[str], free_now: list[int], present: list[int]
) -> tuple[list[str], dict[str, str]]:
    """The grant for `tt-bio train` when the user named no chips.

    A count gives tt-bio "no way to avoid the busy chips" (its own words): it takes the
    first N on the box, and the default of one is chip 0. The grant does not stop a
    multi-chip run, because each rank is started with a grant of its own (its own chip
    for rfd4, the run's chips for OpenFold3). So when a chip is held, tt names the
    chips in the id form, which a training run that is not a mesh run obeys.
    """
    count = _training_chips(args)
    everything = {GRANT_ENV: _listed(free_now)}
    if count is None:
        return args, everything
    if count > len(free_now):
        raise _too_few_error(count, free_now, present)
    if len(free_now) == len(present):
        # Nothing is held, so tt-bio's own pick is safe, and better informed than a
        # pick made here: on a Galaxy it spreads the ranks over the PCIe root complexes.
        appctx.output.ui.note("Every chip is free; tt-bio picks which to train on.")
        return args, everything
    chosen = free_now[:count]
    appctx.output.ui.note(_chips_note(chosen, free_now, present))
    # After the user's own `--chips N`: click acts on the last one.
    return [*args, *_chip_argv("train", chosen)], {GRANT_ENV: _listed(chosen)}


def _and(items: list[str]) -> str:
    return items[0] if len(items) == 1 else f"{', '.join(items[:-1])} and {items[-1]}"


def _held_by_the_controller(
    appctx: AppContext, err: TTError, command: str | None, args: list[str]
) -> None:
    """Say so when chips a run could not have belong to controllers `tt serve`
    started. A controller holds tt-bio's lease like any run, but it does not end
    by itself, and unlike any run it will take this one's work."""
    from ..backends.bio import serving

    held = set(err.details.get("held") or [])
    holders = [c for c in serving.all_running(appctx.paths) if held & set(c.chips)]
    if not holders:
        return
    theirs = sorted(held & {chip for c in holders for chip in c.chips})
    one = len(holders) == 1
    started = _and([f"`tt serve {c.model}`" for c in holders])
    stop = (
        f"`tt model stop {holders[0].model}` stops it and frees them."
        if one
        else "`tt model stop <name>` stops one and frees its chips."
    )
    # Which URL takes the work: the only one, or each with the name it has.
    where = (
        f"`--controller {holders[0].url}`"
        if one
        else "`--controller <url>` with one of "
        + _and([f"{c.url} ({c.model})" for c in holders])
    )
    takes_work = command == "controller" or (
        command in catalogue.CONTROLLER_VERBS and not _flag_value(args, "--controller")
    )
    err.details["controller"] = holders[0].url
    err.details["controllers"] = [c.url for c in holders]
    if set(theirs) != held:
        # Something else has the rest (a served container, a plain run), and what
        # is already said about those stands. Add what is different about these.
        chips_ = f"Chip{'s' if len(theirs) != 1 else ''} {_listed(theirs)}"
        extra = (
            f"{chips_} {'are' if len(theirs) != 1 else 'is'} held by tt-bio's "
            f"controller{'' if one else 's'} ({started}), which "
            f"{'does' if one else 'do'} not end by "
            f"{'itself' if one else 'themselves'}: {stop}"
        )
        if takes_work:
            extra += (
                f" A controller takes work for any tt-bio model: add {where} to the "
                "`tt bio` command."
            )
        err.next_step = f"{err.next_step or ''} {extra}".strip()
        return
    err.what = (
        f"{_sentence(_in_use(sorted(held)))[:-1]} by tt-bio's "
        f"controller{'' if one else 's'}, which {started} started."
    )
    err.why = (
        f"A controller keeps its chips open until it is stopped, so "
        f"{'another server' if command == 'controller' else 'a run that opens a chip itself'} "
        "cannot have one of them."
    )
    if command == "controller":
        # `tt serve` for another model: one that is up will run its jobs too.
        err.next_step = (
            f"{stop[0].upper()}{stop[1:]} Or use what is running: a controller takes "
            f"work for any tt-bio model, so add {where} to the `tt bio` command."
        )
    elif takes_work:
        err.next_step = f"Send this run to it by adding {where}. Or {stop}"
    else:
        err.next_step = stop[0].upper() + stop[1:]


def _grant(
    appctx: AppContext,
    args: list[str],
    *,
    command: str | None = None,
    require_free: bool = True,
) -> tuple[list[str], dict[str, str]]:
    """`_grant_chips`, with a busy chip explained when the controller has it."""
    try:
        return _grant_chips(appctx, args, command=command, require_free=require_free)
    except TTError as err:
        if err.reason == "bio.device.in_use":
            _held_by_the_controller(appctx, err, command, args)
        raise


def _grant_chips(
    appctx: AppContext,
    args: list[str],
    *,
    command: str | None = None,
    require_free: bool = True,
) -> tuple[list[str], dict[str, str]]:
    """Resolve the chip grant for a device-opening run.

    Returns the argv to forward and the environment to add. Either may be empty:
    an unconstrained run is a legitimate outcome (no cards, no runtime), not a
    failure, and tt-bio is perfectly usable without tt's help.

    `command` picks how the chips are spelled for tt-bio (`_CHIP_FLAG`). None is a
    session rather than a single run (the notebook): the grant alone, no flag.
    """
    present = chips.all_ids()
    check = _check_chips(appctx, present)
    free_now = check.free
    if free_now is None:
        _cell, cost = _unguarded_words(check)
        if cost and check.problem != "no_runtime":
            # Said before the run, not only in `tt bio status`: this is the moment
            # a fold can land on a chip a model is using.
            appctx.output.warn(_plain(cost))
        return args, {}
    held_now = [chip for chip in present if chip not in free_now]

    # An empty value is no value: tt-bio tests it for truth and then takes every card
    # from 0 up, so `--devices "$CHIPS"` with the variable unset is not a choice of
    # chips. tt names them as if the option were not there; the last one given counts.
    requested = _requested_devices(command, args) or None
    wanted = _parse_ids(requested) if requested is not None else None
    if command == "train" and held_now:
        size = len(set(wanted)) if wanted is not None else _training_chips(args)
        if _opens_the_mesh(args, size, present):
            raise _mesh_error(args, held_now)

    if requested is not None:
        if wanted is None:
            # Not a list of chip ids as far as tt can tell, so it is forwarded as
            # typed. Whatever tt-bio makes of it, the grant keeps the open on chips
            # that are free.
            if not free_now:
                raise _busy_error(present, [])
            return args, {GRANT_ENV: _listed(free_now)}
        missing = [chip for chip in wanted if chip not in present]
        if missing:
            raise _no_such_chip_error(missing, present)
        held = [chip for chip in wanted if chip not in free_now]
        if held and command == "train" and 0 < len(free_now) < len(set(wanted)):
            raise _too_few_error(len(set(wanted)), free_now, present)
        if held:
            raise _busy_error(held, free_now, instead=_instead(command, args, wanted, free_now))
        # The user's choice is already free: grant exactly that, no wider.
        return args, {GRANT_ENV: _listed(list(dict.fromkeys(wanted)))}

    if not free_now:
        if require_free:
            raise _busy_error(present, [])
        # A long-lived session (the notebook) is not a single job: it is worth opening
        # with nothing free, to read it, edit a sequence or look at an earlier result,
        # and a chip may come free while it is open. The fold cell fails honestly on
        # tt-bio's own lease if one never does.
        appctx.output.warn(
            "Every chip is in use, so a fold will not run yet — "
            "`tt model ps` shows what is holding them."
        )
        # Deliberately no grant: tt-bio reads an *empty* TT_BIO_LEASE_CARDS as
        # unbounded, so writing "" here would hand over the whole box.
        return args, {}

    if command == "train":
        return _grant_training(appctx, args, free_now, present)

    names_chips = _names_chips(command, args)
    chosen, count = free_now, None
    if names_chips and _wants_one_card(command, args):
        chosen = free_now[:1]
    elif names_chips:
        # A count names no chips, so tt names them: tt-bio would otherwise take the
        # first N on the box whether or not something is holding them.
        count = _requested_count(command, args)
        if count is not None:
            chosen = free_now[:count]
    spelled = _chip_argv(command, chosen) if names_chips else []
    appctx.output.ui.note(
        _chips_note(
            chosen,
            free_now,
            present,
            count=count,
            picks_one=not spelled,
            session=command is None,
        )
    )
    return [*args, *spelled], {GRANT_ENV: _listed(chosen)}


def _ready_compiler(appctx: AppContext, binary: Path, *, session: bool = False) -> None:
    """Before a run that opens a card: the compiler its kernels are built with.

    Usually a no-op. The first time (and after tt-bio is reinstalled, or the pin
    moves to a ttnn built with another release) it fetches or re-links tt's copy;
    when the run would die inside the compiler, it stops here with the reason,
    instead of ~80 lines of traceback from inside the kernel build a few seconds in.

    `session` is the notebook: worth opening with the compiler still to fix, as it
    is with no chip free, so the problem is said and the notebook opens.
    """
    if not chips.all_ids():
        # No card, so nothing will be compiled: tt-bio's own "no devices" is the
        # error to show, not a download in front of it.
        return
    try:
        compiler.ensure(appctx.paths, binary, ui=appctx.output.ui, offline=appctx.offline)
    except TTError as err:
        if not session:
            raise
        appctx.output.warn(
            _plain(compiler.in_a_line(err))
            + " Until that is fixed, a fold from the notebook will not get past the compiler."
        )


def _plain(text: str) -> str:
    """`text` for `output.warn`, which reads markup: a path is not markup."""
    from rich.markup import escape

    return escape(text)


def _preflight_compiler(appctx: AppContext, binary: Path, args: list[str]) -> None:
    """`preflight` asks "can this machine run it right now?", and tt-bio cannot answer
    for the compiler, because keeping it is tt's job. So tt answers that part:
    `--download` means "fetch what is missing", which includes the compiler (the
    same word on `weights` gets the same); a plain check says what the first run
    will do, and changes nothing.

    None of these opens a card, so nothing here stops one: a compiler tt cannot
    set up is said, and tt-bio's own check or download goes ahead.
    """
    if not chips.all_ids():
        return
    if "--download" in args:
        try:
            compiler.ensure(
                appctx.paths, binary, ui=appctx.output.ui, offline=appctx.offline, ahead=True
            )
        except TTError as err:
            state = compiler.inspect(appctx.paths, binary)
            appctx.output.warn(_plain(compiler.in_a_line(err, state)))
        return
    state = compiler.inspect(appctx.paths, binary)
    summary, advice = _compiler_summary(state, compiler.managed(appctx.paths, binary))
    if advice:
        appctx.output.ui.note(f"Compiler: {summary}. {advice}")


def _compiler_summary(state: compiler.State, managed: bool = True) -> tuple[str, str | None]:
    """What a fold would compile with, in a few words, and the one thing to know or
    do when that is not a safe copy of the release tt-bio needs (else None).

    `managed` is whether tt installed this tt-bio: tt repairs its own before a run,
    and changes someone else's only when asked.
    """
    if not state.known:
        return f"not checked ({state.why or 'tt cannot read this tt-bio'})", None
    need = f"SFPI {state.required}"
    needs = f"tt-bio needs {need}"
    have = f"SFPI {state.version}" if state.version else None
    fetch = (
        f"tt puts its own copy of {need} in place before the next run that opens a card, "
        f"or now with `{compiler.REPAIR_COMMAND}`."
        if managed
        else f"`{compiler.REPAIR_COMMAND}` links tt's own copy of {need} into this "
        "environment; tt does not change a tt-bio it did not install unless asked."
    )
    if state.source == "private":
        if state.ok:
            return f"{need} (tt's own copy)", None
        return f"tt's copy is {have or 'incomplete'}, {needs}", fetch
    if state.source == "bundled":
        if state.ok:
            return f"{need} (inside tt-bio's environment)", None
        if state.unverified:
            return "inside tt-bio's environment, version not stated", None
        return (
            f"{have} inside tt-bio's environment, {needs}",
            f"Remove {state.path}, then run `{compiler.REPAIR_COMMAND}`.",
        )
    if state.source == "linked":
        # A link to a compiler tt does not keep: made by hand, by tt-bio's own
        # installer, or by a tt with another data directory.
        if state.ok:
            return f"{need} (linked, not tt's copy)", None
        if state.unverified:
            # Short, because it is a table cell; the sentence under the table has the rest.
            return (
                "linked, not tt's copy, version not stated",
                f"{needs}. `{compiler.REPAIR_COMMAND}` replaces the link with tt's own copy.",
            )
        return f"linked to {have}, {needs}", fetch
    if state.source == "system":
        if state.ok:
            return (
                f"{need} (system package)",
                f"The system package matches today, and `tt update` changes it. {fetch}",
            )
        if state.unverified:
            # tt cannot call it wrong, so a run is not stopped over it.
            return "system compiler, version not stated", f"{needs}. {fetch}"
        return f"system has {have}, {needs}", fetch
    return f"none found, {needs}", fetch


# The options of `tt bio install-deps`, for the spelling that goes through `tt bio run`.
_INSTALL_DEPS_FLAGS = {
    "--force": "force",
    "--json": "json",
    "--quiet": "quiet",
    "-q": "quiet",
    "--verbose": "verbose",
    "-v": "verbose",
    "--no-color": "no_color",
}


def _install_deps(appctx: AppContext, *, force: bool = False) -> None:
    """What `tt bio install-deps` and `tt bio run install-deps` both do."""
    from rich.text import Text

    binary = appctx.registry.ensure(TOOL, offline=appctx.offline)
    before = compiler.inspect(appctx.paths, binary)
    state = compiler.ensure(
        appctx.paths,
        binary,
        ui=appctx.output.ui,
        offline=appctx.offline,
        explicit=True,
        force=force,
    )
    if not state.known:
        # Nothing tt can check, so nothing it set up. The way on depends on why.
        why = state.why or "tt cannot read this tt-bio's environment"
        raise TTError(
            "tt did not set up a compiler for this tt-bio.",
            why=f"{binary}: {why}.",
            next_step=state.fix or "`tt bio status` shows which tt-bio tt runs.",
            exit_code=ExitCode.UNSUPPORTED,
            reason="bio.compiler.not_checked",
            details={"tool": TOOL, "path": str(binary), "required": state.required},
        )
    summary, _advice = _compiler_summary(state, compiler.managed(appctx.paths, binary))
    # A link to someone's compiler that `--force` replaced with tt's copy.
    replaced = before.source == "linked" and state.source == "private" and before.path
    payload = {
        "tool": {"name": TOOL, "path": str(binary)},
        "compiler": {**state.to_dict(), "summary": summary},
        "replaced_link_to": str(replaced) if replaced else None,
    }

    def render(data: dict) -> Text:
        found = data["compiler"]
        if found["source"] == "private":
            said = f"The compiler tt-bio needs is in place: {found['summary']}, at {found['path']}."
            if data["replaced_link_to"]:
                said += (
                    f" It takes the place of a link to {data['replaced_link_to']}, "
                    "which is untouched."
                )
        else:
            have = f"SFPI {found['version']}" if found["version"] else "version not stated"
            if found["source"] == "bundled":
                # A compiler in a real directory inside the ttnn package: ttnn uses
                # that one whatever tt links, so there was nothing for tt to set up.
                said = (
                    f"tt-bio's environment has a compiler of its own ({have}), at "
                    f"{found['path']}. ttnn uses that one whatever tt links, so tt left it "
                    "as it is" + (" and fetched nothing." if force else ".")
                )
            else:
                said = (
                    f"tt-bio's environment is linked to a compiler tt does not keep ({have}), "
                    f"at {found['path']}. tt left it as it is; `--force` replaces the link "
                    "with tt's own copy."
                )
        # Text, not a str: a path is not markup, and must not be folded as if it were.
        return Text(f"{said} Nothing system-wide was changed.")

    appctx.output.emit(payload, renderer=render)


def _jupyter_beside(appctx: AppContext, binary: Path) -> Path | None:
    """Where the notebook server is, given where tt-bio is. None if it is not there.

    Two layouts, and which one applies is decided by where tt-bio came from rather
    than by which file happens to exist first.

    **tt installed it.** `uv tool install --with` puts jupyterlab *in* the tool's
    venv without linking its entry points into UV_TOOL_BIN_DIR, so only `tt-bio` is
    symlinked out and `jupyter` stays in the venv's own bin. The venv is the only
    place to look -- and `beside the binary` is emphatically not it: `ensure` hands
    back the symlink in tt's one tool bin directory, where every tool tt installs is
    linked, `tt launch jupyter`'s included. That `jupyter` is a different venv with
    neither tt_bio nor py3Dmol in it, so a notebook started from it fails on the two
    cells that matter -- the fold and the structure.

    **The user owns it** (TT_TOOL_BIN_TT_BIO, or a config override). Then there is no
    managed venv to read and `jupyter` is wherever their tt-bio is.
    """
    managed = appctx.paths.tools_dir / TOOL
    here = Path(binary).parent
    tt_installed = here == appctx.paths.tool_bin_dir or (
        managed.exists() and Path(binary).resolve().is_relative_to(managed.resolve())
    )
    if tt_installed:
        jupyter = managed / "bin" / "jupyter"
        return jupyter if jupyter.exists() else None
    beside = here / "jupyter"
    return beside if beside.exists() else None


def _asks_for_help(args: list[str]) -> bool:
    return any(flag in args for flag in _HELP_FLAGS)


# The tt-bio commands that are a group of steps, each step with a page of its own.
_STEPPED = frozenset({"gen"})


def _help_argv(command: str, args: list[str]) -> list[str]:
    """What tt-bio is asked for the help of `command`: the name of the page, and a
    help flag. Never the rest of the line the user typed.

    A help page does not depend on the other arguments, and passing them on is not
    safe. click gives a value-taking option the next word whatever it looks like, so
    `tt bio predict target.yaml --out_dir --help` is a fold into a directory named
    `--help`, not a question. tt has read it as a question by then, so it would run
    with no chip check and its output hidden behind the spinner.
    """
    steps = []
    if command in _STEPPED:
        for arg in args:
            if arg.startswith("-"):
                break
            steps.append(arg)
    # `--help-all` is a page of its own (`train` has it). `-h` is tt's habit, and not
    # a spelling every tt-bio command answers to, so it is never passed on.
    return [command, *steps, "--help-all" if "--help-all" in args else "--help"]


def _answer(ctx: typer.Context, show: Callable[[AppContext], None]) -> None:
    """Answer a request for help.

    Outside `handle_tt_errors` on purpose, the way Typer's own `--help` is: a
    question about a command is not a use of it, so it is not counted as one in the
    usage statistics and no update notice follows it. An error is still rendered the
    way tt renders errors.
    """
    appctx = get_app_context(ctx)
    try:
        show(appctx)
    except TTError as err:
        render_error(err, appctx.output)
        raise typer.Exit(int(err.exit_code)) from err


def _columns() -> int:
    return shutil.get_terminal_size().columns


def _help_chips(command: str, args: list[str]) -> tuple[str | None, bool]:
    """(chip option, opens a card) for the help page that was asked for. BoltzGen's
    CLI (`gen`) is a page per step, and only two of its steps open a card."""
    if command != "gen":
        return _CHIP_FLAG.get(command), command in _DEVICE_COMMANDS
    step = next((arg for arg in args if not arg.startswith("-")), None)
    if step == "run":
        return _CHIP_FLAG["gen"], True
    return None, step == "execute"


# ttnn reports what it leaked when the interpreter exits, after anything tt-bio said.
_LEAK_REPORT = "nanobind: leaked"
# click's `Error: ...` and argparse's `prog: error: ...`.
_ERROR_LINE = re.compile(r"^\s*(?:\S+: )?error:", re.IGNORECASE)
_DEPRECATION = re.compile(r"^Deprecation warning:.*$", re.MULTILINE)


def _own_words(stderr: str) -> list[str]:
    """What tt-bio itself wrote to stderr, line by line, without ttnn's leak report."""
    return [line.strip() for line in stderr.split(_LEAK_REPORT, 1)[0].splitlines() if line.strip()]


def _no_help(
    command: str, spelling: str, result, behind: tuple[str, str] | None
) -> TTError:
    """tt-bio was asked for help and did not give it: say why, in its words."""
    said = _own_words(result.stderr) or _own_words(result.stdout)
    errors = [line for line in said if _ERROR_LINE.match(line)]
    why = as_tt((errors or said)[-1], _NAMED) if said else None
    details = {"tool": TOOL, "command": command, "returncode": result.returncode}
    no_such_command = bool(why) and "No such command" in why
    if no_such_command and behind and command in UPSTREAM_COMMANDS:
        # Only for a command the pinned tt-bio is known to have. A typo is a typo in
        # every version, and sending it to a 7 GB install helps nobody.
        installed, pinned = behind
        return TTError(
            f"tt-bio {installed}, the version installed, has no `{command}` command.",
            why=f"The next run installs tt-bio {pinned}; this help was asked of the old one.",
            next_step="`tt bio install-deps` installs it now. Then ask again.",
            exit_code=ExitCode.TOOL_MISSING,
            reason="bio.help.behind_pin",
            details={**details, "installed": installed, "pinned": pinned},
        )
    if result.returncode == 2:
        # click's usage error. tt asks for the page and nothing else (`_help_argv`),
        # so what is left is a command this tt-bio does not have.
        return TTError(
            f"tt-bio could not show help for `{command}`.",
            why=why,
            next_step="`tt bio run --help` lists tt-bio's commands."
            if no_such_command
            else f"`tt bio {spelling} --help` on its own lists the command's options.",
            exit_code=ExitCode.USAGE,
            reason="bio.help.unavailable",
            details=details,
        )
    return TTError(
        f"tt-bio did not answer when asked for the help of `{command}`.",
        why=why or "It printed nothing.",
        next_step="`tt bio status` shows which tt-bio this is and whether it is whole.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="bio.help.failed",
        details=details,
    )


def _show_help(appctx: AppContext, command: str, args: list[str]) -> None:
    """Print tt-bio's help for `command`, in tt's spelling, with tt's notes under it.

    Asked of the installed tt-bio rather than kept in tt, so the options are a real
    tt-bio's and never a copy that went stale. Nothing is installed and no chip is
    claimed to answer a question. Before tt-bio is on the machine this says so, and
    how to change that. When the installed tt-bio is not the one the next run will
    install (tt's pin has moved since), the help says whose options these are.
    """
    width = bio_help.text_width(_columns())
    chip_flag, opens_a_card = _help_chips(command, args)
    spelling = command if command in _NAMED else f"run {command}"
    try:
        binary = appctx.registry.resolve(TOOL)
    except TTError as err:
        # Only "it is not installed" is answered with the stub. A broken manifest or
        # an unreadable tool directory is a different problem, and saying "run
        # install-deps" would send someone to a command that cannot work either.
        if err.exit_code != ExitCode.TOOL_MISSING:
            raise
        if command not in UPSTREAM_COMMANDS:
            raise TTError(
                f"tt knows no tt-bio command named `{command}`.",
                why="tt-bio is not installed yet, so it cannot be asked whether it has one.",
                next_step="`tt bio install-deps` installs tt-bio (about 7 GB). "
                "`tt bio run --help` then lists its commands.",
                exit_code=ExitCode.USAGE,
                reason="bio.help.unknown_command",
                details={"tool": TOOL, "command": command},
            ) from None
        added = bio_help.notes(command, chip_flag=chip_flag, opens_a_card=opens_a_card, width=width)
        stub = bio_help.not_installed(spelling, _FORWARDED.get(command), width=width)
        typer.echo(bio_help.compose(stub, added))
        return
    behind = appctx.registry.behind_pin(TOOL)
    added = bio_help.notes(
        command, chip_flag=chip_flag, opens_a_card=opens_a_card, behind=behind, width=width
    )
    with appctx.output.ui.activity(f"Asking tt-bio for the options of `{command}`"):
        result = appctx.runner.capture(
            [str(binary), *_help_argv(command, args)],
            check=False,
            timeout=120,
            tool=TOOL,
            # tt-bio writes to a pipe here, so it cannot see how wide the terminal is.
            env={**os.environ, "COLUMNS": str(_columns())},
        )
    if result.returncode != 0 or not result.stdout.strip():
        raise _no_help(command, spelling, result, behind)
    text = as_tt(result.stdout, _NAMED)
    if command == "gen":
        text = bio_help.as_run_gen(text)
    notice = _DEPRECATION.search(result.stderr.split(_LEAK_REPORT, 1)[0])
    if notice:
        # tt-bio says this on stderr, where the capture would lose it. One write with
        # the page under it, so that a reader such as `| head` closing the pipe early
        # does not make tt exit non-zero on a page it printed in full.
        text = as_tt(notice[0], _NAMED) + "\n\n" + text
    typer.echo(bio_help.compose(text, added))


def _show_run_help(appctx: AppContext, ctx: typer.Context) -> None:
    """Help for `tt bio run` itself. The escape hatch is only useful to someone who
    can see what is behind it, so tt-bio's own list of commands goes underneath."""
    width = bio_help.text_width(_columns())
    # tt-bio is located before the page is printed, so that an error about the tool
    # directory is the whole of the output and not a second half of it (`--json` has
    # to parse).
    try:
        binary = appctx.registry.resolve(TOOL)
    except TTError as err:
        if err.exit_code != ExitCode.TOOL_MISSING:
            raise
        typer.echo(ctx.get_help())
        typer.echo(
            textwrap.fill(
                "tt-bio is not installed yet, so its commands cannot be listed here. "
                "`tt bio install-deps` installs it.",
                width=width,
            )
        )
        return
    behind = appctx.registry.behind_pin(TOOL)
    typer.echo(ctx.get_help())
    listing = None
    try:
        with appctx.output.ui.activity("Asking tt-bio for its commands"):
            result = appctx.runner.capture(
                [str(binary), "--help"],
                check=False,
                timeout=120,
                tool=TOOL,
                env={**os.environ, "COLUMNS": str(_columns())},
            )
        if result.returncode == 0:
            listing = bio_help.command_list(
                result.stdout, _NAMED, behind=behind, width=width
            )
    except TTError:
        listing = None
    typer.echo(listing or "tt-bio did not answer, so its commands are not listed here.")


def _holders_now(appctx: AppContext) -> str | None:
    """After a chip that never opened: what tt can see of who holds the chips now,
    as the next step. None when it sees nothing holding one and nothing to fix.

    A run reaches a held chip two ways. tt could not ask the container runtime, and
    said so before the run; or a model was served between tt's check and tt-bio's
    open, and the next run is kept off its chips.
    """
    present = chips.all_ids()
    check = _check_chips(appctx, present)
    if check.free is None:
        return _unguarded_words(check, happened=True)[1]
    held = [chip for chip in present if chip not in check.free]
    served = [chip for chip in held if chip not in chips.leased(held)]
    if not served:
        return None
    return (
        f"{_sentence(_in_use(served) + ' by a running container now')} Run it again: tt "
        "keeps a run off a chip it can see is held. `tt model ps` shows what is running."
    )


def _beside(binary: Path, name: str) -> str:
    """A program installed with tt-bio, as this user can run it. tt-bio's environment
    is not on their PATH, so the bare name would be a command that does not exist."""
    try:
        there = Path(binary).resolve().parent / name
        return str(there) if there.is_file() else name
    except OSError:
        return name


def _run(appctx: AppContext, binary: Path, command: str, args: list[str], env: dict) -> None:
    """Run tt-bio to the end, and speak for it when it could not finish.

    The exit status is tt-bio's own whenever its output said what happened (a usage
    error, a target it could not fold, Ctrl-C). When tt has to explain, the error
    is tt's, with tt-bio's status in its details.
    """
    argv = [str(binary), command, *args]
    if os.environ.get(EXEC_ENV):
        appctx.runner.exec_tty(argv, env=env)
    outcome = session.run(
        argv,
        named=_NAMED,
        env=env,
        log_dir=appctx.paths.logs_dir,
        show_tracebacks=appctx.output.verbose,
    )
    if outcome.returncode == 0:
        return
    explained = failures.explain(
        command,
        args,
        outcome,
        named=_NAMED,
        compiler=lambda: compiler.inspect(appctx.paths, binary),
        holders=lambda: _holders_now(appctx),
        hf=_beside(binary, "hf"),
    )
    if explained is not None:
        raise explained
    raise typer.Exit(outcome.status)


def _forward(appctx: AppContext, command: str, args: list[str]) -> None:
    """Resolve tt-bio (installing it at the pin on first use) and run the command.

    A request for help never reaches here: every command routes it around its usage
    event first (`_answer`), because a question is not a use. The check below is a
    backstop for a caller added later, not a path anything takes today.
    """
    if _asks_for_help(args):
        _show_help(appctx, command, args)
        return
    env: dict[str, str] = {}
    opens = _opens_a_card(command, args)
    if opens:
        args, env = _grant(appctx, args, command=command)
    binary = appctx.registry.ensure(TOOL, offline=appctx.offline)
    if opens:
        _ready_compiler(appctx, binary)
    elif command == "preflight" or (command == "weights" and "--download" in args):
        _preflight_compiler(appctx, binary, args)
    _run(appctx, binary, command, args, env)


def _hand_off(ctx: typer.Context, command: str, extra: list[str] | None = None) -> None:
    _forward(get_app_context(ctx), command, [*(extra or []), *ctx.args])


def download_weights(appctx: AppContext, model: str) -> None:
    """Fetch one tt-bio model's weights, exactly as `tt bio weights --download` does.

    `tt model pull` calls this instead of the Hugging Face snapshot download the
    rest of the catalogue uses (`modelhub/hub.py`). Three reasons, any one of
    them enough: a model is several artifacts and not always one repo; Boltz-2
    and BoltzGen are stored in tt-bio's own cache root rather than the Hugging
    Face cache, so a snapshot download would put them where nothing reads them;
    and this path also puts the compiler tt-bio's kernels need in place. A
    `tt model pull` that skipped it would leave a model that looks downloaded
    and cannot run.
    """
    _forward(appctx, "weights", ["--download", model])


def _passthrough(name: str, panel: str) -> None:
    """Register one forwarding subcommand. Declared through one function because
    every one of them is the same handful of lines, and a typo in the eleventh is a
    silent wrong flag. The help text is only the line `tt bio --help` lists: the command's
    own `--help` is tt-bio's (`_show_help`)."""

    @handle_tt_errors
    def _run(ctx: typer.Context) -> None:
        _hand_off(ctx, name)

    def _command(ctx: typer.Context) -> None:
        if _asks_for_help(ctx.args):
            _answer(ctx, lambda appctx: _show_help(appctx, name, list(ctx.args)))
        else:
            _run(ctx)

    bio_app.command(
        name,
        context_settings=PASSTHROUGH,
        no_args_is_help=False,
        help=_FORWARDED[name],
        rich_help_panel=panel,
    )(_command)


def run(ctx: typer.Context) -> None:
    """Run a tt-bio command that `tt bio` does not have by name.

    The escape hatch: a tt-bio subcommand this version of tt does not list by name
    still reaches it, so a new upstream command is never gated on a tt release.
    `tt bio run <command> --help` shows that command's options.
    """
    args = list(ctx.args)
    if not args or args[0] in _HELP_FLAGS:
        # `run` has no help option of its own, so that `tt bio run <command> --help`
        # reaches the command it names. Typed with nothing after it (or only `--`),
        # it is a question as well.
        _answer(ctx, lambda appctx: _show_run_help(appctx, ctx))
        return
    command, *rest = args
    if _asks_for_help(rest):
        if command == "install-deps":
            # `tt bio run install-deps` runs tt's own command, so its help is tt's too.
            named = ctx.parent.command.get_command(ctx.parent, command)
            typer.echo(named.get_help(named.make_context(command, [], parent=ctx.parent)))
        else:
            _answer(ctx, lambda appctx: _show_help(appctx, command, rest))
        return
    _run_named(ctx)


@handle_tt_errors
def _run_named(ctx: typer.Context) -> None:
    """`tt bio run <command> ...` once it is known not to be a question."""
    appctx = get_app_context(ctx)
    command, *rest = ctx.args
    if command == "install-deps":
        # tt-bio's own installer puts its compiler in the system package with sudo,
        # the package `tt update` manages. tt keeps that compiler itself, so the
        # familiar spelling does tt's version of the job rather than undo it.
        # It takes what `tt bio install-deps` takes, since that is what it is.
        unknown = [arg for arg in rest if arg not in _INSTALL_DEPS_FLAGS]
        if unknown:
            raise TTError(
                f"`tt bio install-deps` does not take {unknown[0]}.",
                why="tt sets the compiler up itself (no sudo, nothing system-wide), so "
                "tt-bio's installer and its options are not what runs here.",
                next_step="`tt bio install-deps --help` shows what it accepts.",
                exit_code=ExitCode.USAGE,
                reason="bio.install_deps.unknown_option",
            )
        given = {_INSTALL_DEPS_FLAGS[arg] for arg in rest}
        appctx.output.apply_flags(
            json_mode="json" in given,
            quiet="quiet" in given,
            verbose="verbose" in given,
            no_color="no_color" in given,
        )
        _install_deps(appctx, force="force" in given)
        return
    _forward(appctx, command, rest)


@handle_tt_errors
def start(
    ctx: typer.Context,
    directory: str = typer.Option(
        None,
        "--dir",
        "-d",
        help="Where to keep notebooks (default: ~/tt-bio-notebooks).",
    ),
    port: int = typer.Option(
        None,
        "--port",
        min=1,
        max=65535,
        show_default=False,
        help=f"Port for the notebook server. Default {host_notebook.DEFAULT_PORT}, and "
        "tt moves up to the next free port if it is taken; a port named here is used "
        "as named or reported as busy.",
    ),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Do not open a browser; just print the URL."
    ),
    json_mode: bool = typer.Option(
        False,
        "--json",
        help="Report the notebook, chips and port as JSON and exit WITHOUT opening "
        "the server (handing over the terminal and emitting clean JSON on it are "
        "mutually exclusive).",
    ),
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Open a notebook that folds a protein, on chips nothing else is holding.

    The first thing a new user should run. `tt bio predict` assumes you already know
    what you want to fold; this hands you a worked example you can edit and re-run,
    which is how people actually explore these models.

    JupyterLab and py3Dmol live in tt-bio's own environment (see supplement.toml), so
    the notebook can import tt_bio and render a structure from one interpreter.
    """
    from .bio_notebook import STARTER_NAME, write_starter

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)

    workdir = Path(directory).expanduser() if directory else Path.home() / "tt-bio-notebooks"

    # The grant first: it is written into the notebook, so it has to be settled before
    # the file is created, and a box with nothing free should fail here rather than
    # after starting a server.
    _args, env = _grant(appctx, [], require_free=False)
    chips = [int(c) for c in env[GRANT_ENV].split(",")] if env.get(GRANT_ENV) else None

    binary = appctx.registry.ensure(TOOL, offline=appctx.offline)
    jupyter = _jupyter_beside(appctx, binary)
    if jupyter is None:
        # tt-bio installed before the notebook extras were pinned. The version did not
        # change, so ensure() had nothing to re-resolve and returned the old venv —
        # install() re-runs uv at the same pin, which does pick the new `deps` up.
        # Self-healing on purpose: the alternative is telling someone to run a command
        # that, for this exact reason, would not fix it either.
        appctx.output.ui.note("Adding the notebook environment to tt-bio (one time).")
        binary = appctx.registry.install(appctx.registry.spec(TOOL), offline=appctx.offline).path
        jupyter = _jupyter_beside(appctx, binary)
    if jupyter is None:
        raise TTError(
            "tt-bio is installed, but the notebook server is not beside it.",
            why="The `deps` on the tt-bio tool in supplement.toml should have put "
            "jupyterlab in its environment.",
            next_step="Report this with `tt report issue` — the install reported success.",
            exit_code=ExitCode.TOOL_MISSING,
            details={"tool": TOOL},
        )

    # The fold cell opens a card, so the compiler should be in place before it runs.
    _ready_compiler(appctx, binary, session=True)

    starter = workdir / STARTER_NAME
    created = write_starter(starter, chips)

    # `tt` itself, and tt's tool directory, on the notebook's PATH. Every code cell
    # in the starter notebook shells out to `tt bio ...`, and nothing else would put
    # either directory there: tt's tools are not on anyone's PATH, and `tt` is only
    # on this process's by accident of how it was started -- not when something
    # launches it by its full path. Without this the first cell is
    # `FileNotFoundError: 'tt'`. The token is tt's, so the URL below is known before
    # the server is up rather than fished out of its log.
    env = host_notebook.with_tools_on_path(
        {**os.environ, **env}, appctx.paths.tool_bin_dir, host_notebook.tt_dir()
    )

    if json_mode:
        # No token and no port taken: this reports what a run would use and exits, so
        # minting a working token for a server that will not exist would be a secret
        # handed out for nothing.
        appctx.output.emit(
            {
                "directory": str(workdir),
                "notebook": str(starter),
                "created": created,
                "chips": chips,
                "port": port or host_notebook.DEFAULT_PORT,
                "url": host_notebook.url_for(
                    port or host_notebook.DEFAULT_PORT, notebook=STARTER_NAME
                ),
                "started": False,
            }
        )
        return

    # The port before the URL: `jupyter lab` moves to another one when this is taken
    # and says so in a banner, which would leave the URL and the `ssh -L` line below
    # pointing at nothing (`commands/launch.py`, `notebook_port`).
    port = host_notebook.choose_port(
        port or host_notebook.DEFAULT_PORT,
        pinned=port is not None,
        executable=str(jupyter),
        runner=appctx.runner,
        warn=appctx.output.warn,
    )
    env[host_notebook.TOKEN_ENV] = host_notebook.new_token()
    url = host_notebook.url_for(port, env[host_notebook.TOKEN_ENV], STARTER_NAME)
    browser = not no_browser and host_notebook.has_display()

    appctx.output.ui.note(
        f"{'Wrote' if created else 'Keeping'} {starter}"
        + ("" if created else " (already there, left as you had it)")
    )
    # soft_wrap: rich crops a long line rather than folding it, and a URL missing its
    # last characters is a token that does not work. `display=browser`, so someone who
    # asked for no browser is told how to reach it from their own machine.
    for line in host_notebook.directions(url, port, display=browser):
        appctx.output.status(line, soft_wrap=True)

    argv = host_notebook.lab_argv(
        str(jupyter),
        port=port,
        directory=workdir,
        notebook=STARTER_NAME,
        browser=browser,
    )
    appctx.runner.exec_tty(argv, env=env)


@handle_tt_errors
def example(
    ctx: typer.Context,
    names: list[str] = typer.Argument(
        None,
        metavar="[name]...",
        help="Which examples to write (default: all of them). `--list` names them.",
    ),
    directory: str = typer.Option(
        None,
        "--dir",
        "-d",
        help=f"Where to write them (default: ./{bio_example.DEFAULT_DIR}).",
    ),
    list_only: bool = typer.Option(
        False, "--list", help="Say what there is and write nothing."
    ),
    force: bool = typer.Option(
        False, "--force", help="Overwrite files that are already there."
    ),
    json_mode: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Write example inputs, ready to fold.

    Every `tt bio` command that runs a model takes a file, and a machine that has
    just installed tt-bio has no such file: tt-bio's own examples are in its git
    repository, which an install through `tt bio` never clones. This writes them.

    They are small on purpose. The fold is ubiquitin, which comes back in about
    fifteen seconds, and the ligands are scored rather than folded, so the first
    thing a new user sees finishes while they are still watching it.

    A file that is already there is kept, so a re-run never costs you an edit.

    Needs no chips and no tt-bio, so it works before anything is installed.
    """
    from rich.console import Group, RenderableType
    from rich.padding import Padding
    from rich.table import Table
    from rich.text import Text

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)

    try:
        picked = bio_example.chosen(names)
    except KeyError as unknown:
        raise TTError(
            f"There is no example called {unknown.args[0]!r}.",
            why=f"The examples are {', '.join(bio_example.NAMES)}.",
            next_step="Run `tt bio example` for all of them, or name one of those.",
            exit_code=ExitCode.USAGE,
            reason="bio.example.unknown_name",
            details={"name": unknown.args[0], "examples": list(bio_example.NAMES)},
        ) from None

    where = Path(directory).expanduser() if directory else Path(bio_example.DEFAULT_DIR)
    written: list[str] = []
    kept: list[str] = []
    not_mine: list[str] = []
    if list_only:
        # Said rather than ignored in silence: someone who typed `--dir` meant it.
        ignored = [flag for flag, given in (("--dir", directory), ("--force", force)) if given]
        if ignored:
            appctx.output.ui.note(
                f"`--list` writes nothing, so {' and '.join(ignored)} "
                f"{'was' if len(ignored) == 1 else 'were'} ignored."
            )
    else:
        if where.exists() and not where.is_dir():
            raise TTError(
                f"{where} is a file, not a directory.",
                why="The examples are several files, so they need a directory.",
                next_step="Name a directory with `--dir`, or move that file aside.",
                exit_code=ExitCode.USAGE,
                reason="bio.example.not_a_directory",
                details={"directory": str(where)},
            )
        result = bio_example.write(where, picked, force=force)
        written, kept, not_mine = result.wrote, result.kept, result.not_mine
        if result.stopped is not None:
            raise TTError(
                f"Could not write {where / result.stopped}.",
                why=result.why,
                next_step=_after_a_half_write(where, written),
                exit_code=ExitCode.ERROR,
                reason="bio.example.write_failed",
                details={
                    "directory": str(where),
                    "stopped_at": result.stopped,
                    # What did land, so a reader of the JSON is not told the
                    # directory is untouched when it is half full.
                    "written": written,
                    "kept": kept,
                },
            )

    payload = {
        "directory": None if list_only else str(where),
        "written": written,
        "kept": kept,
        # A README that was there before tt was, which tt leaves alone whatever
        # flags it is given.
        "not_mine": not_mine,
        "examples": [
            {
                "name": example.name,
                "summary": example.summary,
                "command": example.command,
                "files": example.paths,
            }
            for example in picked
        ],
    }

    def render(data: dict) -> RenderableType:
        listing = data["directory"] is None
        table = Table(show_header=listing, box=None, pad_edge=False)
        # The command does not wrap: half a command line on each of two rows is
        # not something to copy. The description takes what is left.
        table.add_column("Run" if listing else "", style="bold", no_wrap=True)
        table.add_column("What it does" if listing else "")
        for item in data["examples"]:
            table.add_row(item["command"], item["summary"])
        if listing:
            return table
        said: list[RenderableType] = [Text(_wrote(data))]
        # Where to run them from: every command names its file without a path, which
        # is only true from inside the directory they were just written to. Already
        # there, with `--dir .`, so nothing to say.
        steps: list[RenderableType] = []
        if data["directory"] not in (".", "./"):
            steps.append(Text(f"cd {shlex.quote(data['directory'])}", style="bold"))
        steps.append(table)
        said += [Text(""), *(Padding(step, (0, 0, 0, 2)) for step in steps)]
        return Group(*said)

    appctx.output.emit(payload, renderer=render)


def _after_a_half_write(where: Path, written: list[str]) -> str:
    """What to do when the writing stopped part of the way through. What already
    landed is named: those files are tt's, not the reader's, and the next run
    would otherwise report them as kept."""
    if not written:
        return "Nothing was written. Name a directory you can write to with `--dir`."
    listed = ", ".join(written)
    return (
        f"{len(written)} file{'' if len(written) == 1 else 's'} did land in {where} "
        f"({listed}). Clear the way and run it again, or write them somewhere else "
        f"with `--dir`."
    )


def _wrote(data: dict) -> str:
    """What `tt bio example` did, in one line. A file left alone is said plainly:
    someone re-running this after editing an example should see that their edit
    is still there, and how to say otherwise."""
    written, kept, where = len(data["written"]), len(data["kept"]), data["directory"]
    theirs = data.get("not_mine") or []
    # `--force` was given and these were still kept, so pointing at it would be
    # advice that does not work. Say whose they are instead.
    how = (
        f" {_and_listed(theirs)} is not tt's, so it was left alone."
        if theirs
        else " (`--force` to replace)"
    )
    if not kept:
        return f"Wrote {written} file{'' if written == 1 else 's'} to {where}."
    if not written:
        return f"Everything was already in {where}, left as you had it.{how}"
    return (
        f"Wrote {written} file{'' if written == 1 else 's'} to {where}; "
        f"left {kept} as you had {'it' if kept == 1 else 'them'}.{how}"
    )


def _and_listed(names: list[str]) -> str:
    return names[0] if len(names) == 1 else f"{', '.join(names[:-1])} and {names[-1]}"


@handle_tt_errors
def status(
    ctx: typer.Context,
    json_mode: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Which chips a run would get, and whether tt-bio and its compiler are in place."""
    from rich.console import Group, RenderableType
    from rich.table import Table
    from rich.text import Text

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)

    spec = appctx.registry.spec(TOOL)
    try:
        installed: str | None = str(appctx.registry.resolve(TOOL))
    except TTError:
        installed = None

    ids = chips.all_ids()
    check = _check_chips(appctx, ids)
    free_now = check.free
    unknown, unguarded = _unguarded_words(check) if free_now is None else (None, None)
    # None until tt-bio is installed: which compiler it needs is written in its ttnn
    # wheel, so there is nothing to compare against before that.
    compiler_info = None
    if installed:
        found = compiler.inspect(appctx.paths, installed)
        summary, next_step = _compiler_summary(found, compiler.managed(appctx.paths, installed))
        compiler_info = {**found.to_dict(), "summary": summary, "next_step": next_step}
    payload = {
        "tool": {
            "name": TOOL,
            "pinned_version": spec.golden_version,
            "path": installed,
            "installed": installed is not None,
        },
        "compiler": compiler_info,
        "chips": {
            "present": ids,
            "free": free_now,
            "held": None if free_now is None else [c for c in ids if c not in free_now],
            # Why `free` is null, when it is: the container runtime's side of it.
            "check": {**check.to_dict(), "summary": unknown, "next_step": unguarded},
        },
        "grant_env": GRANT_ENV,
        "controllers": _controller_status(appctx),
    }

    def render(data: dict) -> RenderableType:
        table = Table(title="tt bio")
        table.add_column("")
        table.add_column("")
        tool = data["tool"]
        table.add_row("tt-bio", tool["path"] or f"not installed (pinned {tool['pinned_version']})")
        if data["compiler"] is not None:
            table.add_row("compiler", data["compiler"]["summary"])
        chip = data["chips"]
        table.add_row("chips present", ", ".join(map(str, chip["present"])) or "none")
        if chip["free"] is None:
            table.add_row("chips free", chip["check"]["summary"])
        else:
            table.add_row("chips free", ", ".join(map(str, chip["free"])) or "none")
            table.add_row("chips held", ", ".join(map(str, chip["held"])) or "none")
        if data["controllers"]:
            # Only when there is one: most boxes never start it, and a row saying
            # so would be noise on every one of them.
            table.add_row(
                "controller" if len(data["controllers"]) == 1 else "controllers",
                "\n".join(
                    f"{served['url']}"
                    + (
                        f", chips {', '.join(map(str, served['chips']))}"
                        if served["chips"]
                        else ""
                    )
                    + f" (`tt serve {served['model']}`)"
                    for served in data["controllers"]
                ),
            )
        advice = [
            (data["compiler"] or {}).get("next_step"),
            chip["check"]["next_step"] if chip["present"] else None,
        ]
        if any(advice):
            # Under the table, not in it: a sentence in a cell wraps into a column.
            return Group(table, *(Text(line) for line in advice if line))
        return table

    appctx.output.emit(payload, renderer=render)


def _controller_status(appctx: AppContext) -> list[dict]:
    """The controllers `tt serve` started, for `tt bio status`."""
    from ..backends.bio import serving

    return [
        {
            "url": controller.url,
            "model": controller.model,
            "chips": controller.chips,
            "pid": controller.pid,
        }
        for controller in serving.all_running(appctx.paths)
    ]


@handle_tt_errors
def install_deps(
    ctx: typer.Context,
    force: bool = typer.Option(
        False, "--force", help="Fetch the compiler again, even if tt's copy looks whole."
    ),
    json_mode: bool = typer.Option(False, "--json", help="Emit machine-readable JSON."),
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Set up the compiler tt-bio's kernels need. No sudo, nothing system-wide.

    Installs tt-bio first if it is not on this machine yet (about 7 GB on
    disk), so this is also the way to get tt-bio without running anything.

    A fold does this by itself the first time, so this is for doing it ahead
    of time (before going offline, say) or repairing it: here tt counts the
    files and bytes of its copy, and fetches it again if any of it is gone.
    tt downloads the SFPI release that tt-bio's ttnn wheel names, checks it
    against the hash in the wheel, and keeps it under tt's own data
    directory, so `tt update` and tt-bio never fight over the system SFPI
    package.

    It is also the one command that links tt's copy into a tt-bio tt did
    not install (one reached through TT_TOOL_BIN_TT_BIO or a config
    override).
    """
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    _install_deps(appctx, force=force)


# -- registration ------------------------------------------------------------------------
# In one place, because the order here is the order of `tt bio --help`: where to
# start, then the models, then the machine they run on.
bio_app.command("start", rich_help_panel=PANEL_START)(start)
bio_app.command("example", rich_help_panel=PANEL_START)(example)
for _name in ("predict", "design", "affinity", "dock", "embed", "saprot"):
    _passthrough(_name, PANEL_MODELS)
bio_app.command("status", rich_help_panel=PANEL_MACHINE)(status)
for _name in ("preflight", "weights", "msa"):
    _passthrough(_name, PANEL_MACHINE)
bio_app.command("install-deps", rich_help_panel=PANEL_MACHINE)(install_deps)
# `score` reads a fold that already exists: it runs no model and opens no chip.
for _name in ("score", "controller"):
    _passthrough(_name, PANEL_MORE)
bio_app.command(
    "run",
    context_settings=PASSTHROUGH,
    no_args_is_help=False,  # typed bare, `run` lists tt-bio's commands under its help
    options_metavar="COMMAND [ARGS]...",
    rich_help_panel=PANEL_MORE,
)(run)
