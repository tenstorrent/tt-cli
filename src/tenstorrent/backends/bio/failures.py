# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""What went wrong in a tt-bio run, in a few lines, with the next step.

tt-bio reports a crash the way Python does: a traceback, and for the common cases
two of them, because the process that notices a dead worker raises as well. The
one line that says what happened is near the end of the first. This module reads
the end of a failed run's output and writes the error tt shows in its place.

It recognises the failures that have a known cause and a known fix:

* the kernels did not build (the wrong compiler: an 80-line "device open failed"),
* a chip did not open, or never answered and tt-bio gave up on it,
* a chip was taken by another run between tt's check and tt-bio's open,
* weights could not be downloaded.

Anything else that ended in a traceback is reported with the error that ended it
and the log. Python prints a chained failure in parts ("During handling of the
above exception ..."), and the part that ended the run is the last. A failure
tt-bio explained itself (a usage error, a target it could not fold, any run that
reached its own "Done:" line) gets nothing added: `explain`
returns None, and tt-bio's own words and exit status stand.

Recognition is by the text tt-bio prints, checked against tt-bio 0.49.0. That
text can change. The worst a change does is move a failure from its own message
to the general one; nothing here decides whether a run failed, only how to say so.
"""

from __future__ import annotations

import re
import signal
from typing import Callable, Collection, Sequence

from ...errors import ExitCode, TTError
from .session import TOOL, Outcome
from .wording import as_tt

# tt-bio's exit status for "another process holds the card, nothing ran".
CONTENDED = 75

_MARKER = "Traceback (most recent call last):"
# The first line of an exception as Python prints it under a traceback:
# `ValueError: ...`, `tt_bio.weights.WeightsUnavailable: ...`.
_ERROR_LINE = re.compile(r"^(?P<kind>[A-Za-z_][\w.]*)(?:: (?P<said>.*))?$")
# The process that notices its workers are gone says this, after the worker has
# already said why. It is never the cause.
_NOTICED = "every local worker exited"
# A worker that was still starting when the run came apart is interrupted part-way
# through its own `import`, and leaves a traceback of the interpreter's bootstrap
# ending in a bare `KeyboardInterrupt`. It is printed before the error that ended the
# run, so reading in order picks it -- and it says the user pressed something, which
# is the one thing that did not happen. A real interrupt arrives as a signal, which
# `explain` reads from the exit status before it reads any of this.
_TORN_DOWN = "KeyboardInterrupt"

_CONTENTION = re.compile(r"device contention, nothing ran: (?P<said>[^\n]+)")
# The worker that lost the race names the card and who has it. Its last sentence is
# about file descriptors, and is left out.
_IN_USE = re.compile(
    r"DeviceInUseError: (?P<said>[^\n]+?)(?: Refusing to open it concurrently[^\n]*)?$",
    re.MULTILINE,
)
# The same exception and the same exit status as contention, for the opposite
# reason: the card is nobody else's, it is outside what this run was granted.
_OUTSIDE_GRANT = re.compile(r"outside this job's card grant")
_WORKER_FATAL = re.compile(r"tt-bio worker (?P<label>\S+): device open failed")
# An open that never returns is ended by tt-bio's watchdog (ten minutes in 0.49.0).
# The worker gets no last words: what is left is Python's own `Timeout (0:10:00)!`
# and the stack of the thread that was stuck, which names the open.
_GAVE_UP = re.compile(r"^Timeout \((?P<h>\d+):(?P<m>\d\d):(?P<s>\d\d)\)!$", re.MULTILINE)
_IN_THE_OPEN = re.compile(r" in (?:_open_device_locked|_open_and_init_device|get_device)$", re.M)
_CHIP_IN_LABEL = re.compile(r":tt(\d+)$")
# tt-metal's exceptions carry the readable part on the line after `info:`.
_METAL_THROW = re.compile(r"\bTT_(?:THROW|FATAL|ASSERT)\b")
_METAL_INFO = re.compile(r"^info:\n(?P<said>[^\n]+)", re.MULTILINE)
_BUILD_FAILED = re.compile(r"\b\w+ build failed\. Log:[^\n]*|internal compiler error[^\n]*")
_COMPILER_STAMP = re.compile(r"\(tenstorrent/sfpi:(?P<version>\d+(?:\.\d+)+)")

# What Python prints between the parts of a chained traceback.
_CHAINED = re.compile(
    r"^(?:During handling of the above exception, another exception occurred:"
    r"|The above exception was the direct cause of the following exception:)$",
    re.MULTILINE,
)

_WEIGHTS = re.compile(r"(?P<what>\S+) weights are missing and no source would serve them")
_WEIGHTS_MODEL = re.compile(r"tt-bio preflight (?P<model>[\w.-]+)")
_ARRIVED = re.compile(
    r"Not one byte arrived[^\n]*|\d+ byte\(s\) arrived and then the transfer died\."
)
_TRIED = re.compile(r"^\s*-> (?P<said>[^\n]+)", re.MULTILINE)
# Hugging Face saying no, as opposed to the network failing.
_REFUSED = re.compile(
    r"GatedRepoError|RepositoryNotFoundError|401 Client Error|403 Client Error"
    r"|Access to model \S+ is restricted|Invalid (?:username or password|user token)"
)
# ...and the sentence of its answer that says why, most useful first.
_REFUSALS = tuple(
    re.compile(pattern)
    for pattern in (
        r"Access to model \S+ is restricted[^\n]*",
        r"Invalid (?:username or password|user token)[^\n]*",
        r"Cannot access gated repo[^\n]*",
        r"Repository Not Found for url[^\n]*",
    )
)
# The network failing somewhere inside a Hugging Face download.
_NETWORK = re.compile(
    r"\b(?:LocalEntryNotFoundError|ConnectionError|ConnectError|ConnectTimeout"
    r"|ReadTimeout|ReadTimeoutError|MaxRetryError|NameResolutionError"
    r"|IncompleteRead|ChunkedEncodingError|ProtocolError)\b"
)

# What a command folds with when the user names no model (tt-bio 0.49.0). Only the
# commands that have a `--model` with a default; a name missing from here costs the
# advice its model, never a wrong one.
_DEFAULT_MODEL = {
    "affinity": "nesso1",
    "design": "boltzgen",
    "dock": "diffdock",
    "embed": "esmc-600m",
    "evaluate": "rfd4",
    # The deprecated alias for `design --model boltzgen`, still in 0.49.0.
    "gen": "boltzgen",
    "predict": "boltz2",
    "saprot": "saprot-650m",
}

_WHY_LIMIT = 400


def explain(
    command: str,
    args: Sequence[str],
    outcome: Outcome,
    *,
    named: Collection[str],
    compiler: Callable[[], object] | None = None,
    holders: Callable[[], str | None] | None = None,
    hf: str = "hf",
) -> TTError | None:
    """The error to show for a failed run, or None when tt-bio's own output said it.

    `compiler` is called only for a kernel build failure, and returns the state
    `backends/bio/compiler.inspect` reports (what tt-bio needs, what it would use).
    `holders` is called only for a chip that never opened, and returns what tt can
    see of who holds the chips now, as advice (None when it sees nothing to act on).
    `hf` is the Hugging Face CLI as this user can run it, for a download that was
    refused: it is installed beside tt-bio, which is not on their PATH.
    """
    if outcome.returncode == 0 or outcome.stopped_by is not None:
        return None
    if outcome.reported:
        # tt-bio reached its own end-of-run report: it folded some targets and not
        # others, and said so, per target. That is a better account than anything
        # here, and the status that goes with it is tt-bio's own (1 when every
        # target failed, 2 when some did).
        return None
    text = outcome.text
    # Whether there is a log to send the user to. There usually is; there is not when
    # tt could not write one (a read-only home, a full disk), and advice that names a
    # file nobody can open is worse than advice that does not mention one.
    logged = outcome.log_path is not None
    details: dict = {"tool": TOOL, "command": command, "returncode": outcome.returncode}
    if logged:
        details["log_path"] = str(outcome.log_path)

    def error(what: str, *, why: str | None, next_step: str, reason: str) -> TTError:
        return TTError(
            what,
            why=_clip(as_tt(why, named)) if why else None,
            next_step=next_step,
            exit_code=ExitCode.TOOL_FAILED,
            reason=reason,
            details=details,
        )

    contended = _CONTENTION.search(text)
    if outcome.returncode == CONTENDED or contended:
        in_use = _IN_USE.search(text)
        said = (in_use and in_use["said"]) or (contended and contended["said"]) or None
        if _OUTSIDE_GRANT.search(text):
            # The same status and the same exception, but the opposite situation:
            # nobody else has the chip, tt-bio was asked for one this run was not
            # given. Running it again does exactly the same thing.
            return error(
                "tt-bio tried to open a chip this run was not given.",
                why=said,
                next_step="tt gives a run the chips nothing else is holding and tells "
                "tt-bio which those are. A run that names its own (`--devices`, "
                "`--device_ids`) has to name chips from that set; `tt bio status` "
                "shows which are free now.",
                reason="bio.device.outside_grant",
            )
        return error(
            "A chip this run was given is held by another tt-bio run.",
            why=said,
            next_step="Nothing ran. Run it again: tt gives a run only chips that are free "
            "when it starts, and `tt bio status` shows which those are.",
            reason="bio.device.in_use",
        )

    built = _BUILD_FAILED.search(text)
    if built:
        what, fix = _compiler_words(text, compiler, logged=logged)
        return error(what, why=built[0], next_step=fix, reason="bio.run.compiler")

    weights = _WEIGHTS.search(text)
    # A download outside tt-bio's own fetcher: the hub client, called for a model's
    # weights before the workers start, with a network error in its traceback.
    from_hub = "huggingface_hub" in text.partition(_MARKER)[2]
    if weights or from_hub and (_REFUSED.search(text) or _NETWORK.search(text)):
        model = _model(command, args, text)
        # A bare `tt bio preflight --download` is every model there is, which is not
        # advice. With no model to name, the user is pointed at the list instead.
        download = f"`tt bio preflight {model} --download`" if model else None
        if _REFUSED.search(text):
            refusal = next(filter(None, (said.search(text) for said in _REFUSALS)), None)
            return error(
                f"Hugging Face refused the download of the {model} weights."
                if model
                else "Hugging Face refused the download of the weights.",
                why=refusal[0] if refusal else _cause(text),
                next_step=f"Log in with `{hf} auth login`, or set HF_TOKEN. A gated model also "
                "asks you to accept its terms on its Hugging Face page. Then "
                + (f"{download}." if download else "run it again."),
                reason="bio.run.weights_refused",
            )
        arrived = _ARRIVED.search(text)
        tried = _TRIED.search(text)
        named = weights["what"] if weights else model
        kept = "Files that already arrived are kept; one that was cut off starts again. "
        # A weight a host will not serve can be copied in by hand, and where it goes
        # is in the log -- when there is one.
        by_hand = ", and the log says where to put a file copied by hand" if logged else ""
        if download:
            how = (
                f"{download} fetches them without starting a run. " + kept
                + f"`tt bio preflight {model}` shows which hosts this machine can reach"
                + by_hand + "."
            )
        else:
            how = (
                "`tt bio preflight` says what each model is missing and which hosts this "
                "machine can reach; `--download` after a model's name fetches it without "
                "starting a run. " + kept
                + ("The log says where to put a file copied by hand." if logged else "")
            ).strip()
        return error(
            f"The {named} weights could not be downloaded."
            if named
            else "The weights could not be downloaded.",
            why=(arrived and arrived[0]) or (tried and tried["said"]) or _cause(text),
            next_step=how,
            reason="bio.run.weights",
        )

    gave_up = _GAVE_UP.search(text)
    if gave_up and _IN_THE_OPEN.search(text, gave_up.end()):
        seconds = int(gave_up["h"]) * 3600 + int(gave_up["m"]) * 60 + int(gave_up["s"])
        details["waited_seconds"] = seconds
        return error(
            f"tt-bio waited {_duration(seconds)} for a chip to open, then gave up.",
            why="Something else is using the chip, or it has stopped answering. tt-bio "
            "cannot tell which: the open waits either way.",
            next_step=_ask(holders)
            or "`tt model ps` shows what is being served, and `tt device status` the state "
            "of the boards. If nothing else is using the chip, `tt device reset` brings "
            "it back; that interrupts anything running on the boards.",
            reason="bio.run.device_stuck",
        )

    fatal = _WORKER_FATAL.search(text)
    if fatal:
        chip = _CHIP_IN_LABEL.search(fatal["label"])
        info = _METAL_INFO.search(text)
        return error(
            f"tt-bio could not open chip {chip[1]}." if chip else "tt-bio could not open a chip.",
            why=info["said"] if info else _cause(text),
            next_step="`tt device status` shows the state of the boards, and `tt model ps` "
            "what else is running on them. A chip that stays stuck needs `tt device "
            "reset`, which interrupts anything running on it.",
            reason="bio.run.device_open",
        )

    if outcome.returncode < 0:
        what, why, fix = _signal_words(-outcome.returncode, logged=logged)
        return error(what, why=why, next_step=fix, reason="bio.run.signal")

    if _MARKER not in text:
        return None
    kept = _where_the_rest_is(outcome, logged)
    return error(
        "tt-bio stopped with an error.",
        why=_cause(text),
        next_step=f"{kept}`tt -v bio ...` shows it on screen as it happens.",
        reason="bio.run.failed",
    )


def _ask(question: Callable[[], object] | None):
    """What the caller can find out about the machine, or None. A question that
    fails must not take the explanation of the run's failure down with it."""
    if question is None:
        return None
    try:
        return question()
    except Exception:
        return None


def _duration(seconds: int) -> str:
    if seconds >= 60 and seconds % 60 == 0:
        minutes = seconds // 60
        return f"{minutes} minute{'' if minutes == 1 else 's'}"
    return f"{seconds} second{'' if seconds == 1 else 's'}"


def _compiler_words(
    text: str, compiler: Callable[[], object] | None, *, logged: bool
) -> tuple[str, str]:
    """(what, next step) for a kernel build that failed."""
    used = _COMPILER_STAMP.search(text)
    state = _ask(compiler)
    required = getattr(state, "required", None)
    what = "tt-bio's kernels did not build."
    if used and required and used["version"] != required:
        what = (
            f"tt-bio's kernels did not build: they were compiled with SFPI "
            f"{used['version']}, and tt-bio needs SFPI {required}."
        )
        fix = (
            "`tt bio install-deps` puts the compiler tt-bio needs in place. It needs no "
            "sudo and changes nothing system-wide."
        )
    else:
        fix = (
            "`tt bio install-deps --force` fetches tt-bio's compiler again. If the build "
            "still fails, report it with `tt report issue`"
            + (" and attach the log." if logged else ".")
        )
    return what, fix


def _where_the_rest_is(outcome: Outcome, logged: bool) -> str:
    """One sentence on where the output tt did not leave on the screen can be read."""
    if logged:
        return "The log has the full traceback. "
    if outcome.hidden:
        # The one case with nothing to offer: the traceback was held back and the log
        # could not be written. Saying so beats sending anyone to look for a file.
        return "tt could not write a log, so what it took off the screen is gone. "
    return "Nothing was taken off the screen: that is the whole of it. "


def _signal_words(number: int, *, logged: bool) -> tuple[str, str | None, str]:
    """(what, why, next step) for a run a signal ended."""
    try:
        name = signal.Signals(number).name
    except ValueError:
        name = f"signal {number}"
    if number == signal.SIGKILL:
        return (
            f"tt-bio was killed ({name}).",
            "It did not get to say why. On Linux this is most often the kernel's "
            "out-of-memory killer.",
            "`journalctl -k --since '10 min ago'` (or `dmesg`) says whether memory ran out. "
            "A smaller input or fewer chips at once needs less.",
        )
    return (
        f"tt-bio was stopped by {name}.",
        None,
        "The log has what it printed before that."
        if logged
        else "`tt -v bio ...` leaves everything tt-bio prints on the screen.",
    )


def _error_lines(text: str) -> list[str]:
    """The error each traceback in `text` ends with, in order, as `Kind: what it said`.

    Only its first line. Whatever follows may be the rest of the message or may be
    the next thing printed, and quoting the wrong one is worse than stopping early.

    A chained traceback (`During handling of the above exception ...`, or an explicit
    `raise ... from`) is one failure printed in several parts, and the part that
    ended the run is the last: there, the later error replaces the earlier one. Two
    tracebacks with no such sentence between them are two failures, and both are
    kept -- that is tt-bio's usual shape, the worker's own and then the launcher's
    report that the workers are gone.
    """
    found: list[str] = []
    parts = text.split(_MARKER)[1:]
    for index, part in enumerate(parts):
        said = _first_error(part)
        if said is None:
            continue
        if found and index and _CHAINED.search(parts[index - 1]):
            found[-1] = said
        else:
            found.append(said)
    return found


def _first_error(part: str) -> str | None:
    """The error line a traceback ends with: the first line of it that is not a frame."""
    for line in part.splitlines():
        if not line or line[0] in " \t":
            continue  # the frames, and the carets under them
        return line.strip() if _ERROR_LINE.match(line) else None
    return None


def _cause(text: str) -> str | None:
    """The first error that is not the run coming apart around the one that matters."""
    errors = _error_lines(text)
    cause = next(
        (line for line in errors if _NOTICED not in line and line != _TORN_DOWN), None
    )
    if cause is None:
        return errors[0] if errors else None
    if _METAL_THROW.search(cause):
        # tt-metal's own exceptions put a source location on the first line and
        # the sentence a person can use on the line after `info:`.
        info = _METAL_INFO.search(text, text.find(cause))
        if info:
            return info["said"]
    return cause


def _model(command: str, args: Sequence[str], text: str) -> str | None:
    """The model whose weights are missing: tt-bio names it in its own advice, the
    user may have named it, and otherwise it is whichever the command defaults to.

    None when none of the three answers, which is a command tt-bio has grown since.
    The advice then names no model at all: `<model>` in a line meant to be pasted
    is a redirection, and a guess is worse than a pointer to the list.
    """
    named_by_tt_bio = _WEIGHTS_MODEL.search(text)
    if named_by_tt_bio:
        return named_by_tt_bio["model"]
    for index, arg in enumerate(args):
        if arg == "--model" and index + 1 < len(args):
            return args[index + 1]
        if arg.startswith("--model="):
            return arg.split("=", 1)[1]
    return _DEFAULT_MODEL.get(command)


def _clip(text: str) -> str:
    text = " ".join(text.split())
    return text if len(text) <= _WHY_LIMIT else text[: _WHY_LIMIT - 1].rstrip() + "…"
