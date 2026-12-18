# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""What of tt-bio's output reaches the terminal.

Almost all of it, untouched: tt-bio draws its own live display, and tt relays the
bytes as they come. Two things are different on the way through.

**Command lines are respelled.** `tt-bio preflight boltz2` becomes
`tt bio preflight boltz2`, because someone who came in through `tt bio` has no
`tt-bio` to type (`wording.py`). Whether the words are a command line depends on
what comes before them on their line, so the line so far is remembered across
reads.

**A traceback waits.** When a run dies, tt-bio prints Python's traceback: about
sixty lines for a chip that would not open, and then sixty more from the process
that noticed. The line that says what happened is in there, and nobody finds it.
So from the first `Traceback (most recent call last):` on, output is held instead
of shown:

* tt-bio exits with an error: the held text stays off the screen. It is in the
  log, and tt says what went wrong in a few lines (`failures.py`).
* tt-bio carries on (a worker died and the run went on without it) or finishes
  well: the held text is shown after all, late and unchanged. tt only hides a
  traceback it can replace with something better.
* tt-bio reaches its own end-of-run report ("Done: 3 ok, 1 failed"): the held
  text is shown at once and `reported` is set, so that tt adds nothing. A run
  that said how it went is not a run tt has anything better to say about, even
  when one of its targets left a traceback on the way.

No attempt is made to find where a traceback *ends*. An exception's message can
run over many lines of its own (ttnn's carry a C++ backtrace), and a filter that
guessed would sooner or later show half of one. Everything after the first line
is held, and the exit code decides.

This module is the pure part: bytes in, bytes out, no file descriptors. The
process and the terminal are `session.py`'s.
"""

from __future__ import annotations

import re
import time
from typing import Callable, Collection

from .wording import as_tt_bytes, unfinished

MARKER = b"Traceback (most recent call last):"

# tt-bio's own last word on a run: `Done: 3 ok, 1 failed - <results>`, `Done - <path>`
# for the single-result commands, and the heading over the per-target messages it
# prints when the live display is gone (`4 failed:`). Checked against tt-bio 0.49.0
# (`main.py`, the `predict`/`design`/`affinity` paths).
_REPORTED = re.compile(
    rb"^(?:Done(?:[:\s-]|\xe2\x80\x94)|\d+ failed:)", re.MULTILINE
)

# How long a traceback is held before tt concludes tt-bio survived it. A run that
# is going to die of one does so within about a second (tt-bio polls its workers
# twice a second and gives up on the second look), so this is that with room for
# a slow interpreter shutdown, and short enough that a run that carries on does
# not look hung.
HOLD_SECONDS = 5.0

# The end of the output is kept, as written, for the log and for the explanation.
# A live display repaints several times a second, so this is a few seconds of
# frames and then all of any traceback.
TAIL_BYTES = 256 * 1024

# A worker signs its last words on the line above its traceback:
# `tt-bio worker <label>: device open failed`. That line goes with it, so one that
# ends a chunk waits to see what the next chunk starts with.
_WORKER_SIGNATURE = b"tt-bio worker "
_SIGNATURE_LIMIT = 512

# How much of the line being written is remembered, for telling a command line from
# prose. What decides is the end of it, or that it is nothing but indentation.
_LINE_LIMIT = 256
# Stands for the part of a long line that was let go, so that what is left is not
# mistaken for the start of a line.
_CUT = b"\x00"

# Colour and cursor control (CSI), window titles and links (OSC), and the two-byte
# escapes. Removed from text that is read rather than drawn.
_CONTROL = re.compile(
    rb"\x1b\[[0-?]*[ -/]*[@-~]"
    rb"|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)"
    rb"|\x1b[@-Z\\-_]"
)


def plain(data: bytes) -> str:
    """Output as text someone can read in a log: no control sequences, and of a
    line that was repainted with carriage returns, the last painting."""
    text = _CONTROL.sub(b"", data).replace(b"\r\n", b"\n")
    lines = [line.rsplit(b"\r", 1)[-1] for line in text.split(b"\n")]
    return b"\n".join(lines).decode("utf-8", "replace")


class Screen:
    """Decides, chunk by chunk, what is shown now, what waits and what is never shown.

    `feed` takes what tt-bio just wrote and returns what to put on the terminal.
    `idle` is called when nothing has arrived for a moment, and `finish` once
    tt-bio has exited. `hid` is then true if a traceback was kept off the screen.
    """

    def __init__(
        self,
        named: Collection[str],
        *,
        hold: bool = True,
        patience: float = HOLD_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._named = named
        self._hold = hold
        self._patience = patience
        self._clock = clock
        self._carry = b""  # the start of something that the next chunk may finish
        self._line = b""  # what has been shown of the line now being written
        self._held = bytearray()
        self._held_since: float | None = None
        self._tail = bytearray()
        self._dropped = False
        self.hid = False
        self.reported = False
        self.traceback = False

    # -- what the session asks ------------------------------------------------------
    @property
    def waiting(self) -> bool:
        """Whether something is being kept back, so that `idle` is worth calling soon."""
        return bool(self._carry) or self._held_since is not None

    @property
    def text(self) -> str:
        """The end of everything tt-bio wrote, shown or not, as plain text."""
        return plain(bytes(self._tail))

    @property
    def truncated(self) -> bool:
        """Whether `text` is only the end of the output."""
        return self._dropped

    # -- the stream -------------------------------------------------------------------
    def feed(self, data: bytes) -> bytes:
        self._remember(data)
        shown = self._release() if self._overdue() else b""
        if self._held_since is not None:
            self._held += data
            if _REPORTED.search(data):
                # tt-bio has reported the run itself. Everything waiting is its own
                # output about a run it finished, so it goes to the screen now.
                self.reported = True
                return shown + self._release()
            if MARKER in data:
                self.traceback = True
                # Another worker is going down. The opens are serialised host-wide,
                # so on several chips the workers fail one after another rather than
                # together; wait again from this one, or the first tracebacks are
                # shown and the rest hidden.
                self._held_since = self._clock()
            return shown
        data = self._carry + data
        self._carry = b""
        if MARKER in data:
            # Noted whether or not it is held back: under `tt -v` nothing is held,
            # and this is still a run that ended in a traceback (`session.py` keeps
            # a log of those).
            self.traceback = True
        at = data.find(MARKER) if self._hold else -1
        if at != -1:
            at = _with_signature(data, at)
            self._held += data[at:]
            self._held_since = self._clock()
            shown += self._spell(data[:at])
            if _REPORTED.search(data[at:]):
                # tt-bio reported the run in the same read as the traceback: a short
                # run, or a pipe that delivered both at once. It still said how it
                # went, so nothing is kept back.
                self.reported = True
                shown += self._release()
            return shown
        if _REPORTED.search(data):
            self.reported = True
        # Keep back the start of a marker or of a command line cut in two by the read,
        # and a worker's signature whose traceback has not arrived yet. The signature
        # waits whether or not tracebacks are being held: split across two reads, its
        # `tt-bio worker <label>` would otherwise be read as a command line and
        # respelled.
        start = _marker_prefix(data) if self._hold else 0
        keep = max(unfinished(data), start + _signed_tail(data[: len(data) - start]))
        if keep:
            data, self._carry = data[:-keep], data[-keep:]
        return shown + self._spell(data)

    def idle(self) -> bytes:
        """Nothing new for a moment: stop waiting for the rest of a word, and let a
        traceback go that tt-bio has evidently survived."""
        shown = self._release() if self._overdue() else b""
        if self._carry and self._held_since is None:
            shown += self._spell(self._carry)
            self._carry = b""
        return shown

    def finish(self, *, failed: bool) -> bytes:
        """tt-bio has exited. A traceback it died of stays hidden; one it did not is shown."""
        shown = b""
        if self._held_since is not None:
            if failed:
                self.hid = True
                self._held.clear()
                self._held_since = None
            else:
                shown = self._release()
        if self._carry:
            shown += self._spell(self._carry)
            self._carry = b""
        return shown

    # -- internals --------------------------------------------------------------------
    def _remember(self, data: bytes) -> None:
        self._tail += data
        extra = len(self._tail) - TAIL_BYTES
        if extra > 0:
            del self._tail[:extra]
            self._dropped = True

    def _overdue(self) -> bool:
        return (
            self._held_since is not None
            and self._clock() - self._held_since >= self._patience
        )

    def _release(self) -> bytes:
        held = bytes(self._held)
        self._held.clear()
        self._held_since = None
        return self._spell(held)

    def _spell(self, data: bytes) -> bytes:
        """`data` as it goes to the terminal. Everything shown passes through here,
        in order, which is what keeps `_line` true."""
        if not data:
            return data
        shown = as_tt_bytes(data, self._named, before=self._line)
        newline = data.rfind(b"\n")
        self._line = data[newline + 1 :] if newline != -1 else self._line + data
        if len(self._line) > _LINE_LIMIT:
            self._line = _CUT + self._line[-_LINE_LIMIT:]
        return shown


def _with_signature(data: bytes, at: int) -> int:
    """Where the hold starts: at the traceback, or at the worker's line just above it.

    A worker signs the beginning of its line, which is the same line `_signed_tail`
    recognises at the end of a chunk. Holding from the middle of a line would show
    its first half and keep the rest.
    """
    if at == 0 or data[at - 1 : at] != b"\n":
        return at
    line_start = data.rfind(b"\n", 0, at - 1) + 1
    return line_start if data.startswith(_WORKER_SIGNATURE, line_start) else at


def _signed_tail(data: bytes) -> int:
    """How many bytes at the end of `data` are a worker's signature line, whole or
    cut short by the read."""
    end = len(data) - 1 if data.endswith(b"\n") else len(data)
    start = data.rfind(b"\n", 0, end) + 1
    size = len(data) - start
    if 0 < size <= _SIGNATURE_LIMIT and data.startswith(_WORKER_SIGNATURE, start):
        return size
    return 0


def _marker_prefix(data: bytes) -> int:
    """How many bytes at the end of `data` are the beginning of the marker."""
    for size in range(min(len(MARKER) - 1, len(data)), 0, -1):
        if data.endswith(MARKER[:size]):
            return size
    return 0
