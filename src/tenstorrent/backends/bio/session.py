# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Run tt-bio as a child of tt, with its output passing through tt on the way out.

`tt bio` used to replace itself with tt-bio (`exec`). That is the simplest possible
hand-off, and it leaves nobody to speak once tt-bio has: a run that dies prints
tt-bio's traceback and nothing else, and every hint on the way names a `tt-bio`
command the user does not have. Staying on as the parent is what lets tt keep a
traceback off the screen and say what happened instead (`screen.py`,
`failures.py`).

The cost of staying is that tt now sits between tt-bio and the terminal, so the
job of this module is to be invisible there:

* tt-bio draws a live display when its stderr is a terminal. So when tt's is, the
  child gets a pseudo-terminal of the same size (kept the same when the window
  changes), and when it is a pipe or a file the child gets a pipe. tt-bio makes
  the same choice it would have made alone.
* stdout rides along only when it is the same terminal or file as stderr, so the
  two stay in order. A stdout that goes somewhere else (`> result.json`, a pipe
  to another program) is tt-bio's own, byte for byte.
* stdin is never touched. tt-bio runs in a process group of its own and, on a
  terminal, is handed the foreground, the way a shell hands it to the program it
  started. Ctrl-C then goes to tt-bio and the workers it started, and not to the
  Python that is relaying their output; a command that asks a question
  (`tt bio weights --prune`) can still read the answer. tt keeps the group it
  was started in, takes the terminal back when tt-bio ends, and waits for it
  rather than dying first. A signal sent to tt alone is passed on to the group.
* tt-bio is told who its parent is (`TT_BIO_PARENT_PID`), which arms its own
  guard against outliving it with a chip open.
"""

from __future__ import annotations

import errno
import fcntl
import os
import re
import select
import signal
import subprocess
import sys
import termios
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Collection, Mapping, Sequence

from ...errors import ExitCode, TTError
from ...tools.runlog import open_run_log
from .screen import Screen

TOOL = "tt-bio"
PARENT_ENV = "TT_BIO_PARENT_PID"

# How tt-bio is put in a process group of its own. `process_group` arrived in Python
# 3.11; `setpgrp` in the child before the exec is the same call by hand.
_OWN_GROUP: dict = (
    {"process_group": 0} if sys.version_info >= (3, 11) else {"preexec_fn": os.setpgrp}
)

# How a run says the user stopped it, for a Ctrl-C tt never saw: click's last word
# when it catches the interrupt, and the exception a Python that was not catching it
# ends with. Looked for in the last words only -- a worker that was interrupted while
# the run carried on and failed later is a failure, and tt should say so.
_INTERRUPTED = re.compile(r"^(?:Aborted!|KeyboardInterrupt\b.*)$", re.MULTILINE)
_LAST_WORDS = 500

_CHUNK = 65536
# How soon held-back output is looked at again, and how often tt checks that
# tt-bio is still there when it is quiet.
_TICK = 0.05
_QUIET_TICK = 0.5
# tt-bio has exited but something it started still holds its output open: how
# long tt goes on listening before it stops.
_LINGER = 2.0
# How much of the output's end is handed to `failures.explain`.
_TEXT_CHARS = 64 * 1024

# After a failure on a terminal: default colours and a visible cursor, because a
# display that died mid-frame restores neither.
_TIDY = b"\x1b[0m\x1b[?25h"
# ...and when tt held a traceback back, whatever the display left below the cursor
# is stale (the bytes that would have closed it were held too): start on a clean
# line and clear to the end of the screen.
_CLEAR_BELOW = b"\r\n\x1b[J"


@dataclass(frozen=True)
class Outcome:
    """How a tt-bio run ended, and what it said last."""

    returncode: int  # tt-bio's exit status; negative when a signal stopped it
    text: str = ""  # the end of its output as plain text, shown or not
    hidden: bool = False  # a traceback was kept off the screen
    stopped_by: int | None = None  # the signal it was stopped with on purpose (Ctrl-C)
    log_path: Path | None = None  # where `text` was saved, when it was
    reported: bool = False  # tt-bio reached its own end-of-run report

    @property
    def status(self) -> int:
        """The exit status a shell reports for it."""
        if self.stopped_by is not None:
            return 128 + self.stopped_by
        return self.returncode if self.returncode >= 0 else 128 - self.returncode


def run(
    argv: Sequence[str],
    *,
    named: Collection[str],
    env: Mapping[str, str] | None = None,
    log_dir: Path | None = None,
    show_tracebacks: bool = False,
) -> Outcome:
    """Run `argv` (a tt-bio command line) to the end and report how it went.

    `env` is added to the environment. `named` is what `tt bio` calls by name, for
    respelling tt-bio's hints. `show_tracebacks` leaves every traceback on screen
    as it is written (`tt -v bio ...`).
    """
    argv = [str(arg) for arg in argv]
    child_env = {**os.environ, **(env or {}), PARENT_ENV: str(os.getpid())}
    # Python 3.13 colours tracebacks on a terminal. Plain ones are what tt looks for.
    child_env.setdefault("PYTHON_COLORS", "0")

    for stream in (sys.stdout, sys.stderr):
        try:
            stream.flush()
        except Exception:
            pass

    # None when stderr is not a real file (under a test runner, inside a notebook
    # kernel): tt-bio then gets a pipe and tt writes through the Python object.
    out_fd = _fileno(sys.stderr)
    on_terminal = out_fd is not None and os.isatty(out_fd)
    source = child_end = -1
    if on_terminal:
        try:
            source, child_end = _open_pty(out_fd)
        except OSError:
            on_terminal = False
    if not on_terminal:
        source, child_end = os.pipe()
    shared = out_fd is not None and _same_file(_fileno(sys.stdout), out_fd)

    screen = Screen(named, hold=not show_tracebacks)
    relay = _Relay(out_fd, source)
    # Open while tt still has the terminal: handing it over and taking it back both
    # need a descriptor for it.
    terminal = _controlling_terminal() if on_terminal else None
    proc: subprocess.Popen | None = None
    stopping: list[int] = []

    def on_signal(signum: int, _frame: Any) -> None:
        # tt-bio is in a process group of its own, so nothing here was delivered to
        # it as well: everything tt is sent is passed on, once.
        if signum == signal.SIGWINCH:
            _copy_window_size(out_fd, source)
            return
        stopping.append(signum)
        if proc is not None:
            _send(proc, signum)

    watched = [signal.SIGINT, signal.SIGTERM, signal.SIGHUP]
    if on_terminal:
        watched.append(signal.SIGWINCH)
    # Before tt-bio starts, so that there is no moment at which a Ctrl-C ends tt
    # and leaves tt-bio running with nobody reading it.
    previous = _install(watched, on_signal)
    try:
        try:
            proc = subprocess.Popen(
                argv,
                env=child_env,
                stdout=child_end if shared else None,
                stderr=child_end,
                # Its own process group, and on a terminal the foreground, the way a
                # shell starts a program. Then a Ctrl-C goes straight to tt-bio, as
                # it would with no tt in between, and tt forwards what it is sent
                # itself without having to guess which of the two already had it.
                # Sharing tt's group meant a signal sent to tt alone was swallowed,
                # and one sent to the group arrived twice.
                **_OWN_GROUP,
            )
        except FileNotFoundError as exc:
            raise TTError(
                f"Cannot run {argv[0]!r}: executable not found.",
                next_step="`tt bio install-deps` installs tt-bio again.",
                exit_code=ExitCode.TOOL_MISSING,
                details={"tool": TOOL},
            ) from exc
        except PermissionError as exc:
            raise TTError(
                f"Cannot run {argv[0]!r}: permission denied.",
                why="The file exists but is not executable.",
                next_step=f"chmod +x {argv[0]}",
                exit_code=ExitCode.TOOL_FAILED,
                details={"tool": TOOL},
            ) from exc
        finally:
            os.close(child_end)
        foreground = _hand_over(terminal, proc.pid)
        window = _Window(out_fd, source) if on_terminal else None
        try:
            _pump(proc, source, screen, relay, window)
            returncode = _wait(proc)
        finally:
            if foreground:
                _hand_over(terminal, os.getpgrp())
    finally:
        _restore(previous)
        _close(terminal)
        relay.close()

    stopped_by = _stopped_by(returncode, stopping, screen.text)
    failed = returncode != 0 and stopped_by is None
    relay.show(screen.finish(failed=failed))
    if on_terminal and returncode != 0:
        relay.show(_TIDY + (_CLEAR_BELOW if screen.hid else b""))

    log_path = None
    # A log is kept when tt has anything to add to what is on the screen: it took
    # output away, or the run ended in a way tt-bio did not account for itself -- a
    # traceback, or a signal. A usage error, `Error: no such file`, a Ctrl-C, and a
    # run that printed its own summary are tt-bio's own words, still where the user
    # can see them; the log directory keeps only the newest few files and is shared
    # with tt's other tools, so it is not spent on them.
    unexplained = failed and not screen.reported and (screen.traceback or returncode < 0)
    if screen.hid or unexplained:
        log_path = _save(log_dir, argv, screen)
    return Outcome(
        returncode=returncode,
        text=screen.text[-_TEXT_CHARS:],
        hidden=screen.hid,
        stopped_by=stopped_by,
        log_path=log_path,
        reported=screen.reported,
    )


def _stopped_by(returncode: int, received: list[int], said: str = "") -> int | None:
    """The signal this run was stopped with on purpose, if it was: from the keyboard,
    or because tt itself was told to stop and passed that on.

    The keyboard's Ctrl-C goes to the terminal's foreground group, which while a run
    is going is tt-bio's -- tt never sees it. So the last thing tt-bio said is what
    tells tt that the user stopped the run, where the status alone would not: click
    catches the interrupt, prints `Aborted!` and exits 1, the same status a failure
    has.
    """
    if returncode == 0:
        return None
    if received:
        return received[0]
    if returncode in (-signal.SIGINT, int(ExitCode.INTERRUPTED)):
        return int(signal.SIGINT)
    if _INTERRUPTED.search(said[-_LAST_WORDS:]):
        return int(signal.SIGINT)
    return None


class _Relay:
    """Where tt-bio's output goes once the screen has let it through."""

    def __init__(self, out_fd: int | None, source: int) -> None:
        self._out_fd = out_fd
        self._source = source
        self._open = True

    @property
    def listening(self) -> bool:
        return self._open

    def show(self, data: bytes) -> None:
        if not data:
            return
        try:
            if self._out_fd is not None:
                _write_all(self._out_fd, data)
            elif sys.stderr is not None:
                _write_stream(sys.stderr, data)
            else:
                # No stderr at all (`tt bio predict x 2>&- `, and a host that runs
                # tt with every stream closed). Nowhere to relay to, so stop reading:
                # tt-bio then finds out as it would with no tt in between.
                self.close()
        except OSError:
            # The reader went away (`| head`). Stop listening, so that tt-bio finds
            # out the same way it would have without tt in between.
            self.close()

    def close(self) -> None:
        if self._open:
            self._open = False
            try:
                os.close(self._source)
            except OSError:
                pass


def _pump(
    proc: subprocess.Popen,
    source: int,
    screen: Screen,
    relay: _Relay,
    window: "_Window | None" = None,
) -> None:
    """Relay until tt-bio's output ends."""
    gone_at: float | None = None
    while relay.listening:
        if window is not None:
            window.follow()
        waiting = screen.waiting or gone_at is not None
        try:
            ready, _, _ = select.select([source], [], [], _TICK if waiting else _QUIET_TICK)
        except KeyboardInterrupt:
            # Only when tt's own handler could not be installed. tt-bio got the
            # same Ctrl-C; go on relaying what it says while it stops.
            continue
        if ready:
            data = _read(source)
            if not data:
                return  # every writer has closed it
            relay.show(_guarded(screen.feed, data, fallback=data))
        else:
            relay.show(_guarded(screen.idle, fallback=b""))
        if proc.poll() is not None:
            now = time.monotonic()
            gone_at = now if gone_at is None else gone_at
            if not ready or now - gone_at > _LINGER:
                return


def _guarded(step: Any, *args: bytes, fallback: bytes) -> bytes:
    """A bug in deciding what to show must not cost the user tt-bio's output."""
    try:
        return step(*args)
    except Exception:
        return fallback


def _wait(proc: subprocess.Popen) -> int:
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue


def _save(log_dir: Path | None, argv: Sequence[str], screen: Screen) -> Path | None:
    log = open_run_log(log_dir, TOOL, argv)
    if log is None:
        return None
    with log:
        if screen.truncated:
            log.write("(the start of the output was not kept; this is the end of it)\n\n")
        log.write(screen.text)
    return log.path


# -- terminal plumbing ----------------------------------------------------------------
def _fileno(stream: Any) -> int | None:
    try:
        return stream.fileno()
    except (AttributeError, OSError, ValueError):
        return None


def _same_file(one: int | None, other: int | None) -> bool:
    if one is None or other is None:
        return False
    try:
        a, b = os.fstat(one), os.fstat(other)
    except OSError:
        return False
    return (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino)


def _open_pty(like: int) -> tuple[int, int]:
    """A pseudo-terminal sized like `like`: (tt's end, tt-bio's end)."""
    ours, theirs = os.openpty()
    _copy_window_size(like, theirs)
    try:
        attrs = termios.tcgetattr(theirs)
        # No output processing: the real terminal does its own, and doing it twice
        # turns every newline into two carriage returns and a newline.
        attrs[1] &= ~termios.OPOST
        termios.tcsetattr(theirs, termios.TCSANOW, attrs)
    except (OSError, termios.error):
        pass
    return ours, theirs


def _window_size(fd: int | None) -> bytes | None:
    if fd is None:
        return None
    try:
        return fcntl.ioctl(fd, termios.TIOCGWINSZ, b"\0" * 8)
    except OSError:
        return None


def _copy_window_size(source: int | None, target: int) -> None:
    size = _window_size(source)
    if size is None:
        return
    try:
        fcntl.ioctl(target, termios.TIOCSWINSZ, size)
    except OSError:
        pass


class _Window:
    """Keeps tt-bio's terminal the size of tt's.

    SIGWINCH is delivered to the terminal's foreground process group, which while a
    run is going is tt-bio's, not tt's. So tt is not told when the window changes
    and looks instead, on a tick it takes anyway: one ioctl, a few times a second.
    The handler is kept as well, for the case where tt did not get the terminal.
    """

    def __init__(self, source: int | None, target: int) -> None:
        self._source = source
        self._target = target
        self._size = _window_size(source)

    def follow(self) -> None:
        size = _window_size(self._source)
        if size is not None and size != self._size:
            self._size = size
            try:
                fcntl.ioctl(self._target, termios.TIOCSWINSZ, size)
            except OSError:
                pass


def _controlling_terminal() -> int | None:
    """A descriptor for the terminal tt was started on, or None."""
    try:
        return os.open("/dev/tty", os.O_RDONLY | os.O_NOCTTY)
    except OSError:
        return None


def _close(fd: int | None) -> None:
    if fd is not None:
        try:
            os.close(fd)
        except OSError:
            pass


def _hand_over(terminal: int | None, pgid: int) -> bool:
    """Make `pgid` the terminal's foreground group, as a shell does for the program
    it starts; returns whether it was done.

    Only from the foreground: tt started in the background (`tt bio ... &`) must not
    take the terminal away from the shell. SIGTTOU is ignored while this runs,
    because the call stops its own caller once it is no longer the foreground.
    """
    if terminal is None:
        return False
    try:
        if os.tcgetpgrp(terminal) not in (os.getpgrp(), pgid):
            return False
    except OSError:
        return False
    try:
        previous = signal.signal(signal.SIGTTOU, signal.SIG_IGN)
    except (ValueError, OSError):
        previous = None
    try:
        os.tcsetpgrp(terminal, pgid)
        return True
    except OSError:
        return False
    finally:
        if previous is not None:
            try:
                signal.signal(signal.SIGTTOU, previous)
            except (ValueError, OSError, TypeError):
                pass


def _read(fd: int) -> bytes:
    try:
        return os.read(fd, _CHUNK)
    except OSError as exc:
        if exc.errno == errno.EIO:
            return b""  # a pseudo-terminal nobody is writing to any more
        raise


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    while view:
        view = view[os.write(fd, view) :]


def _write_stream(stream: Any, data: bytes) -> None:
    buffer = getattr(stream, "buffer", None)
    if buffer is not None:
        buffer.write(data)
    else:
        stream.write(data.decode("utf-8", "replace"))
    stream.flush()


def _send(proc: subprocess.Popen, signum: int) -> None:
    """Pass a signal on to tt-bio and the workers it started, which is what the
    terminal would have done: they are its process group."""
    try:
        os.killpg(proc.pid, signum)
        return
    except (OSError, ValueError, ProcessLookupError):
        pass
    try:
        proc.send_signal(signum)
    except (OSError, ValueError):
        pass


def _install(signals: list[int], handler: Any) -> dict[int, Any]:
    """Install `handler`; returns what to put back.

    A signal tt was started with ignored stays ignored, and is not passed on either:
    `nohup tt bio predict targets/ &` means the run should outlive the terminal, and
    tt-bio inherits the ignoring exactly as it would with no tt in between. Nothing
    is installed off the main thread, where Python does not allow it: tt-bio then
    simply gets the signals itself.
    """
    previous: dict[int, Any] = {}
    for signum in signals:
        try:
            if signal.getsignal(signum) is signal.SIG_IGN:
                continue
            previous[signum] = signal.signal(signum, handler)
        except (ValueError, OSError):
            pass
    return previous


def _restore(previous: dict[int, Any]) -> None:
    for signum, handler in previous.items():
        try:
            signal.signal(signum, handler)
        except (ValueError, OSError, TypeError):
            pass
