# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""backends/bio/session.py: tt-bio run as a child of tt, with tt in between.

Every test here starts a real process tree: a small driver that calls `session.run`
(standing in for `tt bio`), and under it a stand-in for tt-bio. What the session
does is about file descriptors, terminals and signals, and none of that can be
seen from inside the process that does it.
"""

from __future__ import annotations

import fcntl
import json
import os
import pty
import select
import signal
import struct
import subprocess
import sys
import termios
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

from tenstorrent.backends.bio import session

pytestmark = pytest.mark.fakes_only

NAMED = ["predict", "preflight"]
TIMEOUT = 30.0

# Stands in for `tt bio`: runs one session and writes how it ended to a file, so
# that its own stdout and stderr carry nothing but what the session relays.
DRIVER = r"""
import json, signal, sys
from pathlib import Path
from tenstorrent.backends.bio import session
from tenstorrent.errors import TTError

spec = json.loads(sys.argv[1])
for signum in spec.get("ignore", []):
    # What `nohup` leaves behind: the signal is ignored before tt starts.
    signal.signal(signum, signal.SIG_IGN)
if spec.get("terminal"):
    # Started as the leader of a new session with a terminal on stderr: take it as
    # the controlling terminal, which is what a shell's window is to `tt`.
    import fcntl, termios
    fcntl.ioctl(2, termios.TIOCSCTTY, 0)
try:
    outcome = session.run(
        spec["argv"],
        named=spec["named"],
        env=spec.get("env"),
        log_dir=Path(spec["log_dir"]),
        show_tracebacks=spec.get("verbose", False),
    )
    report = {
        "returncode": outcome.returncode,
        "status": outcome.status,
        "hidden": outcome.hidden,
        "stopped_by": outcome.stopped_by,
        "text": outcome.text,
        "reported": outcome.reported,
        "log_path": str(outcome.log_path) if outcome.log_path else None,
    }
except TTError as err:
    report = {"error": err.what, "next_step": err.next_step, "exit_code": int(err.exit_code)}
Path(spec["report"]).write_text(json.dumps(report))
"""

TRACEBACK = (
    "Traceback (most recent call last):\n"
    '  File "/opt/tt-bio/main.py", line 10, in <module>\n'
    "    sys.exit(cli())\n"
    "RuntimeError: the chip did not answer\n"
)


def child(body: str) -> list[str]:
    """A stand-in for tt-bio: a Python script, run unbuffered."""
    return [sys.executable, "-u", "-c", "import os, signal, sys, time\n" + body]


def says(text: str, *, code: int = 0) -> list[str]:
    return child(f"sys.stderr.write({text!r})\nsys.exit({code})")


@dataclass
class Run:
    screen: bytes  # what arrived where tt's stderr points
    stdout: bytes  # what arrived on a stdout that goes elsewhere
    report: dict

    @property
    def text(self) -> str:
        return self.screen.decode("utf-8", "replace")

    @property
    def log(self) -> str | None:
        path = self.report.get("log_path")
        return Path(path).read_text() if path else None


class Driver:
    """One `session.run` in its own process, on a pipe or on a terminal."""

    def __init__(self, tmp_path: Path, argv: list[str], *, terminal: bool, **spec) -> None:
        self.report_path = tmp_path / "report.json"
        self.stdout_path = tmp_path / "stdout.bin"
        self.terminal = terminal
        self.screen = b""
        spec = {
            "argv": argv,
            "named": NAMED,
            "log_dir": str(tmp_path / "logs"),
            "report": str(self.report_path),
            **spec,
        }
        self.split = spec.pop("split_stdout", False)
        closed_stderr = spec.pop("closed_stderr", False)
        spec["terminal"] = terminal
        command = [sys.executable, "-c", DRIVER, json.dumps(spec)]
        # A new session either way. On a pipe that is a run with no terminal of its
        # own (from cron); on a terminal the driver takes the new one as its own.
        # Started with Popen rather than `pty.fork()`: forking Python in a test
        # process that has threads is what Python 3.12 warns about.
        if terminal:
            read_end, write_end = pty.openpty()
            fcntl.ioctl(read_end, termios.TIOCSWINSZ, struct.pack("HHHH", 31, 97, 0, 0))
        else:
            read_end, write_end = os.pipe()
        elsewhere = open(self.stdout_path, "wb") if self.split else None
        try:
            self.proc = subprocess.Popen(
                command,
                stdin=write_end if terminal else subprocess.DEVNULL,
                stdout=elsewhere or write_end,
                stderr=write_end,
                start_new_session=True,
                # `2>&-`: the descriptor is closed, not redirected, which is what
                # leaves Python with `sys.stderr is None`.
                preexec_fn=(lambda: os.close(2)) if closed_stderr else None,
            )
        finally:
            os.close(write_end)
            if elsewhere:
                elsewhere.close()
        self.pid, self.fd = self.proc.pid, read_end

    def resize(self, rows: int, columns: int) -> None:
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, columns, 0, 0))

    def type(self, keys: bytes) -> None:
        os.write(self.fd, keys)

    def read_until(self, marker: bytes) -> None:
        """Wait for `marker`. A terminal ends a line with CR LF, so a marker that
        includes the newline is matched against the screen with that undone: the
        point of waiting for one is to know the whole line has been written."""
        deadline = time.monotonic() + TIMEOUT
        while marker not in self.screen.replace(b"\r\n", b"\n"):
            if not self._read(deadline):
                raise AssertionError(f"never saw {marker!r}; got {self.screen!r}")

    def _read(self, deadline: float) -> bool:
        left = deadline - time.monotonic()
        if left <= 0 or not select.select([self.fd], [], [], left)[0]:
            raise AssertionError(f"timed out; got {self.screen!r}")
        try:
            data = os.read(self.fd, 65536)
        except OSError:  # EIO: the terminal's last writer is gone
            return False
        self.screen += data
        return bool(data)

    def finish(self) -> Run:
        deadline = time.monotonic() + TIMEOUT
        while self._read(deadline):
            pass
        return self.wait()

    def wait(self) -> Run:
        os.close(self.fd)
        self.proc.wait(TIMEOUT)
        stdout = self.stdout_path.read_bytes() if self.split else b""
        return Run(self.screen, stdout, json.loads(self.report_path.read_text()))


@pytest.fixture
def start(tmp_path):
    started: list[Driver] = []

    def _start(argv: list[str], *, terminal: bool = False, **spec) -> Driver:
        driver = Driver(tmp_path, argv, terminal=terminal, **spec)
        started.append(driver)
        return driver

    yield _start
    for driver in started:
        try:
            os.killpg(driver.pid, signal.SIGKILL)
        except OSError:
            pass


@pytest.fixture
def run(start):
    def _run(argv: list[str], **options) -> Run:
        return start(argv, **options).finish()

    return _run


both = pytest.mark.parametrize("terminal", [False, True], ids=["piped", "terminal"])


# -- what gets through -------------------------------------------------------------------
@both
def test_tt_bios_output_and_exit_status_come_through(run, terminal):
    done = run(says("folding prot\nDone: 1 ok, 0 failed\n"), terminal=terminal)

    assert done.text.splitlines() == ["folding prot", "Done: 1 ok, 0 failed"]
    assert done.report["returncode"] == 0
    assert done.report["log_path"] is None  # nothing went wrong, nothing to keep


@both
def test_an_error_tt_bio_explained_itself_is_left_as_it_said_it(run, terminal):
    usage = "Usage: tt-bio predict [OPTIONS] DATA\n\nError: Missing argument 'DATA'.\n"

    done = run(says(usage, code=2), terminal=terminal)

    assert "Error: Missing argument 'DATA'." in done.text
    assert "Usage: tt bio predict [OPTIONS] DATA" in done.text  # a line the user can type
    assert done.report["status"] == 2
    assert not done.report["hidden"]
    assert done.report["log_path"] is None  # two lines of usage are not worth a log file


@both
def test_a_traceback_the_run_died_of_goes_to_the_log_not_the_screen(run, terminal):
    done = run(says("folding prot\n" + TRACEBACK, code=1), terminal=terminal)

    assert "folding prot" in done.text
    assert "Traceback" not in done.text
    assert "the chip did not answer" not in done.text
    assert done.report["hidden"]
    assert done.report["status"] == 1
    # ... and tt can still read it, to say what happened.
    assert "RuntimeError: the chip did not answer" in done.report["text"]
    assert "RuntimeError: the chip did not answer" in done.log
    assert "-c" in done.log.splitlines()[0]  # the log starts with the command line


@both
def test_with_verbose_the_traceback_is_on_screen_as_it_is_written(run, terminal):
    done = run(says(TRACEBACK, code=1), terminal=terminal, verbose=True)

    assert "RuntimeError: the chip did not answer" in done.text
    assert not done.report["hidden"]
    assert "RuntimeError: the chip did not answer" in done.log  # the log is kept all the same


@both
def test_a_traceback_tt_bio_survived_is_shown(run, terminal):
    said = "one target failed\n" + TRACEBACK + "Done: 3 ok, 1 failed\n"

    done = run(says(said), terminal=terminal)

    assert "RuntimeError: the chip did not answer" in done.text
    assert done.text.rstrip().endswith("Done: 3 ok, 1 failed")
    assert not done.report["hidden"]


def test_a_terminal_is_left_clean_after_a_hidden_traceback(run):
    frame = "\x1b[?25l  tt-bio  esmfold2-fast  0/1 (0%)\n"

    done = run(says(frame + TRACEBACK, code=1), terminal=True)

    # Default colours, the cursor back, then a fresh line with nothing stale below it.
    # (The second carriage return is the terminal's own, added to tt's newline.)
    assert done.screen.endswith(b"\x1b[0m\x1b[?25h\r\r\n\x1b[J")


def test_a_failure_that_hid_nothing_does_not_clear_the_screen(run):
    done = run(says("Error: no such model\n", code=1), terminal=True)

    assert done.screen.endswith(b"Error: no such model\r\n\x1b[0m\x1b[?25h")


def test_a_newline_reaches_the_terminal_once(run):
    """The terminal turns a newline into carriage return + newline. Doing that on the
    way through tt as well would print every line twice-returned."""
    done = run(says("one\ntwo\n"), terminal=True)

    assert done.screen == b"one\r\ntwo\r\n"


# -- tt-bio sees what it would have seen without tt -------------------------------------
REPORT_STREAMS = """
size = os.get_terminal_size(2) if os.isatty(2) else None
print(json.dumps({"stderr": os.isatty(2), "stdout": os.isatty(1), "stdin": os.isatty(0),
                  "size": size and [size.columns, size.lines]}), file=sys.stderr)
"""


def streams(done: Run) -> dict:
    return json.loads(done.text.strip().splitlines()[-1])


def test_on_a_terminal_tt_bio_gets_a_terminal_of_the_same_size(run):
    done = run(child("import json\n" + REPORT_STREAMS), terminal=True)

    assert streams(done) == {"stderr": True, "stdout": True, "stdin": True, "size": [97, 31]}


def test_piped_tt_bio_gets_a_pipe_and_draws_no_display(run):
    done = run(child("import json\n" + REPORT_STREAMS))

    assert streams(done) == {"stderr": False, "stdout": False, "stdin": False, "size": None}


def test_the_size_follows_the_window(start):
    driver = start(
        child(
            "print('ready', file=sys.stderr)\n"
            "first = os.get_terminal_size(2)\n"
            "for _ in range(200):\n"
            "    time.sleep(0.05)\n"
            "    size = os.get_terminal_size(2)\n"
            "    if size != first:\n"
            "        break\n"
            "print(f'now {size.columns}x{size.lines}', file=sys.stderr)\n"
        ),
        terminal=True,
    )
    driver.read_until(b"ready")
    driver.resize(50, 132)

    done = driver.finish()

    assert "now 132x50" in done.text


@both
def test_a_stdout_that_goes_elsewhere_is_tt_bios_own_byte_for_byte(run, terminal):
    """`tt bio score x > scores.json`: nothing of tt's is in the file, nothing is respelled."""
    body = (
        "sys.stdout.buffer.write(b'{\"hint\": \"tt-bio predict\"}\\x00\\xff\\n')\n"
        "sys.stdout.flush()\n"
        "print('then run tt-bio preflight', file=sys.stderr)\n"
        "print('stdout is a terminal' if os.isatty(1) else 'stdout is not', file=sys.stderr)\n"
    )

    done = run(child(body), terminal=terminal, split_stdout=True)

    assert done.stdout == b'{"hint": "tt-bio predict"}\x00\xff\n'
    assert "then run tt bio preflight" in done.text
    assert "stdout is not" in done.text


def test_stdout_and_stderr_sent_to_one_place_stay_in_order(run):
    """`tt bio predict x 2>&1 | tee log`."""
    body = (
        "print('one')\nsys.stdout.flush()\n"
        "print('two', file=sys.stderr)\n"
        "print('three')\nsys.stdout.flush()\n"
    )

    done = run(child(body))

    assert done.text.splitlines() == ["one", "two", "three"]


def test_tt_bio_is_given_its_grant_and_told_who_its_parent_is(start):
    driver = start(
        child(
            "print(os.environ['TT_BIO_LEASE_CARDS'], os.environ['TT_BIO_PARENT_PID'],"
            " os.getppid(), file=sys.stderr)"
        ),
        env={"TT_BIO_LEASE_CARDS": "1,3"},
    )

    grant, told, parent = driver.finish().text.split()

    assert grant == "1,3"
    assert told == parent == str(driver.pid)


# -- stopping ---------------------------------------------------------------------------
# Counts the interrupts it gets, takes a moment to shut down, and says how many.
# The marker is one write of a whole line, after the handlers are in place: `print`
# writes the text and the newline separately, so a reader waiting for `ready` can be
# let go while the line is half written and before this is ready for a signal.
STOPS_CLEANLY = """
got = []
signal.signal(signal.SIGINT, lambda n, f: got.append('INT'))
signal.signal(signal.SIGTERM, lambda n, f: got.append('TERM'))
sys.stderr.write('ready\\n')
while not got:
    time.sleep(0.02)
time.sleep(0.3)
sys.stderr.write('stopped by %s\\n' % ' '.join(got))
sys.exit(130 if got == ['INT'] else 143)
"""


def test_ctrl_c_reaches_tt_bio_once_and_tt_waits_for_it_to_finish(start):
    driver = start(child(STOPS_CLEANLY), terminal=True)
    driver.read_until(b"ready\n")
    driver.type(b"\x03")

    done = driver.finish()

    # Once: the terminal has handed tt-bio the foreground, so the Ctrl-C went
    # straight to it, and a second one from tt would cut short the shutdown the
    # first one started. (`^C` is the terminal's echo.)
    assert "stopped by INT\r\n" in done.text
    assert done.text.count("stopped by") == 1
    assert done.report["status"] == 130
    assert done.report["stopped_by"] == signal.SIGINT
    assert done.report["log_path"] is None


def test_ctrl_c_is_recognised_from_what_tt_bio_said_when_it_caught_it(start):
    """What really happens: tt-bio holds the terminal's foreground, so the Ctrl-C
    never reaches tt. click catches it, prints `Aborted!` and exits 1 -- the status
    a failure has. tt reads the interrupt from the last words instead, so the run is
    reported as stopped (130), nothing is hidden and no log is kept."""
    body = (
        "try:\n"
        "    sys.stderr.write('ready\\n')\n"
        "    time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        "    sys.stderr.write('\\nAborted!\\n')\n    sys.exit(1)\n"
    )
    driver = start(child(body), terminal=True)
    driver.read_until(b"ready\n")
    driver.type(b"\x03")

    done = driver.finish()

    assert done.report["returncode"] == 1
    assert done.report["stopped_by"] == signal.SIGINT
    assert done.report["status"] == 130
    assert not done.report["hidden"]
    assert done.report["log_path"] is None


def test_a_worker_interrupted_while_the_run_went_on_is_still_a_failure(run):
    """`Aborted!` is the last word or it is not the one that ended the run: here a
    worker was interrupted, the run carried on without it and died of something
    else. tt has something to say about that."""
    done = run(child(
        "sys.stderr.write('Aborted!\\n')\n"
        "sys.stderr.write('w' * 600 + '\\n')\n"
        f"sys.stderr.write({TRACEBACK!r})\n"
        "sys.exit(1)"
    ))

    assert done.report["stopped_by"] is None
    assert done.report["hidden"]


@pytest.mark.parametrize(
    ("signum", "said", "status"),
    [(signal.SIGTERM, "TERM", 143), (signal.SIGINT, "INT", 130)],
)
def test_a_signal_sent_to_tt_alone_is_passed_on(start, signum, said, status):
    """A scheduler stops the job by pid: tt-bio must not be left running with the chip."""
    driver = start(child(STOPS_CLEANLY))
    driver.read_until(b"ready\n")
    os.kill(driver.pid, signum)

    done = driver.finish()

    assert f"stopped by {said}" in done.text.splitlines()
    assert done.report["status"] == status
    assert done.report["stopped_by"] == signum
    assert done.report["log_path"] is None  # stopped on purpose: no evidence needed


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_a_signal_sent_to_the_whole_group_reaches_tt_bio_once(start, signum):
    """`kill -- -<pgid>`, and a service manager stopping the job. tt-bio is in a
    process group of its own, so it is tt that is signalled and tt that passes it
    on: once, not once from the kernel and once from tt."""
    driver = start(child(STOPS_CLEANLY))
    driver.read_until(b"ready\n")
    os.killpg(os.getpgid(driver.pid), signum)

    done = driver.finish()

    said = "INT" if signum == signal.SIGINT else "TERM"
    assert f"stopped by {said}" in done.text.splitlines()


def test_a_signal_tt_was_started_with_ignored_is_left_ignored(start):
    """`nohup tt bio predict targets/ &`, then the terminal closes. nohup means the
    run outlives the hangup; tt-bio inherits the ignoring, as it would with no tt in
    between, and tt does not pass the signal on either."""
    driver = start(
        child(
            "import signal\n"
            "signal.signal(signal.SIGHUP, signal.SIG_IGN)\n"
            "sys.stderr.write('ready\\n')\n"
            "time.sleep(0.6)\n"
            "sys.stderr.write('still here: SIGHUP is %s\\n' % "
            "('ignored' if signal.getsignal(signal.SIGHUP) is signal.SIG_IGN else 'not'))\n",
        ),
        ignore=[signal.SIGHUP],
    )
    driver.read_until(b"ready\n")
    os.kill(driver.pid, signal.SIGHUP)

    done = driver.finish()

    assert "still here: SIGHUP is ignored" in done.text
    assert done.report["returncode"] == 0
    assert done.report["stopped_by"] is None


def test_ctrl_c_shows_whatever_tt_bio_printed_on_its_way_out(start):
    """Nothing is hidden from someone who stopped the run themselves: tt has nothing
    better to put in its place."""
    body = (
        "try:\n"
        "    sys.stderr.write('ready\\n')\n"
        "    time.sleep(30)\n"
        "except KeyboardInterrupt:\n"
        f"    sys.stderr.write({TRACEBACK!r})\n    sys.exit(130)\n"
    )
    driver = start(child(body), terminal=True)
    driver.read_until(b"ready\n")
    driver.type(b"\x03")

    done = driver.finish()

    assert "RuntimeError: the chip did not answer" in done.text
    assert not done.report["hidden"]


def test_a_traceback_is_kept_even_when_the_status_is_the_one_a_usage_error_has(run):
    """tt-bio exits 2 for a usage error AND for "some targets failed, some folded".
    The second can have hidden a traceback, and what tt takes off the screen is
    always kept somewhere."""
    done = run(child(f"sys.stderr.write({TRACEBACK!r})\nsys.exit(2)"))

    assert done.report["hidden"]
    assert done.report["log_path"] is not None
    assert "RuntimeError: the chip did not answer" in done.log


def test_a_usage_error_that_hid_nothing_is_not_worth_a_log(run):
    done = run(says("Usage: tt-bio predict [OPTIONS] DATA\nError: no such option\n", code=2))

    assert not done.report["hidden"]
    assert done.report["log_path"] is None


def test_a_failure_tt_bio_put_in_one_line_is_not_worth_a_log_either(run):
    """No traceback, so nothing was taken off the screen and tt has nothing to add:
    tt-bio's own line is still where the user can read it."""
    done = run(says("Error: 'prot.yaml' does not exist.\n", code=1))

    assert done.report["log_path"] is None
    assert "Error: 'prot.yaml' does not exist." in done.text


def test_a_run_that_reported_itself_is_not_worth_a_log(run):
    """Some targets folded and some did not, and tt-bio said so per target. tt adds
    nothing, so nothing points at a log, and the shared directory keeps its places
    for the runs that need one."""
    done = run(child(
        f"sys.stderr.write({TRACEBACK!r})\n"
        "sys.stderr.write('\\n1 failed:\\n  prot3: device open failed\\n')\n"
        "sys.stderr.write('\\nDone: 3 ok, 1 failed - out/results.json\\n')\n"
        "sys.exit(1)"
    ))

    assert done.report["reported"]
    assert not done.report["hidden"]
    assert done.report["log_path"] is None


def test_a_run_with_no_stderr_at_all_ends_as_tt_bio_ended(run):
    """`tt bio predict x 2>&-`. There is nowhere to relay to, and that is not a
    reason for tt to fail: tt-bio runs, and its status comes back."""
    done = run(child("sys.exit(7)"), closed_stderr=True)

    assert done.report["returncode"] == 7
    assert "error" not in done.report


def test_a_tt_bio_that_a_signal_killed_is_reported_with_the_shells_status(run):
    done = run(child("os.kill(os.getpid(), signal.SIGKILL)"))

    assert done.report["returncode"] == -signal.SIGKILL
    assert done.report["status"] == 137
    assert done.report["stopped_by"] is None  # nobody asked for that
    assert done.report["log_path"] is not None


def test_a_reader_that_goes_away_stops_tt_bio_as_it_would_without_tt(start):
    """`tt bio predict x 2>&1 | head -1`."""
    driver = start(
        child(
            "for n in range(200000):\n"
            "    print('line', n, file=sys.stderr)\n"
        )
    )
    driver.read_until(b"line 0\n")

    done = driver.wait()  # closes the reading end without reading the rest

    assert done.report["returncode"] != 0  # tt-bio hit the closed pipe, as it would alone


def test_something_tt_bio_left_running_does_not_hold_tt_open(run):
    began = time.monotonic()

    done = run(
        child(
            "subprocess = __import__('subprocess')\n"
            "subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(20)'])\n"
            "print('main is done', file=sys.stderr)\n"
        )
    )

    assert "main is done" in done.text
    assert done.report["returncode"] == 0
    assert time.monotonic() - began < 10


# -- a tt-bio that cannot be started ------------------------------------------------------
def test_a_tt_bio_that_is_not_there_is_an_error_with_a_next_step(run, tmp_path):
    done = run([str(tmp_path / "gone" / "tt-bio"), "predict"])

    assert "executable not found" in done.report["error"]
    assert "tt bio install-deps" in done.report["next_step"]
    assert done.report["exit_code"] == 4  # TOOL_MISSING


def test_a_tt_bio_that_may_not_be_run_is_an_error_too(run, tmp_path):
    script = tmp_path / "tt-bio"
    script.write_text("#!/bin/sh\n")
    script.chmod(0o644)

    done = run([str(script), "predict"])

    assert "permission denied" in done.report["error"]


# -- how an ending is reported ------------------------------------------------------------
@pytest.mark.parametrize(
    ("returncode", "stopped_by", "status"),
    [
        (0, None, 0),
        (1, None, 1),
        (75, None, 75),
        (-signal.SIGSEGV, None, 139),  # what a shell reports for a crash
        (-signal.SIGINT, signal.SIGINT, 130),
        (1, signal.SIGINT, 130),  # tt-bio caught Ctrl-C and exited 1: still an interrupt
        (143, signal.SIGTERM, 143),
    ],
)
def test_the_status_is_the_one_a_shell_would_report(returncode, stopped_by, status):
    assert session.Outcome(returncode, stopped_by=stopped_by).status == status
