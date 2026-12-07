# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt-bio's controller as the thing `tt serve <bio model>` starts.

A served model is, everywhere else in tt, a container with an endpoint. tt-bio has
no container, but it does have a server: `tt-bio controller` opens a worker on each
chip it is given, keeps whatever model a worker last ran loaded there, and takes
work over HTTP on 127.0.0.1 from `tt bio predict|design|dock|embed|saprot
--controller URL` (tt-bio docs/multi-host.md). That is what serving one of these
models means, so that is what `tt serve boltz2` starts.

Three things are different from a container and are handled here rather than
hidden:

* **It is a host process.** Nothing restarts it and no runtime lists it, so tt
  writes down what it started (`<data>/bio/controllers/<port>.json`) and checks the
  process behind a record is still the one it started before believing it.
* **It is not one model.** A controller folds and embeds with whichever model a
  job names. tt starts one per `tt serve <model>`, on its own chips and port, and
  records the name it was started for: that is the name `tt model ps` shows and
  the one `tt model stop` and `tt model logs` find it by, so serving a second
  model beside the first, and stopping one of them, is what it is for any other
  model. Nothing stops a job for another model being sent to it.
* **It speaks tt-bio's protocol, not OpenAI's.** Health is `GET /healthz`, and the
  client is the `tt bio` command with `--controller`. `tt launch` cannot use it.

The chips need no bookkeeping: a worker holds tt-bio's own lease on its card for as
long as the controller runs, which is what `tt serve` and `tt bio` already read
(`backends/serving/chips.py`).
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from ...config.paths import Paths
from ...errors import ExitCode, TTError
from ...models.served import ServedModel

BACKEND = "tt-bio"  # ServedModel.backend, and the catalogue's BACKEND
DEFAULT_PORT = 8765  # tt-bio's own default for `controller --port`
HOST = "127.0.0.1"  # the controller binds nothing else, and has no authentication

# A worker registers once its chip has opened, a few seconds each. Generous, because
# the alternative to waiting is telling someone a server is up that is not.
READY_TIMEOUT_S = 180.0
STOP_TIMEOUT_S = 30.0
_HTTP_TIMEOUT_S = 2.0
_LOG_TAIL_LINES = 15


@dataclass(frozen=True)
class Controller:
    """A controller tt started, as written to the state file."""

    pid: int  # also its process group: it is started as a session leader
    port: int
    model: str  # the name `tt serve` was given
    chips: list[int]  # the chips it was granted; empty when tt could not tell
    started_at: str  # ISO 8601 UTC, whole seconds
    log: str
    # The kernel's start time for `pid` (clock ticks since boot). A pid is reused;
    # a pid that started at the same tick is not.
    started_tick: int | None = None

    @property
    def url(self) -> str:
        return f"http://{HOST}:{self.port}"


def state_dir(paths: Paths) -> Path:
    """One record per controller, named for its port. A file each, so that two
    `tt serve` at once never rewrite the other's record."""
    return paths.data_dir / "bio" / "controllers"


def state_file(paths: Paths, port: int) -> Path:
    return state_dir(paths) / f"{port}.json"


def log_file(paths: Paths, model: str, port: int) -> Path:
    return paths.logs_dir / f"bio-controller-{model}-{port}.log"


def last_log(paths: Paths, model: str) -> Path | None:
    """The newest log of a controller started for `model`, whichever port it
    served on. For after a stop, when the record that named the log is gone."""
    logs = sorted(
        (
            path
            for path in paths.logs_dir.glob(f"bio-controller-{model}-*.log")
            # `esmc-300m` must not find `esmc-300m-<something>`'s: what follows the
            # name is the port and nothing else.
            if path.stem.removeprefix(f"bio-controller-{model}-").isdigit()
        ),
        key=lambda p: p.stat().st_mtime,
    )
    return logs[-1] if logs else None


# -- the process ------------------------------------------------------------------------
def _started_tick(pid: int) -> int | None:
    """Field 22 of /proc/<pid>/stat, or None where there is no /proc to ask."""
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return None
    # The command name is in parentheses and may itself contain spaces or ")".
    fields = stat.rsplit(")", 1)[-1].split()
    try:
        return int(fields[19])
    except (IndexError, ValueError):
        return None


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A child tt has not waited for is still there as a zombie, and it is not running.
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[-1].split()[0]
    except (OSError, IndexError):
        return True
    return state != "Z"


def _is_ours(controller: Controller) -> bool:
    if not _alive(controller.pid):
        return False
    tick = _started_tick(controller.pid)
    return controller.started_tick is None or tick is None or tick == controller.started_tick


def all_running(paths: Paths) -> list[Controller]:
    """Every controller tt started whose process is still that process, oldest
    first.

    A record whose process is gone is removed: the controller was killed, or the
    machine restarted, and either way it is serving nothing.
    """
    found: list[Controller] = []
    try:
        records = sorted(state_dir(paths).glob("*.json"))
    except OSError:
        return found
    for path in records:
        try:
            controller = Controller(**json.loads(path.read_text()))
        except (OSError, ValueError, TypeError):
            continue
        if _is_ours(controller):
            found.append(controller)
            continue
        try:
            path.unlink()
        except OSError:
            pass
    found.sort(key=lambda c: (c.started_at, c.port))
    return found


def running(paths: Paths, model: str) -> Controller | None:
    """The controller `tt serve <model>` started, if it is still running."""
    return next((c for c in all_running(paths) if c.model == model), None)


def _write_state(paths: Paths, controller: Controller) -> None:
    path = state_file(paths, controller.port)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(asdict(controller), indent=1) + "\n")
    os.replace(tmp, path)


# -- the endpoint -----------------------------------------------------------------------
def _get(url: str) -> dict | None:
    try:
        with urllib.request.urlopen(url, timeout=_HTTP_TIMEOUT_S) as response:
            doc = json.loads(response.read().decode("utf-8", "replace"))
    except (OSError, ValueError, urllib.error.URLError):
        return None
    return doc if isinstance(doc, dict) else None


def healthy(url: str) -> bool:
    return bool((_get(f"{url}/healthz") or {}).get("ok"))


def cluster(url: str) -> dict | None:
    """`GET /cluster`: the workers, what each has loaded, and the jobs in hand."""
    return _get(f"{url}/cluster")


def jobs_running(url: str) -> int:
    doc = cluster(url) or {}
    try:
        return int((doc.get("jobs") or {}).get("running", 0))
    except (TypeError, ValueError):
        return 0


def port_in_use(port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.settimeout(0.5)
        return probe.connect_ex((HOST, port)) == 0


def free_port(paths: Paths, *, first: int | None = None, tries: int = 50) -> int:
    """The first port from tt-bio's default up that nothing is listening on and no
    controller of tt's has. The first model served gets 8765, the next 8766."""
    first = DEFAULT_PORT if first is None else first
    taken = {c.port for c in all_running(paths)}
    for port in range(first, first + tries):
        if port not in taken and not port_in_use(port):
            return port
    return first


def not_openai_error(controllers: list[Controller], what: str, *, wanted: str) -> TTError:
    """The only servers on this machine are tt-bio controllers, and `wanted` needs
    an OpenAI-compatible one. Says what is running, why it cannot be used for this,
    and the two ways on: use it the way it can be used, or serve something else."""
    from . import catalogue

    def how(controller: Controller) -> str:
        model = catalogue.BY_NAME.get(controller.model)
        return (
            catalogue.submit_command(model, controller.url)
            if model is not None
            else f"tt bio predict <input> --controller {controller.url}"
        )

    one = len(controllers) == 1
    served = " and ".join(f"{c.model} (at {c.url})" for c in controllers)
    return TTError(
        what,
        why=f"What is being served here is {served}, by tt-bio's controller. "
        f"{'It takes' if one else 'They take'} folding and embedding jobs from the "
        f"`tt bio` command; {'it has' if one else 'they have'} no OpenAI-compatible "
        f"API, which is what {wanted} talks to.",
        next_step=f"Send {'it' if one else 'one of them'} work with:\n"
        + "\n".join(f"  {how(c)}" for c in controllers)
        + "\n`tt bio example` writes an input to try. For a chat or embedding "
        "endpoint, serve a catalog model beside it: `tt model list` shows them, and "
        "a controller's chips stay its own.",
        exit_code=ExitCode.UNSUPPORTED,
        reason="serve.bio.not_openai",
        details={
            "controller": controllers[0].url,
            "model": controllers[0].model,
            "controllers": [{"url": c.url, "model": c.model} for c in controllers],
        },
    )


# -- start and stop ---------------------------------------------------------------------
def _log_tail(path: Path) -> str:
    try:
        lines = path.read_text(errors="replace").splitlines()
    except OSError:
        return ""
    return "\n".join(line for line in lines[-_LOG_TAIL_LINES:] if line.strip())


# click's exit status for a command line it could not parse.
_USAGE_STATUS = 2


def _error_line(text: str) -> str | None:
    """The `Error:` line of click's usage error in `text`, if there is one."""
    errors = [
        line.split("Error:", 1)[1].strip()
        for line in text.splitlines()
        if line.lstrip().startswith("Error:")
    ]
    return errors[-1] if errors else None


def _usage_error(path: Path) -> str | None:
    """The `Error:` line of a usage error in the controller's output, if any."""
    try:
        return _error_line(path.read_text(errors="replace"))
    except OSError:
        return None


def options_refused(said: str, *, started: bool, details: dict | None = None) -> TTError:
    """The one error for options the controller will not take: the same card
    whether the controller refused them on start or a dry run asked first."""
    outcome = (
        "which refused it and exited before it opened a chip."
        if started
        else "which refuses it. Nothing was started."
    )
    return TTError(
        f"tt-bio's controller did not accept its options: {said}",
        why="For a tt-bio model, anything `tt serve` does not recognize is passed to "
        f"tt-bio's controller, {outcome} Options for an LLM server (vLLM's, a "
        "bundle's) have nothing to configure here.",
        next_step="Drop or correct the option and run it again. "
        "`tt bio controller --help` lists what the controller takes; "
        "`--device` and `--port` are `tt serve`'s own.",
        exit_code=ExitCode.USAGE,
        reason="serve.bio.unknown_option",
        details={"tt_bio_said": said, **(details or {})},
    )


def dry_run_refusal(binary: Path, args: list[str], *, timeout_s: float = 60.0) -> str | None:
    """What tt-bio says is wrong with `args` as controller options, or None.

    For `tt serve --dry-run` only: a real serve asks nothing and lets the
    controller refuse on start, because this costs a couple of seconds of
    importing tt-bio. `tt-bio controller --help <args>` parses the whole line
    before it answers, so a wrong option is click's usage error (exit 2) and
    nothing is started; `--help` goes first, where no option can take it as a
    value. Anything other than a usage error is not an answer about the options.
    """
    try:
        asked = subprocess.run(
            [str(binary), "controller", "--help", *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if asked.returncode != _USAGE_STATUS:
        return None
    return _error_line(asked.stderr + asked.stdout)


def _group_alive(pgid: int) -> bool:
    """Whether anything is left in the process group: the controller or a worker."""
    try:
        os.killpg(pgid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _kill_group(pid: int, timeout_s: float) -> None:
    """SIGTERM to the controller's process group (it and its workers), then SIGKILL
    to whatever is left. tt-bio's workers close their chips on SIGTERM.

    Waits for the group, not the controller: it is gone in milliseconds, and a
    worker is still closing its chip for a moment after. "Stopped, the chips are
    free" has to be true when it is said.
    """
    for signum, wait_s in ((signal.SIGTERM, timeout_s), (signal.SIGKILL, 5.0)):
        try:
            os.killpg(pid, signum)
        except (ProcessLookupError, PermissionError):
            return
        deadline = time.monotonic() + wait_s
        while time.monotonic() < deadline:
            try:
                # Reap it if it is this process's child; otherwise init does. A
                # zombie leader keeps the group, so this has to happen first.
                os.waitpid(pid, os.WNOHANG)
            except ChildProcessError:
                pass
            if not _group_alive(pid):
                return
            time.sleep(0.2)


def start(
    binary: Path,
    *,
    paths: Paths,
    model: str,
    port: int,
    args: list[str],
    env: dict[str, str],
    chips: list[int],
    ready_timeout_s: float | None = None,
    on_wait=None,
) -> Controller:
    """Start `tt-bio controller` detached, wait until its workers are in, record it.

    `args` and `env` are what `tt bio controller` would have handed tt-bio: the
    chips spelled for it, and the grant that keeps it on them. `on_wait(online,
    expected)` is called while workers register, for a progress line.
    """
    log = log_file(paths, model, port)
    log.parent.mkdir(parents=True, exist_ok=True)
    argv = [str(binary), "controller", "--port", str(port), *args]
    child_env = {**os.environ, **env}
    child_env.setdefault("PYTHON_COLORS", "0")
    with open(log, "wb") as out:
        # A session of its own: it outlives this command, a Ctrl-C at the terminal
        # that started it does not reach it, and its pid names the whole group.
        proc = subprocess.Popen(
            argv,
            env=child_env,
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    controller = Controller(
        pid=proc.pid,
        port=port,
        model=model,
        chips=list(chips),
        started_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        log=str(log),
        started_tick=_started_tick(proc.pid),
    )
    expected = max(1, len(chips))
    if ready_timeout_s is None:
        ready_timeout_s = READY_TIMEOUT_S
    deadline = time.monotonic() + ready_timeout_s
    online = 0
    while time.monotonic() < deadline:
        code = proc.poll()
        if code is not None:
            said = _usage_error(log) if code == _USAGE_STATUS else None
            if said is not None:
                # Its own argument parser turned the line down, before a worker
                # was started or a chip opened. tt keeps no list of its options
                # to check against first, so this is where a wrong one is caught.
                raise options_refused(
                    said, started=True, details={"status": code, "log": str(log)}
                )
            raise TTError(
                "tt-bio's controller stopped before it was ready.",
                why=f"It exited with status {code}. Its last words:\n{_log_tail(log)}".rstrip(),
                next_step=f"The whole log is {log}. `tt bio status` shows the chips and "
                "the compiler tt-bio needs.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="serve.bio.controller_exited",
                details={"status": code, "log": str(log)},
            )
        if healthy(controller.url):
            online = int((cluster(controller.url) or {}).get("online_workers") or 0)
            if on_wait is not None:
                on_wait(online, expected)
            if online >= expected:
                _write_state(paths, controller)
                return controller
        time.sleep(0.5)
    _kill_group(proc.pid, STOP_TIMEOUT_S)
    raise TTError(
        "tt-bio's controller did not come up.",
        why=f"{online} of {expected} workers had opened their chip after "
        f"{int(ready_timeout_s)} s, so tt stopped it rather than leave half a server "
        f"running. Its last words:\n{_log_tail(log)}".rstrip(),
        next_step=f"The whole log is {log}. `tt bio preflight` checks a chip can run a "
        "model at all.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="serve.bio.controller_not_ready",
        details={"online": online, "expected": expected, "log": str(log)},
    )


def stop(paths: Paths, controller: Controller, *, timeout_s: float = STOP_TIMEOUT_S) -> None:
    _kill_group(controller.pid, timeout_s)
    try:
        state_file(paths, controller.port).unlink()
    except OSError:
        pass


# -- `tt model ps` ----------------------------------------------------------------------
def served_rows(
    paths: Paths, *, probe: bool = True, now: datetime | None = None
) -> list[ServedModel]:
    """Each controller tt is running, as a `tt model ps` row."""
    now = now or datetime.now(timezone.utc)
    rows = []
    for controller in all_running(paths):
        try:
            started = datetime.strptime(
                controller.started_at, "%Y-%m-%dT%H:%M:%SZ"
            ).replace(tzinfo=timezone.utc)
            uptime = int((now - started).total_seconds())
        except ValueError:
            uptime = None
        if not probe:
            health = "unknown"
        else:
            health = "healthy" if healthy(controller.url) else "starting"
        rows.append(
            ServedModel(
                name=controller.model,
                backend=BACKEND,
                container=None,
                container_id=None,
                image=None,
                port=controller.port,
                # Not `/v1`: there is no OpenAI API here, and a URL that claimed one
                # would be handed to a client that cannot use it.
                base_url=controller.url,
                status="running",
                health=health,
                started_at=controller.started_at,
                uptime_s=uptime,
                profile=None,
                served_id=None,
                # The same two columns a bare-metal bundle server fills: the chips
                # it holds, and the process there is instead of a container.
                devices=list(controller.chips) or None,
                pid=controller.pid,
            )
        )
    return rows
