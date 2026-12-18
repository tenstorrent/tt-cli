# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Watching a serve go from the command to ready, whichever backend is serving.

A serve has two halves and they are owned by different things. The backend
prepares — bundle, image, weights — and starts a container; the *engine* then
boots inside it, which is usually ~95% of the wall clock. Only the first half
differs between tt-inference-server and tt-model, so only the first half is
delegated: a `Preparation` (see preparation.py) reports its own rows and names
the container it started, and from that point this module reads the container's
own log and classifies it with one tracker. Both paths therefore render from
the same code over the same bytes, which is what makes them identical rather
than merely similar. See `docs/serve-progress-contract.md`.

Every raw line, from both halves, is teed to one file under tt's own logs
directory.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import os
import re
import selectors
import signal
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable, Sequence

from ...errors import ExitCode, TTError
from ...launchers import discovery
from ...output import OutputManager
from ...redaction import Redactor
from ...tools.runlog import open_secure_file
from ...tools.runner import LineSplitter, Runner
from ...ui.cards import notice_panel, ready_panel
from ...ui.format import fmt_bytes, fmt_duration
from . import chips, readiness
from .preparation import Preparation
from .progress import Checklist, PhaseTracker, WeightsProgress, phases_for

#: A cold boot JIT-compiles kernels and can genuinely take the best part of an
#: hour on a large model; the wait is bounded so a hung device still ends.
READY_TIMEOUT_ENV = "TT_SERVE_READY_TIMEOUT"
DEFAULT_READY_TIMEOUT_S = 60 * 60
_PROBE_INTERVAL_S = 3.0
_PROBE_TIMEOUT_S = 2.0
_LIVENESS_INTERVAL_S = 10.0
_TAIL_POLL_S = 0.25
_CHUNK = 8192
#: Bounds one pass's read of the container log, so a burst of output cannot
#: starve the health probe while still draining far faster than a boot writes.
_MAX_CHUNKS_PER_PASS = 64
#: How often to ask docker whether a named-but-not-yet-created container exists.
_EXISTS_INTERVAL_S = 1.0
#: How often to re-measure the weights cache. It walks a directory, and a
#: download worth watching lasts minutes.
_WEIGH_INTERVAL_S = 1.5
#: After the endpoint answers, how long to let run.py notice that for itself and
#: exit. It polls the same endpoint, so this is a formality — but returning
#: while it is mid-write would break its pipe for no reason.
_EXIT_GRACE_S = 20.0
READY_ROW = "endpoint answering"
#: How long a boot may go without a new log line before tt says so. A device
#: that will not open, or a loader spinning one core, looks exactly like a slow
#: step otherwise, and the endpoint stays the only judge of ready either way.
STALL_S = 180.0
#: Sooner while the device opens: that takes seconds on a board that was reset,
#: and a chip left without one hangs right there. A hint, not a timeout — a
#: large mesh can open slower, and the wait stays TT_SERVE_READY_TIMEOUT.
DEVICE_STALL_S = 90.0
#: How a `docker logs --follow` that a Ctrl-C reached ends: 130 from a docker
#: CLI that handles SIGINT itself (29.x does), -SIGINT from one killed by it.
_INTERRUPTED_EXITS = (128 + signal.SIGINT, -signal.SIGINT)

# The watched boot's phase, for either backend.
START_PHASE = "Start"

@dataclass(frozen=True)
class BootResult:
    """The outcome of one watched serve. `ready` is False only when tt could not
    follow the boot at all — a failure raises instead."""

    ready: bool
    #: the OpenAI /v1 base; None for a co-host group with no vLLM member
    endpoint: str | None
    container: str | None
    raw_log: Path
    elapsed: float
    #: how readiness was judged, when not by /v1/models (readiness.py)
    check: readiness.ReadyCheck | None = None
    #: a co-host group's members, as its status endpoint reports them
    members: dict[str, readiness.CohostMember] = field(default_factory=dict)
    #: this serve started nothing: the backend found the model already up, and
    #: `container` is the one serving it (followed to ready if it was starting)
    already: bool = False
    #: with `already`: the chips `container` holds, when docker can say
    chips: tuple[int, ...] = ()


class StoppedWatching(KeyboardInterrupt):
    """Ctrl-C during a watched boot, with what was left running.

    A KeyboardInterrupt still, so anything that catches one keeps working; it
    only carries what the card needs. `running` is None when tt never learned
    of a container (the backend was still preparing).
    """

    def __init__(
        self, container: str | None = None, *, running: bool | None = None,
        chips: Sequence[int] = (),
    ) -> None:
        super().__init__()
        self.container = container
        self.running = running
        self.chips = tuple(chips)


@contextlib.contextmanager
def _ctrl_c_stops_watching():
    """Make "Ctrl-C stops watching" true when tt was started with SIGINT ignored.

    A caller that wants Ctrl-C to be tt's alone ignores it around the call, as
    `tt robotics serve` does. Python then never raises KeyboardInterrupt, so tt
    kept watching while the same Ctrl-C ended its `docker logs` child, and read
    the end of that stream as a container that had died. Only for the watch, in
    the main thread, over an inherited SIG_IGN; any other handler is left alone.
    """
    if (
        threading.current_thread() is not threading.main_thread()
        or signal.getsignal(signal.SIGINT) is not signal.SIG_IGN
    ):
        yield
        return
    signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)


def report_watched(
    output: OutputManager,
    *,
    name: str,
    backend: str,
    watch: Callable[[], BootResult],
    phase: str | None = None,
) -> int:
    """Run `watch` as `phase`, then draw the ready card after it collapses."""
    ui = output.ui
    try:
        with _ctrl_c_stops_watching(), ui.phase(phase) if phase else contextlib.nullcontext():
            ui.note(f"Raw output: tt model logs {name} --follow")
            result = watch()
    except KeyboardInterrupt as interrupt:
        # Ctrl-C stops the watching, not the container: the documented way out,
        # so a notice and 130, never an error.
        ui.card(stopped_watching_panel(name, interrupt))
        return int(ExitCode.INTERRUPTED)
    if phase:
        ui.final_stepper()
    if not result.ready:
        output.warn(
            f"tt could not follow {name}'s boot; it may still be starting. "
            "`tt model ps` shows what is up."
        )
        return 0
    payload = {
        "model": name,
        "backend": backend,
        "endpoint": result.endpoint,
        "container": result.container,
        "log": str(result.raw_log),
        "ready_seconds": None if result.already else round(result.elapsed, 1),
        "timings": ui.timings.to_dict(),
    }
    if result.already:
        payload |= {"already_serving": True, "chips": list(result.chips)}
    check = result.check
    if check is not None and check.how == readiness.COHOST:
        payload |= {
            "ready_by": check.how,
            "members": [
                {
                    "name": member,
                    "kind": info.kind,
                    "url": f"http://127.0.0.1:{info.port}" if info.port else None,
                }
                for member, info in result.members.items()
            ],
            "status": check.url,
        }
    elif check is not None and check.how == readiness.HEALTH:
        payload |= {"ready_by": check.how, "health": check.url}
    output.emit(payload, renderer=_ready_card)
    return 0


def stopped_watching_panel(name: str, interrupt: BaseException | None = None):
    """What Ctrl-C during a boot left behind, and the commands that act on it."""
    watch_it = [
        "Status · tt model ps",
        f"Logs · tt model logs {name} --follow",
        f"Stop · tt model stop {name}",
    ]
    again = ["Status · tt model ps", f"Serve it again · tt serve {name}"]
    running = getattr(interrupt, "running", None)
    if running:
        where = f" on {_chips_text(interrupt.chips)}" if interrupt.chips else ""
        lines, actions = [f"{name} is still starting{where}."], watch_it
    elif running is False:
        lines, actions = [f"{name} is not running any more."], again
    elif isinstance(interrupt, StoppedWatching) and interrupt.container is None:
        # The backend was still preparing and got the same Ctrl-C, so saying
        # the server keeps starting could be untrue.
        lines, actions = [f"{name} had not started yet."], again
    else:
        lines, actions = [f"{name} may still be starting."], watch_it
    return notice_panel(
        "[warning]Stopped watching[/warning]",
        [*lines, "", *(f"[muted]{line}[/muted]" for line in actions)],
        border_style="warning",
    )


def _chips_text(held: Sequence[int]) -> str:
    return ("chip " if len(held) == 1 else "chips ") + ", ".join(map(str, held))


def _ready_card(data: dict):
    """The end-of-serve card: where the server is, and what to do with it next.
    A co-host group lists its members and status endpoint (and `tt launch` when
    a member speaks the OpenAI API), and a server without the OpenAI API its
    health URL, instead of the OpenAI client rows. A model that was already
    serving gets the same rows under its own title, with the chips it holds."""
    name = data["model"]
    ready_by = data.get("ready_by")
    if ready_by == readiness.COHOST:
        rows = [(m["name"], m["url"] or "—") for m in data["members"]]
        rows.append(("status", f"curl {data['status']}"))
        if data["endpoint"]:
            rows.append(("chat", "tt launch"))
    elif ready_by == readiness.HEALTH:
        rows = [
            ("endpoint", data["health"].removesuffix("/health")),
            ("health", f"curl {data['health']}"),
        ]
    else:
        rows = [
            ("endpoint", data["endpoint"]),
            ("models", f"curl {data['endpoint']}/models"),
            ("chat", "tt launch"),
        ]
    logs_stop = [
        f"[muted]Logs · tt model logs {name} --follow[/muted]",
        f"[muted]Stop · tt model stop {name}[/muted]",
    ]
    if data.get("already_serving"):
        held = data.get("chips") or []
        if held:
            rows.insert(0, ("chip" if len(held) == 1 else "chips", ", ".join(map(str, held))))
        return ready_panel(
            f"{name} is already serving",
            rows,
            footer_lines=[
                f"[muted]Nothing new was started · {data['container']}[/muted]",
                *logs_stop,
            ],
        )
    return ready_panel(
        f"{name} ready",
        rows,
        footer_lines=[
            f"[muted]Ready in {fmt_duration(data['ready_seconds'])} · via {data['backend']}[/muted]",
            *logs_stop,
        ],
    )


def endpoint_for(prepare: Preparation, port: int) -> str:
    """Where to look for the server: what the container published, if the
    backend chose the port itself, else the one we asked for."""
    return f"http://127.0.0.1:{prepare.endpoint_port or port}/v1"


def ready_timeout_s() -> int:
    """How long to wait for the server, from the environment."""
    raw = os.environ.get(READY_TIMEOUT_ENV)
    if not raw:
        return DEFAULT_READY_TIMEOUT_S
    try:
        value = int(raw)
    except ValueError:
        value = 0
    if value <= 0:
        raise TTError(
            f"{READY_TIMEOUT_ENV}={raw!r} is not a positive number of seconds.",
            next_step=f"Unset it, or set it to a whole number (default {DEFAULT_READY_TIMEOUT_S}).",
            exit_code=ExitCode.USAGE,
        )
    return value


def raw_log_path(logs_dir: Path, model_name: str) -> Path:
    """Where this serve's full output is teed, one file per run."""
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return logs_dir / f"serve-{model_name}-{stamp}.log"


def newest_raw_log(logs_dir: Path, model_name: str) -> Path | None:
    """The latest raw_log_path() written for `model_name`, or None."""
    pattern = re.compile(rf"serve-{re.escape(model_name)}-\d{{8}}-\d{{6}}\.log")
    logs = [p for p in logs_dir.glob(f"serve-{model_name}-*.log") if pattern.fullmatch(p.name)]
    return max(logs, key=lambda p: p.stat().st_mtime, default=None)


def start_detached(
    runner: Runner, argv: Sequence[str], *, env: dict[str, str], raw_log: Path, tool: str
) -> subprocess.Popen:
    """Start a serve that outlives tt, its output going straight to `raw_log`."""
    with open_secure_file(raw_log, "wb") as sink:
        return runner.popen_detached(argv, log=sink, env=env, tool=tool)


#: The line tt-model prints as a self-contained bundle hands over to its run.sh.
_SERVER_START_RE = re.compile(r"^\[vLLM self-contained: ")
#: Engine rows that download weights; their bytes land in the host cache.
_FETCH_KEYS = ("fetch", "fetch_late")


def watch_detached_serve(
    *,
    runner: Runner,
    output: OutputManager,
    prepare: Preparation,
    argv: Sequence[str],
    env: dict[str, str],
    tool: str,
    model_name: str,
    engines: Sequence[str],
    port: int,
    raw_log: Path,
    weights: WeightsProgress | None = None,
    weights_repo: str | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> BootResult:
    """Start a bare-metal serve in the background and follow its log file to ready.

    The server writes the log itself, so it keeps running after tt exits. The
    preparation drives the checklist until the engine's own log takes over. A
    weights download the server makes itself is measured in the host cache, as
    bytes, like any other.
    """
    if not port_is_free(port):
        raise TTError(
            f"{model_name} could not start: port {port} is already taken.",
            next_step=f"Serve it elsewhere: `tt serve {model_name} --port <other>`.",
            exit_code=ExitCode.TOOL_FAILED,
        )
    started = time.monotonic()
    deadline = started + ready_timeout_s()
    base_url = f"http://127.0.0.1:{port}/v1"
    engine = PhaseTracker(phases_for(engines))
    proc = start_detached(runner, argv, env=env, raw_log=raw_log, tool=tool)
    lines = LineSplitter()
    serving = fatal = False
    next_probe = next_weigh = 0.0
    weighed = 0  # bytes of the server's own weights download seen so far
    # When the server last wrote a line, its last one, and whether this quiet
    # stretch has been called out.
    heard, last, stalled = started, None, False

    def fetching() -> bool:
        phase = engine.current
        return weights is not None and phase is not None and phase.key in _FETCH_KEYS

    with open(raw_log, "rb") as log, Checklist(output) as view:
        view.plan([*prepare.planned, *_boot_steps(engines)])
        view.begin(prepare.label, placeholder=True)

        def read() -> bool:
            nonlocal serving, fatal, weighed, heard, last, stalled
            chunk = log.read(_CHUNK * _MAX_CHUNKS_PER_PASS)
            for line in lines.feed(chunk):
                output.raw(line)
                heard, stalled = time.monotonic(), False
                if line.strip():
                    last = line
                prepared = prepare.feed(line)
                was_fetching = fetching()
                booted = engine.feed(line)
                if was_fetching or fetching():
                    # Its own bar counts files; the bytes are measured instead.
                    booted = [
                        dataclasses.replace(e, detail=fmt_bytes(weighed))
                        if e.kind == "done" and weighed else e
                        for e in booted if e.kind != "progress"
                    ]
                if not serving and (booted or _SERVER_START_RE.match(line)):
                    serving = True
                    _apply(view, prepare.finish())
                _apply(view, booted if serving else prepared)
                fatal = fatal or bool(_FATAL_RE.search(line))
            return bool(chunk)

        def fail(exited: bool) -> TTError:
            read()
            view.fail(detail=fmt_bytes(weighed) if fetching() and weighed else None)
            return _boot_error(
                model_name,
                engine if serving and engine.evidence() else prepare,
                raw_log=raw_log,
                exited=exited,
                deadline_s=int(deadline - started),
                verbose=output.verbose,
                diagnosis=getattr(prepare, "diagnosis", None),
            )

        while True:
            if not read():
                sleep(_TAIL_POLL_S)
            if proc.poll() is not None:
                raise fail(exited=True)
            if fatal:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGTERM)
                raise fail(exited=True)
            now = time.monotonic()
            if fetching() and now >= next_weigh:
                next_weigh = now + _WEIGH_INTERVAL_S
                weights.track(weights_repo)
                weighed = _show_weights(view, weights) or weighed
            if now >= next_probe:
                next_probe = now + _PROBE_INTERVAL_S
                if discovery.probe(base_url, timeout_s=_PROBE_TIMEOUT_S) and _healthy(base_url):
                    _apply(view, engine.finish() if serving else prepare.finish())
                    view.instant(READY_ROW)
                    return BootResult(True, base_url, None, raw_log, now - started)
            phase = engine.current if serving else None
            key = phase.key if phase else None
            if not stalled and now - heard >= stall_after(key):
                stalled = True
                for line in stall_hint(model_name, key, last, now - heard):
                    view.aside(line)
            if now >= deadline:
                raise fail(exited=False)


def watch_serve(
    *,
    runner: Runner,
    output: OutputManager,
    prepare: Preparation,
    argv: Sequence[str],
    env: dict[str, str],
    cwd: str | None,
    tool: str,
    model_name: str,
    engines: Sequence[str],
    port: int,
    raw_log: Path,
    runtime: str,
    weights_cache: Path | None = None,
    hf_token: str | None = None,
) -> BootResult:
    """Run the serve, render it as a checklist, and wait for the server.

    Returns once the endpoint answers. Raises TTError if the boot fails or the
    wait runs out; KeyboardInterrupt is left to the caller, whose container is
    still booting in the background either way.
    """
    started = time.monotonic()
    deadline = started + ready_timeout_s()
    # Built at the handover, not here: a backend may only work out which stack
    # it is launching while it prepares (a bundle's manifest arrives with it).
    trackers: dict[str, PhaseTracker] = {}
    redactor = Redactor(known=[hf_token] if hf_token else ())

    with open_secure_file(raw_log, "w", buffering=1) as sink, Checklist(output) as view:
        def keep(line: str) -> None:
            """Every line, from both halves: to the tee'd file always, and to
            the screen under --verbose, where the checklist prints plainly and
            the two interleave in the order things happened."""
            sink.write(redactor.text(line) + "\n")
            output.raw(line)

        view.plan([*prepare.planned, *_boot_steps(engines)])
        view.begin(prepare.label, placeholder=True)
        watch = functools.partial(
            _watch, view, prepare, trackers, engines, keep,
            port=port, runner=runner, runtime=runtime, deadline=deadline,
            weights=WeightsProgress(weights_cache, token=hf_token) if weights_cache else None,
            model_name=model_name,
        )
        outcome = watch(proc=runner.popen_piped(argv, env=env, cwd=cwd, tool=tool))
        already = outcome == "failed" and _adopt_already_running(runner, runtime, prepare)
        if already:
            # The backend refused because this very model is up already: that
            # answers "serve it", but only once it answers. One still starting
            # is followed as if this serve had started it — its log, the same
            # probe, Ctrl-C and bound — so `tt serve` still returns only when
            # `tt launch` straight afterwards works.
            media = "media" in (prepare.engines() or engines)
            labels = _labels(runner, runtime, str(prepare.container))
            if _answering(runner, runtime, prepare, port, labels, media=media):
                view.note(f"already running as {prepare.container}")
                outcome = "ready"
            else:
                view.note(f"already running as {prepare.container} · following its boot")
                outcome = watch(proc=None)
        base_url = endpoint_for(prepare, port)
        container = trackers.get("container")
        if outcome == "ready":
            _apply(view, container.finish() if container else prepare.finish())
            # The one row the endpoint proves rather than a log: /v1/models
            # answered, which is what makes `tt launch` work straight after.
            view.instant(READY_ROW)
        elif outcome == "no-container":
            # The backend named no container. Either it started none, or it
            # says so in a way we no longer recognise — so there is nothing to
            # follow and nothing we can honestly claim about readiness. The
            # serve itself is unaffected.
            view.note("no container to follow — see the raw output")
            return BootResult(
                False, endpoint_for(prepare, port), None, raw_log,
                time.monotonic() - started,
            )
        else:
            view.fail()
            if already:
                # The container's own log, never the refusal that led to it.
                evidence_from, diagnosis = container or PhaseTracker(()), None
            else:
                evidence_from = (
                    container if container is not None and container.evidence() else prepare
                )
                diagnosis = getattr(prepare, "diagnosis", None)
            raise _boot_error(
                model_name,
                evidence_from,
                raw_log=raw_log,
                exited=outcome != "timeout",
                deadline_s=int(deadline - started),
                verbose=output.verbose,
                diagnosis=diagnosis,
            )

    check, members = _ready_detail(runner, runtime, str(prepare.container))
    if check is not None and check.how == readiness.COHOST:
        # The lowest port a group publishes is its first member's, often a plain
        # HTTP app; the OpenAI endpoint is a vLLM member's, and an app-only group
        # has none.
        chat = next((m.port for m in members.values() if m.chat), None)
        base_url = f"http://127.0.0.1:{chat}/v1" if chat else None
    return BootResult(
        True, base_url, prepare.container, raw_log, time.monotonic() - started,
        check=check, members=members, already=already,
        chips=_held_chips(runner, runtime, str(prepare.container))[1] if already else (),
    )


def _adopt_already_running(runner: Runner, runtime: str, prepare: Preparation) -> bool:
    """Whether the backend refused only because this model is already up, in a
    container that is still running; that container becomes this serve's.

    tt-model refuses a second serve of a running model (same bundle, profile and
    instance) before it does anything else, and names the container. Its word
    is checked with docker: a name that is not running is the failure it reads
    as.
    """
    name = getattr(prepare, "already_running", None)
    if not name:
        return False
    running, ports = _inspect_ports(runner, runtime, name)
    if not running:
        return False
    prepare.container = name
    prepare.endpoint_port = min(ports, default=None)
    return True


def _held_chips(
    runner: Runner, runtime: str, container: str
) -> tuple[bool | None, tuple[int, ...]]:
    """(running, the chips it holds) for one container, read as `tt model ps`
    reads them; (None, ()) when docker cannot say."""
    listed = runner.capture(
        [runtime, "inspect", "--format", "{{json .}}", container], tool=runtime, check=False,
    )
    try:
        info = json.loads(listed.stdout or "null") if listed.returncode == 0 else None
    except ValueError:
        info = None
    if not isinstance(info, dict):
        return None, ()
    running = bool((info.get("State") or {}).get("Running"))
    return running, tuple(sorted(chips.held_by(info, chips.all_ids()))) if running else ()


# -- the watch loop ---------------------------------------------------------------------
def _watch(
    view: Checklist,
    prepare: Preparation,
    trackers: dict[str, PhaseTracker],
    engines: Sequence[str],
    keep: Callable[[str], None],
    *,
    proc: subprocess.Popen | None,
    port: int,
    runner: Runner,
    runtime: str,
    deadline: float,
    weights: WeightsProgress | None = None,
    sleep: Callable[[float], None] = time.sleep,
    model_name: str = "<model>",
) -> str:
    """Drain the backend and the container's log together until one settles it.

    Returns "ready", "timeout", "no-container" or "failed". The endpoint is the
    authority on ready — the logs only decide which row is active — and the
    container going away is the authority on failure. Ctrl-C raises
    StoppedWatching, saying what it leaves running.

    With no `proc`, there is no backend: `prepare.container` is one that was
    already up, and only its boot is followed.
    """
    selector = selectors.DefaultSelector()
    backend_out = proc.stdout if proc is not None else None
    if backend_out is not None:
        selector.register(backend_out, selectors.EVENT_READ)
    backend = LineSplitter()
    tail = LineSplitter()
    state: dict[str, object] = {
        "logs": None, "gone": False, "fatal": False, "next_look": 0.0, "next_weigh": 0.0,
        "fetching": None, "hf_home": None,
        # The container's labels, read once it exists: they say which test of
        # readiness applies (readiness.py), so nothing is probed before them.
        "labels": None,
        # When the container last wrote a line, its last one, and whether this
        # quiet stretch has been called out (notice_a_stall).
        "heard": 0.0, "last": None, "stalled": False,
    }

    def pump_backend(chunk: bytes) -> None:
        """The backend's own output. It drives the preparation rows until the
        container log takes over, and after that is kept only for the tail a
        failure quotes — a backend still polling /health is not a boot step."""
        for line in backend.feed(chunk):
            keep(line)
            events = prepare.feed(line)
            if state["logs"] is None:
                _apply(view, events)

    def follow_container() -> None:
        """Hand the checklist over to the container's own log, once there is one.

        Existence is checked first because a backend can name the container
        before it has created one: run.py echoes the whole `docker run` command,
        `--name` and all, and only then executes it. Following too early gets
        "No such container", which reads as a container that has already died.
        """
        # `gone` as well as `logs`: once the stream has ended, following again
        # would replay the whole boot and walk the checklist through it twice.
        if state["logs"] is not None or state["gone"] or prepare.container is None:
            return
        now = time.monotonic()
        if now < state["next_look"]:
            return
        state["next_look"] = now + _EXISTS_INTERVAL_S
        exists = runner.capture(
            [runtime, "inspect", "--format", "{{.Id}}", str(prepare.container)],
            tool=runtime, check=False,
        )
        if exists.returncode != 0:
            # Not created yet — unless there is no backend to create it: a
            # container that was up and has since been removed is gone.
            state["gone"] = proc is None
            return
        state["labels"] = _labels(runner, runtime, str(prepare.container))
        if prepare.endpoint_port is None:
            prepare.endpoint_port = min(
                _inspect_ports(runner, runtime, str(prepare.container))[1], default=None
            )
        _apply(view, prepare.finish())
        trackers["container"] = PhaseTracker(phases_for(prepare.engines() or engines))
        view.plan(_boot_steps(prepare.engines() or engines))
        view.begin("waiting for the model server", placeholder=True)
        try:
            logs = runner.popen_piped(
                [runtime, "logs", "--follow", prepare.container], tool=runtime
            )
        except TTError:  # no runtime, or it will not start — probe only
            state["gone"] = True
            return
        state["logs"] = logs
        state["heard"] = time.monotonic()
        selector.register(logs.stdout, selectors.EVENT_READ)

    def read_logs(stream) -> None:
        """One bounded read of the container's log, only when it has something.

        Never called speculatively: this is a pipe, so `read1` blocks until a
        byte arrives, and a container that has finished booting and gone quiet
        would hang the loop exactly when the health probe matters most.
        """
        for _ in range(_MAX_CHUNKS_PER_PASS):
            chunk = stream.read1(_CHUNK)
            if not chunk:
                follower = state["logs"]
                selector.unregister(stream)
                stream.close()
                state["logs"] = None
                if _ended_by_ctrl_c(follower):
                    # The Ctrl-C reached `docker logs` too, or only it when tt
                    # runs with SIGINT ignored: the watching stopped, and the
                    # container did not.
                    raise KeyboardInterrupt
                # Otherwise `docker logs --follow` ends when the container does,
                # and `docker run --rm` means a crashed boot is removed rather
                # than left exited — so this, not an inspect, is how we learn.
                state["gone"] = True
                return
            for line in tail.feed(chunk):
                keep(line)
                state["heard"], state["stalled"] = time.monotonic(), False
                if line.strip():
                    state["last"] = line
                _apply(view, trackers["container"].feed(line))
                if _FATAL_RE.search(line):
                    state["fatal"] = True
                fetching = _CONTAINER_FETCH_RE.search(line)
                if fetching:
                    state["fetching"] = fetching.group(1)
            if len(chunk) < _CHUNK:
                return  # drained for now; let the loop breathe

    def show_weights() -> None:
        """Measure the weights download, since neither backend reports it.

        Rate-limited because it walks a directory; the row it writes to is
        whichever step the backend said was fetching, so it stops as soon as
        that step does.
        """
        if weights is None:
            return
        weights.track(prepare.weights_repo)
        now = time.monotonic()
        if prepare.weights_repo is None or now < state["next_weigh"]:
            return
        state["next_weigh"] = now + _WEIGH_INTERVAL_S
        _show_weights(view, weights)

    def show_container_weights() -> None:
        """What has landed of a download the container makes itself, measured
        inside it: its volume is not readable from the host. Bytes only — the
        Hub's total counts files the server never fetches."""
        tracker = trackers.get("container")
        phase = tracker.current if tracker is not None else None
        repo = state["fetching"]
        now = time.monotonic()
        if phase is None or phase.key != "fetch" or not repo or now < state["next_weigh"]:
            return
        state["next_weigh"] = now + _WEIGH_INTERVAL_S
        try:
            if state["hf_home"] is None:
                env = runner.capture(
                    [runtime, "inspect", "--format", "{{range .Config.Env}}{{println .}}{{end}}",
                     str(prepare.container)], tool=runtime, check=False, timeout=5,
                ).stdout.splitlines()
                state["hf_home"] = next(
                    (e.split("=", 1)[1] for e in env if e.startswith("HF_HOME=")), ""
                )
            if not state["hf_home"]:
                state["fetching"] = None
                return
            path = f"{state['hf_home']}/hub/models--{str(repo).replace('/', '--')}"
            du = runner.capture(
                [runtime, "exec", str(prepare.container), "du", "-sb", path],
                tool=runtime, check=False, timeout=5,
            )
        except TTError:
            state["fetching"] = None
            return
        size = du.stdout.split()[0] if du.returncode == 0 and du.stdout.split() else ""
        if size.isdigit() and int(size):
            view.detail(fmt_bytes(int(size)))

    def notice_a_stall() -> None:
        """Say so, once per quiet stretch, when the container has written
        nothing for longer than its step allows (stall_after): its last line,
        and what usually causes that."""
        tracker = trackers.get("container")
        if state["logs"] is None or tracker is None or state["stalled"]:
            return
        quiet = time.monotonic() - float(state["heard"])
        key = tracker.current.key if tracker.current else None
        if quiet < stall_after(key):
            return
        state["stalled"] = True
        held = _held_chips(runner, runtime, str(prepare.container))[1]
        for line in stall_hint(model_name, key, state["last"], quiet, held=held):
            view.aside(line)

    def drain() -> None:
        """Read out everything the backend said on its way out, before judging
        it. Deciding first and reading afterwards loses the container it names
        last of all, and truncates the saved log at whatever we had seen."""
        while True:
            chunk = proc.stdout.read1(_CHUNK)
            if not chunk:
                break
            pump_backend(chunk)
        for line in backend.flush():
            keep(line)
            prepare.feed(line)
        if proc.returncode != 0:
            # A backend that failed started nothing of ours.
            return
        if prepare.container is None:
            prepare.resolve_container(runner, runtime)
        follow_container()

    def finish(outcome: str) -> str:
        # Whatever the container has already written and we have not read: the
        # endpoint answering must not cut the saved log short, and a bounded
        # non-blocking sweep cannot hang on a container that is still talking.
        for _ in range(_MAX_CHUNKS_PER_PASS):
            ready = [
                key for key, _ in selector.select(timeout=0)
                if key.fileobj is not backend_out
            ]
            if not ready:
                break
            for key in ready:
                read_logs(key.fileobj)
        container = trackers.get("container")
        for line in tail.flush():
            keep(line)
            if container is not None:
                _apply(view, container.feed(line))
        return outcome

    # No backend: nothing to drain, and nothing that can fail but the container.
    drained = proc is None
    ready_at: float | None = None
    next_probe = 0.0
    try:
        while True:
            # One select for both: the backend's pipe and the container's log.
            # It is also what paces the loop once neither has anything to say.
            if selector.get_map():
                events = selector.select(timeout=_TAIL_POLL_S)
            else:  # neither yet (no backend, log not followed): just pace
                sleep(_TAIL_POLL_S)
                events = []
            for key, _ in events:
                if key.fileobj is backend_out:
                    chunk = backend_out.read1(_CHUNK)
                    if not chunk:
                        selector.unregister(backend_out)
                        continue
                    pump_backend(chunk)
                else:
                    read_logs(key.fileobj)

            follow_container()
            show_weights()
            show_container_weights()
            if ready_at is None:
                notice_a_stall()

            if not drained and proc.poll() is not None:
                drain()
                drained = True

            now = time.monotonic()
            # A backend that gave up is a failure, whatever the port says: with
            # another model already serving there, the probe would answer for it.
            if proc is not None and drained and proc.returncode != 0 and ready_at is None:
                return finish("failed")

            if (
                ready_at is None and prepare.container and state["labels"] is not None
                and now >= next_probe
            ):
                next_probe = now + _PROBE_INTERVAL_S
                media = "media" in (prepare.engines() or engines)
                if _answering(runner, runtime, prepare, port, state["labels"], media=media):
                    # Not returned yet unless the backend is done: it may poll
                    # the same endpoint and be about to exit on its own, and
                    # cutting its pipe mid-write would break a serve that has
                    # already succeeded.
                    ready_at = now
            if ready_at is not None and (drained or now - ready_at > _EXIT_GRACE_S):
                return finish("ready")
            if drained and prepare.container is None:
                return finish("no-container")
            if state["fatal"] and ready_at is None:
                # The media server stays up, holding the chip, after its worker dies.
                runner.capture([runtime, "stop", str(prepare.container)], tool=runtime, check=False)
                return finish("failed")
            if state["gone"] and ready_at is None:
                return finish("failed")
            if now >= deadline:
                return finish("timeout")
    except KeyboardInterrupt as interrupt:
        raise _stopped_watching(runner, runtime, prepare.container) from interrupt
    finally:
        selector.close()
        logs = state["logs"]
        if logs is not None:
            _release(logs)
            logs.terminate()
        if proc is not None:
            _release(proc)


def _answering(
    runner: Runner, runtime: str, prepare: Preparation, port: int, labels: dict,
    *, media: bool = False,
) -> bool:
    """Whether this serve's server is ready, by the test its kind calls for, and
    is this container's rather than a neighbour's on the same port."""
    container = str(prepare.container)
    if readiness.how(labels) != readiness.OPENAI:
        # A co-host group or a server without the OpenAI API (readiness.py),
        # asked on a port this container publishes.
        running, ports = _inspect_ports(runner, runtime, container)
        check = readiness.ready_check(labels, ports)
        return running and check is not None and readiness.answers(
            check, timeout_s=_PROBE_TIMEOUT_S
        )
    base_url = endpoint_for(prepare, port)
    answers = discovery.probe(base_url, timeout_s=_PROBE_TIMEOUT_S)
    if not answers and media:
        # Older media-server images serve no /v1/models.
        answers = _media_ready(base_url)
    return bool(
        answers
        and _healthy(base_url)
        and _serves_on(runner, runtime, container, prepare.endpoint_port or port)
    )


def _ready_detail(
    runner: Runner, runtime: str, container: str
) -> tuple[readiness.ReadyCheck | None, dict[str, readiness.CohostMember]]:
    """For a ready server judged other than by /v1/models: its check and, for a
    co-host group, its members (from its status endpoint), for the card."""
    labels = _labels(runner, runtime, container)
    if readiness.how(labels) == readiness.OPENAI:
        return None, {}
    check = readiness.ready_check(labels, _inspect_ports(runner, runtime, container)[1])
    if check is None or check.how != readiness.COHOST:
        return check, {}
    return check, readiness.cohost_members(check.url, timeout_s=_PROBE_TIMEOUT_S) or {}


def _labels(runner: Runner, runtime: str, container: str) -> dict:
    """The container's labels; empty when docker cannot say (the /v1/models
    test then applies, as it did before kinds were told apart)."""
    listed = runner.capture(
        [runtime, "inspect", "--format", "{{json .Config.Labels}}", container],
        tool=runtime, check=False,
    )
    try:
        labels = json.loads(listed.stdout or "null") if listed.returncode == 0 else None
    except ValueError:
        labels = None
    return labels if isinstance(labels, dict) else {}


def _media_ready(base_url: str) -> bool:
    url = base_url.removesuffix("/v1") + "/tt-liveness"
    try:
        with urllib.request.urlopen(url, timeout=_PROBE_TIMEOUT_S) as reply:
            return bool(json.loads(reply.read()).get("model_ready"))
    except (OSError, ValueError, AttributeError):
        return False


def _healthy(base_url: str) -> bool:
    url = base_url.removesuffix("/v1") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=_PROBE_TIMEOUT_S) as reply:
            return reply.status == 200
    except urllib.error.HTTPError as err:
        return err.code == 404
    except (OSError, ValueError):
        return False


def _boot_steps(engines: Sequence[str]) -> list[str]:
    return [phase.label for phase in phases_for(engines) if phase.planned] + [READY_ROW]


def _serves_on(runner: Runner, runtime: str, container: str, port: int) -> bool:
    """Whether `container` is running and is what listens on host `port`.

    What makes an answering endpoint this serve's rather than a neighbour's. A
    container on the host network publishes nothing, so for one of those
    running is all docker can vouch for.
    """
    running, ports = _inspect_ports(runner, runtime, container)
    return running and (not ports or port in ports)


def _inspect_ports(runner: Runner, runtime: str, container: str) -> tuple[bool, set[int]]:
    """(running, host ports it publishes). Not running when docker cannot say."""
    listed = runner.capture(
        [runtime, "inspect", "--format",
         "{{.State.Running}} {{json .NetworkSettings.Ports}}", container],
        tool=runtime, check=False,
    )
    running, _, raw = listed.stdout.strip().partition(" ")
    if listed.returncode != 0 or running != "true":
        return False, set()
    try:
        bindings = json.loads(raw) or {}
    except ValueError:
        bindings = {}
    return True, {
        int(binding["HostPort"])
        for published in bindings.values() if isinstance(published, list)
        for binding in published
        if isinstance(binding, dict) and str(binding.get("HostPort", "")).isdigit()
    }


def port_is_free(port: int) -> bool:
    """Whether this host port can be bound right now, the way docker will bind
    it (the wildcard address). A snapshot: something can still take it before
    the container starts, and then docker's own error stands."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("", port))
        except OSError:
            return False
    return True


def pick_free_port(preferred: int, *, attempts: int = 100) -> int | None:
    """The first free port at or above `preferred`, as tt-model picks its own."""
    for candidate in range(preferred, min(preferred + attempts, 65536)):
        if port_is_free(candidate):
            return candidate
    return None


def _ended_by_ctrl_c(follower: subprocess.Popen | None) -> bool:
    """Whether a `docker logs --follow` that just ended was ended by SIGINT."""
    if follower is None:
        return False
    try:
        code = follower.wait(timeout=1.0)
    except subprocess.TimeoutExpired:
        return False
    return code in _INTERRUPTED_EXITS


def _stopped_watching(runner: Runner, runtime: str, container: str | None) -> StoppedWatching:
    """The Ctrl-C, with what it left: the container tt was following, whether
    it still runs and on which chips."""
    if container is None:
        return StoppedWatching()
    running, held = _held_chips(runner, runtime, container)
    return StoppedWatching(container, running=running, chips=held)


def stall_after(phase_key: str | None) -> float:
    """How long the boot may be quiet at this step before tt says so."""
    return DEVICE_STALL_S if phase_key == "device" else STALL_S


def stall_hint(
    model_name: str,
    phase_key: str | None,
    last_line: str | None,
    quiet_s: float,
    *,
    held: Sequence[int] = (),
) -> list[str]:
    """What to say when a boot has written nothing for a while: for how long,
    its last line, and the likely cause with the commands for it. Pure."""
    said = f"no new output for {fmt_duration(quiet_s)}"
    if last_line and last_line.strip():
        said += f" · last line: {Redactor().text(last_line.strip())[:160]}"
    if phase_key == "device":
        reset = f"tt device reset {' '.join(map(str, held))}" if held else "tt device reset <chip>"
        return [
            said,
            (
                "A chip that does not open usually needs a reset: "
                f"`tt model stop {model_name}`, then `{reset}`, then serve it again."
            ),
        ]
    return [
        said,
        (
            "A cold boot can go quiet while it compiles or converts weights. If it stays "
            f"stuck: `tt model logs {model_name} --follow`, `tt model stop {model_name}`."
        ),
    ]


def _release(proc: subprocess.Popen) -> None:
    """Stop reading, without stopping the tool.

    run.py outlives a successful watch by a few seconds and the container
    outlives them both, so this never signals anything: it closes our end of the
    pipe and reaps the process if it has already finished.
    """
    if proc.stdout is not None:
        proc.stdout.close()
    proc.poll()


def _show_weights(view: Checklist, weights: WeightsProgress) -> int:
    """Draw what has landed; returns the bytes on disk."""
    sample = weights.sample()
    if sample is None:
        return 0
    done, total = sample
    if total > 0:
        view.progress(done, total, is_bytes=True)
    elif done:
        # No total from the Hub: say what has landed rather than guess at a
        # percentage of something we do not know.
        view.detail(fmt_bytes(done))
    return done


def _apply(view: Checklist, events) -> None:
    for event in events:
        if event.kind == "start":
            view.begin(event.label)
        elif event.kind == "done":
            view.done(event.label, event.detail)
        elif event.kind == "progress":
            view.progress(event.done, event.total, is_bytes=event.is_bytes)
        elif event.kind == "detail" and event.detail:
            view.detail(event.detail)


# -- failure ---------------------------------------------------------------------------
_HELD_RE = re.compile(
    r"Sysmem mapped at unexpected NOC address|CHIP_IN_USE|stale process holding"
    # tt-model refusing up front: every chip is mounted by a running container.
    r"|tt device\(s\) are free"
)
_FLAG_RE = re.compile(r"unrecognized arguments|error: argument|no such option")
_CONTAINER_FETCH_RE = re.compile(
    r"(?:Downloading weights for model|Loading HuggingFace model):\s*(\S+)"
)
_RESET_RE = re.compile(
    r"Try resetting the board|Timed out while waiting for active ethernet core"
    r"|reset chips first"  # qwen-tt, on chips a tt-metal model left its fabric firmware on
)
# A device that will not open: servers stay up after it (the media server,
# tt-model's image servers answering /health 500), so the log has to say so.
_FATAL_RE = re.compile(rf"Worker \d+ device init failed|{_RESET_RE.pattern}")


def _boot_error(
    model_name: str,
    evidence_from,
    *,
    raw_log: Path,
    exited: bool,
    deadline_s: int,
    cause: TTError | None = None,
    verbose: bool = False,
    diagnosis: dict | None = None,
) -> TTError:
    """Say why the serve did not reach ready, quoting the line that explains it.

    Never a dump of the last N lines: the full output is on disk and named in the
    error, and the one line worth reading has usually scrolled past hundreds of
    traceback lines by the time the container exits.
    """
    evidence = list(evidence_from.evidence())
    joined = "\n".join(evidence)
    # No "see the log" in next_step: the error panel prints details["log_path"]
    # under every error, and saying it twice reads as noise.
    if diagnosis:
        # The backend worked out why itself; it knows things we do not.
        return TTError(
            f"{model_name} could not start: "
            f"{_text(diagnosis.get('cause')) or 'the boot failed'}.",
            why=_text(diagnosis.get("detail")) or _text(diagnosis.get("evidence")) or None,
            next_step="  ".join(str(a) for a in diagnosis.get("actions") or ()) or None,
            exit_code=ExitCode.TOOL_FAILED,
            details={"log_path": str(raw_log)},
        )
    if _HELD_RE.search(joined):
        return TTError(
            f"{model_name} could not start: the Tenstorrent device is already in use.",
            why="Another process has the card open — usually another served model, "
            "or a stale one that did not release it.",
            next_step="`tt model ps` to see what is running, `tt model stop <model>` "
            "to free the card, then re-run.",
            exit_code=ExitCode.TOOL_FAILED,
            details={"log_path": str(raw_log)},
        )
    if _FLAG_RE.search(joined):
        return TTError(
            f"{model_name} could not start: the engine rejected one of the arguments.",
            why="Everything `tt serve` does not recognise is forwarded to the "
            "engine, and it refused one of them.",
            next_step="Drop it, or check `tt serve --help` for the flag you meant — "
            "tt's own options must come before the model name.",
            exit_code=ExitCode.USAGE,
            details={"log_path": str(raw_log)},
        )
    if _RESET_RE.search(joined):
        return TTError(
            f"{model_name} could not start: the Tenstorrent device needs a reset.",
            why="tt-metal could not bring the mesh up — an ethernet core did not "
            "come back, which is what a board left in a bad state by an earlier "
            "run looks like.",
            next_step="`tt device reset`, then re-run. If it repeats, check "
            "`tt model ps` for another server still holding the card.",
            exit_code=ExitCode.TOOL_FAILED,
            details={"log_path": str(raw_log)},
        )
    if "Address already in use" in joined:
        return TTError(
            f"{model_name} could not start: its port is already taken.",
            why="Something else was listening when the server tried to bind.",
            next_step=f"Serve it elsewhere: `tt serve {model_name} --port <other>`.",
            exit_code=ExitCode.TOOL_FAILED,
            details={"log_path": str(raw_log)},
        )
    if exited:
        return TTError(
            f"{model_name} stopped before the server was ready.",
            # The log first: `cause` only ever says "exited with status 1", while
            # the line the tool printed on its way out names the actual reason.
            why=_tt_spelling(_last_meaningful(evidence) or (cause.what if cause else "")) or None,
            next_step="The saved output has the full traceback."
            if verbose
            else "Re-run with `tt --verbose serve` to watch the server's own output "
            "as it happens.",
            exit_code=ExitCode.TOOL_FAILED,
            details={"log_path": str(raw_log)},
        )
    return TTError(
        f"{model_name} did not report ready within {deadline_s // 60} minutes.",
        why="The server is still running — a cold boot compiles kernels and can "
        "simply be slow.",
        next_step=f"Keep watching with `tt model logs {model_name} --follow`, raise the "
        f"bound with {READY_TIMEOUT_ENV}=<seconds>, or stop it with "
        f"`tt model stop {model_name}`.",
        exit_code=ExitCode.TOOL_FAILED,
        details={"log_path": str(raw_log)},
    )


_NOISE_PREFIXES = ("^", 'File "', "return ", "self.", "raise ")
#: tt-model's refusal of a second serve (preparation._ALREADY_RUNNING_RE), when
#: tt quotes it: its `tt-model stop <model>` names a program the user never ran
#: and may not have on PATH (tt runs its own pin), and `tt model stop <model>`
#: takes the same argument. Only that exact form: a refusal naming an instance
#: (`--name`, which `tt model stop` lacks) and every other tt-model command keep
#: tt-model's spelling, because their flags are not tt's.
_REFUSAL_STOP_RE = re.compile(
    r"(?P<lead>is already running\. Stop it first:\s+)tt-model stop (?P<model>\S+)\s*$"
)


def _tt_spelling(text: str) -> str:
    """tt-model's already-running refusal, with its stop command as tt's."""
    return _REFUSAL_STOP_RE.sub(r"\g<lead>tt model stop \g<model>", text)


def _last_meaningful(evidence: Sequence[str]) -> str | None:
    """The last line that reads like a cause, skipping traceback scaffolding."""
    for line in reversed([ln.strip() for ln in evidence if ln.strip()]):
        if not line.startswith(_NOISE_PREFIXES) and "Traceback" not in line:
            return line[:300]
    return None


def _text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""
