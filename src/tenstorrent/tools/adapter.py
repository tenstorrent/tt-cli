# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Running a command whose implementation lives in a package of its own.

`tt bio` is the first: everything it does is in tt-bio-adapter, a separate
distribution tt installs like any other tool (`supplement.toml`), and tt-cli
keeps only a command that starts it. This module is the tt side of that
arrangement, and nothing in it is about tt-bio:

* `host_document` is what tt tells the adapter when it starts it: how to call tt
  back, which chips nothing holds, and where the tool the adapter wraps is. It
  travels in one environment variable, as JSON.
* `run` starts the adapter as a child with the terminal, waits, and returns its
  exit status. tt stays the parent so that the command is counted and the update
  notice follows it, as for any other tt command.
* `ask` runs one of the adapter's own JSON commands and reads the answer, for the
  places where tt needs a fact rather than a hand-over (`modelhub/toolmodels.py`).

The other direction is `commands/host.py`: the hidden `tt host` commands an
adapter calls back for what has to be asked or done later.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from ..backends.serving import chips
from ..errors import ExitCode, TTError

HOST_VERSION = 1


@dataclass(frozen=True)
class Adapter:
    """One command implemented outside tt-cli."""

    tool: str  # the adapter's own entry in supplement.toml
    wraps: str  # the tool it runs, whose path and pin tt passes it
    host_env: str  # where the host document goes
    result_env: str  # where the adapter leaves a failure's reason slug


BIO = Adapter(
    tool="tt-bio-adapter",
    wraps="tt-bio",
    host_env="TT_BIO_ADAPTER_HOST",
    result_env="TT_BIO_ADAPTER_RESULT",
)


def tt_argv() -> list[str]:
    """How to run this same tt again, from any directory and any PATH."""
    return [sys.executable, "-m", "tenstorrent"]


# -- what tt knows -----------------------------------------------------------------------
def chips_document(appctx) -> dict:
    """Which chips are on this machine and which of them nothing holds.

    `free` is None when that could not be determined, and `problem` says why:
    "no_chips", "no_runtime", or what `chips.unreadable_because` reports
    ("denied", "unreachable", "failed") with the runtime's own words in `said`.
    None and [] are different answers: None is "tt has nothing trustworthy to
    say", [] is a definite "every chip is busy".

    Never raises for a missing container runtime: a host without one has no
    containers holding chips either, which is a good answer, not an error.
    """
    present = chips.all_ids()
    doc: dict = {
        "present": present,
        "free": None,
        "leased": sorted(chips.leased(present)),
        "problem": None,
        "runtime": None,
        "said": None,
    }
    if not present:
        return {**doc, "problem": "no_chips"}
    runtime = shutil.which("docker") or shutil.which("podman")
    if runtime is None:
        return {**doc, "problem": "no_runtime"}
    doc["runtime"] = runtime
    free_now = chips.free(appctx.runner, runtime, present)
    if free_now is not None:
        return {**doc, "free": free_now}
    problem, said = chips.unreadable_because(appctx.runner, runtime)
    return {**doc, "problem": problem, "said": said or None}


def tool_document(
    appctx, name: str, *, action: str | None = None, offline: bool = False
) -> dict:
    """Where a tool is, and whether it is the one tt pins.

    `action` is "ensure" (install it at the pin if it is missing or behind) or
    "install" (install it at the pin again, which is how a changed `deps` list
    reaches an environment whose version did not move). A TTError becomes the
    document's `error`, in `TTError.to_dict()`'s shape, for the adapter to raise
    as its own: it is the adapter's command the user is looking at.
    """
    registry = appctx.registry
    doc: dict = {
        "name": name,
        "path": None,
        "source": None,
        "pinned": None,
        "behind": None,
        "error": None,
    }
    try:
        spec = registry.spec(name)
        doc["pinned"] = spec.golden_version
        if action == "ensure":
            registry.ensure(name, offline=offline)
        elif action == "install":
            registry.install(spec, offline=offline)
        # `resolve` raises the "not installed" error, in tt's words.
        doc["path"] = str(registry.resolve(name))
        found = registry._resolve_or_none(name)
        doc["source"] = found[1] if found else None
        behind = registry.behind_pin(name)
        doc["behind"] = list(behind) if behind else None
    except TTError as err:
        doc["error"] = err.to_dict()["error"]
    return doc


def host_document(appctx, adapter: Adapter) -> dict:
    return {
        "version": HOST_VERSION,
        "tt": tt_argv(),
        "offline": bool(appctx.offline),
        "chips": chips_document(appctx),
        "tool": tool_document(appctx, adapter.wraps),
    }


def global_flags(appctx) -> list[str]:
    """tt's own global flags, as the adapter takes them in front of its command."""
    output = appctx.output
    flags = [
        flag
        for flag, on in (
            ("--json", output.json_mode),
            ("--quiet", output.quiet),
            ("--verbose", output.verbose),
            ("--no-color", output.no_color),
            ("--offline", appctx.offline),
            ("--no-pager", output.no_pager),
        )
        if on
    ]
    return flags


# -- finding and starting the adapter ----------------------------------------------------
def locate(appctx, adapter: Adapter) -> Path | None:
    """The adapter if it is installed. Never installs."""
    try:
        return appctx.registry.resolve(adapter.tool)
    except TTError:
        return None


def ensure(appctx, adapter: Adapter) -> Path:
    """The adapter, installed at tt's pin if it is missing or behind."""
    return appctx.registry.ensure(adapter.tool, offline=appctx.offline)


def _environment(appctx, adapter: Adapter, extra: dict[str, str] | None = None) -> dict[str, str]:
    env = dict(os.environ)
    env[adapter.host_env] = json.dumps(host_document(appctx, adapter))
    env.update(extra or {})
    return env


# The signals a parent that is only waiting passes on. SIGINT and SIGQUIT are not
# among them: the terminal sends those to the whole foreground group, so the
# adapter has had them already, and it decides what Ctrl-C means.
_FORWARDED = (signal.SIGTERM, signal.SIGHUP)


def _wait(process: subprocess.Popen) -> int:
    """Wait for the child with the terminal, as a parent that owns none of it."""
    previous = {}

    def forward(signum, _frame) -> None:
        try:
            process.send_signal(signum)
        except OSError:
            pass

    try:
        for signum in _FORWARDED:
            previous[signum] = signal.signal(signum, forward)
        for signum in (signal.SIGINT, signal.SIGQUIT):
            previous[signum] = signal.signal(signum, signal.SIG_IGN)
    except ValueError:
        pass  # not the main thread (a test runner): the child still gets the terminal's
    try:
        code = process.wait()
    finally:
        for signum, handler in previous.items():
            signal.signal(signum, handler)
    # Killed by a signal: the status a shell would report for it.
    return 128 - code if code < 0 else code


def run(appctx, adapter: Adapter, args: list[str]) -> tuple[int, str | None]:
    """Run the adapter's command to the end. Returns its exit status and, when it
    failed with an error of its own, that error's reason slug."""
    binary = ensure(appctx, adapter)
    # Give the terminal back first: a spinner thread left running would paint over
    # whatever the adapter draws.
    appctx.output.release_ui()
    handle, result = tempfile.mkstemp(prefix="tt-adapter-", suffix=".json")
    os.close(handle)
    try:
        argv = [str(binary), *global_flags(appctx), *args]
        try:
            process = subprocess.Popen(
                argv, env=_environment(appctx, adapter, {adapter.result_env: result})
            )
        except OSError as exc:
            raise TTError(
                f"Cannot run {binary}.",
                why=str(exc),
                next_step=f"`tt update --include-lazy` reinstalls {adapter.tool}.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="adapter.cannot_run",
                details={"tool": adapter.tool},
            ) from exc
        code = _wait(process)
        reason = None
        try:
            reason = json.loads(Path(result).read_text() or "{}").get("reason")
        except (OSError, ValueError):
            pass
        return code, reason
    finally:
        try:
            os.unlink(result)
        except OSError:
            pass


def hand_over(appctx, adapter: Adapter, args: list[str]) -> None:
    """Run the adapter's command as this one: return if it succeeded, and end with
    its exit status if it did not.

    A failure is a `TTError` that is already `shown`: the adapter has said what
    went wrong, in its own words, so the error carries its exit code and reason
    (to the usage statistics, and to a caller with more names to go through) and
    is not drawn again. Whoever catches one must leave it undrawn too."""
    import typer

    code, reason = run(appctx, adapter, args)
    if code == 0:
        return
    try:
        exit_code = ExitCode(code)
    except ValueError:
        exit_code = None
    if reason is None and exit_code in (None, ExitCode.INTERRUPTED):
        # Ctrl-C, a signal, or a status that is not one of tt's and came with no
        # reason: not a failure to report and carry on from. The command ends
        # here, with exactly that status.
        raise typer.Exit(code)
    raise TTError("", exit_code=exit_code or ExitCode.ERROR, reason=reason, shown=True)


def ask(appctx, adapter: Adapter, args: list[str], *, timeout: float = 30.0) -> dict | None:
    """One of the adapter's JSON commands, answered, or None: when the adapter is
    not installed, did not answer in time, or printed something that is not a
    document. Never installs, and never raises: the callers are listings, which
    must still list everything else.

    No host document goes with it. These are questions about the adapter's own
    side (its models, what it is serving), and working out who holds the chips
    to ask them would cost a container query on every `tt model list`.
    `appctx` may be None where the caller has none (the catalogue)."""
    if appctx is None:
        from ..context import AppContext

        appctx = AppContext.create()
    binary = locate(appctx, adapter)
    if binary is None:
        return None
    env = dict(os.environ)
    env.pop(adapter.host_env, None)
    try:
        asked = subprocess.run(
            [str(binary), *args],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=timeout,
            check=False,
        )
        doc = json.loads(asked.stdout) if asked.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None
    return doc if isinstance(doc, dict) else None
