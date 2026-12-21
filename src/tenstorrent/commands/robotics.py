# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt robotics` — TT-Robotics, through its own `tt-robotics` command.

TT-Robotics serves robot policies on this machine's chips, checks and benchmarks
them, trains, simulates, validates datasets, and ships a reference app. It is its
own CLI, and tt neither reimplements nor lists any of it: every argument after
`robotics` (`--help`, `--version` and `--` included) is handed to `tt-robotics`
unchanged with `exec_tty`, so its help has one source, its exit code is the
command's exit code, and a verb TT-Robotics adds works here the day it ships.

What tt adds:

* the install: TT-Robotics is a lazy uv tool, installed at its pin on first use
  under the registry's per-tool lock, so two first uses install it once, and said
  in one line first, so the wait before the first help is not a silent pause. When
  tt's pin moves while a TT-Robotics runs (the web app, a training run), the call
  runs the installed one, rather than reinstall it under that process, and so it does,
  with a warning, when the update to the new pin fails, which leaves the installed
  one as it was;
* tt's own pieces, in the environment (`_env`): the `tt` that is running, tt's
  Hugging Face cache, `TT_ROBOTICS_FRONTEND=tt` so TT-Robotics' hints name `tt
  robotics` commands, and, for a verb that starts or stops models (`_starts_models`),
  the tt-model tt pins (TT-Robotics serves stacks with it, and the one on PATH may
  not be the pinned one) and the Hugging Face token. Help, the version and the verbs
  that only read need neither: they never install tt-model, never fail for want of
  it, and never see the token;
* tab completion after `tt robotics` (`Verbatim.shell_complete`): TT-Robotics'
  own, from its command tree, read with its Python; never an install;
* tt's global flags, which come before `robotics` and so never reach TT-Robotics'
  parser (`_forward_flags`): `--json` is added to its arguments (each verb that
  prints a result takes it), `--offline` and `--no-color` reach it and every tt it
  runs as TT_OFFLINE / HF_HUB_OFFLINE and NO_COLOR, `-v` and `--no-pager` concern
  only tt's own install output, and `-q` is refused: TT-Robotics has no quiet mode.
"""

from __future__ import annotations

import importlib
import os
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import typer
from typer.core import TyperCommand

from ..cli import handle_tt_errors
from ..context import AppContext, get_app_context
from ..errors import ExitCode, TTError
from ..modelhub.hub import hf_home_dir, hf_token
from ..tools.registry import env_var_for, short_version

TOOL = "tt-robotics"

# Said before the install, so the first `tt robotics …` is not a long pause before any
# help. The size is what the install takes on disk at the pin (the tool, its simulator
# and the CPU build of torch), counted as `tt self remove-tool` frees it: the uv cache
# tt installs it from and the venv hardlinked from it. 2.8 GB at 89faaab; re-measure
# when the pin moves.
FIRST_USE = "Installing TT-Robotics for its first use (once per version, about 3 GB on disk)…"

# TT-Robotics' help and version options. Click handles them before anything runs (help
# at any level, the version at the top), so a call with one needs nothing of tt's.
HELP_FLAGS = frozenset({"-h", "--help"})
VERSION_FLAGS = frozenset({"-V", "--version"})

# TT-Robotics' verbs that never start or stop a model, at the pinned release: they read
# tt's catalog, what runs, logs and served policies, or work on files. TT-Robotics runs
# tt-model itself only to bring stacks up and down (`serve --stack`, `stop --stack`,
# `demo up` and `down`, the web app's buttons, `train --take-chips`), so these never need
# it. Any verb not named here or in READ_ONLY_DEMO_VERBS, one a later TT-Robotics adds
# included, gets tt-model: a wrong guess costs an install, never a broken command.
# Re-check these and DEMO_GROUPS when the pin moves.
READ_ONLY_VERBS = frozenset(
    {"list", "status", "logs", "spec", "check", "bench", "sim", "dataset", "home"}
)

# The reference app's verbs (`demo …`) that only read, by the words after `demo`: its
# recipes and status read files and probe what runs, and the rest ask the running app over
# HTTP. Those that were top-level before v3 answer to their old names too (`tt robotics
# recipes`), hidden aliases TT-Robotics keeps for a release; `status` and `dataset` are
# not among them: at the top level they are robotics verbs (READ_ONLY_VERBS).
READ_ONLY_DEMO_VERBS = tuple(
    tuple(verb.split())
    for verb in (
        "recipes",
        "status",
        "open",
        "jobs",
        "skill list",
        "skill show",
        "lesson list",
        "lesson show",
        "audit show",
        "dataset inspect",
    )
)

# `demo`'s groups. Alone, each prints its help, as `demo` alone does, so nothing runs.
# The old top-level names of the first five do the same; at the top level, `dataset` and
# `sim` are robotics verbs (READ_ONLY_VERBS).
DEMO_GROUPS = frozenset(
    {"vision", "skill", "lesson", "audit", "task", "dataset", "sim"}
)


# Run by TT-Robotics' own Python (`-I -c COMPLETE WORD… INCOMPLETE`): completes the
# words after `tt robotics` from TT-Robotics' command tree with the click its Typer
# uses, one `type<TAB>value<TAB>help` line per candidate. Exits 1 on anything
# unexpected (an older or newer layout), which reads as "nothing to offer".
COMPLETE = r"""
import sys
try:
    from typer.main import get_command
    try:
        from typer._click import shell_completion as sc
    except ImportError:
        from click import shell_completion as sc
    from tt_robotics.cli import app

    class Complete(sc.ShellComplete):
        name = "tt"
        source_template = ""

        def source_vars(self):
            return {}

        def get_completion_args(self):
            return [], ""

        def format_completion(self, item):
            return ""

    args, incomplete = sys.argv[1:-1], sys.argv[-1]
    for item in Complete(get_command(app), {}, "tt-robotics", "_").get_completions(args, incomplete):
        print(item.type, item.value, " ".join(str(item.help or "").split()), sep="\t")
except Exception:
    sys.exit(1)
"""


class Verbatim(TyperCommand):
    """A command that parses nothing: every token after its name is TT-Robotics'.

    `ignore_unknown_options` alone is not enough, because click still consumes
    `--help` and `--`, and `tt robotics demo run -- …` must reach TT-Robotics as typed.
    """

    def parse_args(self, ctx, args):
        ctx.args = list(args)
        return []

    def shell_complete(self, ctx, incomplete):
        """Tab completion after `tt robotics`: TT-Robotics' own verbs and options."""
        return complete(list(ctx.args), incomplete)


def complete(args: list[str], incomplete: str) -> list:
    """TT-Robotics' completions for `tt robotics ARGS… INCOMPLETE`, as click
    CompletionItems, from the TT-Robotics tt resolves (an override included). A tab
    press never installs anything: nothing is offered until TT-Robotics is installed,
    nor when its Python cannot read its command tree within a few seconds."""
    from .._compat import click
    from ..config.paths import get_paths
    from ..config.store import ConfigStore
    from ..tools.registry import ToolRegistry

    try:
        item_class = importlib.import_module(f"{click.__name__}.shell_completion").CompletionItem
        paths = get_paths()
        binary = ToolRegistry(paths, ConfigStore(paths)).resolve(TOOL)
    except (ImportError, AttributeError, TTError):
        return []
    python = Path(os.path.realpath(binary)).parent / "python"
    if not python.is_file():
        return []
    try:
        proc = subprocess.run(
            [str(python), "-I", "-c", COMPLETE, *args, incomplete],
            capture_output=True,
            text=True,
            stdin=subprocess.DEVNULL,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    if proc.returncode != 0:
        return []
    items = []
    for line in proc.stdout.splitlines():
        kind, _, rest = line.partition("\t")
        value, _, help_ = rest.partition("\t")
        if value:
            items.append(item_class(value, type=kind or "plain", help=help_ or None))
    return items


def _tt_binary() -> str | None:
    """The `tt` that is running: the entry point beside this interpreter (uv tool,
    pipx and venv installs all put it there), else the one on PATH."""
    beside = Path(sys.executable).parent / "tt"
    return str(beside) if beside.is_file() else shutil.which("tt")


def _before_dashdash(args: list[str]) -> list[str]:
    """The arguments TT-Robotics' own parser reads: everything before a `--`."""
    return args[: args.index("--")] if "--" in args else args


def _starts_models(args: list[str]) -> bool:
    """Whether this call may start or stop a model, and so needs tt-model.

    The verb is the first argument that is not an option (TT-Robotics' top level
    takes only flags), and a `demo` verb the words after it (neither `demo` nor its
    groups take options). No verb is the first screen, and `demo` or one of
    DEMO_GROUPS with no verb under it is its help: nothing runs. A word after a `--`
    there is still the verb (click runs `demo -- up` as `demo up`), and tt does not
    read past a `--`, so that call gets tt-model. A help or version flag means
    nothing runs; READ_ONLY_VERBS and READ_ONLY_DEMO_VERBS never start or stop
    anything."""
    head = _before_dashdash(args)
    verb_at = next((i for i, arg in enumerate(head) if not arg.startswith("-")), len(head))
    if any(arg in HELP_FLAGS for arg in head) or any(
        arg in VERSION_FLAGS for arg in head[:verb_at]
    ):
        return False
    words = tuple(arg for arg in head if not arg.startswith("-"))
    if words and words[0] in READ_ONLY_VERBS:
        return False
    rest = words[1:] if words[:1] == ("demo",) else words  # or an old top-level name
    if not rest or (len(rest) == 1 and rest[0] in DEMO_GROUPS):
        return len(args) > len(head) + 1  # a verb after the `--`, else nothing runs
    # A read-only verb, with whatever arguments.
    return not any(rest[: len(verb)] == verb for verb in READ_ONLY_DEMO_VERBS)


def _env(appctx: AppContext, args: list[str]) -> dict[str, str]:
    """What a forwarded run gets on top of the caller's environment.

    A TT_ROBOTICS_* value or HF_TOKEN the user exported wins. HF_HOME is
    hf_home_dir(), the cache every `tt serve` path uses (it already honours an
    exported HF_HOME unless tt's config names another), so a stack TT-Robotics
    serves and a model `tt serve` serves share one copy of the weights.

    The Hugging Face token goes only where it is used. A model TT-Robotics serves
    through `tt serve` gets it from that tt; the containers tt-model starts for a
    stack get it only from tt-model's own environment, so a call that may start
    models is given the token hf_token() finds: tt secrets, where `tt model login`
    keeps it, else `hf auth login`'s file. Help, the version and the read-only verbs
    never see it. None of them calls the Hub, and a tt they run reads tt secrets
    itself; huggingface_hub does not, so a verb that came to download from the Hub
    would have to be given the token too.
    """
    env: dict[str, str] = {"TT_ROBOTICS_FRONTEND": "tt"}
    starts_models = _starts_models(args)
    if starts_models and not os.environ.get("TT_ROBOTICS_TT_MODEL"):
        # ensure, not resolve: on a box where tt never installed its tt-model,
        # TT-Robotics would otherwise fall back to whatever tt-model is on PATH.
        env["TT_ROBOTICS_TT_MODEL"] = str(appctx.registry.ensure("tt-model", offline=appctx.offline))
    tt = _tt_binary()
    if tt:
        env["TT_ROBOTICS_TT"] = tt
    token = hf_token(appctx.config) if starts_models else None
    if token:
        env["HF_TOKEN"] = token[0]
    env = {key: value for key, value in env.items() if not os.environ.get(key)}
    env["HF_HOME"] = str(hf_home_dir(appctx.config))
    return env


def _forward_flags(appctx: AppContext, args: list[str]) -> tuple[list[str], dict[str, str]]:
    """tt's global flags, for the TT-Robotics call: (its arguments, environment to add).

    `tt --json robotics status` is `tt-robotics status --json`: the flag goes before
    a `--` (after one it would be a verb's argument) unless it is there already, and
    a verb without --json says so itself. --offline reaches it and the tt commands
    it runs (TT_OFFLINE) and Hugging Face downloads (HF_HUB_OFFLINE); --no-color
    reaches its output as NO_COLOR, which Rich honours. -q cannot reach anything:
    refused, with where to go instead, rather than ignored."""
    out = appctx.output
    if out.quiet:
        raise TTError(
            "TT-Robotics has no quiet mode, so tt's -q would not quiet it.",
            next_step=f"Run it without -q: {shlex.join(['tt', 'robotics', *args])}. "
            "For output a script reads, add --json after the command.",
            exit_code=ExitCode.USAGE,
            reason="robotics.quiet_unsupported",
        )
    head = _before_dashdash(args)
    if out.json_mode and "--json" not in head:
        args = [*head, "--json", *args[len(head) :]]
    env: dict[str, str] = {}
    if appctx.offline:
        env.update(TT_OFFLINE="1", HF_HUB_OFFLINE="1")
    if out.no_color:
        env["NO_COLOR"] = "1"
    return args, env


def _overridden(appctx: AppContext) -> bool:
    """An env or config override names the TT-Robotics binary: tt installs nothing."""
    return bool(os.environ.get(env_var_for(TOOL)) or appctx.config.get(f"tools.override.{TOOL}"))


def _stale_install(appctx: AppContext) -> Path | None:
    """The TT-Robotics tt installed at another pin than this tt's, if that is so."""
    done = appctx.registry.state.get(TOOL)
    if _overridden(appctx) or not (done and done.path.exists()):
        return None
    return done.path if done.version != appctx.registry.spec(TOOL).golden_version else None


def _installed_version(appctx: AppContext) -> str:
    """The TT-Robotics version tt's record names, short."""
    done = appctx.registry.state.get(TOOL)
    return short_version(done.version) if done else "?"


def _will_install(appctx: AppContext) -> bool:
    """What registry.ensure(TOOL) is about to decide: install, unless an env or config
    override names a binary or TT-Robotics is already installed at its pin."""
    if _overridden(appctx):
        return False
    done = appctx.registry.state.get(TOOL)
    if not (done and done.path.exists()):
        return True
    # A stale TT-Robotics that is running is kept (ensure's keep_in_use), not replaced.
    return _stale_install(appctx) is not None and not appctx.registry.processes_using(TOOL)


@handle_tt_errors
def robotics(ctx: typer.Context) -> None:
    """Robot policies on Tenstorrent: serve, check, bench, train, simulate (TT-Robotics)."""
    appctx = get_app_context(ctx)
    args, flag_env = _forward_flags(appctx, ctx.args)
    binary = _stale_install(appctx) if appctx.offline else None
    if binary is not None:
        # Any TT-Robotics can take the call; the new pin can wait for the network.
        appctx.output.ui.note(
            "Offline: running the installed TT-Robotics; updating it to this tt's pin "
            "needs the network once."
        )
    else:
        binary = _ensure_tt_robotics(appctx, ctx.args)
    appctx.runner.exec_tty([str(binary), *args], env={**_env(appctx, args), **flag_env})


def _ensure_tt_robotics(appctx: AppContext, typed: list[str]) -> Path:
    """TT-Robotics at this tt's pin, installed first if need be (said in one line)."""
    stale = _stale_install(appctx)
    pin = short_version(appctx.registry.spec(TOOL).golden_version or "")
    if _will_install(appctx):
        if stale is None:
            appctx.output.ui.note(FIRST_USE)
        else:
            appctx.output.ui.note(
                f"Updating TT-Robotics {_installed_version(appctx)} to {pin}, this tt's pin…"
            )
    # Any TT-Robotics can take the call, so neither of two cases replaces one under a
    # running process: another tt installing it (at its own pin, mid-upgrade) is waited
    # for and its install run; one that runs (the web app, a training run) when this tt
    # pins another version is kept, and the new pin installs after it stops.
    try:
        return appctx.registry.ensure(
            TOOL, offline=appctx.offline, reuse_concurrent=True, keep_in_use=True
        )
    except TTError as err:
        # An update that failed (the new pin's build, the network) left the installed
        # TT-Robotics as it was, and that one can take the call too.
        kept = _stale_install(appctx) if err.reason == "tool.update_failed" else None
        if kept is not None and err.details.get("tool") == TOOL:
            log = err.details.get("log_path")
            appctx.output.warn(
                f"{err.what} Running {_installed_version(appctx)} for this call; the next "
                f"one tries {pin} again." + (f" Full output: {log}" if log else "")
            )
            return kept
        if err.reason != "tool.offline_not_cached" or err.details.get("tool") != TOOL:
            raise
        raise TTError(
            "TT-Robotics is not installed yet, and installing it needs the network once.",
            why="--offline is set, and no copy of it is cached on this machine.",
            next_step=f"Run {shlex.join(['tt', 'robotics', *typed])} once without "
            "--offline (about 3 GB); later runs work offline.",
            exit_code=ExitCode.OFFLINE,
            reason="robotics.offline_not_installed",
            details=err.details,
        ) from err
