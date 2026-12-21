# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt launch` — point a client at a model that is already being served.

tt does not start the model's server: it discovers what `tt serve` (or tt-model)
has running, checks the model can do what the client needs, and then either
configures an installed client and hands over the terminal, or — with consent —
starts a client that runs as a container.

One connect command per client, all sharing `_connect` and telling themselves
apart by `ctx.info_name`, so `tt launch --help` enumerates the clients and adding
one stays a change to the registry alone.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
import sys
from pathlib import Path

import typer
from rich.console import Group
from rich.table import Table
from rich.text import Text

from .._compat import confirm
from ..backends.serving.inference_server import InferenceServerBackend
from ..backends.serving.model_manager import ModelManagerBackend
from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import get_app_context
from ..errors import ExitCode, TTError
from ..features import enabled
from ..launchers import LAUNCHERS, Launcher, notebook
from ..launchers.apps.jupyter import TOOL as TOOL_JUPYTER
from ..launchers.apps.plugin import PluginLauncher, check_requirements, parse_caps
from ..launchers.base import (
    DEFAULT_WEB_PORT,
    LaunchEnv,
    LaunchOptions,
    Preparation,
    RunningModel,
    resolve_executable,
    serves_chat,
    tool_call_parser,
    tool_calling_models,
)
from ..launchers.discovery import DEFAULT_PORT, base_url_for, discover
from ..modelhub import toolmodels
from ..modelhub.catalog import ModelCatalog

launch_app = typer.Typer(
    help="Connect a client to a model tt is already serving.", no_args_is_help=True
)
# Reserved by the group itself: a client may not be named any of these.
SUBCOMMANDS = ("list", "stop", "disconnect", "plugin")


def complete_tool(incomplete: str) -> list[str]:
    return [name for name in LAUNCHERS if name.startswith(incomplete)]


def _stdin_isatty() -> bool:
    """Test seam: CliRunner replaces sys.stdin, so tests patch this, not isatty."""
    return sys.stdin.isatty()


def _launcher(tool: str) -> Launcher:
    # A TT Studio plugin started with `tt launch plugin FOLDER` is stopped and removed
    # by its id: `tt launch stop plugin:com.example.chat`.
    if tool.lower().startswith("plugin:") and len(tool) > len("plugin:"):
        return PluginLauncher.from_id(tool.split(":", 1)[1])
    launcher = LAUNCHERS.get(tool.lower())
    if launcher is None:
        raise TTError(
            f"Unknown client {tool!r}.",
            why=f"tt launch supports: {', '.join(sorted(LAUNCHERS))}.",
            next_step="Run `tt launch list` to see them.",
            exit_code=ExitCode.USAGE,
        )
    return launcher


def _installed_or_none(launcher: Launcher, config, output) -> str | None:
    """A soft check for a listing/preview: "not installed" is an expected, cheap
    answer here, so it skips the fresh-shell retry `resolve_executable` otherwise
    pays for a miss that would actually block the user."""
    try:
        return resolve_executable(launcher, config, output, retry_path=False)
    except TTError:
        return None


def _local_candidate_ports(appctx) -> list[int]:
    """Ports tt itself is serving on, read off running containers via docker —
    the same lookup `tt model stop` uses to find a model's container. Ordered by
    backend, not meaningfully rankable otherwise."""
    ports: list[int] = []
    inference = InferenceServerBackend(
        appctx.registry, appctx.runner, appctx.config, appctx.output
    )
    try:
        ports += [c.port for c in inference.running_containers() if c.port]
    except TTError:
        pass  # no docker/podman, or it failed — model_manager or the plain default may still work
    model_manager = ModelManagerBackend(
        appctx.registry, appctx.runner, appctx.config, appctx.output
    )
    try:
        ports += model_manager.running_ports()
    except TTError:
        pass
    return ports


def _discover_local(appctx, *, refuse: bool = True) -> list[RunningModel]:
    """Every model found without --port/--url: on every container tt itself
    started, or (docker absent, or nothing found there) tt's plain default
    port. Aggregated across every port that answers — with more than one
    container running, --model has to be able to find one regardless of which
    container actually serves it, not just whichever answers first.

    With nothing found, a tool's own server (tt-bio's controller) is named as the
    reason and refused, which prints. `refuse=False` leaves that out, for a caller
    that goes on without a model: it gets the plain error to catch."""
    ports = _local_candidate_ports(appctx) or [DEFAULT_PORT]
    served: list[RunningModel] = []
    last_error: TTError | None = None
    for port in ports:
        try:
            served += discover(f"http://127.0.0.1:{port}/v1")
        except TTError as exc:
            last_error = exc
    if not served:
        # Something may be being served all the same, which is why "serve one"
        # would be the wrong advice: the tool says what it is, and that no client
        # here can use it.
        if refuse:
            toolmodels.refuse_non_openai(
                appctx,
                "There is no server here for a client to connect to.",
                wanted="every `tt launch` client",
            )
        raise last_error
    return served


def _deep_research_llm(appctx, served: list[RunningModel]) -> str | None:
    """deep-research's LLM, when its recipe's models are the ones serving (the others
    embed and rerank, and tt's catalog may know none)."""
    if not enabled("deep-research"):
        return None
    from ..deep_research import serving_llm

    try:
        llm = serving_llm(appctx)
    except TTError:
        return None  # deep-research's trouble must not stop another client's launch
    if llm not in {s.served_id for s in served}:
        return None
    appctx.output.status(f"Using {llm}, the LLM of the deep-research recipe that is serving.")
    return llm


def _select(appctx, served: list[RunningModel], wanted: str | None) -> RunningModel:
    """The model to connect to, with its catalog entry attached when tt knows it."""
    catalog = ModelCatalog()
    # cached_sizes={} skips the HF cache scan: matching only needs names.
    resolved = [
        dataclasses.replace(s, entry=catalog.find(s.served_id, cached_sizes={}))
        for s in served
    ]
    if wanted is None:
        if len(resolved) > 1:
            appctx.output.warn(
                f"the server is serving {len(resolved)} models; using "
                f"{resolved[0].served_id} (choose with --model)."
            )
        return resolved[0]
    target = wanted.lower()
    for candidate in resolved:
        names = {candidate.served_id.lower()}
        if candidate.entry is not None:
            names |= {candidate.entry.name.lower(), candidate.entry.hf_repo.lower()}
        if target in names:
            return candidate
    raise TTError(
        f"{wanted} is not being served at {resolved[0].base_url}.",
        why="The server reports: " + ", ".join(s.served_id for s in resolved) + ".",
        next_step=f"Serve it first (`tt serve {wanted}`), or drop --model.",
        exit_code=ExitCode.USAGE,
    )


def _check_capability(appctx, launcher: Launcher, model: RunningModel, *, force: bool) -> None:
    """Refuse a model the client cannot actually work with."""
    entry = model.entry
    if entry is None:
        if launcher.requires_tool_calling:
            appctx.output.warn(
                f"{model.served_id} is not in the model catalog — tt cannot confirm "
                f"it supports the tool calling {launcher.id} needs."
            )
        return
    chat = serves_chat(entry)
    if chat and (tool_call_parser(entry) or not launcher.requires_tool_calling):
        return
    if not chat:
        what = f"{entry.name} is not a language model."
        why = (
            f"{launcher.id} needs chat completions; tt serves {entry.name} "
            f"({entry.model_type}) through {', '.join(entry.engines) or 'no vLLM engine'}."
        )
    else:
        what = f"{entry.name} cannot do tool calling."
        why = (
            f"{launcher.id} needs a model served with a vLLM tool-call parser, and "
            f"the support list publishes none for {entry.name}."
        )
    if force:
        appctx.output.warn(f"{why} Continuing because --force was given.")
        return
    alternatives = tool_calling_models(ModelCatalog())
    step = "Deploy a model with tool calling instead"
    if alternatives:
        step += f", e.g. `tt serve {alternatives[0]}` ({', '.join(alternatives)})"
    raise TTError(
        what,
        why=why,
        next_step=f"{step}.",
        exit_code=ExitCode.UNSUPPORTED,
        details={"model": entry.name, "tool": launcher.id},
    )


def _ask(appctx, question: str, *, yes: bool) -> None:
    """Ask before touching a file tt does not own, or pulling and starting a
    container. Non-interactive without --yes is a usage error rather than a silent
    yes: these edit your configuration or download gigabytes."""
    if yes:
        return
    if appctx.output.json_mode or appctx.output.quiet or not _stdin_isatty():
        raise TTError(
            "Refusing to make changes without confirmation.",
            why="stdin is not a terminal (or --json/--quiet is in effect), so there "
            "is no way to ask.",
            next_step="Re-run with --yes once you have checked `--dry-run`.",
            exit_code=ExitCode.USAGE,
        )
    if not confirm(f"{question}. Continue?"):
        raise TTError("Nothing was changed.", exit_code=ExitCode.OK)


# -- connect (one command per client) ---------------------------------------------
def _connect(
    ctx: typer.Context,
    model: str = typer.Option(
        None,
        "--model",
        help="Which served model to connect to, when more than one is running.",
    ),
    port: int = typer.Option(
        None, "--port", min=1, max=65535, help="Port the model is served on."
    ),
    url: str = typer.Option(
        None, "--url", help="Full OpenAI-compatible base URL, ending in /v1."
    ),
    web_port: int = typer.Option(
        None,
        "--web-port",
        min=1,
        max=65535,
        help=f"Host port for a web UI (default {DEFAULT_WEB_PORT}, or the next free one).",
    ),
    web: bool = typer.Option(
        False,
        "--web",
        help="Open the client's web UI instead of its terminal UI, where it has one.",
    ),
    force: bool = typer.Option(
        False, "--force", help="Connect even if the model cannot do tool calling."
    ),
    yes: bool = typer.Option(
        False, "--yes", "-y", help="Skip the confirmation prompt."
    ),
    no_exec: bool = typer.Option(
        False, "--no-exec", help="Prepare the client but do not start it."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be done, and change nothing."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    # Which client this is comes from the invoked command name, so every client
    # shares this one implementation.
    launcher = _launcher(ctx.info_name)
    if web and not getattr(launcher, "web_ui", False):
        raise TTError(
            f"{launcher.id} has no web UI to open.",
            why="--web is for clients that ship their own web interface.",
            next_step="Drop --web to use its terminal UI.",
            exit_code=ExitCode.USAGE,
        )
    if url is None and port is None:
        served = _discover_local(appctx)
        if model is None and len(served) > 1:
            model = _deep_research_llm(appctx, served)
    else:
        served = discover(base_url_for(url, port))
    target = _select(appctx, served, model)
    _check_capability(appctx, launcher, target, force=force)
    # A dry run must not require the client to be installed. It still resolves one
    # when it can, so what it reports (an existing container, say) is the truth on
    # this machine rather than a guess.
    executable = (
        _installed_or_none(launcher, appctx.config, appctx.output)
        if dry_run
        else resolve_executable(launcher, appctx.config, appctx.output)
    )
    options = LaunchOptions(
        web_port=web_port or DEFAULT_WEB_PORT,
        web_port_pinned=web_port is not None,
        web=web,
    )
    prep = launcher.plan(target, options, executable=executable, runner=appctx.runner)
    # A terminal client is still configured under --no-exec — that is what the flag
    # is for. For a service, starting it is the only action, so it waits for start.
    start = not dry_run and not no_exec and not (json_mode and launcher.hands_over_terminal)
    act = start or (launcher.hands_over_terminal and not dry_run)
    env = LaunchEnv(executable, appctx.runner, appctx.output)
    if act:
        if prep.consent:
            _ask(appctx, prep.consent, yes=yes)
        launcher.apply(target, prep, env)
    appctx.output.emit(_payload(launcher, target, prep, acted=act), renderer=_renderer)
    if start:
        launcher.handoff(target, prep, env)


for _name, _launcher_obj in LAUNCHERS.items():
    # An adapter that needs no served model is not connecting anything, so it is
    # not this command: it brings its own (`jupyter`, below).
    if not getattr(_launcher_obj, "needs_model", True):
        continue
    launch_app.command(
        _name,
        help=f"Connect {_name} ({'terminal client' if _launcher_obj.hands_over_terminal else 'web service'}).",
    )(handle_tt_errors(_connect))


# -- jupyter -----------------------------------------------------------------------
@launch_app.command("jupyter")
@handle_tt_errors
@toolmodels.documented(
    """
    For a notebook that folds — one that has to `import tt_bio` and open a chip —
    use `tt bio start`, which is this with tt-bio's own interpreter and a starter
    notebook that folds on the chips that are free. Neither holds a chip while the
    notebook is open: a cell takes one when it runs.
    """
)
def jupyter(
    ctx: typer.Context,
    directory: str = typer.Option(
        None, "--dir", "-d", help="Where the notebooks are (default: ~/tt-notebooks)."
    ),
    port: int = typer.Option(
        None,
        "--port",
        min=1,
        max=65535,
        show_default=False,
        help=f"Port for the notebook server. Default {notebook.DEFAULT_PORT}, and tt "
        "moves up to the next free port if it is taken; a port named here is used as "
        "named or reported as busy.",
    ),
    no_browser: bool = typer.Option(
        False, "--no-browser", help="Never open a browser, even with a display."
    ),
    model: str = typer.Option(
        None, "--model", help="Which served model the notebook should point at."
    ),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be done, and change nothing."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Open JupyterLab on this machine (installs it the first time).

    Unlike the other clients here it needs nothing served: a notebook is worth
    having on its own. When a model is being served, the notebook is told where it
    is, in `TT_MODEL_URL` and `OPENAI_BASE_URL`.

    tt's tool directory is on the notebook's PATH, so a cell can call `tt` and
    the tools it installed by name.
    """
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    launcher = _launcher("jupyter")

    workdir = Path(directory).expanduser() if directory else Path.home() / "tt-notebooks"
    # Pointed at a model only if one is already being served: nothing here starts
    # one, and a notebook with nothing behind it is the ordinary case. Asking for a
    # particular model and finding none is still an error — that was a request.
    # Only then is a tt-bio controller worth refusing over: without --model the
    # notebook opens anyway, and a refusal printed first would say otherwise.
    try:
        served = _discover_local(appctx, refuse=bool(model))
    except TTError:
        if model:
            raise
        served = []
    target = _select(appctx, served, model) if served else None

    # `--json` and `--dry-run` both stop short of starting anything, so neither
    # installs 190 MB to answer a question, and neither mints a token for a server
    # that will not exist.
    starting = not (dry_run or json_mode)
    executable = str(appctx.registry.ensure(
        TOOL_JUPYTER, offline=appctx.offline
    )) if starting else launcher.locate(appctx)
    pinned = port is not None
    port = port or notebook.DEFAULT_PORT
    if starting or not pinned:
        # The port a run takes, which is the next free one when the default is busy.
        # `--dry-run` and `--json` say that port too, or the plan would name a port
        # the run does not use. One asked for by name is reported as asked: nothing
        # is binding it here, and the run is where it is found busy.
        port = notebook.choose_port(
            port,
            pinned=pinned,
            executable=executable,
            runner=appctx.runner,
            warn=appctx.output.warn,
        )
    token = notebook.new_token() if starting else ""
    browser = not no_browser and notebook.has_display()
    argv = notebook.lab_argv(
        executable or "jupyter", port=port, directory=workdir, browser=browser
    )
    env = notebook.with_tools_on_path(
        dict(os.environ), appctx.paths.tool_bin_dir, notebook.tt_dir()
    )
    if token:
        env[notebook.TOKEN_ENV] = token
    if target is not None:
        env |= {
            "TT_MODEL_URL": target.base_url,
            "TT_MODEL_ID": target.served_id,
            "OPENAI_BASE_URL": target.base_url,
        }

    url = notebook.url_for(port, token)
    payload = {
        "directory": str(workdir),
        "port": port,
        "url": url,
        "model": None if target is None else {"id": target.served_id, "url": target.base_url},
        "command": argv,
        "started": starting,
    }

    def render(data: dict) -> Group:
        lines = [Text(f"Notebooks: {data['directory']}")]
        if data["model"]:
            lines.append(Text(f"Serving now: {data['model']['id']} at {data['model']['url']}"))
        lines += [
            Text(each)
            for each in notebook.directions(data["url"], data["port"], display=browser)
        ]
        if not data["started"]:
            lines.append(Text(f"Would run: {shlex.join(data['command'])}"))
        return Group(*lines)

    # soft_wrap, because the URL and the `ssh -L` line are there to be copied: rich
    # crops a long line to the terminal rather than folding it, and a URL missing its
    # last ten characters is a token that does not work. The terminal wraps instead.
    appctx.output.emit(payload, renderer=render, soft_wrap=True)
    if not starting:
        # Handing the terminal to a server and emitting clean JSON on it are
        # mutually exclusive, as they are for `tt bio start`.
        return
    workdir.mkdir(parents=True, exist_ok=True)
    appctx.runner.exec_tty(argv, env=env)


# -- plugin: a TT Studio plugin folder, run without Studio ---------------------------
@launch_app.command("plugin", no_args_is_help=True)
@handle_tt_errors
def plugin(
    ctx: typer.Context,
    folder: str = typer.Argument(help="The plugin's folder: its manifest.json and Dockerfile."),
    image: str = typer.Option(
        None, "--image", help="Run this already-built image instead of building the folder."
    ),
    cap: list[str] = typer.Option(
        None,
        "--cap",
        help="CAPABILITY=URL: an OpenAI-style server for one capability (repeatable), "
        "e.g. image-generation=http://127.0.0.1:8001/v1. The discovered model serves the rest.",
    ),
    lan: bool = typer.Option(
        False,
        "--lan",
        help="Also share the plugin's UI on the local network, to anyone with the link tt prints "
        "(plain HTTP; they use it as you). Each launch makes a new link. Needs plugin SDK 1.8.2.",
    ),
    lan_port: int = typer.Option(
        None, "--lan-port", min=1, max=65535, help="Host port for the shared UI (default 8091, or the next free one)."
    ),
    host_network: bool = typer.Option(
        False,
        "--host-network",
        help="Share the host's network (bound to 127.0.0.1) so the plugin reaches a loopback "
        "model server directly, for hosts whose firewall drops container traffic to it.",
    ),
    model: str = typer.Option(
        None, "--model", help="Which served model to use, when more than one is running."
    ),
    port: int = typer.Option(None, "--port", min=1, max=65535, help="Port the model is served on."),
    url: str = typer.Option(None, "--url", help="Full OpenAI-compatible base URL, ending in /v1."),
    web_port: int = typer.Option(
        None,
        "--web-port",
        min=1,
        max=65535,
        help=f"Host port for the plugin (default {DEFAULT_WEB_PORT}, or the next free one).",
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    no_exec: bool = typer.Option(False, "--no-exec", help="Show the plan, start nothing."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Show what would be done, and change nothing."),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Run a TT Studio plugin on its own, against the model tt is serving.

    Builds the folder's Dockerfile, runs it the way TT Studio runs plugins (read-only,
    no capabilities, its storage as volumes) with plugin SDK 1.7's standalone mode, and
    publishes it on 127.0.0.1. Its settings page is at /_tt/configure. Stop it with
    `tt launch stop plugin:<id>`, remove it with `tt launch disconnect plugin:<id>`.
    """
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    launcher = PluginLauncher.from_folder(folder, image=image, caps=parse_caps(cap), host_network=host_network,
                                          lan=lan, lan_port=lan_port)
    # Contracts: refuse hardware the plugin doesn't run on before building anything, and
    # take its secrets from tt's store.
    if (launcher.manifest.get("requires") or {}).get("hardware"):
        for warning in check_requirements(launcher.manifest, _detected_hardware(appctx)):
            appctx.output.warn(warning)
    if launcher.secret_names:
        launcher.use_secrets(*_secret_source(appctx))
    if url is None and port is None:
        served = _discover_local(appctx)
    else:
        served = discover(base_url_for(url, port))
    target = _select(appctx, served, model)
    executable = (
        _installed_or_none(launcher, appctx.config, appctx.output)
        if dry_run
        else resolve_executable(launcher, appctx.config, appctx.output)
    )
    options = LaunchOptions(web_port=web_port or DEFAULT_WEB_PORT, web_port_pinned=web_port is not None)
    prep = launcher.plan(target, options, executable=executable, runner=appctx.runner)
    start = not dry_run and not no_exec
    env = LaunchEnv(executable, appctx.runner, appctx.output)
    if start:
        if prep.consent:
            _ask(appctx, prep.consent, yes=yes)
        launcher.apply(target, prep, env)
    appctx.output.emit(_payload(launcher, target, prep, acted=start), renderer=_renderer)
    if start:
        launcher.handoff(target, prep, env)


def _detected_hardware(appctx) -> str | None:
    """This box's board in tt's names (`p150x4`), or None when tt can't tell."""
    from ..backends.device import get_device_backend
    from ..backends.serving.inference_server import infer_device_config

    try:
        return infer_device_config(get_device_backend(appctx).snapshot().devices)
    except TTError:
        return None


def _secret_source(appctx):
    """tt's secret store for a plugin's secrets, or (None, why it can't be read)."""
    from ..secrets import SecretsManager

    manager = SecretsManager.from_context(appctx)
    try:
        status = manager.status()
    except TTError as exc:
        return None, exc.why or str(exc)
    if not status.reachable or not status.initialized:
        return None, "the store isn't running; `tt secrets init` starts it"
    if not status.has_keys:
        return None, f"tt holds no key for the store at {status.address}"
    return manager, None


# -- list -------------------------------------------------------------------------
@launch_app.command("list")
@handle_tt_errors
def list_apps(
    ctx: typer.Context,
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Show every client tt can connect, and whether each is usable now."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    appctx.output.emit(_catalog(appctx), renderer=_catalog_renderer)


def _catalog(appctx) -> list[dict]:
    """What each client is and whether it could run right now."""
    rows = []
    for launcher in LAUNCHERS.values():
        # An adapter that knows where its own program lives (tt installs Jupyter)
        # is asked; the rest are looked for on PATH, as before.
        finder = getattr(launcher, "locate", None)
        executable = (
            finder(appctx) if finder else _installed_or_none(launcher, appctx.config, appctx.output)
        )
        # Container clients report container_state and host services service_state;
        # either is one cheap question, so a listing can afford to ask.
        container = getattr(launcher, "container_state", None)
        # A host service is asked only where the adapter says the service is the
        # client (`service_is_the_client`). Hermes has a `service_state` too, for
        # `tt launch stop`, but it answers about its optional dashboard: asking it
        # here would list Hermes as "stopped" while `tt launch hermes` works.
        service = (
            getattr(launcher, "service_state", None)
            if getattr(launcher, "service_is_the_client", False)
            else None
        )
        state = container or service
        # Asked once: for a container client this is a `docker inspect`.
        now = state(executable, appctx.runner) if state else None
        rows.append(
            {
                "tool": launcher.id,
                "kind": getattr(
                    launcher,
                    "kind",
                    "terminal" if launcher.hands_over_terminal else "web service",
                ),
                "requires_tool_calling": launcher.requires_tool_calling,
                "needs_model": getattr(launcher, "needs_model", True),
                "configures": launcher.target(),
                "needs": " or ".join(launcher.binaries),
                "available": executable is not None,
                # tt installs this one itself, so "not here yet" is not a problem
                # the person has to solve before running it.
                "installs": getattr(launcher, "installs_itself", False),
                # `state` covers both kinds; `container_state` is kept as it was,
                # so anything reading this JSON for containers still works.
                "state": now,
                "container_state": now if container else None,
            }
        )
    return rows


def _catalog_renderer(rows: list[dict]) -> Table:
    table = Table(title="tt launch", show_header=True, header_style="bold")
    for column in ("client", "kind", "model", "status", "configures"):
        table.add_column(column, overflow="fold")
    for row in rows:
        # Running first: a notebook tt can see but has no binary for is running, not
        # waiting to be installed.
        if row["state"] == "running":
            status = "[green]running[/green]"
        elif not row["available"] and row.get("installs"):
            status = "[dim]installs on use[/dim]"
        elif not row["available"]:
            status = f"[dim]needs {row['needs']}[/dim]"
        elif row["state"] == "stopped":
            status = "stopped"
        else:
            status = "ready"
        if not row.get("needs_model", True):
            wants = "none needed"
        else:
            wants = "tool calling" if row["requires_tool_calling"] else "any chat model"
        table.add_row(
            row["tool"],
            row["kind"],
            wants,
            status,
            row["configures"],
        )
    return table


# -- stop / disconnect ------------------------------------------------------------
@launch_app.command("stop", no_args_is_help=True)
@handle_tt_errors
def stop(
    ctx: typer.Context,
    tool: str = typer.Argument(help="Client to stop.", autocompletion=complete_tool),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Stop a client's web service (a container, or Hermes' dashboard), keeping its data."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    launcher = _launcher(tool)
    # Container clients report container_state; a terminal client with a web mode
    # (Hermes) reports service_state instead.
    state = getattr(launcher, "service_state", None) or getattr(launcher, "container_state", None)
    if state is None:
        raise TTError(
            f"{launcher.id} is not something tt runs.",
            why="It is a client on your machine; tt only writes its configuration.",
            next_step=f"Quit {launcher.id} itself, or run `tt launch disconnect "
            f"{launcher.id}` to undo its configuration.",
            exit_code=ExitCode.USAGE,
        )
    finder = getattr(launcher, "locate", None)
    executable = finder(appctx) if finder else resolve_executable(
        launcher, appctx.config, appctx.output
    )
    if state(executable, appctx.runner) != "running":
        appctx.output.status(f"{launcher.target()} is not running.")
        appctx.output.emit({"tool": launcher.id, "stopped": False}, renderer=lambda _: None)
        return
    launcher.stop(LaunchEnv(executable, appctx.runner, appctx.output))
    appctx.output.status(f"Stopped {launcher.target()}; its data is kept.")
    appctx.output.emit({"tool": launcher.id, "stopped": True}, renderer=lambda _: None)


@launch_app.command("disconnect", no_args_is_help=True)
@handle_tt_errors
def disconnect(
    ctx: typer.Context,
    tool: str = typer.Argument(
        help="Client to disconnect.", autocompletion=complete_tool
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip the confirmation prompt."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Show what would be undone, and change nothing."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Undo what tt configured for a client, leaving its own data alone."""
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    launcher = _launcher(tool)
    executable = _installed_or_none(launcher, appctx.config, appctx.output)
    plan = launcher.disconnect_plan(executable, appctx.runner)
    payload = {
        "tool": launcher.id,
        "target": launcher.target(),
        "what": plan,
        "undone": False,
    }
    if plan is None:
        appctx.output.status(f"Nothing to undo for {launcher.id}.")
        appctx.output.emit(payload, renderer=lambda _: None)
        return
    if dry_run:
        appctx.output.status(f"Would undo: {plan}")
        appctx.output.emit(payload, renderer=lambda _: None)
        return
    _ask(appctx, f"Undo: {plan}", yes=yes)
    if executable is None and not launcher.hands_over_terminal:
        raise TTError(
            f"{' or '.join(launcher.binaries)} is not installed.",
            why=f"Removing {launcher.target()} needs a container runtime.",
            next_step=launcher.install_hint,
            exit_code=ExitCode.TOOL_MISSING,
        )
    launcher.disconnect(LaunchEnv(executable or "", appctx.runner, appctx.output))
    appctx.output.status(f"Done: {plan}")
    appctx.output.emit({**payload, "undone": True}, renderer=lambda _: None)


# -- shared rendering -------------------------------------------------------------
def _payload(launcher: Launcher, model: RunningModel, prep: Preparation, *, acted: bool) -> dict:
    return {
        "tool": launcher.id,
        "model": model.served_id,
        "catalog_name": model.entry.name if model.entry else None,
        "base_url": model.base_url,
        "tool_call_parser": tool_call_parser(model.entry) if model.entry else None,
        "config_path": str(prep.config.path) if prep.config else None,
        "config_key": prep.config.key if prep.config else None,
        "config_block": prep.config.block if prep.config else None,
        "url": prep.url,
        "env": prep.env,
        "steps": prep.steps,
        "applied": acted,
        **prep.rows,
    }


def _renderer(payload: dict) -> Group:
    verb = "connected" if payload["applied"] else "would connect"
    table = Table(title=f"tt launch {payload['tool']} — {verb}", show_header=False)
    table.add_column("field", style="bold")
    table.add_column("value", overflow="fold")
    model = payload["model"]
    if payload["catalog_name"] and payload["catalog_name"] != model:
        model += f"  [dim]({payload['catalog_name']})[/dim]"
    table.add_row("model", model)
    table.add_row("endpoint", payload["base_url"])
    table.add_row("tool-call parser", payload["tool_call_parser"] or "—")
    # The last four are tt launch plugin's own rows; other clients don't have them.
    for key in ("container", "image", "endpoint_in_container", "plugin", "capabilities", "secrets", "settings",
                "shared_on_lan"):
        if payload.get(key):
            table.add_row(key.replace("_", " "), payload[key])
    if payload["config_path"]:
        table.add_row(
            "config", f"{payload['config_path']}  [dim]({payload['config_key']})[/dim]"
        )
    if payload["url"]:
        table.add_row("open", payload["url"])
    for key, value in (payload.get("env") or {}).items():
        table.add_row(key, value)
    body = [table]
    if not payload["applied"]:
        if payload["config_block"]:
            body += [
                Text("\nblock:", style="bold"),
                Text(json.dumps(payload["config_block"], indent=2), style="dim"),
            ]
        if payload["steps"]:
            body.append(Text("\ncommands:", style="bold"))
            body += [
                Text(" ".join(shlex.quote(a) for a in step), style="dim")
                for step in payload["steps"]
            ]
    return Group(*body)
