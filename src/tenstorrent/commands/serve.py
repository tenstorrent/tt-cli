# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt serve` — run inference (or benchmarks/evals) on a model.

Three serving paths. With no flag, the path is picked by the model name: a
name in tt-inference-server's released spec goes to tt-inference-server; a name
only TT-Studio's catalog knows goes to studio; a Hugging Face bundle id
(`namespace/name`) neither knows falls back to tt-model. `--inference-server`,
`--studio` or `--model-manager` forces one — studio deploys every model in its
catalog, tt-inference-server's included — and with no model at all opens a
picker of what that backend serves."""

from __future__ import annotations

import json
import re
import shlex
import sys
from enum import Enum

import typer
from rich.console import Group
from rich.table import Table
from rich.text import Text

from ..backends.device import get_device_backend
from ..backends.serving.inference_server import (
    _ONE_CHIP_DEVICES,
    START_PHASE,
    InferenceServerBackend,
    choose_device,
    infer_device_config,
)
from ..backends.serving.model_manager import (
    ModelManagerBackend,
    looks_like_bundle_id,
)
from ..backends.bio import catalogue as bio
from ..backends.serving.studio import StudioBackend
from .._compat import confirm, prompt
from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import get_app_context
from ..errors import ExitCode, TTError
from ..models.model import ModelInfo
from ..modelhub import bundles
from ..modelhub.catalog import ModelCatalog, unknown_model_error
from ..modelhub.completions import complete_model
from ..tools.registry import env_var_for


PANEL_BUNDLE = "tt-model bundles"


class Workflow(str, Enum):
    server = "server"
    benchmarks = "benchmarks"
    evals = "evals"


class Backend(str, Enum):
    auto = "auto"
    inference_server = "inference-server"
    studio = "studio"
    model_manager = "model-manager"
    # Never asked for by a flag: a tt-bio model has one path, and its name picks it.
    bio = "tt-bio"


def _stdin_isatty() -> bool:
    """Test seam: CliRunner replaces sys.stdin, so tests patch this, not isatty."""
    return sys.stdin.isatty()


# The tt-inference-server and tt-model paths. Start is skipped, not dropped, when
# the child takes the terminal. tt-studio renders its own deploy, so the
# studio path declares no phases.
PHASES = ["Checks", "Prepare", START_PHASE]


def _autodetect_device(appctx) -> str | None:
    """Best-effort device config from our own tt-smi snapshot. run.py's built-in
    detection crashes on fresh checkouts (see backends/serving/inference_server.py), so serve
    passes --device explicitly whenever the host is confidently mappable."""
    ui = appctx.output.ui
    with ui.step("Detecting device configuration") as step:
        try:
            snap = get_device_backend(appctx).snapshot()
        except TTError as err:
            step.skip("auto-detect unavailable")
            appctx.output.warn(
                f"device auto-detect skipped ({err.what}) — "
                "pass --device if the server cannot infer it."
            )
            return None
        device = infer_device_config(snap.devices)
        if device is None:
            step.skip("no mappable device")
        else:
            step.detail(f"{device} (override with --device)")
    if device is None:
        seen = ", ".join(sorted({d.board_type or "?" for d in snap.devices})) or "none"
        # Actionable, so it is never folded, and it lands after the step collapses.
        appctx.output.warn(
            f"could not map detected boards ({seen}) to a device config — "
            "pass --device if the server cannot infer it."
        )
    return device


# Unknown options are collected into ctx.args and forwarded to tt-model for a bundle id.
SERVE_CONTEXT_SETTINGS = {"allow_extra_args": True, "ignore_unknown_options": True}

@handle_tt_errors
def serve(
    ctx: typer.Context,
    model: str = typer.Argument(
        None,
        help="Catalog model name (Llama-3.1-8B-Instruct), a tt-model bundle id "
        "(namespace/name), or the path of a local package's tt_kernel_manifest.json. "
        "Omit it with --inference-server/--studio/--model-manager to pick from a list.",
        autocompletion=complete_model,
    ),
    inference_server: bool = typer.Option(
        False,
        "--inference-server",
        help="Serve through tt-inference-server (default when its spec has the model).",
    ),
    studio: bool = typer.Option(
        False,
        "--studio",
        help="Serve through TT-Studio: any model in its catalog, tt-inference-server's "
        "included (default for the models only studio carries).",
    ),
    model_manager: bool = typer.Option(
        False,
        "--model-manager",
        help="Serve through tt-model (default for a bundle id, namespace/name).",
    ),
    workflow: Workflow = typer.Option(
        Workflow.server, "--workflow", help="server, benchmarks, or evals."
    ),
    device: str = typer.Option(
        None,
        "--device",
        help="Device config override (e.g. p300x2); default: auto-detect on host.",
    ),
    port: int = typer.Option(
        None,
        "--port",
        min=1,
        max=65535,
        help="Host port for the OpenAI-compatible API (default: the server's own).",
    ),
    offline: bool = typer.Option(
        False, "--offline", help="Use only pre-seeded caches; never download."
    ),
    force: bool = typer.Option(
        False,
        "--force",
        help="Serve even on a board tt records the model as failing on.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help="Show the resolved configuration and the command, without running it.",
    ),
    profile: str = typer.Option(
        None,
        "--profile",
        help="Bundles: serve this profile instead of the bundle's default "
        "(`tt model profiles NAME` lists them).",
        rich_help_panel=PANEL_BUNDLE,
    ),
    detach: bool = typer.Option(
        False,
        "--detach",
        help="Bundles: return once the container is up instead of following the boot.",
        rich_help_panel=PANEL_BUNDLE,
    ),
    print_only: bool = typer.Option(
        False,
        "--print",
        help="Bundles: print the exact launch command and environment instead of "
        "running it.",
        rich_help_panel=PANEL_BUNDLE,
    ),
    refresh: bool = typer.Option(
        False,
        "--refresh",
        help="Bundles: update to the Hub's newest revision before serving.",
        rich_help_panel=PANEL_BUNDLE,
    ),
    no_update_check: bool = typer.Option(
        False,
        "--no-update-check",
        help="Bundles: skip the advisory about a newer revision on the Hub.",
        rich_help_panel=PANEL_BUNDLE,
    ),
    no_weights: bool = typer.Option(
        False,
        "--no-weights",
        help="Bundles: do not pre-fetch the weights on the host; the engine loads "
        "them itself.",
        rich_help_panel=PANEL_BUNDLE,
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Bundles: serve an unverified bundle without asking.",
        rich_help_panel=PANEL_BUNDLE,
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Serve a model for inference via tt-inference-server, TT-Studio, or
    tt-model (for a bundle id neither catalog covers).

    The boot is shown as a live checklist — image, weights, device, KV cache,
    warmup — and the command returns once the endpoint answers. The server's own
    output is saved to a file the run names; `--verbose` also prints it.

    For a bundle id, anything tt serve does not recognize is passed to tt-model —
    its own flags and its vLLM passthrough: `tt serve ns/model -- --max-model-len 4096`.

    A tt-bio model (`tt model list --bio`) is served by tt-bio's controller: a
    process on this host, not a container, that keeps models loaded on the chips
    and takes work from `tt bio <command> --controller URL`. It is not an
    OpenAI-compatible endpoint. It serves on one free chip, as a catalog model
    does on a multi-chip box; `--device p300` (or p300x2, ...) makes it that
    board's number of chips, tt's choice of which, and
    anything tt serve does not recognize is passed to the controller, so
    `tt serve boltz2 -- --device_ids 0,1` names them exactly.
    """
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    offline = offline or appctx.offline
    # Unrecognized options are collected rather than rejected (see the command's
    # context_settings) so tt-model's vLLM passthrough reaches it unchanged.
    extra_args = list(ctx.args)
    backend = _requested_backend(
        inference_server=inference_server, studio=studio, model_manager=model_manager
    )
    # tt-model's own serve options, spelled the way it takes them. Declared here
    # so they show up in --help and in the dry-run plan, rather than only working
    # by accident of the passthrough.
    serve_flags = ["--profile", profile] if profile else []
    serve_flags += [
        flag
        for flag, on in (
            ("--detach", detach),
            ("--print", print_only),
            ("--refresh", refresh),
            ("--no-update-check", no_update_check),
            ("--no-weights", no_weights),
        )
        if on
    ]
    catalog = ModelCatalog()
    if model is None:
        model = _pick_model(appctx, catalog, backend)
    entry = catalog.find(model)
    if entry is None and backend is Backend.studio and looks_like_bundle_id(model):
        entry = _community_entry(model)
    chosen = _resolve_backend(entry, model, backend, catalog_origin=catalog.origin)
    if chosen is Backend.model_manager:
        _serve_with_tt_model_manager(
            appctx, model, catalog_origin=catalog.origin,
            workflow=workflow, device=device, offline=offline,
            port=port, serve_flags=serve_flags, extra_args=extra_args, dry_run=dry_run,
            yes=yes,
        )
        return
    if serve_flags and chosen is Backend.bio:
        given = [f for f in serve_flags if f.startswith("--")]
        verb = "only applies" if len(given) == 1 else "only apply"
        why = (
            "They configure how a bundle is served. A tt-bio model is served by "
            "tt-bio's controller, which has no profiles, no Hub revision to refresh "
            "and no weights for tt to pre-fetch."
        )
        if given == ["--detach"]:
            why = (
                "It makes a bundle's serve return instead of following the boot. For "
                "a tt-bio model that is already what happens: `tt serve` returns as "
                "soon as the controller's workers are ready."
            )
        raise TTError(
            f"{' and '.join(given)} {verb} to a tt-model bundle; {entry.name} is a "
            "tt-bio model.",
            why=why,
            next_step=f"Drop {'it' if len(given) == 1 else 'them'}: `tt serve "
            f"{entry.name}`. `--device` sizes the server, and `tt serve {entry.name} "
            "--dry-run` shows what would start.",
            exit_code=ExitCode.USAGE,
            reason="serve.bio.bundle_flag",
        )
    if serve_flags:
        given = [f for f in serve_flags if f.startswith("--")]
        verb = "only applies" if len(given) == 1 else "only apply"
        raise TTError(
            f"{' and '.join(given)} {verb} to a tt-model bundle; {entry.name} is "
            + ("a community model served by TT-Studio." if _is_community(entry) else "a catalog model."),
            why="They configure how a bundle is served; tt-inference-server and TT-Studio have "
            "no profiles or Hub revisions to refresh, and print their plan with --dry-run.",
            next_step="Drop the flag, or use `tt serve --dry-run`.",
            exit_code=ExitCode.USAGE,
        )
    if chosen is Backend.bio:
        _serve_with_bio(
            appctx, entry, workflow=workflow, device=device, port=port,
            offline=offline, force=force, extra_args=extra_args, dry_run=dry_run,
        )
        return
    if extra_args:
        raise TTError(
            f"Unrecognized arguments for a catalog model: {' '.join(extra_args)}",
            why="Extra arguments are passed through to tt-model, which only serves "
            "bundle ids; tt-inference-server takes its options from tt serve itself.",
            next_step="Drop them, or use `tt serve --workflow/--device`.",
            exit_code=ExitCode.USAGE,
        )
    if chosen is Backend.studio:
        _serve_with_studio(
            appctx, entry, workflow=workflow, device=device, offline=offline,
            port=port, dry_run=dry_run, yes=yes,
        )
        return
    server = InferenceServerBackend(
        appctx.registry, appctx.runner, appctx.config, appctx.output
    )
    if device is None:
        board = _autodetect_device(appctx)
        device = choose_device(entry, board) if board else None
    # Spec device_type keys are lowercased throughout (`tt model list --hw` does
    # the same), and every per-device lookup is by that key.
    device = device.lower() if device else device
    if dry_run:
        # No preflight and no install: a dry run must not require docker, or fetch
        # a checkout, to describe what it would do.
        plan = server.plan(
            entry, workflow=workflow.value, device=device, port=port, force=force
        )
        appctx.output.emit(plan, renderer=_plan_renderer)
        return
    # launch() owns Start.
    ui = appctx.output.ui
    ui.register_phases(PHASES)
    with ui.phase("Checks"):
        server.preflight(entry, workflow=workflow.value)
    with ui.phase("Prepare"):
        launch = server.prepare(
            entry,
            workflow=workflow.value,
            device=device,
            offline=offline,
            port=port,
            force=force,
        )
    code = server.launch(launch)
    if code:
        raise typer.Exit(code)


_BACKEND_FLAGS = {
    Backend.inference_server: "--inference-server",
    Backend.studio: "--studio",
    Backend.model_manager: "--model-manager",
}


def _requested_backend(
    *, inference_server: bool, studio: bool, model_manager: bool
) -> Backend:
    """The one path the flags ask for; none means auto. The flags are exclusive."""
    chosen = [
        b
        for b, on in (
            (Backend.inference_server, inference_server),
            (Backend.studio, studio),
            (Backend.model_manager, model_manager),
        )
        if on
    ]
    if len(chosen) > 1:
        raise TTError(
            "Pick one serving path.",
            why=" and ".join(_BACKEND_FLAGS[b] for b in chosen) + " were both given.",
            next_step="Pass at most one of --inference-server, --studio, --model-manager.",
            exit_code=ExitCode.USAGE,
        )
    return chosen[0] if chosen else Backend.auto


def _resolve_backend(
    entry: ModelInfo | None, model: str, backend: Backend, *, catalog_origin: str
) -> Backend:
    """Which path serves `model`. auto: tt-inference-server when its spec has the
    model, else studio, else a bundle id. An explicit choice the model does not
    offer is refused rather than handed to a tool that will fail later with less
    context."""
    if entry is None:
        if backend in (Backend.auto, Backend.model_manager):
            # _serve_with_tt_model_manager keeps the bundle-shape guard and its error.
            return Backend.model_manager
        raise TTError(
            f"{model} is not a {backend.value} model.",
            why=f"It is not in the model catalog ({catalog_origin}); only tt-model "
            "bundle ids (namespace/name) serve outside it.",
            next_step=f"Run `tt model list` to see what {backend.value} serves, or drop "
            f"{_BACKEND_FLAGS[backend]}.",
            exit_code=ExitCode.UNSUPPORTED,
        )
    if bio.is_bio(entry):
        # Before the backend flags are read: no flag changes the answer, and
        # "not served through studio" would be a true sentence about the wrong
        # thing. A tt-bio model is served one way, by tt-bio's own controller.
        runs = bio.BY_NAME.get(entry.name)
        if runs is None or not bio.served(runs):
            how = (
                f"\n  {runs.command}" if runs else f"\n  tt bio predict <input> --model {entry.name}"
            )
            raise TTError(
                f"{entry.name} is not a served model.",
                why="`tt serve` starts tt-bio's controller for a tt-bio model, and it "
                "does not run this one. "
                + (bio.why_not_served(runs) if runs else "It runs as a command instead."),
                next_step=f"Run it with:{how}\n"
                f"`tt model info {entry.name}` says what it does, and `tt bio example` "
                "writes an input to try it on.",
                exit_code=ExitCode.UNSUPPORTED,
                reason="serve.bio_model",
            )
        if backend is not Backend.auto:
            raise TTError(
                f"{entry.name} is not served through {backend.value}.",
                why="It is a tt-bio model: tt-bio's own controller serves it, on this "
                "host and not in a container.",
                next_step=f"Drop {_BACKEND_FLAGS[backend]}: `tt serve {entry.name}`.",
                exit_code=ExitCode.UNSUPPORTED,
                reason="serve.bio_model.backend",
            )
        return Backend.bio
    if backend is Backend.auto:
        return (
            Backend.inference_server
            if Backend.inference_server.value in entry.backends
            else Backend.studio
        )
    if backend is Backend.model_manager:
        raise TTError(
            f"{entry.name} is a catalog model, not a tt-model bundle.",
            why="model-manager serves bundle ids (namespace/name) only.",
            next_step=f"Drop --model-manager, or use `tt serve {entry.name} "
            f"{_BACKEND_FLAGS[Backend(entry.backends[0])]}`.",
            exit_code=ExitCode.USAGE,
        )
    if backend.value not in entry.backends:
        alternatives = " or ".join(
            f"`tt serve {entry.name} {_BACKEND_FLAGS[Backend(b)]}`" for b in entry.backends
        )
        raise TTError(
            f"{entry.name} is not served through {backend.value}.",
            why=f"tt serves it through {', '.join(entry.backends)}"
            + (
                "; TT-Studio's catalog does not carry it."
                if backend is Backend.studio
                else "."
            ),
            next_step=f"Use {alternatives}, or drop {_BACKEND_FLAGS[backend]}.",
            exit_code=ExitCode.UNSUPPORTED,
        )
    return backend


_COMMUNITY_MODEL_TYPE = "community"


def _is_community(entry: ModelInfo) -> bool:
    return entry.model_type == _COMMUNITY_MODEL_TYPE


def _community_entry(name: str) -> ModelInfo:
    """A catalog-shaped stand-in for a community model, so the studio path
    treats it like any other model it is asked to run."""
    return ModelInfo(name=name, hf_repo=name, model_type=_COMMUNITY_MODEL_TYPE, backends=["studio"])


def _community_bundle_names(appctx, device: str | None, *, exclude: set[str]) -> list[str]:
    """Verified community bundles for the picker that run on this device when it is
    known — the same rows `tt model list` shows for it, so a p150 bundle is offered
    on a p300x2. The Hub being unreachable costs the extra rows, not the picker."""
    try:
        found = bundles.search_community(config=appctx.config)
    except TTError as err:
        appctx.output.warn(
            f"Could not fetch community bundles: {err.what}. Showing catalog models only."
        )
        return []
    return [b.name for b in found if b.name not in exclude and bundles.runs_on(b, device)]


def _pick_model(appctx, catalog: ModelCatalog, backend: Backend) -> str:
    """Interactive fallback for `tt serve --studio` (or another path flag) with no
    model: a numbered list of what that backend serves here — for studio its
    whole catalog plus tt-model-manager community bundles — on stderr, answered
    with a number."""
    if appctx.output.json_mode or appctx.output.quiet or not _stdin_isatty():
        raise TTError(
            "No model given.",
            why="The interactive picker needs a terminal and is disabled with "
            "--json/--quiet.",
            next_step="Pass a model: `tt serve <model>` (see `tt model list`).",
            exit_code=ExitCode.USAGE,
        )
    choices_display = None
    if backend is Backend.model_manager:
        choices = [b.name for b in bundles.local_bundles(config=appctx.config)]
        if not choices:
            raise TTError(
                "No tt-model bundles are pulled on this machine.",
                next_step="`tt model list --community` to browse, "
                "`tt model pull <namespace>/<name>` to fetch one.",
                exit_code=ExitCode.ERROR,
            )
        label = "Pulled tt-model bundles"
    else:
        # Never the tt-bio rows: the picker opens for a path flag, and no path
        # flag serves them (`_resolve_backend`). Offering them here would be a
        # numbered list whose first answer is an error.
        models = [m for m in catalog.list() if not bio.is_bio(m)]
        if backend is not Backend.auto:
            models = [m for m in models if backend.value in m.backends]
        device = _autodetect_device(appctx)
        if device:
            models = [
                m for m in models if device in m.hardware and m.devices[device].supported
            ]
        if not models:
            raise TTError(
                f"No {backend.value} models for this machine.",
                next_step="`tt model list --all` shows every model on every device.",
                exit_code=ExitCode.ERROR,
            )
        choices = [m.name for m in models]
        label = f"Models for {device}" if device else "Models"
        if backend is Backend.auto:
            width = max(len(name) for name in choices)
            choices_display = [
                f"{m.name:<{width}}  {', '.join(m.backends)}" for m in models
            ]
        if backend is Backend.studio:
            community = _community_bundle_names(appctx, device, exclude=set(choices))
            if community:
                choices += community
    appctx.output.status(f"{label} ({backend.value}):")
    for i, text in enumerate(choices_display or choices, start=1):
        appctx.output.status(f"  {i:>3}. {text}")
    # err=True keeps the prompt on stderr: stdout stays the tool's own output.
    choice = prompt(
        "Model", default="1", value_proc=_choice_parser(len(choices)), err=True
    )
    return choices[choice - 1]


def _choice_parser(count: int):
    """A `prompt(value_proc=...)` that accepts a list number from 1 to `count`.

    Raising BadParameter makes the prompt ask again instead of aborting the
    command. This is deliberately not a click ParamType (IntRange): Typer does
    not re-export those, and the vendored module that held them was removed in
    Typer 0.29.0.
    """

    def parse(value: str) -> int:
        text = value.strip()
        if text.isdecimal() and 1 <= int(text) <= count:
            return int(text)
        raise typer.BadParameter(f"enter a number from 1 to {count}")

    return parse


def _serve_with_studio(
    appctx,
    entry: ModelInfo,
    *,
    workflow: Workflow,
    device: str | None,
    offline: bool,
    port: int | None,
    dry_run: bool,
    yes: bool = False,
) -> None:
    studio = StudioBackend(appctx.registry, appctx.runner, appctx.config, appctx.output)
    if workflow is not Workflow.server:
        raise studio.unsupported_workflow(workflow.value)
    # Studio asks about an unverified bundle itself, but only after its ~2 minute
    # stack-up, and refuses without a terminal; ask here first so a no costs nothing.
    unverified = _is_community(entry) and not _check_verified(appctx, entry.name)
    if dry_run:
        appctx.output.emit(studio.plan(entry, offline=offline), renderer=_plan_renderer)
        return
    if unverified:
        if appctx.output.json_mode or appctx.output.quiet or not _stdin_isatty():
            raise TTError(
                f"Refusing to serve unverified bundle {entry.name} through TT-Studio.",
                why="TT-Studio confirms unverified bundles itself, interactively, and "
                "--yes cannot answer for it.",
                next_step="Run it from a terminal, or use `tt serve "
                f"{entry.name} --model-manager --yes`.",
                exit_code=ExitCode.USAGE,
            )
        _confirm_unverified(appctx, entry.name, yes=yes)
    studio.preflight(entry)
    studio.serve(entry, offline=offline, device=device, port=port)


# What `tt serve <bio model>` will not take from the caller, because tt sets it.
_BIO_OWN_FLAGS = ("--port", "--no-local-workers")


# tt-bio's two ways to say which chips a controller serves on.
_BIO_CHIP_FLAGS = ("--device_ids", "--num_devices")


def _bio_chip_count(entry: ModelInfo, device: str) -> int:
    """How many chips `--device <config>` asks for, read the way the other serving
    paths read it (`InferenceServerBackend._place`): a one-chip configuration is
    one chip, tt's choice of which; anything else is the board it names.

    A tt-bio model has no per-board specification to look up, so the configuration
    is only a size here. It is still checked against the boards the model runs on
    and against this machine, so a typo or another machine's board is refused.
    """
    from ..backends.serving import chips as serving_chips

    if device not in entry.hardware:
        raise TTError(
            f"{entry.name} does not run on {device}.",
            why=f"tt-bio runs it on {', '.join(entry.hardware)}.",
            next_step=f"Drop --device to serve on one free chip, or pick the chips "
            f"with `tt serve {entry.name} -- --device_ids 0,1`.",
            exit_code=ExitCode.USAGE,
            reason="serve.bio.device_unknown",
        )
    present = len(serving_chips.all_ids())
    if device in _ONE_CHIP_DEVICES:
        count = 1
    else:
        sized = bundles._hardware_chips(device)
        # A name with no chip count in it (t3k) is the whole machine.
        count = sized[1] if sized else present
    if present and count > present:
        raise TTError(
            f"--device {device} is {count} chips, and this machine has {present}.",
            next_step=f"Drop --device to serve on one free chip, or pick the chips "
            f"with `tt serve {entry.name} -- --device_ids 0,1`.",
            exit_code=ExitCode.USAGE,
            reason="serve.bio.device_too_big",
        )
    return count


def _bio_enough_free(appctx, entry: ModelInfo, device: str, wanted: int) -> None:
    """Refuse a configuration there are not enough free chips for. Left to the
    grant, a count above what is free becomes what is free, which is right for a
    run and wrong for a server someone asked to be a particular size."""
    from . import bio as bio_cmd

    free = bio_cmd._check_chips(appctx).free
    if free is None or len(free) >= wanted:
        return
    raise TTError(
        f"--device {device} needs {wanted} chip{'s' if wanted != 1 else ''}, and "
        f"{len(free) or 'none'} {'is' if len(free) == 1 else 'are'} free.",
        why="The others are held by a served model or a tt-bio run.",
        next_step="`tt model ps` shows what is running, and `tt bio status` which "
        "chips are free."
        + (
            f" Or serve on what is free: `tt serve {entry.name} -- --device_ids "
            f"{','.join(map(str, free))}`."
            if free
            else ""
        ),
        exit_code=ExitCode.TOOL_FAILED,
        reason="serve.bio.device_not_free",
        details={"wanted": wanted, "free": free},
    )


def _bio_chips(env: dict[str, str]) -> list[int]:
    """The chips in a grant (`TT_BIO_LEASE_CARDS=0,1`), or none when tt made none."""
    from .bio import GRANT_ENV

    return [int(c) for c in env.get(GRANT_ENV, "").split(",") if c.strip().isdigit()]


def _serve_with_bio(
    appctx,
    entry: ModelInfo,
    *,
    workflow: Workflow,
    device: str | None,
    port: int | None,
    offline: bool,
    force: bool = False,
    extra_args: list[str],
    dry_run: bool,
) -> None:
    """Start a tt-bio controller for a tt-bio model, or say it is already served.

    One controller per model served, on its own chips and port, so a second
    tt-bio model beside the first is a second row in `tt model ps` that stops by
    itself, as it is for any other model.

    The chips, the compiler and the refusals are `tt bio controller`'s own
    (`commands/bio.py`): this is that command, detached, waited for and recorded,
    so that `tt model ps` and `tt model stop` know about it.
    """
    from ..backends.bio import serving
    from . import bio as bio_cmd

    model = bio.BY_NAME[entry.name]
    if workflow is not Workflow.server:
        raise TTError(
            f"--workflow {workflow.value} is not available for a tt-bio model.",
            why="benchmarks and evals are tt-inference-server workflows: they drive "
            "an OpenAI-compatible server, and a tt-bio model is served by tt-bio's "
            "controller, which is not one.",
            next_step=f"Drop --workflow to serve it: `tt serve {entry.name}`. To time "
            f"or score the model itself, run its command: `{model.command}`.",
            exit_code=ExitCode.UNSUPPORTED,
        )
    wanted = None
    if device is not None:
        device = device.lower()
        wanted = _bio_chip_count(entry, device)
        named = next((f for f in _BIO_CHIP_FLAGS if bio_cmd._flag_value(extra_args, f)), None)
        if named:
            raise TTError(
                f"--device and {named} both say which chips to serve on.",
                why=f"--device {device} is a number of chips, which tt then picks from "
                f"the free ones; {named} is tt-bio's own way to say the same thing.",
                next_step="Pass one of them.",
                exit_code=ExitCode.USAGE,
            )
    if force:
        # Not refused: it is harmless, and scripts pass it for every model.
        appctx.output.warn(
            "--force has nothing to override for a tt-bio model: tt records no "
            "board as failing for one."
        )
    for flag in _BIO_OWN_FLAGS:
        if any(arg == flag or arg.startswith(flag + "=") for arg in extra_args):
            raise TTError(
                f"{flag} is not passed through to tt-bio's controller.",
                why="tt sets the port from its own --port, and starts the workers "
                "itself so it can tell when the server is ready.",
                next_step=f"Use `tt serve {entry.name} --port <n>`."
                if flag == "--port"
                else "Drop it.",
                exit_code=ExitCode.USAGE,
            )
    current = serving.running(appctx.paths, entry.name)
    asked_port = port
    # tt-bio's default for the first, the next free one for a model served beside it.
    port = port or serving.free_port(appctx.paths)
    if wanted is None and not any(
        bio_cmd._flag_value(extra_args, f) for f in _BIO_CHIP_FLAGS
    ):
        # One chip unless asked for more, which is where a catalogue model lands
        # on a multi-chip box too. `tt-bio controller` by itself takes every chip
        # on the machine; a server that does that by default leaves nothing for
        # the next `tt serve` on a shared box.
        wanted, defaulted = 1, True
    else:
        defaulted = False
    # What the caller typed for the controller, before tt adds a chip count to it.
    passed = list(extra_args)
    if wanted is not None:
        # A count in tt-bio's own spelling. `_grant` turns it into the first that
        # many free chips, by id, exactly as it does for `tt bio controller`.
        extra_args = [*extra_args, "--num_devices", str(wanted)]
    if dry_run:
        # A dry run is the one place tt asks tt-bio about the options, since it
        # starts nothing that could refuse them. It installs nothing either, so
        # a box without tt-bio yet gets a plan that says they were not checked.
        options_checked = None
        if passed:
            try:
                installed = appctx.registry.resolve(bio_cmd.TOOL)
            except TTError:
                installed = None
            options_checked = installed is not None
            if installed is not None:
                said = serving.dry_run_refusal(installed, passed)
                if said is not None:
                    raise serving.options_refused(
                        said, started=False, details={"options": passed}
                    )
        if current is not None:
            port = current.port
        url = f"http://{serving.HOST}:{port}"
        appctx.output.emit(
            {
                "model": entry.name,
                "backend": serving.BACKEND,
                "url": url,
                "port": port,
                "running": current is not None,
                "device": device,
                "chip_count": wanted,
                "argv": ["tt-bio", "controller", "--port", str(port), *extra_args],
                "options_checked": options_checked,
                "submit": bio.submit_command(model, url),
            },
            renderer=_plan_renderer,
        )
        return
    if current is not None:
        # Served already: a second `tt serve` of it is a question about the
        # first, not a second server.
        if not defaulted or asked_port not in (None, current.port):
            # Asked for particular chips or a port, and not given them: say so,
            # rather than report a server as if it were the one described.
            appctx.output.warn(
                f"{entry.name} is already served, and keeps the chips and port it "
                f"has. To change them: `tt model stop {entry.name}`, then `tt serve` "
                "again."
            )
        _emit_bio_served(appctx, model, current, already=True)
        return
    if serving.port_in_use(port):
        raise TTError(
            f"Port {port} is already in use.",
            why="Something else is listening there, so tt-bio's controller cannot.",
            next_step=f"Pick another: `tt serve {entry.name} --port <n>`, or drop "
            "--port and tt takes the next free one. `tt model ps` shows what is "
            "serving where.",
            exit_code=ExitCode.ERROR,
            reason="serve.bio.port_in_use",
        )
    ui = appctx.output.ui
    ui.register_phases(PHASES)
    with ui.phase("Checks"):
        with ui.step("Resolving tt-bio"):
            binary = appctx.registry.ensure(bio_cmd.TOOL, offline=offline)
        with ui.step("Chips") as step:
            if device is not None:
                _bio_enough_free(appctx, entry, device, wanted)
            args, env = bio_cmd._grant(appctx, list(extra_args), command="controller")
            chips = _bio_chips(env)
            step.detail(", ".join(str(c) for c in chips) if chips else "tt-bio decides")
    with ui.phase("Prepare"):
        bio_cmd._ready_compiler(appctx, binary)
    with ui.phase(START_PHASE):
        with ui.step("Starting tt-bio's controller") as step:
            controller = serving.start(
                binary,
                paths=appctx.paths,
                model=entry.name,
                port=port,
                args=args,
                env=env,
                chips=chips,
                on_wait=lambda online, expected: step.detail(
                    f"{online} of {expected} workers ready"
                ),
            )
    _emit_bio_served(appctx, model, controller, already=False)


def _emit_bio_served(appctx, model, controller, *, already: bool) -> None:
    payload = {
        "model": model.name,
        "backend": bio.BACKEND,
        "url": controller.url,
        "port": controller.port,
        "pid": controller.pid,
        "chips": controller.chips,
        "log": controller.log,
        "already_running": already,
        "submit": bio.submit_command(model, controller.url),
    }
    appctx.output.emit(payload, renderer=_bio_served_renderer)


def _bio_served_renderer(d: dict) -> str:
    on = f" on chip{'s' if len(d['chips']) != 1 else ''} " + ", ".join(
        str(c) for c in d["chips"]
    ) if d["chips"] else ""
    already = "already " if d["already_running"] else ""
    return (
        f"{d['model']} is {already}served by tt-bio's controller at {d['url']}{on}.\n"
        f"Send it work with:\n  {d['submit']}\n"
        "Each chip keeps the model it last ran loaded, so the next run of it skips "
        "the load.\n"
        f"`tt model ps` shows it, `tt model logs {d['model']}` its output, and "
        f"`tt model stop {d['model']}` stops it and frees the chips."
    )


def _plan_renderer(plan: dict) -> Group:
    table = Table(title=f"tt serve {plan['model']} — dry run", show_header=False)
    table.add_column("field", style="bold")
    # fold, not the default ellipsis: an image ref or a cache path is only useful
    # in full.
    table.add_column("value", overflow="fold")
    if plan.get("backend") == "tt-bio":
        table.add_row("backend", "tt-bio controller (a host process, no container)")
        table.add_row(
            "endpoint",
            f"{plan['url']}"
            + ("  [dim](already running)[/dim]" if plan["running"] else ""),
        )
        table.add_row(
            "chips",
            f"{plan['chip_count']} free chip{'s' if plan['chip_count'] != 1 else ''}, "
            f"tt's choice  [dim](--device {plan['device']})[/dim]"
            if plan.get("device")
            else "one free chip, tt's choice  [dim](--device p300x2 for more, or "
            "`-- --device_ids 0,1` to name them)[/dim]"
            if plan.get("chip_count")
            else "[dim]named by the controller options below[/dim]",
        )
        if plan.get("options_checked") is not None:
            table.add_row(
                "controller options",
                "accepted by the installed tt-bio"
                if plan["options_checked"]
                else "not checked: tt-bio is not installed yet, and a dry run "
                "installs nothing. The first `tt serve` installs it, and reports "
                "an option the controller refuses.",
            )
        table.add_row("send it work", plan["submit"])
    elif plan.get("backend") == "tt-model":
        table.add_row("backend", "tt-model (bundle)")
        bundle = plan["bundle"]
        if bundle:
            device = bundle["hardware"] or "—"
            if bundle["arch"] and bundle["device_count"]:
                device += f"  [dim]({bundle['arch']}, {bundle['device_count']} chips)[/dim]"
            table.add_row("device", device)
            table.add_row("engine", bundle["engine"] or "—")
            table.add_row("docker image", bundle["image"] or "—")
            table.add_row("tool-call parser", bundle["tool_call_parser"] or "—")
            table.add_row("reasoning parser", bundle["reasoning_parser"] or "—")
            table.add_row(
                "tt config", json.dumps(bundle["tt_config"]) if bundle["tt_config"] else "—"
            )
            if bundle["max_model_len"]:
                table.add_row("max model len", str(bundle["max_model_len"]))
            table.add_row("weights", bundle["weights_repo"] or "—")
            if bundle["tt_metal_version"]:
                table.add_row("tt-metal", bundle["tt_metal_version"])
            if bundle["profiles"]:
                table.add_row("profiles", ", ".join(bundle["profiles"]))
            table.add_row(
                "port",
                f"{plan['port']}  [dim](--port override)[/dim]"
                if plan["port"]
                else f"{bundle['port'] or '—'}  [dim](from the bundle)[/dim]",
            )
            if bundle.get("members"):
                table.add_row("members", _members_cell(bundle, plan["port"] or bundle["port"]))
        elif bundle is None:
            table.add_row(
                "configuration",
                "not pulled yet — tt-model resolves it from the bundle at launch",
            )
        else:
            # serve_details() returns {} for both "no manifest on disk" and "the
            # manifest would not parse"; naming only the second reads as damage
            # when the usual cause is simply that it is not there.
            table.add_row(
                "configuration",
                "installed, but no readable manifest — tt-model resolves it at launch",
            )
        if not plan["installed"]:
            table.add_row("tt-model", "not installed — `tt update` or this serve installs it")
        if plan.get("serve_flags"):
            table.add_row("tt-model options", " ".join(plan["serve_flags"]))
        if plan["extra_args"]:
            table.add_row("passthrough", " ".join(plan["extra_args"]))
    elif plan.get("backend") == "studio":
        table.add_row("backend", "TT-Studio")
        table.add_row("tt-studio", plan["path"] or "not installed — the first serve installs it")
        table.add_row("HF token", _token_cell(plan["hf_token_source"]))
        table.add_row(
            "deploy",
            "[dim]studio picks the chips and the port; tt-studio reports the endpoint "
            "once the model is healthy[/dim]",
        )
    else:
        table.add_row("backend", "tt-inference-server")
        table.add_row("workflow", plan["workflow"])
        device = plan["device_sent"] or "auto (server decides)"
        if plan["served_through"]:
            device = (
                f"{plan['device_sent']}  "
                f"[dim](asked for {plan['device_requested']}; no spec for it)[/dim]"
            )
        table.add_row("device", device)
        table.add_row("engines", ", ".join(plan["engines"]) or "—")
        table.add_row("status", plan["status"] or "—")
        image = plan["docker_image"] or plan["spec_docker_image"] or "resolved by the server"
        if plan["docker_image"]:
            image += "\n[dim]override — the spec pins "
            image += f"{plan['spec_docker_image'] or 'no image'}[/dim]"
        table.add_row("docker image", image)
        table.add_row("tool-call parser", plan["tool_call_parser"] or "—")
        table.add_row("reasoning parser", plan["reasoning_parser"] or "—")
        tt_config = plan["forced_tt_config"] or plan["spec_tt_config"]
        source = "forced by tt" if plan["forced_tt_config"] else "from the model spec"
        table.add_row(
            "tt config", f"{json.dumps(tt_config)} [dim]({source})[/dim]" if tt_config else "—"
        )
        if plan["host_volume"]:
            table.add_row(
                "weights",
                f"{plan['host_volume']}\n[dim]pre-seeded volume — weights and "
                "tt_metal_cache reused; the HF cache is not consulted[/dim]",
            )
        elif plan["host_hf_cache"]:
            table.add_row("weights cache", plan["host_hf_cache"])
        else:
            table.add_row(
                "weights",
                "[dim]fetched by the container; the host cache is not used[/dim]",
            )
        if not plan["installed"]:
            table.add_row(
                "tt-inference-server", "not installed — serving installs it first"
            )
        table.add_row("HF token", _token_cell(plan["hf_token_source"]))
        table.add_row(
            "port",
            f"{plan['port']}  [dim](--port override)[/dim]"
            if plan["port"]
            else f"{plan['default_port']}  [dim]("
            + ("SERVICE_PORT" if plan["default_port_from_env"] else "server default")
            + ")[/dim]",
        )
    # The command goes below the table, not in a cell: Rich truncates a long cell
    # with an ellipsis, and a command you cannot copy is worse than none.
    command = Text(" ".join(shlex.quote(a) for a in plan["argv"]), style="dim")
    return Group(table, Text("\ncommand:", style="bold"), command)


def _members_cell(bundle: dict, port: int | None) -> str:
    """A cohost group's members and status endpoint, at real ports when the
    serve port is known, else as offsets from it."""
    def at(offset: int) -> str:
        return str(port + offset) if port else f"+{offset}"

    members = ", ".join(f"{m['name']} {at(m['port_offset'])}" for m in bundle["members"])
    return f"{members} · status {at(bundle['status_offset'])}"


def _token_cell(source: str | None) -> str:
    """Where HF_TOKEN would come from — never the token itself."""
    if source == "env":
        return "from the shell (HF_TOKEN)"
    if source == "tt-secrets":
        return "from tt secrets (`tt model login`)"
    if source == "hf-login":
        return "from the Hugging Face login store"
    return "none [dim](gated models need `hf auth login` or HF_TOKEN)[/dim]"


# Printed under the unverified-bundle warning, so the [y/N] after it is an informed
# choice: "unverified" means both untested and unreviewed.
_UNVERIFIED_RISKS = (
    "  Untested: Tenstorrent hasn't run it on hardware, so it may not work.\n"
    "  Unreviewed: Tenstorrent hasn't checked its code for security issues.\n"
    "  We recommend a verified bundle instead (`tt model list` shows them)."
)


def _tt_model_build(appctx) -> str:
    """The tt-model that will run: the golden pin for the managed install, else
    where the env var or config override points, since that build is the user's."""
    found = appctx.registry._resolve_or_none("tt-model")
    if found is not None and found[1] in ("env", "override"):
        path, source = found
        origin = env_var_for("tt-model") if source == "env" else "tools.override.tt-model"
        return f"{path} (from {origin})"
    pin = appctx.registry.spec("tt-model").golden_version or ""
    return pin[:7] if re.fullmatch(r"[0-9a-f]{40}", pin) else pin


def _check_verified(appctx, model: str) -> bool:
    """Whether `model` is a verified community bundle; warns when it is not.
    Fails closed: an unreadable catalog counts as unverified."""
    try:
        verified = bundles.is_verified(model, bundles.curated_ids())
    except TTError as err:
        appctx.output.warn(
            f"could not check the community catalog ({err.what}); "
            f"treating {model} as unverified.\n{_UNVERIFIED_RISKS}"
        )
        return False
    if not verified:
        appctx.output.warn(f"{model} is not a verified community bundle.\n{_UNVERIFIED_RISKS}")
    return verified


def _confirm_unverified(appctx, model: str, *, yes: bool) -> None:
    """Ask before serving an unverified bundle. Non-interactive without --yes is a
    usage error rather than a silent yes; declining is a clean exit 0."""
    if yes:
        return
    if appctx.output.json_mode or appctx.output.quiet or not _stdin_isatty():
        raise TTError(
            f"Refusing to serve unverified bundle {model} without confirmation.",
            why="stdin is not a terminal (or --json/--quiet is in effect), so there "
            "is no way to ask.",
            next_step="Re-run with --yes to serve it anyway.",
            exit_code=ExitCode.USAGE,
        )
    if not confirm(f"Serve unverified bundle {model}?"):
        # A plain line, not a TTError: declining is not a failure, and a TTError
        # renders as a red error card whatever its exit code.
        appctx.output.status("Nothing was served.", style="red")
        raise typer.Exit(int(ExitCode.OK))


def _serve_with_tt_model_manager(
    appctx,
    model: str,
    *,
    catalog_origin: str,
    workflow: Workflow,
    device: str | None,
    offline: bool,
    port: int | None,
    extra_args: list[str],
    serve_flags: list[str] | None = None,
    dry_run: bool = False,
    yes: bool = False,
) -> None:
    """Fallback path: a name the released spec does not know. Only Hub-style bundle
    ids and local package manifests route here — anything else is a catalog typo
    and gets the catalog's error."""
    local = bundles.is_manifest_path(model)
    if not (local or looks_like_bundle_id(model)):
        raise unknown_model_error(model, catalog_origin)
    backend = ModelManagerBackend(
        appctx.registry, appctx.runner, appctx.config, appctx.output
    )
    if workflow is not Workflow.server:
        raise backend.unsupported_workflow(workflow.value)
    if device is not None:
        appctx.output.warn(
            "--device is a tt-inference-server option; tt-model detects the machine "
            "itself (override with its own --arch). To serve on one chip, pass "
            "tt-model's --device-id N."
        )
    # The author's own build: no catalog row can vouch for it, so there is
    # nothing to warn about or confirm.
    verified = local or _check_verified(appctx, model)
    if dry_run:
        plan = backend.plan(
            model, offline=offline, port=port, serve_flags=serve_flags, extra_args=extra_args
        )
        appctx.output.emit(plan, renderer=_plan_renderer)
        return
    if not verified and "--print" not in (serve_flags or []):
        _confirm_unverified(appctx, model, yes=yes)
    ui = appctx.output.ui
    if local:
        ui.note(f"Serving the local package {model} through tt-model")
    elif verified:
        ui.note(f"{model} is in the community catalog — serving it with tt-model")
    else:
        origin = f" ({catalog_origin})" if appctx.output.verbose else ""
        ui.note(f"{model} is not in the model catalog{origin} — serving it as a tt-model bundle")
    ui.register_phases(PHASES)
    thin = bundles.is_thin(model, offline=offline)
    with ui.phase("Checks"):
        with ui.step("Container runtime") as step:
            if thin:
                step.detail("not needed: the bundle runs from its own venv")
            else:
                backend.preflight()
                step.detail("docker")
    with ui.phase("Prepare"):
        with ui.step("Resolving tt-model") as step:
            launch = backend.prepare(
                model, offline=offline, port=port, serve_flags=serve_flags,
                extra_args=extra_args, thin=thin,
            )
            step.detail(_tt_model_build(appctx))
    code = backend.launch(launch)
    if code:
        raise typer.Exit(code)
