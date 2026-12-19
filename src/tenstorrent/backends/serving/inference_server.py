# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Inference backend: preflight + delegate to tt-inference-server's run.py.

tt-inference-server lives in an isolated git checkout + venv managed by the
registry (GitVenvInstaller). Preflight catches the big environmental gaps
(container runtime, uncached gated models) before a long tool run fails
confusingly halfway through."""

from __future__ import annotations

import contextlib
import json
import os
import re
import secrets
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ...config.store import ConfigStore
from ...errors import ExitCode, TTError
from ...models.device import DeviceSnapshot
from ...models.model import DeviceSupport, ModelInfo
from ...modelhub.hub import (
    container_readable_umask,
    hf_home_dir,
    hf_token,
    uses_host_weight_cache,
)
from ...output import OutputManager
from ...tools.registry import ToolRegistry
from ...tools.runner import Runner
from . import bare_metal, boot, chips
from .preparation import RunPyPreparation

TOOL = "tt-inference-server"
WORKFLOWS = ("server", "benchmarks", "evals")
# tt-model's own default; tt serve applies it here too so an unspecified --port
# means the same thing on both backends.
DEFAULT_SERVICE_PORT = 20000

# (board family, board count) → run.py --device id (v0.18.0 choices). tt-smi
# reports one entry per asic with a revision suffix ("p300c", "n150 L"); dual-asic
# boards (n300, p300) share a board_id across their two entries, so boards are
# counted by unique board_id, not by entry.
_BOARDS_TO_DEVICE = {
    ("e150", 1): "e150",
    ("n150", 1): "n150",
    ("n150", 4): "n150x4",
    ("n300", 1): "n300",
    ("n300", 4): "t3k",
    ("p100", 1): "p100",
    ("p150", 1): "p150",
    # Not a run.py --device of its own: choose_device runs a model on one chip of it,
    # and tt-model bundles name it (p150x2).
    ("p150", 2): "p150x2",
    ("p150", 4): "p150x4",
    ("p150", 8): "p150x8",
    ("p300", 1): "p300",
    ("p300", 2): "p300x2",
}

# A Galaxy is one chassis whose 32 asics all report the *same* board_id, so the
# unique-board_id count above reads it as a single board. These are counted per
# asic instead, and keyed by tt-smi's whole family token ("tt-galaxy-wh L" — the
# families carry no revision digit, which is why _FAMILY_RE admits them apart from
# the card pattern). Both rows mirror upstream's own table, tt-inference-server
# workflows/device_utils.py: BOARD_TYPE_COUNT_TO_DEVICE; a half-detected chassis
# maps to nothing so the caller is told to pass --device rather than handed a
# device run.py will fail on.
_CHASSIS_TO_DEVICE = {
    ("tt-galaxy-wh", 32): "galaxy",
    ("tt-galaxy-bh", 32): "blackhole_galaxy",
}
_CHASSIS_FAMILIES = frozenset(family for family, _ in _CHASSIS_TO_DEVICE)

# Card families spell "n150", "p300c"; Galaxy families spell "tt-galaxy-wh" and
# carry no digit at all, so they need their own alternative.
_FAMILY_RE = re.compile(r"^(tt-galaxy-[a-z]+|[a-z]+\d+)")


# tt-studio's placement (docker_utils.infer_inference_server_device): on a
# multi-chip board a model with a spec for the board's own chip runs on one chip.
_BOARD_TO_CHIP = {
    "n150x4": "n150",
    "t3k": "n300",
    "p150x2": "p150",
    "p150x4": "p150",
    "p150x8": "p150",
    "p300x2": "p150",
}
_WHOLE_BOARD_LLM_BOARDS = {"n150x4", "t3k"}
# P300 cards: one chip alone is a CUSTOM cluster to tt-metal, which only boots a
# spec that names its mesh graph (the media p150 specs do; vLLM's do not).
_MESH_DESC_BOARDS = {"p300x2"}
_SPEECH_TYPES = {"audio", "text_to_speech"}
_ONE_CHIP_DEVICES = {"e150", "n150", "n300", "p100", "p150"}


def choose_device(model: ModelInfo, board: str) -> str:
    chip = _BOARD_TO_CHIP.get(board)
    if chip is None:
        return board
    if model.model_type in ("llm", "vlm") and board in _WHOLE_BOARD_LLM_BOARDS:
        return board
    if model.model_type in _SPEECH_TYPES and chip == "n300" and "n150" in model.devices:
        chip = "n150"
    spec = model.devices.get(chip)
    if spec is None or not spec.supported:
        return board
    if board in _MESH_DESC_BOARDS and not spec.mesh_graph_desc:
        return board
    return chip


def infer_device_config(devices: Sequence[DeviceSnapshot]) -> str | None:
    """Map a tt-smi snapshot to a run.py --device id; None if not confidently
    mappable (mixed board types, unknown family, unmapped count)."""
    families: dict[str, list[DeviceSnapshot]] = {}
    for dev in devices:
        if not dev.board_type:
            return None
        family = _FAMILY_RE.match(dev.board_type.strip().lower())
        if family is None:
            return None
        families.setdefault(family.group(1), []).append(dev)
    if len(families) != 1:
        return None
    (family_name, members), = families.items()
    if family_name in _CHASSIS_FAMILIES:
        return _CHASSIS_TO_DEVICE.get((family_name, len(members)))
    boards = {dev.board_id or f"entry-{dev.index}" for dev in members}
    return _BOARDS_TO_DEVICE.get((family_name, len(boards)))


@dataclass(frozen=True)
class Artifact:
    """One removable on-disk artifact of a served model."""

    kind: str  # "logs" | "volume"
    path: Path
    size_bytes: int


def _dir_size(path: Path) -> int:
    total = 0
    for child in path.rglob("*"):
        try:
            if child.is_file() and not child.is_symlink():
                total += child.stat().st_size
        except OSError:  # vanished mid-walk, or unreadable — not worth failing over
            continue
    return total


def _model_glob(model: ModelInfo, suffix: str) -> str:
    """Filename glob for one model's workflow_logs entries. Names embed the model
    between underscores, so the underscore-delimited pattern cannot confuse
    Llama-3.1-8B with Llama-3.1-8B-Instruct. Shared by rm and logs so they agree
    on what "this model's files" means."""
    return f"*_{model.name}_{suffix}"


def _size_of(path: Path) -> int:
    try:
        return _dir_size(path) if path.is_dir() else path.stat().st_size
    except OSError:
        return 0



# tt-inference-server names its containers tt-inference-server-<short_uuid> and sets
# no labels, so the name cannot say which model a container serves. Two mounts can,
# and both are derived from the model spec upstream (v0.18.0):
#   * the readonly weights bind mount, whose source is the HF snapshot dir
#     (…/models--<org>--<name>/snapshots/<rev>) — always present on tt's path, since
#     `tt serve` always passes --host-hf-cache;
#   * otherwise the named volume `volume_id_<impl_id>-<model_name>`
#     (generate_docker_volume_name in workflows/run_docker_server.py).
# Both are implementation details rather than a published contract: if either format
# changes, identification degrades to "unidentified" and the caller must fall back to
# a container id. Track them when the pin is bumped, alongside _BOARDS_TO_DEVICE.
CONTAINER_PREFIX = "tt-inference-server-"
_HF_SNAPSHOT_RE = re.compile(r"models--([^/]+?)--([^/]+?)[/\\]snapshots")
# volume_id_<impl_id>-<model_name> for a docker named volume, and
# volume_id_<impl_id>-<model_name>-v<version> for a --host-volume subdirectory.
# impl_id itself contains hyphens ("tt-transformers", "forge-vllm-plugin"), so
# the name is kept whole and matched against a model rather than split.
_VOLUME_PREFIX = "volume_id_"


START_PHASE = boot.START_PHASE


@dataclass(frozen=True)
class ServeLaunch:
    """A resolved, ready-to-run server invocation.

    prepare() produces it and launch() consumes it, so the work we own can sit in
    a phase and the hand-off to run.py is a separate, explicit step.
    """

    argv: list
    env: dict
    cwd: str
    workflow: str
    model_name: str
    # What the watched boot needs on top: the model, the device spec it resolved
    # to, and the --service-port value it has to poll.
    model: ModelInfo | None = None
    support: DeviceSupport | None = None
    port: str = ""


@dataclass(frozen=True)
class ServerContainer:
    """A running tt-inference-server container, with whatever identity we could read."""

    id: str
    name: str
    image: str
    hf_repo: str | None = None  # from the weights bind mount
    volume: str | None = None  # volume_id_<impl_id>-<model_name>, kept whole
    port: int | None = None  # host port published to the container's 8000

    @property
    def identified(self) -> bool:
        return bool(self.hf_repo or self.volume)

    def matches(self, model: ModelInfo) -> bool:
        if self.hf_repo and self.hf_repo.lower() == model.hf_repo.lower():
            return True
        # Two real shapes, and impl_id itself contains hyphens so neither can be
        # split reliably: a docker named volume is volume_id_<impl>-<model> (no
        # version — generate_docker_volume_name drops it so image upgrades reuse
        # the volume), while a --host-volume subdirectory is
        # volume_id_<impl>-<model>-v<version>. Match the model name either way.
        if not self.volume:
            return False
        volume, name = self.volume.lower(), model.name.lower()
        return volume.endswith(f"-{name}") or f"-{name}-v" in volume


def parse_inspect_records(stdout: str) -> list[dict]:
    """`docker inspect` records out of one capture, in whichever shape it printed.

    Whole output first. Podman ignores `--format '{{json .}}'` for `inspect` and
    pretty-prints one multi-line JSON array (or a single object), so the complete text
    is the authoritative document — and it has to be tried first: an inner line can be
    a complete object on its own, e.g. an empty `{}` as the last element of a nested
    array, and a line-by-line read would return that `{}` and lose the real record.

    Docker honours the format string and emits one JSON object per line, which is not
    one JSON document; that fails to parse as a whole and falls through to the
    per-line read. Either way only dicts are records: a scalar reaching a caller is an
    AttributeError on `.get`, which is how `tt model stop` used to die on podman.
    """
    text = stdout.strip()
    if not text:
        return []
    try:
        doc = json.loads(text)
    except ValueError:
        pass
    else:
        if isinstance(doc, dict):
            return [doc]
        if isinstance(doc, list):
            return [d for d in doc if isinstance(d, dict)]
    records: list[dict] = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            doc = json.loads(line)
        except ValueError:
            continue
        if isinstance(doc, dict):
            records.append(doc)
    return records


def _identity_from_inspect(entry: dict) -> tuple[str | None, str | None]:
    """(hf_repo, volume_name) read out of one `docker inspect` record.

    Also used by `tt model ps` (backends/serving/ps.py) to name a container."""
    hf_repo = volume = None
    for mount in entry.get("Mounts") or []:
        match = _HF_SNAPSHOT_RE.search(str(mount.get("Source") or ""))
        if match and not hf_repo:
            hf_repo = f"{match.group(1)}/{match.group(2)}"
        # The same volume arrives two ways: as a docker named volume (Name set)
        # by default, or — when tt passes --host-volume for a pre-seeded one — as
        # a bind whose Source *ends* with the identical volume_id_ directory name.
        source = Path(str(mount.get("Source") or "")).name
        name = str(mount.get("Name") or "")
        candidate = name if name.startswith(_VOLUME_PREFIX) else source
        if candidate.startswith(_VOLUME_PREFIX) and not volume:
            volume = candidate
    return hf_repo, volume


def _port_from_inspect(entry: dict) -> int | None:
    """The host port published to the container, from one `docker inspect` record.

    run.py always binds its own side at 8000 (`--service-port` only changes the
    host side), and publishes nothing else — so any one binding found is it.
    """
    for bindings in ((entry.get("NetworkSettings") or {}).get("Ports") or {}).values():
        for binding in bindings or []:
            host_port = binding.get("HostPort")
            if host_port:
                return int(host_port)
    return None


# Conventional location for pre-seeded persistent volumes, overridable with
# paths.preloaded_volume_directory.
DEFAULT_PRELOADED_VOLUME_DIR = Path("data") / "tt-cache"


def preloaded_volume_root(
    model: ModelInfo, support: DeviceSupport | None, config: ConfigStore
) -> Path | None:
    """The volume root to hand the server, when it holds one for this model.

    tt-inference-server takes a *root* and appends
    `volume_id_<impl_id>-<model_name>-v<version>` itself, so the check has to
    reconstruct that exact name. Matching the model alone is not enough: impl and
    version are per device, and Qwen3-32B alone spans four different directory
    names across its boards. A near-miss would pass the flag, find nothing under
    the name the server wants, and quietly build a second copy inside the user's
    directory — worse than not using it at all.

    That exact-directory test is the whole gate. A machine with no such directory
    gets None, which leaves the server on its own docker volume: the default, and
    what every machine without a pre-seeded volume keeps doing.
    """
    if support is None or not (support.impl_id and support.version):
        return None
    configured = str(config.get("paths.preloaded_volume_directory") or "").strip()
    root = (
        Path(configured).expanduser()
        if configured
        else Path.home() / DEFAULT_PRELOADED_VOLUME_DIR
    )
    volume = root / f"volume_id_{support.impl_id}-{model.name}-v{support.version}"
    return root if volume.is_dir() else None


def _vllm_override_args(support: DeviceSupport) -> dict[str, object]:
    """vLLM flags the spec publishes but the server does not apply on its own.

    `tool_call_parser_name` and `reasoning_parser_name` are metadata: nothing in
    tt-inference-server reads them, so a container started without them cannot
    answer a `tool_choice: "auto"` request and coding agents get empty replies.
    Both flags are required together — vLLM refuses to start with auto tool choice
    and no parser — so an entry without a parser gets neither.

    Only meaningful on the vLLM branch of run_docker_server; media and forge
    containers never see --vllm-override-args.
    """
    if "vLLM" not in support.engines or not support.tool_call_parser:
        return {}
    overrides: dict[str, object] = {
        "enable-auto-tool-choice": True,
        "tool-call-parser": support.tool_call_parser,
    }
    if support.reasoning_parser:
        overrides["reasoning-parser"] = support.reasoning_parser
    return overrides


class InferenceServerBackend:
    def __init__(
        self,
        registry: ToolRegistry,
        runner: Runner,
        config: ConfigStore,
        output: OutputManager,
    ) -> None:
        self.registry = registry
        self.runner = runner
        self.config = config
        self.output = output

    def preflight(self, model: ModelInfo, *, workflow: str = "server") -> None:
        ui = self.output.ui
        with ui.step("Container runtime") as step:
            if shutil.which("docker"):
                step.detail("docker")
            elif shutil.which("podman"):
                step.detail("podman")
            else:
                raise TTError(
                    "No container runtime found.",
                    why="tt-inference-server runs model backends in containers "
                    "(docker or podman).",
                    next_step="Install one — e.g. https://docs.docker.com/engine/install/ — "
                    "then re-run. `tt update` can set this up on supported distros.",
                    exit_code=ExitCode.TOOL_MISSING,
                    reason="tool.missing.docker",
                    details={"tool": "docker"},
                )
        # run.py would prompt on /dev/tty behind the progress view.
        if workflow == "server":
            with ui.step("Hugging Face token"):
                if self._would_prompt_for_hf_token():
                    raise TTError(
                        "tt serve needs a Hugging Face token.",
                        why="tt-inference-server requires HF_TOKEN for every containerized "
                        "serve — it fetches weights and tokenizers from the Hub — and asks "
                        "for it interactively when it is unset.",
                        next_step="Run `hf auth login` once, or export HF_TOKEN=hf_… — then "
                        "re-run.",
                        exit_code=ExitCode.CONFIG,
                        reason="hf.token.missing",
                    )
        if not model.cached and uses_host_weight_cache(model):
            self.output.ui.alert(
                f"{model.name} is not in the local model cache; the server will "
                f"download it on startup (`tt model pull {model.name}` avoids the wait)."
            )

    def _would_prompt_for_hf_token(self) -> bool:
        """Whether a containerized serve would stop and ask for HF_TOKEN.

        run.py demands it for every `--docker-server` run, cached weights or
        not (handle_secrets: huggingface_required is true whenever
        docker_server is). It writes what it is given to `<checkout>/.env` and
        reads that back on later runs, so a checkout already holding one never
        asks again — and a checkout that does not exist yet certainly will.
        """
        if hf_token(self.config) is not None:
            return False
        root = self.checkout_root()
        dotenv = root / ".env" if root is not None else None
        if dotenv is None or not dotenv.is_file():
            return True
        try:
            lines = dotenv.read_text().splitlines()
        except OSError:
            return True
        return not any(
            line.strip().startswith("HF_TOKEN=") and line.strip() != "HF_TOKEN="
            for line in lines
        )

    def _env(self, model: ModelInfo) -> dict[str, str]:
        """Environment for run.py. Runner.stream() *replaces* the child
        environment rather than merging, so os.environ is inherited explicitly.

        MODEL_SOURCE is set for two reasons. It stops setup_host prompting "How do
        you want to provide a model? 1) Download from Hugging Face 2) Local
        folder", which it does whenever the variable is unset. And `noaction`
        tells setup_host the server provides its own weights, which is true for
        STT/TTS and forge containers: with `huggingface` the host downloads the
        whole repo (12 GB for distil-large-v3), mounts it readonly, and the
        container ignores it and downloads its own copy anyway.
        """
        env = dict(os.environ)
        source = "huggingface" if uses_host_weight_cache(model) else "noaction"
        env.setdefault("MODEL_SOURCE", source)
        # run.py reads HF_TOKEN from its environment (or its own .env) and, upstream,
        # getpass-prompts when neither has one. A token from `hf auth login` is
        # handed over so a user who already logged in is never asked again
        # (preflight refuses the serve when there is no token at all).
        token = hf_token(self.config)
        if token:
            env.setdefault("HF_TOKEN", token[0])
        # tt runs the server with --no-auth, so no JWT secret is ever checked — but
        # setup_host still getpass-prompts "Enter your JWT_SECRET:" whenever the
        # variable is unset (and dies with EOFError when stdin is not a terminal).
        # A throwaway value keeps the deploy non-interactive; the user's own
        # JWT_SECRET, if exported, is left alone.
        env.setdefault("JWT_SECRET", secrets.token_hex(32))
        # run.py logs to sys.stdout, which Python block-buffers at 8 KB when it
        # is a pipe rather than a terminal — so a watched serve saw nothing for
        # minutes and the checklist sat on its first row. The tool is the one
        # being watched; it has to flush as it writes.
        env.setdefault("PYTHONUNBUFFERED", "1")
        # v0.21.0 added a readiness gate to ServerCommand: with more than one boot
        # attempt — its default of 2 — run.py blocks polling /health until the
        # model is warm (up to an hour), and tears the container down and retries
        # if that runs out. tt already owns both halves of that: the container log
        # drives the checklist and the same endpoint decides ready. Leaving the
        # gate on means two processes waiting on one boot, and two deciding when
        # to destroy it. One attempt restores the fire-and-forget return. (Set
        # TT_SERVER_BOOT_ATTEMPTS yourself to keep the retry; the watcher reads
        # the boot correctly either way.)
        env.setdefault("TT_SERVER_BOOT_ATTEMPTS", "1")
        # huggingface_hub 1.32+ links downloads into a cache-wide store that run.py
        # does not mount (v0.24/v0.25 only for pinned revisions), so the server
        # would find its weight files missing. Keep them in the repo's own folder.
        env.setdefault("HF_HUB_DISABLE_SHARED_BLOBS", "1")
        return env

    def _python_for(self, entry: Path) -> str:
        venv_python = entry.parent.parent / "venv" / "bin" / "python"
        return str(venv_python) if venv_python.exists() else sys.executable

    def plan(
        self,
        model: ModelInfo,
        *,
        workflow: str = "server",
        device: str | None = None,
        port: int | None = None,
        force: bool = False,
        entry: Path | None = None,
    ) -> dict:
        """Everything `serve` would run, without running it.

        `entry` is the resolved run.py. When it is not given, the checkout is
        resolved without installing — a dry run must not fetch a git repo just to
        describe what it would do — and falls back to a placeholder.
        """
        self._check_servable(model)
        if entry is None:
            found = self.registry._resolve_or_none(TOOL)
            entry = Path(found[0]) if found else None
        support = self._check_supported(model, device, force=force)
        volume_root = preloaded_volume_root(model, support, self.config)
        settings = {
            "model": model.tt_model_id,
            "workflow": workflow,
            "device_requested": device,
            "device_sent": (support.serve_as or device) if support else device,
            "served_through": support.serve_as if support and support.serve_as else None,
            "engines": list(support.engines) if support else [],
            "status": support.status if support else None,
            "spec_docker_image": support.docker_image if support else None,
            "docker_image": None,
            "tool_call_parser": support.tool_call_parser if support else None,
            "reasoning_parser": support.reasoning_parser if support else None,
            # the spec's own value, applied by the server without a flag
            "spec_tt_config": support.override_tt_config if support else None,
            "forced_tt_config": None,
            # Exactly what _argv will pass: a pre-seeded volume replaces the HF
            # cache rather than layering with it, so reporting both would tell a
            # --json consumer the cache is in play when it is not.
            "host_hf_cache": str(hf_home_dir(self.config))
            if uses_host_weight_cache(model) and volume_root is None
            else None,
            "host_volume": str(volume_root) if volume_root else None,
            "port": port,
            # run.py reads SERVICE_PORT from the environment it inherits; tt serve
            # falls back to DEFAULT_SERVICE_PORT rather than run.py's own 8000.
            "default_port": os.environ.get("SERVICE_PORT", str(DEFAULT_SERVICE_PORT)),
            "default_port_from_env": "SERVICE_PORT" in os.environ,
            "installed": entry is not None,
            "hf_token_source": (hf_token(self.config) or (None, None))[1],
        }
        forced = (support.serve_overrides or {}) if support else {}
        settings["docker_image"] = forced.get("docker_image")
        settings["forced_tt_config"] = forced.get("override_tt_config")
        settings["argv"] = self._argv(
            model,
            workflow=workflow,
            support=support,
            device=device,
            port=port,
            entry=entry,
        )
        return settings

    def _check_servable(self, model: ModelInfo) -> None:
        if not model.tt_model_id:
            raise TTError(
                f"{model.name} cannot be served by tt-inference-server.",
                why="The catalog entry has no tt-inference-server model id for it.",
                next_step="Run `tt model list` and pick a servable model "
                "(e.g. Llama-3.1-8B-Instruct).",
                exit_code=ExitCode.UNSUPPORTED,
            )
    def _check_supported(
        self, model: ModelInfo, device: str | None, *, force: bool
    ) -> DeviceSupport | None:
        support = model.devices.get(device) if device else None
        if device and support is None:
            # Passing it on means run.py rejects it as an unknown choice, and
            # everything keyed on the device — parsers, image override, a
            # pre-seeded volume — is silently skipped on the way there.
            known = ", ".join(model.devices) or "none"
            raise TTError(
                f"{model.name} has no support entry for {device}.",
                why=f"Devices for this model: {known}.",
                next_step=f"Pick one of those, drop --device to auto-detect, or run "
                f"`tt model info {model.name}`.",
                exit_code=ExitCode.USAGE,
            )
        if support is not None and not support.supported and not force:
            mark = support.unsupported
            raise TTError(
                f"{model.name} does not run on {device}.",
                why=f"{mark.details} (seen {mark.verified_on}"
                + (f", {mark.source}" if mark.source else "")
                + ")",
                next_step="Run `tt model list` for what does run on this board, "
                "or pass --force to try anyway.",
                exit_code=ExitCode.UNSUPPORTED,
            )
        return support

    def _argv(
        self,
        model: ModelInfo,
        *,
        workflow: str,
        support: DeviceSupport | None,
        device: str | None,
        port: int | None,
        entry: Path | None,
        device_ids: Sequence[int] | None = None,
    ) -> list[str]:
        """The run.py command line. `entry` is None for a dry run, which has not
        resolved (and must not install) the checkout."""
        # Always prefer an explicit --device: run.py's own auto-detection is
        # broken on fresh checkouts (v0.18.0 ordering bug: parse_arguments()
        # calls infer_default_device(), which needs the bootstrap uv that
        # bootstrap_uv() only creates later in main()). The serve command
        # auto-fills `device` from our own tt-smi snapshot.
        argv = [self._python_for(entry), str(entry)] if entry else ["<run.py>"]
        argv += ["--model", model.tt_model_id, "--workflow", workflow]
        if workflow == "server":
            # the server workflow demands an explicit backend mode; containers
            # are the supported path (preflight already required docker/podman).
            # --local-server (bare-metal tt-metal dev setups) is out of scope
            # for the beta — run run.py directly for that.
            argv += ["--docker-server"]
            # tt serves models for local use, so the server runs unauthenticated.
            argv += ["--no-auth"]
        # A pre-seeded volume and the HF cache are alternatives, not layers:
        # setup_host.check_setup() returns on host_hf_cache before it ever looks
        # at host_model_volume_root, so passing both means the volume is never
        # consulted. When there is a volume for this model, it already holds the
        # weights (and the tt_metal_cache), so it wins.
        volume_root = preloaded_volume_root(model, support, self.config)
        if volume_root:
            argv += ["--host-volume", str(volume_root)]
        elif not uses_host_weight_cache(model):
            # The container fetches its own weights, so the readonly HF mount
            # setup_host would build is never read. Passing the flag would only
            # make it download the repo to the host first (see _env).
            pass
        else:
            # without --host-hf-cache, run.py downloads a fresh copy of the
            # weights into a docker volume and ignores the host HF cache entirely
            # — passing it makes the server reuse (and populate) the same cache
            # tt model pull uses. run.py accepts both <root>/models--* and
            # <root>/hub/models--*.
            argv += ["--host-hf-cache", str(hf_home_dir(self.config))]
        if support is not None:
            # A model reached through a device fallback has no spec under this
            # board's own name; asking for it would 404 on the spec lookup.
            argv += ["--device", support.serve_as or device]
            overrides = _vllm_override_args(support)
            if overrides:
                argv += ["--vllm-override-args", json.dumps(overrides)]
            # Only forced values: the server already folds the spec's own
            # override_tt_config into vllm_args, so passing that back would be a
            # no-op at best (workflows/model_spec.py, DeviceModelSpec.__post_init__).
            forced = support.serve_overrides or {}
            if forced.get("docker_image"):
                argv += ["--override-docker-image", str(forced["docker_image"])]
            if forced.get("override_tt_config"):
                argv += ["--override-tt-config", json.dumps(forced["override_tt_config"])]
        elif device:
            argv += ["--device", device]
        if device_ids:
            argv += ["--device-id", ",".join(map(str, device_ids))]
        # Always pass it explicitly: otherwise run.py falls back to its own
        # SERVICE_PORT/8000 default instead of ours.
        argv += ["--service-port", self._service_port(port)]
        return argv

    def prepare(
        self,
        model: ModelInfo,
        *,
        workflow: str = "server",
        device: str | None = None,
        offline: bool = False,
        port: int | None = None,
        force: bool = False,
    ) -> "ServeLaunch":
        """Everything before the server takes the terminal: checks, the managed
        checkout, and the argv. Split from launch() so `tt serve` can put this in
        a phase and hand off cleanly afterwards."""
        ui = self.output.ui
        with ui.step(f"Checking {model.name} is servable"):
            self._check_servable(model)
            support = self._check_supported(model, device, force=force)
        if support is not None and support.serve_as:
            # A state, not an action, and worth saying out loud: the user asked for
            # one device spec and is getting another.
            self.output.status(
                f"{model.name} has no {device} spec — serving it through the "
                f"{support.serve_as} one."
            )
        # registry.ensure may clone the repo and build a venv — minutes of work
        # that now renders its own steps (see tools/installers.py).
        entry = self.registry.ensure(TOOL, offline=offline)
        device_ids = None
        if workflow == "server":
            device_ids = self._place(model, support, device)
            port = self._free_service_port(model, port)
        argv = self._argv(
            model,
            workflow=workflow,
            support=support,
            device=device,
            port=port,
            entry=Path(entry),
            device_ids=device_ids,
        )
        return ServeLaunch(
            argv=argv,
            env=self._env(model),
            # run.py assumes CWD is the repo root (it reads Path("VERSION") etc.);
            # the official installer's wrapper script cd's there too.
            cwd=str(Path(entry).parent),
            workflow=workflow,
            model_name=model.name,
            model=model,
            support=support,
            port=self._service_port(port),
        )

    def launch(self, plan: "ServeLaunch") -> int:
        """Run run.py. `--workflow server` is watched to ready as the Start phase
        (see _serve_watched); anything else hands it the terminal.

        run.py downloads the weights the container bind-mounts, so it runs under a
        container-readable umask. It saves HF_TOKEN to <checkout>/.env only when that
        file is missing, and the container reads the token from there alone, so an
        empty .env gets the token here, created private."""
        dotenv = Path(plan.cwd) / ".env"
        fd = os.open(dotenv, os.O_CREAT | os.O_WRONLY, 0o600)
        with os.fdopen(fd, "w") as f:
            if os.fstat(fd).st_size == 0 and plan.env.get("HF_TOKEN"):
                f.write(f"HF_TOKEN={plan.env['HF_TOKEN']}\n")
        with container_readable_umask():
            if "--host-hf-cache" in plan.argv:
                # run.py refuses a mount source that does not exist, and the HF cache
                # does not until `hf auth login` or a first pull creates it.
                hf_cache = plan.argv[plan.argv.index("--host-hf-cache") + 1]
                with contextlib.suppress(OSError):  # run.py still names the path
                    Path(hf_cache).mkdir(parents=True, exist_ok=True)
            return self._launch(plan)

    def _launch(self, plan: "ServeLaunch") -> int:
        ui = self.output.ui
        if plan.workflow == "server" and plan.model is not None and plan.port.isdigit():
            return self._serve_watched(
                plan.model,
                plan.argv,
                env=plan.env,
                cwd=plan.cwd,
                support=plan.support,
                port=int(plan.port),
            )
        # Nothing to watch: benchmarks/evals, or a port we cannot poll.
        ui.skip_phase(
            START_PHASE,
            f"run.py runs {plan.workflow} in the foreground"
            if plan.workflow != "server"
            else f"SERVICE_PORT={plan.port!r} is not a port tt can watch",
        )
        ui.final_stepper()
        self.output.status(
            f"Starting tt-inference-server ({plan.workflow}) for {plan.model_name} "
            "— Ctrl-C to stop."
        )
        ui.handoff()
        return self.runner.stream(
            plan.argv, env=plan.env, cwd=plan.cwd, tool=TOOL
        )

    @staticmethod
    def _service_port(port: int | None) -> str:
        """Exactly what --service-port gets: the flag, SERVICE_PORT, or our default.

        A string, and unvalidated, because a hand-set SERVICE_PORT belongs to the
        user: run.py is the right place for it to be rejected. launch() parses the
        result to know which port to poll, and skips the wait when it cannot.
        """
        if port is not None:
            return str(port)
        return str(os.environ.get("SERVICE_PORT", DEFAULT_SERVICE_PORT))

    def serve(
        self,
        model: ModelInfo,
        *,
        workflow: str = "server",
        device: str | None = None,
        offline: bool = False,
        port: int | None = None,
        force: bool = False,
    ) -> int:
        """prepare + launch, for callers that don't need the two separated."""
        return self.launch(
            self.prepare(
                model,
                workflow=workflow,
                device=device,
                offline=offline,
                port=port,
                force=force,
            )
        )

    def _place(
        self, model: ModelInfo, support: DeviceSupport | None, device: str | None
    ) -> list[int] | None:
        ids = chips.all_ids()
        taken = chips.claimed(self.runner, self.container_runtime(), ids) if ids else None
        if taken is None:
            return None
        taken |= bare_metal.held_chips()
        sent = (support.serve_as or device) if support else device
        if sent in _ONE_CHIP_DEVICES and len(ids) > 1:
            free = [i for i in ids if i not in taken]
            if not free:
                raise self._in_use(model, f"All {len(ids)} chips are in use.")
            self.output.ui.note(f"Serving on chip {free[0]} ({sent}).")
            return free[:1]
        if sent == "galaxy_t3k":
            # run.py needs the 8 chips of one Galaxy tray, which enumerate together.
            trays = [ids[i : i + 8] for i in range(0, len(ids) - 7, 8)]
            tray = next((t for t in trays if not set(t) & taken), None)
            if tray is None:
                raise self._in_use(model, "No Galaxy tray has all 8 chips free.")
            self.output.ui.note(f"Serving on chips {tray[0]}-{tray[-1]} ({sent}).")
            return tray
        if taken:
            held = ", ".join(map(str, sorted(taken)))
            raise self._in_use(
                model, f"{model.name} needs the whole board, and chip(s) {held} are in use."
            )
        return None

    @staticmethod
    def _in_use(model: ModelInfo, what: str) -> TTError:
        return TTError(
            what,
            why="Another served model or a running tt-bio job holds them.",
            next_step=f"`tt model ps` to see what is running, `tt model stop <model>` "
            f"to free them, then re-run `tt serve {model.name}`.",
            exit_code=ExitCode.TOOL_FAILED,
            reason="serve.device.in_use",
        )

    def _free_service_port(self, model: ModelInfo, port: int | None) -> int | None:
        """The port to serve on, checked before run.py is asked to publish it.

        docker refuses a taken port only once run.py runs the container, into a
        log file of run.py's own, and meanwhile the model already on it answers
        every probe. So a port the user chose is refused here while the reason
        can still be said; left to us, we walk up past busy ones as tt-model
        does, which is what lets a second model serve beside the first.
        """
        setting = self._service_port(port)
        if not setting.isdigit():
            return port  # the user's SERVICE_PORT; run.py is the one to reject it
        wanted = int(setting)
        if boot.port_is_free(wanted):
            return port
        if port is not None or "SERVICE_PORT" in os.environ:
            raise TTError(
                f"Port {wanted} is already in use.",
                why="Another server — often a model served earlier — is listening there.",
                next_step=f"Pick another: `tt serve {model.name} --port <port>`, or "
                "`tt model ps` to see what is running.",
                exit_code=ExitCode.USAGE,
                reason="serve.port.in_use",
            )
        chosen = boot.pick_free_port(wanted)
        if chosen is None:
            raise TTError(
                f"No free port found from {wanted} upward.",
                next_step=f"Pass one explicitly: `tt serve {model.name} --port <port>`.",
                exit_code=ExitCode.USAGE,
                reason="serve.port.in_use",
            )
        self.output.ui.note(f"Port {wanted} is in use; serving on {chosen} instead.")
        return chosen

    def _serve_watched(
        self,
        model: ModelInfo,
        argv: Sequence[str],
        *,
        env: dict[str, str],
        cwd: str,
        support: DeviceSupport | None,
        port: int,
    ) -> int:
        """`--workflow server`: render the boot as a checklist and wait it out.

        The checklist is the Start phase's body; the ready card follows once
        the stepper is complete.

        run.py returns as soon as the container is *listed*, which is minutes
        before a large model has finished loading — so waiting here is what makes
        `tt serve` mean "the endpoint is up", which is what `tt launch` straight
        afterwards needs it to mean.
        """
        raw_log = boot.raw_log_path(self.config.paths.logs_dir, model.name)
        return boot.report_watched(
            self.output,
            name=model.name,
            backend="tt-inference-server",
            phase=START_PHASE,
            watch=lambda: boot.watch_serve(
                runner=self.runner,
                output=self.output,
                prepare=RunPyPreparation(),
                argv=argv,
                env=env,
                cwd=cwd,
                tool=TOOL,
                model_name=model.name,
                engines=list(support.engines) if support else [],
                port=port,
                raw_log=raw_log,
                weights_cache=hf_home_dir(self.config),
                hf_token=(hf_token(self.config) or (None,))[0],
                runtime=self.container_runtime(),
            ),
        )

    # -- artifact cleanup (`tt model rm`) --------------------------------------------
    def checkout_root(self) -> Path | None:
        """The managed checkout, or None when the tool was never installed (nothing
        to clean). Deliberately resolve-only: `tt model rm` must never *install*
        tt-inference-server just to find out there is nothing to remove."""
        try:
            found = self.registry._resolve_or_none(TOOL)
        except TTError:
            return None
        if found is None:
            return None
        root = Path(found[0]).parent
        return root if root.is_dir() else None

    def removable_artifacts(self, model: ModelInfo) -> list[Artifact]:
        """Per-model leftovers in the checkout, newest-cost-first.

        Deliberately NOT included: the docker image (derived from
        (version, tt_metal_commit) and shared by up to ~15 catalog models — the
        release spec has 41 images for 67 models), and `.workflow_venvs/`, which
        is per-*workflow* and shared across every model. Removing either to clean
        up one model would slow down or break the others."""
        root = self.checkout_root()
        if root is None:
            return []
        found: list[Artifact] = []
        # Log/spec filenames embed the model name between underscores
        # (vllm_<ts>_<model>_<device>_server.log), so an underscore-delimited glob
        # cannot confuse Llama-3.1-8B with Llama-3.1-8B-Instruct.
        logs_dir = root / "workflow_logs"
        if logs_dir.is_dir():
            for path in sorted(logs_dir.rglob(_model_glob(model, "*"))):
                found.append(Artifact("logs", path, _size_of(path)))
        # persistent_volume/volume_id_<impl>-<model>-v<version>/ — only created when
        # run.py is given --host-volume (tt serve passes --host-hf-cache instead), so
        # this is for checkouts someone also drove by hand.
        volumes = root / "persistent_volume"
        if volumes.is_dir():
            for path in sorted(volumes.glob(f"volume_id_*-{model.name}-v*")):
                found.append(Artifact("volume", path, _size_of(path)))
        return found

    def log_files(self, model: ModelInfo) -> list[Path]:
        """This model's log files under the checkout's workflow_logs/, oldest first.

        run.py writes its own log to run_logs/run_<ts>_<model>_<workflow>_<id>.log
        and streams the server container's output to
        docker_server/{vllm|media|multihost}_<ts>_<model>_<device>_<workflow>.log
        (v0.18.0; re-check on a pin bump). The `.log` suffix keeps the
        runtime_model_specs/*.json sidecars out."""
        root = self.checkout_root()
        if root is None:
            return []
        logs_dir = root / "workflow_logs"
        if not logs_dir.is_dir():
            return []
        files = [p for p in logs_dir.rglob(_model_glob(model, "*.log")) if p.is_file()]
        return sorted(files, key=lambda p: (p.stat().st_mtime, p.name))

    def newest_log_file(self, model: ModelInfo) -> Path | None:
        """The log most recently written to — the live server's, when one is running:
        run.py's foreground `docker run` keeps appending container output to it."""
        files = self.log_files(model)
        return files[-1] if files else None

    def remove_artifacts(self, artifacts: Sequence[Artifact]) -> int:
        """Delete the given artifacts; returns the bytes reclaimed."""
        import shutil

        freed = 0
        for art in artifacts:
            try:
                if art.path.is_dir():
                    shutil.rmtree(art.path)
                else:
                    art.path.unlink()
            except PermissionError as exc:
                raise TTError(
                    f"Cannot remove {art.path}.",
                    why="It is owned by another user — container-created paths are "
                    "often owned by root.",
                    next_step=f"sudo rm -rf {art.path}",
                    exit_code=ExitCode.NEEDS_SUDO,
                ) from exc
            except FileNotFoundError:
                continue
            except OSError as exc:
                raise TTError(
                    f"Cannot remove {art.path}.", why=str(exc), exit_code=ExitCode.ERROR
                ) from exc
            freed += art.size_bytes
        return freed

    # -- running containers (`tt model stop`) -----------------------------------------
    def container_runtime(self) -> str:
        """docker or podman, whichever is on PATH (preflight accepts either)."""
        found = shutil.which("docker") or shutil.which("podman")
        if not found:
            raise TTError(
                "No container runtime found.",
                why="tt-inference-server runs its model backends in containers, so "
                "listing or stopping one needs docker or podman.",
                next_step="Install one — e.g. https://docs.docker.com/engine/install/",
                exit_code=ExitCode.TOOL_MISSING,
                details={"tool": "docker"},
            )
        return found

    def running_containers(self) -> list[ServerContainer]:
        """Every running tt-inference-server container, with any identity we can read.

        One `ps` plus one `inspect` for all ids. A container we cannot identify is
        still returned (with identified=False) so the caller can report it instead of
        silently ignoring a running server."""
        runtime = self.container_runtime()
        listed = self.runner.capture(
            [runtime, "ps", "--filter", f"name=^{CONTAINER_PREFIX}", "--format", "{{.ID}}"],
            tool=runtime,
        )
        ids = [line.strip() for line in listed.stdout.splitlines() if line.strip()]
        containers: list[ServerContainer] = []
        for entry in self.inspect_containers(ids):
            hf_repo, volume = _identity_from_inspect(entry)
            containers.append(
                ServerContainer(
                    id=str(entry.get("Id") or "")[:12],
                    name=str(entry.get("Name") or "").lstrip("/"),
                    image=str((entry.get("Config") or {}).get("Image") or ""),
                    hf_repo=hf_repo,
                    volume=volume,
                    port=_port_from_inspect(entry),
                )
            )
        return containers

    def inspect_containers(self, ids: Sequence[str]) -> list[dict]:
        """Raw `inspect` records for the given ids, in one call.

        Parsing is shared with `tt model ps` (see parse_inspect_records): podman
        ignores the format string and pretty-prints an array, so a per-line read on
        its own used to hand callers scalars and crash `tt model stop`.
        """
        if not ids:
            return []
        runtime = self.container_runtime()
        inspected = self.runner.capture(
            [runtime, "inspect", "--format", "{{json .}}", *ids], tool=runtime
        )
        return parse_inspect_records(inspected.stdout)

    def stop_containers(self, containers: Sequence[ServerContainer]) -> None:
        """`docker stop` each one: SIGTERM plus grace, never kill — the server has to
        close the device mesh on its way out or the devices need a reset."""
        runtime = self.container_runtime()
        for container in containers:
            self.output.status(f"Stopping {container.name} ({container.id}) …")
            self.runner.capture([runtime, "stop", container.id], tool=runtime)
