# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt-model-manager serving backend (its CLI is `tt-model`) — the second `tt serve` path.

tt-inference-server serves the models in its released spec; tt-model serves
self-contained bundles published as Hugging Face repos (`namespace/name`),
through the Tenstorrent vLLM plugin. `tt serve` prefers the spec and falls back
here, so a bundle id nobody has curated still serves with one command.

Kept deliberately thin: bundle resolution, compatibility checks and engine env
are tt-model's own job, and it reports them itself. All we own is finding the
pinned binary (installed by `tt update`, or on first use) and sharing our HF cache.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from ...config.store import ConfigStore
from ...errors import ExitCode, TTError
from ...modelhub import bundles
from ...modelhub.hub import hf_home_dir, hf_token
from ...output import OutputManager
from ...tools.registry import ToolRegistry
from ...tools.runner import Runner
from . import bare_metal, boot, readiness
from .preparation import ModelManagerPreparation
from .progress import WeightsProgress

TOOL = "tt-model"  # the distribution, the command, and the manifest key
# tt-model's own default. Left to itself it walks up past busy ports, so this is
# only where tt starts looking; the container says where it actually listens
# (ModelManagerPreparation.resolve_container).
DEFAULT_PORT = 20000
# tt-model-manager's own container label (container.py: LABEL); every container
# it starts carries it, and always under docker, never podman.
_LABEL = "org.tenstorrent.tt-model"
# A co-host group's status endpoint is local and answers at once when it is up;
# this runs on every `tt launch` / `tt model check` without --port.
_STATUS_TIMEOUT_S = 1.5
# One published host port in `docker ps`'s Ports column, or a run of them: docker
# collapses consecutive ports, `0.0.0.0:21010-21013->21010-21013/tcp`.
_PUBLISHED_RE = re.compile(r":(\d+)(?:-(\d+))?->")


def looks_like_bundle_id(name: str) -> bool:
    """Whether `name` could be a tt-model bundle: a Hub repo id, `namespace/name`.

    The routing guard for `tt serve`. Without it a typo'd catalog name ("Llama-3.1-8B-Instrukt")
    would fall through to tt-model and surface a Hub 404 instead of our
    "unknown model, run `tt model list`" error.
    """
    parts = name.split("/")
    return len(parts) == 2 and all(parts) and not any(c.isspace() for c in name)


def _log_slug(target: str) -> str:
    """A file-name-safe name for a serve's raw log: the package's directory for a
    manifest path, the Hub id with its slash replaced otherwise."""
    if bundles.is_manifest_path(target):
        return Path(target).expanduser().resolve().parent.name
    return target.replace("/", "--")


class LaunchMode(Enum):
    """How a `tt-model serve` runs, and whether tt follows it to ready."""

    FOLLOW_CONTAINER = "follow-container"  # tt-model starts a container; tt follows its log
    HANDOFF = "handoff"  # tt-model runs in the foreground: --print, or --detach for a container
    FOLLOW_PROCESS = "follow-process"  # a v6 thin bundle in the background, followed
    START_PROCESS = "start-process"  # the same, not waited on (--detach)

    @classmethod
    def for_serve(cls, serve_flags: list[str] | None, *, thin: bool) -> "LaunchMode":
        """--detach and --print mean no boot follows that tt could honestly report on."""
        flags = set(serve_flags or ())
        if "--print" in flags:
            return cls.HANDOFF
        if thin:
            return cls.START_PROCESS if "--detach" in flags else cls.FOLLOW_PROCESS
        return cls.HANDOFF if "--detach" in flags else cls.FOLLOW_CONTAINER

    @property
    def watched(self) -> bool:
        return self in (LaunchMode.FOLLOW_CONTAINER, LaunchMode.FOLLOW_PROCESS)

    @property
    def in_background(self) -> bool:
        """tt runs the serve in its own session, so it outlives tt."""
        return self in (LaunchMode.FOLLOW_PROCESS, LaunchMode.START_PROCESS)


@dataclass(frozen=True)
class BundleLaunch:
    """A resolved `tt-model serve`, from prepare() to launch()."""

    argv: list
    repo_id: str
    port: int | None
    mode: LaunchMode


class ModelManagerBackend:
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

    def _env(self, *, watched: bool = False) -> dict[str, str]:
        """Environment for every tt-model call.

        Runner.stream() *replaces* the child environment rather than merging it
        (exec_tty merges), so os.environ is inherited explicitly — tt-model needs
        PATH, HF_TOKEN and the tt-metal/vLLM vars its launch path reads. HF_HOME is
        pinned on **every** subcommand, not just the ones that download: `rm
        --include-weights` deletes from whatever cache its process resolves, so a
        configured paths.hf_model_cache_directory has to reach teardown too, or tt
        would delete from the default cache and orphan the real weights. HF_TOKEN
        is seeded from the HF login store when the shell has none, like the other
        backends. `watched` adds the progress contract, only for a serve tt
        renders itself.
        """
        env = {**os.environ, "HF_HOME": str(hf_home_dir(self.config))}
        token = hf_token(self.config)
        if token:
            env.setdefault("HF_TOKEN", token[0])
        if not watched:
            return env
        return {
            **env,
            # Asked for, not required: a tt-model that predates it prints its
            # own checklist instead and tt shows one row for the whole
            # preparation (docs/serve-progress-contract.md). An env var rather
            # than a flag because `tt-model serve` forwards anything it does not
            # claim to vLLM, so an unknown flag would reach the engine.
            "TT_MODEL_PROGRESS": "ndjson",
            # Its output is ours to render; its own view would fight the pipe.
            "TT_MODEL_NO_PIN": "1",
            # As for run.py: a piped Python block-buffers its stdout, so a step
            # that takes minutes would not be seen to start until it ended.
            "PYTHONUNBUFFERED": "1",
        }

    def preflight(self) -> str:
        """Checks: the container runtime tt-model needs."""
        return self._docker()

    def prepare(
        self,
        repo_id: str,
        *,
        offline: bool = False,
        port: int | None = None,
        serve_flags: list[str] | None = None,
        extra_args: list[str] | None = None,
        thin: bool = False,
    ) -> "BundleLaunch":
        """Prepare: tt-model itself and its argv. The bundle, image and weights
        are fetched during Start."""
        entry = self.registry.ensure(TOOL, offline=offline)
        mode = LaunchMode.for_serve(serve_flags, thin=thin)
        if mode.in_background:
            self._refuse_a_second_copy(repo_id)
            # tt follows the server itself, so it must know the port up front: a
            # passthrough --port wins in the launch command, so it wins here too.
            port = (
                bare_metal.last_port(list(extra_args or ()))
                or port
                or boot.pick_free_port(DEFAULT_PORT)
                or DEFAULT_PORT
            )
        argv = self._argv(
            repo_id, offline=offline, port=port, serve_flags=serve_flags,
            extra_args=extra_args, entry=Path(entry), mode=mode,
        )
        return BundleLaunch(argv=argv, repo_id=repo_id, port=port, mode=mode)

    def launch(self, plan: "BundleLaunch") -> int:
        """Start: watch the boot, or skip it and hand off for --detach/--print. A
        v6 thin bundle runs in the background, so it outlives tt."""
        ui = self.output.ui
        repo_id = plan.repo_id
        if not plan.mode.watched:
            ui.skip_phase(boot.START_PHASE, "not waiting for the boot (--detach or --print)")
            ui.final_stepper()
            if plan.mode is LaunchMode.START_PROCESS:
                boot.start_detached(
                    self.runner, plan.argv, env=self._env(), raw_log=self._raw_log(repo_id),
                    tool=TOOL,
                )
                self.output.status(
                    f"Starting {repo_id} in the background on port {plan.port}. "
                    f"Follow it with `tt model logs {repo_id} --follow`; "
                    "`tt model ps` lists it once it is up."
                )
                return 0
            self.output.status(f"Serving {repo_id} via tt-model …")
            ui.handoff()
            return self.runner.stream(plan.argv, env=self._env(), tool=TOOL)

        def watch() -> boot.BootResult:
            common = dict(
                runner=self.runner,
                output=self.output,
                prepare=ModelManagerPreparation(repo_id),
                argv=plan.argv,
                env=self._env(watched=True),
                tool=TOOL,
                model_name=repo_id,
                engines=[self._engine(repo_id)],
                port=plan.port or DEFAULT_PORT,
                raw_log=self._raw_log(repo_id),
            )
            token = (hf_token(self.config) or (None,))[0]
            if plan.mode is LaunchMode.FOLLOW_PROCESS:
                return boot.watch_detached_serve(
                    **common,
                    weights=WeightsProgress(hf_home_dir(self.config), token=token),
                    weights_repo=bundles.weights_repo(repo_id),
                )
            return boot.watch_serve(
                **common,
                cwd=None,
                weights_cache=hf_home_dir(self.config),
                hf_token=token,
                runtime=self._docker(),
            )

        return boot.report_watched(
            self.output, name=repo_id, backend="tt-model", phase=boot.START_PHASE, watch=watch
        )

    @staticmethod
    def _refuse_a_second_copy(repo_id: str) -> None:
        """A thin bundle has one install and one PID file: a second serve would
        contend for the same chips and hide the first from ps and stop."""
        running = next(
            (s for s in bare_metal.running_servers() if s.repo_id.lower() == repo_id.lower()),
            None,
        )
        if running is not None:
            raise TTError(
                f"{repo_id} is already being served on port {running.port} (pid {running.pid}).",
                why="A thin bundle runs one copy at a time.",
                next_step=f"Use the running one, or `tt model stop {repo_id}` first.",
                exit_code=ExitCode.TOOL_FAILED,
            )

    def _raw_log(self, repo_id: str) -> Path:
        return boot.raw_log_path(self.config.paths.logs_dir, _log_slug(repo_id))

    def newest_serve_log(self, repo_id: str) -> Path | None:
        """The log of this bundle's latest `tt serve`, or None."""
        return boot.newest_raw_log(self.config.paths.logs_dir, _log_slug(repo_id))

    def serve(
        self,
        repo_id: str,
        *,
        offline: bool = False,
        port: int | None = None,
        serve_flags: list[str] | None = None,
        extra_args: list[str] | None = None,
    ) -> int:
        """prepare + launch.

        `serve_flags` are tt-model's own serve options that `tt serve` declares
        (--profile, --detach, --print, …), already spelled the way tt-model takes
        them. `extra_args` are appended verbatim after those — where tt-model
        itself expects them (its serve declares allow_extra_args/ignore_unknown_options
        and forwards what it does not claim to vLLM)."""
        return self.launch(
            self.prepare(
                repo_id, offline=offline, port=port, serve_flags=serve_flags,
                extra_args=extra_args,
            )
        )

    def serve_detached(self, repo_id: str, serve_flags: list[str]) -> int:
        """Start a bundle with tt-model's own --detach, without tt's boot view: for
        a caller that waits on the bundle's readiness itself (`tt launch`)."""
        plan = self.prepare(repo_id, serve_flags=serve_flags)
        return self.runner.stream(plan.argv, env=self._env(), tool=TOOL)

    @staticmethod
    def _engine(repo_id: str) -> str:
        """Which stack the bundle boots, for picking the container template.

        Most bundles run the Tenstorrent vLLM plugin — the same stack the
        catalog's vLLM models boot, so the same phases read their log — but a
        `tt-dit-server` one is a diffusion pipeline and looks nothing like it.
        An unpulled bundle has no manifest to ask; vLLM is the common case and
        a template that does not match costs rows, not correctness.
        """
        details = bundles.serve_details(repo_id) or {}
        return details.get("engine") or "vLLM"

    def _docker(self) -> str:
        """tt-model only ever uses docker (container.py), never podman."""
        found = shutil.which("docker")
        if found is None:
            raise TTError(
                "No container runtime found.",
                why="tt-model serves bundles as docker containers.",
                next_step="Install docker — e.g. https://docs.docker.com/engine/install/",
                exit_code=ExitCode.TOOL_MISSING,
                reason="tool.missing.docker",
                details={"tool": "docker"},
            )
        return found

    def _argv(
        self,
        repo_id: str,
        *,
        offline: bool,
        port: int | None,
        extra_args: list[str] | None,
        entry: Path | None,
        mode: LaunchMode,
        serve_flags: list[str] | None = None,
    ) -> list[str]:
        """The tt-model command line. `entry` is None for a dry run, which must not
        install the tool just to describe what it would run."""
        argv = [str(entry)] if entry else ["<tt-model>"]
        if mode.in_background:
            # tt runs this serve in the background itself; tt-model's --detach is
            # for containers only.
            serve_flags = [f for f in serve_flags or () if f != "--detach"]
        if mode.watched:
            # --verbose before the subcommand: it is a global option, so it is
            # not swept into serve's passthrough to vLLM, and it stops tt-model
            # capturing each step's output into a buffer it then discards —
            # which is the only way its steps are visible through a pipe at all.
            argv.append("--verbose")
        argv += ["serve", repo_id]
        if mode is LaunchMode.FOLLOW_CONTAINER:
            # tt watches the boot itself, from the container's own log; tt-model
            # waiting too would mean two processes on one boot (and, on a
            # failure, two deciding to tear it down).
            argv.append("--detach")
        if offline:
            # tt-model would otherwise pull the bundle from the Hub.
            argv.append("--local-only")
        if port is not None:
            argv += ["--port", str(port)]
        argv += list(serve_flags or ())
        argv += list(extra_args or ())
        return argv

    def plan(
        self,
        repo_id: str,
        *,
        offline: bool = False,
        port: int | None = None,
        serve_flags: list[str] | None = None,
        extra_args: list[str] | None = None,
    ) -> dict:
        """What `serve` would run.

        tt-model owns bundle configuration and applies it itself, so tt passes no
        launch flags on this path. For a bundle already pulled, its manifest is on
        disk and records the same things tt resolves for the other backend — image,
        parsers, tt config, port — so report those rather than leaving the preview
        empty. A bundle that has not been pulled has no manifest, and fetching one
        to describe a serve would turn a preview into a download.
        """
        installed = self.registry._resolve_or_none(TOOL)
        return {
            "bundle": bundles.serve_details(repo_id),
            "backend": "tt-model",
            "model": repo_id,
            "offline": offline,
            "port": port,
            "serve_flags": list(serve_flags or ()),
            "extra_args": list(extra_args or ()),
            "installed": installed is not None,
            "argv": self._argv(
                repo_id,
                offline=offline,
                port=port,
                serve_flags=serve_flags,
                extra_args=extra_args,
                entry=Path(installed[0]) if installed else None,
                mode=LaunchMode.for_serve(
                    serve_flags, thin=bundles.is_thin(repo_id, offline=True)
                ),
            ),
        }

    def running_ports(self) -> list[int]:
        """Host ports an OpenAI client can use: tt-model's containers' and its
        thin bundles'.

        tt-model publishes host:container on the same port number, so `docker ps`
        alone gives it — no `inspect` call needed, unlike the tt-inference-server
        side where the container's own port is fixed and the host port varies.
        A container publishing consecutive ports shows them as one range there.

        A co-host group publishes one port per member plus a status port, and
        only its vLLM members speak the OpenAI API: its status endpoint says
        which those are, and only they are offered. A group whose status endpoint
        does not answer yet offers nothing — no member is serving then either.
        """
        ports = {s.port for s in bare_metal.running_servers() if s.port}
        docker = shutil.which("docker")
        if docker is None:
            return sorted(ports)
        listed = self.runner.capture(
            [
                docker, "ps", "--filter", f"label={_LABEL}",
                "--format", f'{{{{.Label "{readiness.KIND_LABEL}"}}}}\t{{{{.Ports}}}}',
            ],
            tool="docker",
        )
        for line in listed.stdout.splitlines():
            kind, _, published = line.rpartition("\t")
            found = {
                port
                for first, last in _PUBLISHED_RE.findall(published)
                for port in range(int(first), int(last or first) + 1)
            }
            check = readiness.ready_check({readiness.KIND_LABEL: kind}, found)
            if check is None or check.how != readiness.COHOST:
                ports |= found
                continue
            members = readiness.cohost_members(check.url, timeout_s=_STATUS_TIMEOUT_S) or {}
            ports |= {m.port for m in members.values() if m.chat and m.port in found}
        return sorted(ports)

    def running_repos(self) -> list[str]:
        """Bundles (Hub repo ids) tt-model's own containers are serving right now,
        read off their labels. Best effort: no docker → nothing."""
        docker = shutil.which("docker")
        if docker is None:
            return []
        listed = self.runner.capture(
            [
                docker, "ps",
                "--filter", f"label={_LABEL}",
                "--format", f'{{{{.Label "{_LABEL}.repo"}}}}',
            ],
            tool="docker",
        )
        return sorted({line.strip() for line in listed.stdout.splitlines() if line.strip()})

    def bundle_serving(self, name: str) -> str | None:
        """The bundle id of the running server `name` names, by its bundle id or by
        the model id it serves (its weights repo, which is what the API reports):
        a thin bundle's server or a container. None when nothing running matches."""
        server = bare_metal.server_for(name)
        if server is not None:
            return server.repo_id
        docker = shutil.which("docker")
        if docker is None:
            return None
        listed = self.runner.capture(
            [
                docker, "ps",
                "--filter", f"label={_LABEL}.weights={name}",
                "--format", f'{{{{.Label "{_LABEL}.repo"}}}}',
            ],
            tool="docker", check=False,
        )
        return next((line.strip() for line in listed.stdout.splitlines() if line.strip()), None)

    def running_profiles(self, repo_id: str) -> list[str]:
        """Profiles of `repo_id`'s containers that are running right now.

        tt-model names a container `tt-model-<name>-<profile>` and, when asked for
        logs without a profile, picks the first profile whose name is a *substring*
        of a running container — so `p150` claims the `p150x2` container and docker
        then reports it missing. Its labels say exactly which profile is up, so tt
        reads them and asks for that one. Best effort: no docker → nothing."""
        docker = shutil.which("docker")
        if docker is None:
            return []
        try:
            listed = self.runner.capture(
                [
                    docker, "ps",
                    "--filter", f"label={_LABEL}.repo={repo_id}",
                    "--format", f'{{{{.Label "{_LABEL}.profile"}}}}',
                ],
                tool="docker",
            )
        except TTError:
            return []
        return [line.strip() for line in listed.stdout.splitlines() if line.strip()]

    def unsupported_workflow(self, workflow: str) -> TTError:
        return TTError(
            f"tt-model cannot run the {workflow!r} workflow.",
            why="It serves an OpenAI-compatible server only; benchmarks and evals "
            "are tt-inference-server workflows.",
            next_step="Serve a model from `tt model list` for benchmarks or evals.",
            exit_code=ExitCode.UNSUPPORTED,
        )

    def _installed_entry(self) -> Path:
        """Resolve tt-model *without* installing it.

        stop/rm/profiles/check inspect or tear down what is already here: fetching a
        git repo and building a uv venv just to discover there is nothing to act on
        is backwards. serve()/pull() still use ensure(), where installing is the
        whole point."""
        found = self.registry._resolve_or_none(TOOL)
        if found is None:
            raise TTError(
                "tt-model is not installed, so there is nothing for tt to act on.",
                why="No bundle has been pulled or served through the tt-model path "
                "on this machine, and `tt update` has not installed the tool.",
                next_step="`tt update` installs it; `tt model pull <namespace>/<name>` "
                "or `tt serve <namespace>/<name>` install it and fetch a bundle.",
                exit_code=ExitCode.TOOL_MISSING,
                reason="tool.missing.tt_model",
                details={"tool": TOOL},
            )
        return Path(found[0])

    def is_installed(self) -> bool:
        """Whether tt-model is already on this machine, without installing it."""
        return self.registry._resolve_or_none(TOOL) is not None

    def info(self, repo_id: str) -> int:
        """Stream `tt-model info <repo_id>`: the bundle's manifest and tt-model's
        compatibility verdict against this machine.

        Inspection, not a launch, so like stop/rm it uses the tool only when it is
        already installed — `tt model info` must not clone and build a tool just to
        describe a bundle. Callers check is_installed() and fall back to the
        catalog row tt can read on its own (modelhub.bundles.describe)."""
        entry = self._installed_entry()
        self.output.status(f"Inspecting {repo_id} via tt-model …")
        return self.runner.stream([str(entry), "info", repo_id], env=self._env(), tool=TOOL)

    def inspect(self, repo_id: str) -> tuple[dict | None, str | None]:
        """Capture `tt-model info <repo_id>` and parse its manifest and compatibility verdict.

        Upstream `tt-model info` prints the bundle's JSON manifest followed by
        textual compatibility prose against this machine.

        Returns:
            (manifest_dict, compatibility_verdict_str)
        """
        entry = self._installed_entry()
        self.output.status(f"Inspecting {repo_id} via tt-model …")
        res = self.runner.capture(
            [str(entry), "info", repo_id],
            env=self._env(),
            tool=TOOL,
            check=False,
        )
        if res.returncode != 0 and not res.stdout.strip():
            return None, res.stderr.strip() or None

        stdout = res.stdout.strip()
        manifest: dict | None = None
        verdict: str | None = None

        if stdout.startswith("{"):
            try:
                decoder = json.JSONDecoder()
                manifest, idx = decoder.raw_decode(stdout)
                verdict = stdout[idx:].strip() or None
            except json.JSONDecodeError:
                verdict = stdout
        else:
            verdict = stdout or None

        return manifest, verdict

    def profiles(self, repo_id: str) -> int:
        """Show a container package's serve profiles via `tt-model profiles`."""
        entry = self._installed_entry()
        return self.runner.stream([str(entry), "profiles", repo_id], env=self._env(), tool=TOOL)

    def search(
        self,
        query: str = "",
        *,
        limit: int = 50,
        catalog: bool = False,
        arch: str | None = None,
    ) -> list[dict]:
        """`tt-model search --json`: published bundles on the Hub, newest first.

        Rows are tt-model's own contract (id, private, downloads, last_modified);
        the tool's filters (--catalog, --arch) are applied by it, so tt shows the same
        set `tt-model search` would. A search needs the Hub anyway, so installing the
        tool here (ensure) costs nothing extra."""
        entry = self.registry.ensure(TOOL)
        argv = [str(Path(entry)), "search", query, "--limit", str(limit), "--json"]
        if catalog:
            argv.append("--catalog")
        if arch:
            argv += ["--arch", arch]
        result = self.runner.capture(argv, env=self._env(), tool=TOOL)
        try:
            rows = json.loads(result.stdout or "[]")
        except ValueError as exc:
            # capture() keeps the tool's output to itself, so --verbose only shows
            # it if it is replayed here before the error.
            for line in [*result.stdout.splitlines(), *result.stderr.splitlines()]:
                self.output.raw(line)
            tail = (result.stdout or "").strip().splitlines()
            raise TTError(
                "tt-model search returned something other than JSON.",
                why=tail[-1] if tail else str(exc),
                next_step="Re-run with --verbose to see the tool's own output.",
                exit_code=ExitCode.TOOL_FAILED,
                details={"tool": TOOL},
            ) from exc
        return [row for row in rows if isinstance(row, dict) and row.get("id")]

    def check(
        self,
        prompt: str | None,
        *,
        base_url: str,
        model: str | None = None,
        print_only: bool = False,
        task: str | None = None,
        tools: bool | None = None,
        output: Path | None = None,
        extra_args: list[str] | None = None,
    ) -> int:
        """Send the served model a request that suits its task via `tt-model check`.

        tt-model discovers the served model id from the server itself, picks the
        request from the pulled bundle's task, and forwards any option it does not
        reserve into the request body, so the vLLM sampling surface
        (`--max-tokens 8`, `--temperature 0.7`) comes for free."""
        entry = self._installed_entry()
        argv = [str(entry), "check"]
        if prompt is not None:
            argv.append(prompt)
        argv += ["--base-url", base_url]
        if model:
            argv += ["--model", model]
        if print_only:
            argv.append("--print")
        if task:
            argv += ["--task", task]
        if tools is not None:
            argv.append("--tools" if tools else "--no-tools")
        if output:
            argv += ["--output", str(output)]
        argv += list(extra_args or ())
        return self.runner.stream(argv, env=self._env(), tool=TOOL)

    def login(self, token: str | None = None) -> int:
        """Log in to the Hugging Face Hub through tt-model (it reuses HF's own token
        store, so `tt model pull` of a gated bundle and `hf` itself agree).

        Without a token tt-model prompts, so the terminal is handed over."""
        entry = self.registry.ensure(TOOL)
        argv = [str(Path(entry)), "login"]
        if token:
            return self.runner.stream(argv + ["--token", token], env=self._env(), tool=TOOL)
        self.runner.exec_tty(argv, env=self._env())

    def set_catalog_listing(self, repo_id: str, *, listed: bool) -> int:
        """`tt-model publish` / `unpublish`: opt a pushed bundle in or out of the
        community catalog. publish also makes a private repo public — tt-model says
        so loudly itself, and tt asks before calling it."""
        entry = self.registry.ensure(TOOL)
        verb = "publish" if listed else "unpublish"
        self.output.status(f"{verb.capitalize()}ing {repo_id} via tt-model …")
        return self.runner.stream([str(Path(entry)), verb, repo_id], env=self._env(), tool=TOOL)

    def passthrough(self, subcommand: str, args: list[str]) -> int:
        """Run a tt-model authoring command (`package`, `package-thin`, `push`) with
        its arguments untouched, and return its exit code.

        These are the author's surface: dozens of flags that tt-model documents and
        validates itself. Re-declaring them here would only add a place for the two
        to drift apart, so tt forwards them and lets tt-model's own --help answer."""
        entry = self.registry.ensure(TOOL)
        return self.runner.stream(
            [str(Path(entry)), subcommand, *args], env=self._env(), tool=TOOL, check=False
        )

    def stop(self, repo_id: str, *, profile: str | None = None) -> int:
        """Stop a running container package via `tt-model stop`.

        Straight passthrough on purpose: tt-model SIGTERMs first so the server can
        close the device mesh, and resets the mesh with tt-smi if docker has to
        SIGKILL — behaviour we should delegate to, not reimplement."""
        entry = self._installed_entry()
        argv = [str(entry), "stop", repo_id]
        if profile:
            argv += ["--profile", profile]
        self.output.status(f"Stopping {repo_id} via tt-model …")
        return self.runner.stream(argv, env=self._env(), tool=TOOL)

    def logs(
        self, repo_id: str, *, follow: bool = False, profile: str | None = None
    ) -> int:
        """Show a running container package's output via `tt-model logs`.

        tt-model resolves the running container for the bundle (and profile) and
        runs `docker logs [--follow]` on it. Read-only, so like stop/rm it never
        installs the tool. check=False: Ctrl-C on --follow ends the child with 130,
        which is the user stopping, not the tool failing."""
        entry = self._installed_entry()
        argv = [str(entry), "logs", repo_id]
        if follow:
            argv.append("--follow")
        if profile:
            argv += ["--profile", profile]
        self.output.status(f"Showing {repo_id} logs via tt-model …")
        return self.runner.stream(argv, env=self._env(), tool=TOOL, check=False)

    def rm_argv(
        self, entry: Path, repo_id: str, *, include_weights: bool, keep_cache: bool
    ) -> list[str]:
        """The `tt-model rm` command line (shared with --dry-run, which prints it)."""
        argv = [str(entry), "rm", repo_id]
        if keep_cache:
            argv.append("--keep-cache")
        if include_weights:
            argv.append("--include-weights")
        return argv

    def rm(
        self, repo_id: str, *, include_weights: bool = False, keep_cache: bool = False
    ) -> int:
        """Remove an installed bundle via `tt-model rm`.

        tt-model owns what "remove" means here — containers, image, pulled manifest,
        kernel cache and its own HF snapshot — and keeps the weights unless
        --include-weights, since they are shared with everything else on the host."""
        entry = self._installed_entry()
        argv = self.rm_argv(
            entry, repo_id, include_weights=include_weights, keep_cache=keep_cache
        )
        self.output.status(f"Removing {repo_id} via tt-model …")
        return self.runner.stream(argv, env=self._env(), tool=TOOL)

    def pull(self, repo_id: str, *, with_weights: bool = True, force: bool = False) -> int:
        """Install a bundle via `tt-model pull` (its venv/image and, by default, the
        weights too).

        tt-model skips weights by default — the model class fetches them at load —
        but `tt model pull` means "have it ready before serving", so we ask for them.
        Cheap to ask: for a container package (the norm since v5.1) tt-model puts
        them in the host HF cache, so anything already there is skipped and a partial
        download resumes. A legacy venv bundle instead copies them into its own
        directory (`local_dir`), where the shared cache cannot help — pass
        with_weights=False if that copy is not wanted."""
        entry = self.registry.ensure(TOOL)
        argv = [str(Path(entry)), "pull", repo_id]
        if with_weights:
            argv.append("--with-weights")
        if force:
            # tt-model reinstalls regardless of what is there and pushes past a
            # compatibility *warning* (never an arch mismatch).
            argv.append("--force")
        self.output.status(f"Pulling {repo_id} via tt-model …")
        return self.runner.stream(argv, env=self._env(), tool=TOOL)
