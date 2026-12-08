# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""TT-Studio serving backend — the third `tt serve` path.

Studio deploys the models in its own catalog (modelhub/studio.py) — most of
them tt-inference-server's, run from the same images, plus a few only studio
carries. The `tt-studio` command owns the whole stack — docker
compose, the deploy, progress and health — so tt only finds the pinned install
and streams `tt-studio run <model>`. Stopping a model is `tt-studio --stop-model
<model>` (which resets its chips) followed by `tt-studio --stop` for studio's own
services. A plain `--stop` leaves model containers running on purpose (they
survive a studio restart), so `tt model stop --studio` stops each model first
(see stop_all).
"""

from __future__ import annotations

import json
import os
import shutil
import urllib.request
from pathlib import Path

from ...config.store import ConfigStore
from ...errors import ExitCode, TTError
from ...models.model import ModelInfo
from ...modelhub.hub import hf_token
from ...output import OutputManager
from ...tools.registry import ToolRegistry
from ...tools.runner import Runner

TOOL = "tt-studio"

# Every container studio starts joins this network — its own cleanup uses it as
# the filter (tt_setup/cleanup/_resource_ops.py).
STUDIO_NETWORK = "tt_studio_network"
COMPOSE_PROJECT_LABEL = "com.docker.compose.project"
# Studio's backend, and the label it puts on a model it runs on the host (a v6 bundle).
STUDIO_BACKEND = "http://localhost:8000"
BARE_METAL_LABEL = "org.tenstorrent.tt-studio.bare-metal"


def runtime_root() -> Path:
    """Where the tt-studio wheel stages its compose files, .env and logs."""
    return Path(os.environ.get("TT_STUDIO_HOME", "").strip() or "~/.tt-studio").expanduser().absolute()


class StudioBackend:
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

    def preflight(self, model: ModelInfo) -> None:
        self._docker()

    def _docker(self) -> str:
        found = shutil.which("docker")
        if not found:
            raise TTError(
                "docker not found.",
                why="TT-Studio runs its services and model containers with docker "
                "compose (podman is not supported).",
                next_step="Install it — https://docs.docker.com/engine/install/ — then re-run.",
                exit_code=ExitCode.TOOL_MISSING,
                details={"tool": "docker"},
            )
        return found

    def _env(self) -> dict[str, str]:
        """Runner.stream() replaces the child environment, so os.environ is
        inherited explicitly. Studio adopts HF_TOKEN from the environment on its
        own, so a token from the HF login store is exported for it here."""
        env = dict(os.environ)
        found = hf_token(self.config)
        if found:
            env.setdefault("HF_TOKEN", found[0])
        return env

    def _argv(self, model: ModelInfo, *, binary: Path | None) -> list[str]:
        return [str(binary) if binary else "<tt-studio>", "run", model.name]

    def serve(
        self,
        model: ModelInfo,
        *,
        offline: bool = False,
        device: str | None = None,
        port: int | None = None,
    ) -> int:
        if device is not None or port is not None:
            self.output.warn(
                "--device/--port are tt-inference-server options; studio allocates "
                "chips and ports itself (its own `--device-id` picks chips)."
            )
        binary = Path(self.registry.ensure(TOOL, offline=offline))
        self._remove_old_checkouts()
        self.output.status(
            f"Starting TT-Studio and deploying {model.name} — Ctrl-C stops watching, "
            f"`tt model stop {model.name}` stops the model and studio."
        )
        # Release every live row first: tt-studio owns the terminal from here on.
        self.output.ui.handoff()
        try:
            return self.runner.stream(
                self._argv(model, binary=binary), env=self._env(), tool=TOOL
            )
        except TTError as exc:
            if exc.exit_code == ExitCode.TOOL_FAILED:
                # A deploy that died part-way leaves studio's stack up with no
                # model behind it; take it down so the error is the only thing
                # left. Only a real failure — Ctrl-C is a KeyboardInterrupt, not
                # a TTError, and "stops watching" as the status line promises.
                self._teardown(binary, after=f"deploying {model.name} failed")
            raise

    def _old_checkouts(self) -> list[Path]:
        """Clones an earlier tt left under the tools dir (`tt-studio-<ref>/src/run.py`).
        The PyPI install lives in plain `tt-studio/`, which this never matches."""
        tools = self.registry.paths.tools_dir
        if not tools.is_dir():
            return []
        return [
            d
            for d in sorted(tools.glob(f"{TOOL}-*"))
            if d.is_dir() and not d.is_symlink() and (d / "src" / "run.py").is_file()
        ]

    def _remove_old_checkouts(self) -> None:
        """Delete the git checkouts the PyPI install replaces (~200 MB each). Best
        effort, and skipped while a studio stack is up: an old stack's compose files
        live in its checkout, and `--stop` needs them."""
        old = self._old_checkouts()
        if not old:
            return
        try:
            services, models = self._containers(self._docker())
            if services or models:
                return
        except Exception:
            return  # cannot tell whether a stack is up, so leave the checkouts alone
        for d in old:
            try:
                shutil.rmtree(d)
            except OSError as exc:
                self.output.warn(f"Could not remove the old TT-Studio checkout {d}: {exc}")
                continue
            self.output.status(f"Removed the old TT-Studio checkout {d} (studio now installs from PyPI).")

    def _teardown(self, binary: Path, *, after: str) -> int:
        """`tt-studio --stop`: stop studio's services (not the models it deployed).
        Best-effort — a teardown that fails must not mask what it was cleaning up
        after — so the status is returned, not raised."""
        self.output.status(f"Stopping TT-Studio ({after}) …")
        rc = self.runner.stream(
            [str(binary), "--stop"], env=self._env(), tool=TOOL, check=False
        )
        if rc != 0:
            self.output.warn(
                f"TT-Studio's `tt-studio --stop` exited with status {rc}; its containers "
                f"may still be running. Check with `docker ps`, or run `{binary} --stop` "
                "to retry."
            )
        return rc

    def plan(self, model: ModelInfo, *, offline: bool = False) -> dict:
        """What `serve` would run, without installing or touching docker."""
        installed = self.registry._resolve_or_none(TOOL)
        binary = Path(installed[0]) if installed else None
        token = hf_token(self.config)
        return {
            "backend": "studio",
            "model": model.name,
            "offline": offline,
            "installed": binary is not None,
            "path": str(binary) if binary else None,
            "hf_token_source": token[1] if token else None,
            "argv": self._argv(model, binary=binary),
        }

    def unsupported_workflow(self, workflow: str) -> TTError:
        return TTError(
            f"TT-Studio cannot run the {workflow!r} workflow.",
            why="It deploys an inference server only; benchmarks and evals are "
            "tt-inference-server workflows.",
            next_step="Serve a model `tt model list` shows for inference-server.",
            exit_code=ExitCode.UNSUPPORTED,
        )

    def _installed_binary(self) -> Path:
        """Resolve tt-studio without installing it: teardown must not install it
        to discover there is nothing to tear down."""
        found = self.registry._resolve_or_none(TOOL)
        if found is None:
            raise TTError(
                "TT-Studio is not installed, so there is nothing for tt to stop.",
                why="tt installs it on the first `tt serve` through studio, not for teardown.",
                next_step="`tt serve <model> --studio` installs it and deploys.",
                exit_code=ExitCode.TOOL_MISSING,
                details={"tool": TOOL},
            )
        return Path(found[0])

    def stop(self, model: ModelInfo) -> int:
        """`--stop-model` first, so studio resets the model's chips, then `--stop`
        for the stack itself: with the model gone nothing needs studio's
        containers and services, and leaving them up is what people asked
        `tt model stop` to prevent."""
        binary = self._installed_binary()
        argv = [str(binary), "--stop-model", model.name]
        self.output.status(f"Stopping {model.name} via TT-Studio …")
        # check=False: a `--stop-model` that fails (the model already died, or
        # never finished deploying) must not skip the teardown — the stack is
        # still up either way, and leaving it up is the thing this command
        # exists to prevent. The failure is raised once the stack is down.
        rc = self.runner.stream(argv, env=self._env(), tool=TOOL, check=False)
        after = f"{model.name} stopped" if rc == 0 else f"stopping {model.name} failed"
        self._teardown(binary, after=after)
        if rc != 0:
            raise TTError(
                f"TT-Studio's `tt-studio --stop-model {model.name}` exited with status {rc}.",
                exit_code=ExitCode.TOOL_FAILED,
                details={"tool": TOOL, "returncode": rc},
            )
        return rc

    def _containers(self, docker: str) -> tuple[list[str], list[tuple[str, str]]]:
        """Studio's running containers: (service names, [(id, name)] of the models
        it deployed). Read from the same `docker inspect` scan `tt model ps` uses."""
        from .ps import STUDIO_IMAGE_PREFIX, _inspect_all

        services: list[str] = []
        models: list[tuple[str, str]] = []
        for entry in _inspect_all(self.runner, docker, include_stopped=False):
            config = entry.get("Config") or {}
            networks = (entry.get("NetworkSettings") or {}).get("Networks") or {}
            if STUDIO_NETWORK not in networks and not str(config.get("Image") or "").startswith(
                STUDIO_IMAGE_PREFIX
            ):
                continue
            name = str(entry.get("Name") or "").lstrip("/")
            if COMPOSE_PROJECT_LABEL in (config.get("Labels") or {}):
                services.append(name)
            else:
                models.append((str(entry.get("Id") or "")[:12], name))
        return services, models

    def _host_models(self) -> list[str]:
        """Models studio runs on the host (v6 bundles), which docker cannot see,
        from studio's own deployment list. [] when its backend does not answer."""
        try:
            with urllib.request.urlopen(f"{STUDIO_BACKEND}/models/deployed/", timeout=5) as resp:
                deployed = json.loads(resp.read() or b"{}")
            return [
                str(e["name"]) for e in deployed.values()
                if e.get("name") and (e.get("labels") or {}).get(BARE_METAL_LABEL) == "true"
            ]
        except (OSError, ValueError, AttributeError, TypeError):
            return []

    def stop_all(self) -> dict:
        """`tt model stop --studio`: every model studio deployed, then its services.

        Each model goes through `--stop-model` (one at a time: studio refuses the
        whole batch if one name does not resolve, as a model still loading does not),
        which resets its chips. Whatever is left — studio's backend is down, or the
        stop failed — gets a plain `docker stop`, because `--stop` alone keeps model
        containers running."""
        docker = self._docker()
        services, models = self._containers(docker)
        if not services and not models:
            return {"running": False, "stopped": [], "services_stopped": False}
        binary = self._installed_binary() if services else None
        host = self._host_models() if binary is not None else []
        if binary is not None:
            for name in [n for _, n in models] + host:
                self.output.status(f"Stopping {name} via TT-Studio …")
                self.runner.stream(
                    [str(binary), "--stop-model", name],
                    env=self._env(),
                    tool=TOOL,
                    check=False,
                )
            _, left = self._containers(docker)
        else:
            left = models
        for container_id, name in left:
            self.output.status(f"Stopping {name} ({container_id}) with docker …")
            self.runner.capture([docker, "stop", container_id], tool="docker")
        if left:
            self.output.warn(
                f"{', '.join(n for _, n in left)} stopped without TT-Studio's chip reset; "
                "if the next deploy cannot open the device, run `tt-smi -r`."
            )
        if binary is not None and self._teardown(binary, after="its models stopped") != 0:
            raise TTError(
                "TT-Studio's `tt-studio --stop` failed; its services may still be running.",
                next_step=f"Retry with `{binary} --stop`.",
                exit_code=ExitCode.TOOL_FAILED,
                details={"tool": TOOL},
            )
        return {
            "running": True,
            "stopped": [name for _, name in models] + host,
            "services_stopped": bool(services),
        }
