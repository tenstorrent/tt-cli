# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""TT Studio plugin adapter: a plugin folder, run on its own against the served model.

A TT Studio plugin is a folder with a `manifest.json` and a `Dockerfile`. From plugin
SDK 1.7 the same image runs without Studio when `TT_PLUGIN_HOST=standalone`: the SDK
starts a small core on loopback inside the plugin and sends model calls to the
OpenAI-style servers in `TT_CAP_URL_<CAPABILITY>`. So tt builds
the folder, runs the image with the flags Studio runs plugins with, publishes it on
127.0.0.1 only (a standalone plugin has no login), and prints the app and its settings
page (`/_tt/configure`). Design: studio2 `docs/proposals/sdk-standalone.md`.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

from ...errors import ExitCode, TTError
from ..base import LaunchEnv, Preparation, RunningModel
from ..container import _HOST_ALIAS, ContainerLauncher, container_base_url, wait_until_ready

MIN_SDK = (1, 7, 0)
_CAP = re.compile(r"^[a-z][a-z0-9-]*$")
_SDK_VERSION = re.compile(r'^SDK_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"', re.M)


def plugin_slug(plugin_id: str) -> str:
    """A container-safe name for a plugin id (`com.example.chat` -> `com-example-chat`)."""
    return re.sub(r"[^a-z0-9-]+", "-", plugin_id.lower()).strip("-")[:48]


def cap_env(capability: str) -> str:
    return "TT_CAP_URL_" + capability.upper().replace("-", "_")


def parse_caps(values: list[str] | None) -> dict[str, str]:
    """`--cap CAPABILITY=URL`, repeatable, as {capability: url}."""
    caps: dict[str, str] = {}
    for value in values or []:
        cap, sep, url = value.partition("=")
        if not sep or not _CAP.match(cap) or not re.match(r"^https?://", url):
            raise TTError(
                f"--cap {value!r} is not CAPABILITY=URL.",
                why="Each --cap names a capability and an OpenAI-style server for it.",
                next_step="For example: --cap image-generation=http://127.0.0.1:8001/v1",
                exit_code=ExitCode.USAGE,
            )
        caps[cap] = url.rstrip("/")
    return caps


def read_plugin(folder: Path) -> dict:
    """The folder's manifest, after checking it is a plugin this can run standalone."""
    manifest_path = folder / "manifest.json"
    if not manifest_path.is_file():
        raise TTError(
            f"{folder} is not a TT Studio plugin folder.",
            why="It has no manifest.json.",
            next_step="Point at the folder that holds the plugin's manifest.json and Dockerfile.",
            exit_code=ExitCode.USAGE,
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not (isinstance(manifest, dict) and manifest.get("id") and manifest.get("version")):
            raise ValueError
    except ValueError:
        raise TTError(
            f"{manifest_path} is not a valid plugin manifest.",
            why="It must be a JSON object with an id and a version.",
            exit_code=ExitCode.CONFIG,
        ) from None
    if not (folder / "Dockerfile").is_file():
        raise TTError(
            f"{folder} has no Dockerfile.",
            why="tt builds the plugin's image from the folder, as Studio does.",
            exit_code=ExitCode.CONFIG,
        )
    sdk_file = folder / "app" / "tt_plugin_sdk.py"
    found = _SDK_VERSION.search(sdk_file.read_text(encoding="utf-8")) if sdk_file.is_file() else None
    version = tuple(int(x) for x in found.groups()) if found else None
    if version is None or version < MIN_SDK:
        have = ".".join(map(str, version)) if version else "unknown"
        raise TTError(
            f"{manifest['id']} can't run outside TT Studio yet.",
            why=f"Running without Studio needs plugin SDK {'.'.join(map(str, MIN_SDK))} or later; "
            f"this plugin has {have}.",
            next_step="Update the plugin's SDK files (`tt_plugin.py sync`), then retry.",
            exit_code=ExitCode.UNSUPPORTED,
            details={"plugin": manifest["id"], "sdk": have},
        )
    return manifest


class PluginLauncher(ContainerLauncher):
    """One TT Studio plugin, built from its folder and run standalone."""

    id = "plugin"
    # What an existing container was set up for. The discovered server is a chat server, so
    # it serves text and vision only: an image or speech capability shows as missing in the
    # plugin's /_tt/setup instead of being sent to it.
    base_url_env = "TT_CAP_URL_TEXT_GENERATION"
    CHAT_CAPABILITIES = ("text-generation", "vision")
    ready_timeout_s = 300.0  # a first start may unpack weights or build a database
    poll_s = 5.0  # how long each readiness check waits before the container's state is checked

    def __init__(
        self,
        folder: Path | None,
        manifest: dict,
        *,
        image: str | None = None,
        caps: dict[str, str] | None = None,
        host_network: bool = False,
    ) -> None:
        self.folder = folder
        # --host-network: share the host's network, bind 127.0.0.1 only, and reach a
        # loopback model server as is. For hosts whose firewall drops container traffic
        # to the model port (ufw's default INPUT policy does).
        self.host_network = host_network
        self._host_url: str | None = None
        self.manifest = manifest
        self.plugin_id = manifest["id"]
        slug = plugin_slug(self.plugin_id)
        self.container = f"tt-plugin-{slug}"
        self.built_image = image is None
        self.image = image or f"tt-plugin/{slug}:{manifest['version']}"
        ui = manifest.get("ui") or {}
        health = manifest.get("health") or {}
        self.container_port = int(ui.get("port") or health.get("port") or 8000)
        self.ui_path = ui.get("path") or "/"
        self.health_path = health.get("path") or "/health"
        self.storage = [s for s in manifest.get("storage") or [] if isinstance(s, dict) and s.get("name")]
        self.volume = f"{self.container}-{self.storage[0]['name']}" if self.storage else ""
        self.caps = dict(caps or {})

    @classmethod
    def from_folder(cls, folder: str, *, image: str | None = None, caps: dict[str, str] | None = None,
                    host_network: bool = False):
        path = Path(folder).expanduser().resolve()
        return cls(path, read_plugin(path), image=image, caps=caps, host_network=host_network)

    @classmethod
    def from_id(cls, plugin_id: str) -> "PluginLauncher":
        """Enough to stop or remove a plugin's container by its id."""
        return cls(None, {"id": plugin_id, "version": "0"})

    def target(self) -> str:
        return f"plugin {self.plugin_id} (container {self.container})"

    def volumes(self) -> list[tuple[str, str, bool]]:
        return [(f"{self.container}-{s['name']}", s["path"], bool(s.get("read_only"))) for s in self.storage]

    def container_env(self, model: RunningModel, inner_url: str) -> dict:
        env = {"TT_PLUGIN_HOST": "standalone", "TT_PLUGIN_ID": self.plugin_id}
        for cap in self.CHAT_CAPABILITIES:
            env[cap_env(cap)] = inner_url
        for cap, url in sorted(self.caps.items()):
            env[cap_env(cap)] = url if self.host_network else container_base_url(url)
        return env

    def plan(self, model, options, *, executable, runner) -> Preparation:
        self._host_url = model.base_url
        state = self._existing(executable, runner)[0] if executable else "unknown"
        prep = super().plan(model, options, executable=executable, runner=runner)
        url = prep.url.rstrip("/") if prep.url else None
        steps = list(prep.steps)
        consent = prep.consent
        rows = {**prep.rows, "plugin": f"{self.manifest.get('name', self.plugin_id)} {self.manifest['version']}"}
        if self.built_image and self.folder is not None and url:
            # tt owns this image, so build it on every launch and run a fresh container from it:
            # otherwise edits to the plugin folder are ignored while a container exists. The
            # classic builder's cache keeps an unchanged build quick; the volumes are kept.
            exe = executable or self.binaries[0]
            web_port = int(url.rsplit(":", 1)[1])
            existing = state in ("running", "stopped")
            steps = [[exe, "build", "-t", self.image, str(self.folder)]]
            steps += [[exe, "stop", self.container]] if state == "running" else []
            steps += [[exe, "rm", self.container]] if existing else []
            steps.append(self._run_argv(exe, model, container_base_url(model.base_url), web_port))
            consent = (
                f"Build {self.plugin_id} from {self.folder} as {self.image} and run it as "
                f"{self.container} on 127.0.0.1:{web_port}"
            )
            if existing:
                consent += ", replacing the existing container (its data volumes are kept)"
                rows["container"] = f"{self.container} ({state}, to be rebuilt and recreated)"
            rows["image"] = self.image
        elif steps and steps[0][1:2] == ["pull"] and executable and self._image_is_local(executable, runner):
            # --image names one already on this machine, such as a tag tt built on an earlier
            # launch: run it as is. Pulling it would fail for an image no registry has.
            steps = steps[1:]
            consent = f"Run {self.image} (already on this machine) as {self.container} on 127.0.0.1:{url.rsplit(':', 1)[1]}"
            rows["image"] = f"{self.image} (local)"
        if url:
            rows["settings"] = f"{url}/_tt/configure"
        if self.host_network:
            rows["endpoint_in_container"] = f"{model.base_url} (host network)"
        if self.caps:
            rows["capabilities"] = ", ".join(f"{c}={u}" for c, u in sorted(self.caps.items()))
        return Preparation(
            rows=rows,
            config=prep.config,
            steps=steps,
            consent=consent,
            url=f"{url}{self.ui_path}" if url else None,
            env=prep.env,
        )

    def apply(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        for step in prep.steps:
            if step[1:2] == ["build"]:
                # Studio builds plugins with Docker's classic builder; so does tt.
                env.runner.stream(step, tool=self.id, env={**os.environ, "DOCKER_BUILDKIT": "0"})
            else:
                env.runner.stream(step, tool=self.id)

    def handoff(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        assert prep.url is not None
        base = prep.url[: len(prep.url) - len(self.ui_path)] if prep.url.endswith(self.ui_path) else prep.url
        env.output.status(f"Waiting for {self.plugin_id} to answer at {base}{self.health_path} …")
        ready = self._wait_until_ready(f"{base}{self.health_path}", env)
        if ready:
            env.output.status(f"{self.plugin_id} is ready at {prep.url}")
            env.output.status(f"Its settings and model servers: {base}/_tt/configure")
        else:
            env.output.warn(
                f"{self.plugin_id} did not answer within {int(self.ready_timeout_s)}s — it may still be "
                f"starting. Check with: docker logs -f {self.container}"
            )

    def _wait_until_ready(self, url: str, env: LaunchEnv) -> bool:
        """Wait for the plugin to answer, checking between polls that its container is still
        up: one that exited won't answer, and waiting out the timeout only hides why."""
        deadline = time.monotonic() + self.ready_timeout_s
        while (left := deadline - time.monotonic()) > 0:
            started = time.monotonic()
            if wait_until_ready(url, min(self.poll_s, left)):
                return True
            if env.executable and self.container_state(env.executable, env.runner) in ("stopped", "absent"):
                raise self._exited(env)
            if time.monotonic() - started < 1.0:  # answered with an error at once: don't spin
                time.sleep(1.0)
        return False

    def _exited(self, env: LaunchEnv) -> TTError:
        logs = env.runner.capture([env.executable, "logs", "--tail", "20", self.container], check=False)
        lines = "\n".join(f"{logs.stdout or ''}\n{logs.stderr or ''}".strip().splitlines()[-20:])
        return TTError(
            f"{self.plugin_id} stopped before it answered.",
            why="Its container exited." + (f" The last lines it logged:\n{lines}" if lines else ""),
            next_step=f"Fix what the log shows, then launch again. The whole log: docker logs {self.container}",
            exit_code=ExitCode.TOOL_FAILED,
            reason="plugin.exited",
            details={"plugin": self.plugin_id, "container": self.container},
        )

    def _image_is_local(self, executable: str, runner) -> bool:
        found = runner.capture([executable, "image", "inspect", "--format", "{{.Id}}", self.image], check=False)
        return found.returncode == 0

    def disconnect_plan(self, executable, runner) -> str | None:
        if executable is None or self.container_state(executable, runner) == "absent":
            return None
        kept = ", ".join(v for v, _, _ in self.volumes()) or "none"
        return f"remove the {self.container} container (its data volumes are kept: {kept})"

    def _check_endpoint(self, configured_for, wanted) -> None:
        super()._check_endpoint(configured_for, self._host_url if self.host_network and self._host_url else wanted)

    def _existing(self, executable: str, runner):
        state, configured_for, published = super()._existing(executable, runner)
        if state != "absent" and published is None:  # host network: the port is in PORT
            result = runner.capture([executable, "inspect", "--format", "{{json .Config.Env}}", self.container],
                                    check=False)
            try:
                for item in json.loads(result.stdout or "[]") or []:
                    if item.startswith("PORT="):
                        published = int(item.split("=", 1)[1])
            except (ValueError, TypeError):
                pass
        return state, configured_for, published

    def _run_argv(self, executable: str, model: RunningModel, inner_url: str, web_port: int) -> list[str]:
        res = self.manifest.get("resources") or {}
        if self.host_network:
            inner_url = model.base_url
            network = ["--network", "host", "-e", "HOST=127.0.0.1", "-e", f"PORT={web_port}"]
        else:
            # Loopback only: a standalone plugin has no login of its own.
            network = ["-p", f"127.0.0.1:{web_port}:{self.container_port}",
                       "--add-host", f"{_HOST_ALIAS}:host-gateway"]
        argv = [
            executable, "run", "-d",
            "--name", self.container,
            *network,
            # The settings Studio runs every plugin with.
            "--read-only", "--tmpfs", "/tmp:rw,noexec,nosuid,size=256m",
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges:true", "--pids-limit", "512",
            "--memory", f"{int(res.get('memory_mb', 1024))}m", "--cpus", str(float(res.get("cpus", 1.0))),
        ]
        for name, path, read_only in self.volumes():
            argv += ["-v", f"{name}:{path}{':ro' if read_only else ''}"]
        for key, value in self.container_env(model, inner_url).items():
            argv += ["-e", f"{key}={value}"]
        argv.append(self.image)
        return argv
