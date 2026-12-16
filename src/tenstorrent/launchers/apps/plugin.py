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

Two plugin contracts are kept here, as Studio keeps them:

* Declared requirements: a manifest's `requires.hardware` (the boards it runs on, in tt's
  names) is checked against this box before anything is built (`check_requirements`).
* Secrets come from tt: each secret the manifest declares is read from `tt secrets` at
  `tt-studio/plugins/<id>/<NAME>` (the path TT Studio uses) and handed over as a
  read-only file in `/run/secrets`, from a private folder in the user's runtime
  directory (`TT_SECRETS_FROM=tt` tells the SDK). Values never reach argv or the env.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Protocol

from ...errors import ExitCode, TTError
from ..base import LaunchEnv, Preparation, RunningModel
from ..container import (
    _HOST_ALIAS,
    ContainerLauncher,
    container_base_url,
    wait_until_ready,
)

MIN_SDK = (1, 7, 0)
# Sharing the UI on the LAN (studio2 docs/plugin-ui-sharing.md) needs the SDK's shared listener.
MIN_SDK_LAN = (1, 8, 2)
LAN_CONTAINER_PORT = 8081
LAN_DEFAULT_PORT = 8091


def lan_address() -> str:
    """This host's address on its default route (what the LAN reaches it at), or 127.0.0.1."""
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        try:
            probe.connect(("192.0.2.1", 9))  # no packet is sent: this only picks the route
            return probe.getsockname()[0]
        except OSError:
            return "127.0.0.1"


_CAP = re.compile(r"^[a-z][a-z0-9-]*$")
_SDK_VERSION = re.compile(r'^SDK_VERSION\s*=\s*"(\d+)\.(\d+)\.(\d+)"', re.M)
# A secret's name becomes a file name in the plugin's secrets folder, so it can't hold a path:
# no `/`, and no leading `.` (which also rules out `.` and `..`).
_SECRET_NAME = re.compile(r"^[A-Za-z0-9_][A-Za-z0-9_.-]*$")


def plugin_sdk_version(folder: Path) -> tuple[int, int, int] | None:
    """The plugin SDK version in the folder's `app/tt_plugin_sdk.py`, or None if it has none."""
    sdk_file = folder / "app" / "tt_plugin_sdk.py"
    found = _SDK_VERSION.search(sdk_file.read_text(encoding="utf-8")) if sdk_file.is_file() else None
    return tuple(int(x) for x in found.groups()) if found else None  # type: ignore[return-value]


def check_secret_names(manifest: dict) -> None:
    """Refuse a manifest whose secret names aren't plain file names."""
    bad = [
        str(x["name"]) for x in manifest.get("secrets") or []
        if isinstance(x, dict) and x.get("name") and not _SECRET_NAME.match(str(x["name"]))
    ]
    if bad:
        raise TTError(
            f"{manifest['id']} declares a secret name tt won't use.",
            why=f"Each secret becomes a file in the plugin's secrets folder, so its name must be letters, "
            f"digits, `_`, `.` or `-`, and can't start with `.` or `-`. Not allowed: {', '.join(map(repr, bad))}.",
            next_step="Rename the secret in the plugin's manifest.json, then retry.",
            exit_code=ExitCode.CONFIG,
            reason="plugin.bad_secret_name",
            details={"plugin": manifest["id"], "names": bad},
        )


def plugin_slug(plugin_id: str) -> str:
    """A container-safe name for a plugin id (`com.example.chat` -> `com-example-chat`)."""
    return re.sub(r"[^a-z0-9-]+", "-", plugin_id.lower()).strip("-")[:48]


def cap_env(capability: str) -> str:
    return "TT_CAP_URL_" + capability.upper().replace("-", "_")


def secret_key(plugin_id: str, name: str) -> str:
    """Where `tt secrets` keeps a plugin's secret: the path TT Studio uses too."""
    return f"tt-studio/plugins/{plugin_id}/{name}"


class SecretSource(Protocol):
    def get(self, path: str) -> str | None: ...
    def exists(self, path: str) -> bool: ...


def check_requirements(manifest: dict, hardware: str | None) -> list[str]:
    """Refuse a plugin this box can't run, before anything is built. Returns warnings.

    `requires.hardware` lists the boards it runs on in tt's names (`p150x4`, `n300`, the
    names a catalog model's hardware uses); `hardware` is this box's, or None when tt
    can't tell (then it is a warning, not a refusal)."""
    boards = (manifest.get("requires") or {}).get("hardware") or []
    if not boards:
        return []
    if hardware is None:
        return [f"{manifest['id']} runs on {', '.join(boards)}, and tt can't tell which board this is."]
    if hardware not in boards:
        raise TTError(
            f"{manifest['id']} {manifest.get('version', '')} can't run on this box.".replace("  ", " "),
            why=f"It runs on {', '.join(boards)}; this box is {hardware}.",
            next_step="Run it on a box it supports.",
            exit_code=ExitCode.UNSUPPORTED,
            reason="plugin.incompatible",
            details={"plugin": manifest["id"], "requires": boards, "hardware": hardware},
        )
    return []


def runtime_root() -> Path:
    """A private folder for files a running plugin reads: the user's runtime directory
    (tmpfs, owner-only, gone at reboot) when there is one, else an owner-only folder in the
    temp dir. The temp dir is shared, so a folder someone else made first, or a link, is
    refused rather than used; the mode is set through the opened folder, not its path."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    root = Path(base) / "tt" if base and Path(base).is_dir() else Path(tempfile.gettempdir()) / f"tt-{os.getuid()}"
    root.mkdir(mode=stat.S_IRWXU, parents=True, exist_ok=True)
    try:
        fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    except OSError as err:
        raise _unsafe_root(root, "it is a link or not a folder") from err
    try:
        st = os.fstat(fd)
        if st.st_uid != os.getuid():
            raise _unsafe_root(root, f"it belongs to uid {st.st_uid}, not you")
        if stat.S_IMODE(st.st_mode) != stat.S_IRWXU:
            os.fchmod(fd, stat.S_IRWXU)  # owner only: plugin secrets are written here
    finally:
        os.close(fd)
    return root


def _unsafe_root(root: Path, why: str) -> TTError:
    return TTError(
        f"tt won't keep plugin files in {root}.",
        why=f"{why[0].upper()}{why[1:]}, so others could read or swap what tt writes there.",
        next_step=f"Remove {root}, or set XDG_RUNTIME_DIR to a private folder, then run it again.",
        exit_code=ExitCode.CONFIG,
        reason="plugin.unsafe_runtime_dir",
        details={"path": str(root)},
    )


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
    check_secret_names(manifest)
    version = plugin_sdk_version(folder)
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
        lan: bool = False,
        lan_port: int | None = None,
    ) -> None:
        self.folder = folder
        # --lan: also share the UI on the local network, to holders of a link made at each launch
        # (studio2 docs/plugin-ui-sharing.md). The SDK in the plugin serves it on LAN_CONTAINER_PORT.
        self.lan = lan
        self.lan_port = lan_port
        self.lan_token: str | None = None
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
        self.secret_names = [
            str(x["name"]) for x in manifest.get("secrets") or [] if isinstance(x, dict) and x.get("name")
        ]
        # Set by `use_secrets`: where the values come from (tt's store), or why it can't be read.
        self.secret_source: SecretSource | None = None
        self.secret_problem: str | None = None
        self.runtime_root: Callable[[], Path] = runtime_root

    def use_secrets(self, source: SecretSource | None, problem: str | None = None) -> None:
        self.secret_source, self.secret_problem = source, problem

    @property
    def secrets_dir(self) -> Path:
        return self.runtime_root() / "plugins" / plugin_slug(self.plugin_id) / "secrets"

    def secrets_row(self) -> str:
        """Which declared secrets tt's store has (names only, never values)."""
        if self.secret_source is None:
            return f"from tt secrets, not readable ({self.secret_problem or 'no store'}): " + ", ".join(
                self.secret_names
            )
        parts = []
        for name in self.secret_names:
            key = secret_key(self.plugin_id, name)
            try:
                have = self.secret_source.exists(key)
            except TTError:
                have = False
            parts.append(f"{name} (set)" if have else f"{name} (not set: tt secrets put {key})")
        return ", ".join(parts)

    def write_secrets(self) -> list[str]:
        """Write the declared secrets tt's store has into the plugin's private folder, the
        one mounted at /run/secrets, and drop any that are gone. Returns the missing names."""
        check_secret_names(self.manifest)  # read_plugin checked already; a name here is a path
        folder = self.secrets_dir
        folder.mkdir(mode=0o755, parents=True, exist_ok=True)
        folder.chmod(0o755)  # the plugin runs as its own user; the parent folders are 0700
        missing = []
        for name in self.secret_names:
            value = None
            if self.secret_source is not None:
                try:
                    value = self.secret_source.get(secret_key(self.plugin_id, name))
                except TTError:
                    value = None
            target = folder / name
            if value:
                tmp = folder / f".{name}.tmp"
                tmp.unlink(missing_ok=True)  # a read-only one left by a crash can't be opened for writing
                fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o444)
                # The umask applies to os.open's mode: with 0007 the file would be 0440, and the
                # plugin, which runs as its own user, couldn't read it.
                os.fchmod(fd, 0o444)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(value)
                os.replace(tmp, target)
            else:
                target.unlink(missing_ok=True)
                missing.append(name)
        return missing

    def remove_secrets(self) -> None:
        shutil.rmtree(self.secrets_dir.parent, ignore_errors=True)

    @classmethod
    def from_folder(cls, folder: str, *, image: str | None = None, caps: dict[str, str] | None = None,
                    host_network: bool = False, lan: bool = False, lan_port: int | None = None):
        path = Path(folder).expanduser().resolve()
        manifest = read_plugin(path)
        if lan:
            have = plugin_sdk_version(path)
            if have is None or have < MIN_SDK_LAN:
                raise TTError(
                    f"{manifest['id']} can't be shared on the local network yet.",
                    why=f"--lan needs plugin SDK {'.'.join(map(str, MIN_SDK_LAN))} or later; this plugin has "
                    f"{'.'.join(map(str, have)) if have else 'unknown'}.",
                    next_step="Update the plugin's SDK files (`tt_plugin.py sync`), then retry.",
                    exit_code=ExitCode.UNSUPPORTED,
                )
            if not manifest.get("ui"):
                raise TTError(f"{manifest['id']} has no web UI to share.", exit_code=ExitCode.USAGE)
        return cls(path, manifest, image=image, caps=caps, host_network=host_network, lan=lan, lan_port=lan_port)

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
        if self.secret_names:
            env["TT_SECRETS_FROM"] = "tt"
        for cap in self.CHAT_CAPABILITIES:
            env[cap_env(cap)] = inner_url
        for cap, url in sorted(self.caps.items()):
            env[cap_env(cap)] = url if self.host_network else container_base_url(url)
        # Always set, so a container started with --lan is recreated by a launch without it
        # (and the other way round): an empty value turns sharing off.
        if self.lan:
            import hashlib
            import secrets as _secrets

            if self.lan_token is None:  # one link per launch; the next launch's link replaces it
                self.lan_token = _secrets.token_urlsafe(32)
            env["TT_LAN_PORT"] = str(self.lan_port if self.host_network else LAN_CONTAINER_PORT)
            env["TT_LAN_TOKEN_SHA256"] = hashlib.sha256(self.lan_token.encode()).hexdigest()
        else:
            env["TT_LAN_PORT"] = ""
            env["TT_LAN_TOKEN_SHA256"] = ""
        return env

    def plan(self, model, options, *, executable, runner) -> Preparation:
        self._host_url = model.base_url
        if self.lan and self.lan_port is None:
            from ..container import port_is_free

            # Keep the port a running shared container already has, so a relaunch only changes the link.
            if executable:
                found = runner.capture([executable, "port", self.container, f"{LAN_CONTAINER_PORT}/tcp"], check=False)
                for line in (found.stdout or "").splitlines():
                    tail = line.rsplit(":", 1)[-1].strip()
                    if tail.isdigit():
                        self.lan_port = int(tail)
                        break
            if self.lan_port is None:
                self.lan_port = next((p for p in range(LAN_DEFAULT_PORT, LAN_DEFAULT_PORT + 50) if port_is_free(p)),
                                     LAN_DEFAULT_PORT)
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
        if self.secret_names:
            # Values are read only after this yes, including for a container that is already
            # running and would otherwise need no consent at all.
            names = ", ".join(self.secret_names)
            consent = (
                f"{consent}, and give it its secrets ({names}) from tt secrets"
                if consent
                else f"Give the running {self.container} its secrets ({names}) from tt secrets"
            )
        if url:
            rows["settings"] = f"{url}/_tt/configure"
        if self.host_network:
            rows["endpoint_in_container"] = f"{model.base_url} (host network)"
        if self.caps:
            rows["capabilities"] = ", ".join(f"{c}={u}" for c, u in sorted(self.caps.items()))
        if self.secret_names:
            rows["secrets"] = self.secrets_row()
        if self.lan:
            rows["shared_on_lan"] = (f"http://{lan_address()}:{self.lan_port} — anyone with the link uses it as you; "
                                     "the link is printed when it starts, and each launch makes a new one")
            consent = (consent or f"Run {self.container}") + (
                f", and share its UI on the local network on port {self.lan_port} (plain HTTP; anyone with "
                "the link uses it as you)")
        return Preparation(
            rows=rows,
            config=prep.config,
            steps=steps,
            consent=consent,
            url=f"{url}{self.ui_path}" if url else None,
            env=prep.env,
        )

    def apply(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        if self.secret_names:
            # Before any step, and on every launch: a running plugin reads the files on each
            # call, and a restarted one finds them again (the runtime dir is cleared at reboot).
            missing = self.write_secrets()
            if missing:
                env.output.warn(
                    "Not set in tt secrets: "
                    + ", ".join(f"{n} (tt secrets put {secret_key(self.plugin_id, n)})" for n in missing)
                )
        for step in prep.steps:
            if step[1:2] == ["build"]:
                # Studio builds plugins with Docker's classic builder; so does tt.
                env.runner.stream(step, tool=self.id, env={**os.environ, "DOCKER_BUILDKIT": "0"})
            else:
                env.runner.stream(step, tool=self.id)
        if prep.steps:
            # As ContainerLauncher.apply does: the planned state ("absent", "to be rebuilt") is history now.
            prep.rows["container"] = f"{self.container} (running)"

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
        if self.lan and self.lan_token:
            # Printed either way: this launch's link is the only one that works, and a slow
            # start shouldn't mean launching again (and turning it off) to get it.
            env.output.status(
                f"Shared on your local network{'' if ready else ' once it is up'}: "
                f"http://{lan_address()}:{self.lan_port}/_tt/lan/{self.lan_token}"
            )
            env.output.status(
                "Anyone with that link uses the app as you. Launching again makes a new link and turns the old "
                f"one off; `tt launch stop plugin:{self.plugin_id}` stops sharing. If a firewall blocks port "
                f"{self.lan_port} from the LAN, open it."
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

    def disconnect(self, env: LaunchEnv) -> None:
        super().disconnect(env)
        self.remove_secrets()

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
        if state != "absent" and isinstance(configured_for, dict):
            # A container from before --lan existed wasn't shared: the same as an empty value.
            configured_for.setdefault("TT_LAN_PORT", "")
            configured_for.setdefault("TT_LAN_TOKEN_SHA256", "")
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
            if self.lan:
                # The shared listener answers only the share link and the UI (the SDK's LanGate).
                network += ["-p", f"0.0.0.0:{self.lan_port}:{LAN_CONTAINER_PORT}"]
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
        if self.secret_names:
            argv += ["-v", f"{self.secrets_dir}:/run/secrets:ro"]
        for key, value in self.container_env(model, inner_url).items():
            argv += ["-e", f"{key}={value}"]
        argv.append(self.image)
        return argv
