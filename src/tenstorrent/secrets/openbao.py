# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""OpenBao, run and unsealed by tt: the SecretsManager.

tt owns the whole lifecycle: it pulls the pinned image, writes OpenBao's config, runs
the container (restart unless-stopped, published on loopback only by default),
initialises it on first run with a single key share, keeps the unseal key and root
token in 0600 files under tt's data directory, unseals it, and mounts KV v2 at
`secret/`. Every step is idempotent, so `ensure_running()` is also the repair path.

Layout under `<data_dir>/secrets/openbao/` (0700):

    config/config.hcl      written by tt     -> /openbao/config (ro)
    file/                  OpenBao storage   -> /openbao/file
    tt/start.sh            written by tt     -> /openbao/tt (ro)
    tt/unseal.json  0600   the unseal key    -> /openbao/tt (ro)
    root.token      0600   the root token    (never mounted)

The container runs start.sh, which starts `bao server` under the image's own
dumb-init and, in the background, unseals the server with tt/unseal.json once it
answers. That is what brings OpenBao back unsealed after a reboot or a container
restart without anyone running tt. Keeping the key on the same disk is a deliberate
trade: physical access to the machine is out of scope (docs/secrets.md).

The container runs as the invoking user (podman: --userns=keep-id; rootless docker:
container root, which is that user), so every file stays owned by them and nothing
needs sudo to read, back up or delete.

No terminal output here: this is a library. Every failure is a TTError with a
`secrets.*` reason.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import ipaddress
import json
import os
import re
import shutil
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterator, Sequence
from urllib.parse import urlsplit

import httpx

from ..config.paths import Paths
from ..errors import ExitCode, TTError
from .client import MOUNT, SecretsClient, unreachable_error, http_error, validate_path

BACKEND = "openbao"
CONTAINER_PORT = 8200
DEFAULT_ALIAS = "openbao"
# Identity policies are named tt-identity-<name>, so tt only ever touches its own.
IDENTITY_POLICY_PREFIX = "tt-identity-"
# Token metadata key that ties a token to the identity it was issued for.
IDENTITY_META = "tt_identity"
DEFAULT_PERIOD = "768h"
# A label every container tt creates carries, and the one holding the run spec hash.
LABEL_COMPONENT = "org.tenstorrent.tt.component"
LABEL_SPEC = "org.tenstorrent.tt.secrets.spec"
# Bump when the run argv or the files tt writes change shape, so existing containers
# are re-created on the next init.
_SPEC_VERSION = "1"

_IDENTITY_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,62}$")
_PERIOD_RE = re.compile(r"^[1-9][0-9]{0,5}[smhd]$")
_NETWORK_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,127}$")

CONFIG_HCL = """\
# Written by tt (`tt secrets init`), which rewrites it on every init: edits are lost.
# /openbao/file is tt's data directory, owned by the user tt runs as.
storage "file" {
  path = "/openbao/file"
}
# Plain HTTP: the port is published on the address in tt's `secrets.address` (loopback
# by default) and on any Docker network tt was asked to join. See docs/secrets.md.
listener "tcp" {
  address     = "0.0.0.0:8200"
  tls_disable = true
}
api_addr = "http://127.0.0.1:8200"
ui = false
"""

START_SH = """\
#!/bin/sh
# Written by tt (`tt secrets init`), which rewrites it on every init: edits are lost.
# Starts OpenBao and, in the background, unseals it with the key tt stored at init,
# so the server comes back unsealed after every restart without anyone running tt.
ulimit -c 0
export BAO_ADDR=http://127.0.0.1:8200
(
  while :; do
    bao status >/dev/null 2>&1
    rc=$?
    # 0 = unsealed: done. 2 = sealed (or not initialised yet: tt will init it).
    [ "$rc" -eq 0 ] && exit 0
    if [ "$rc" -eq 2 ] && [ -s /openbao/tt/unseal.json ]; then
      wget -q -O /dev/null --post-file=/openbao/tt/unseal.json "$BAO_ADDR/v1/sys/unseal" || true
    fi
    sleep 2
  done
) &
exec bao server -config=/openbao/config
"""


# -- typed results ---------------------------------------------------------------------
@dataclass(frozen=True)
class SecretsSettings:
    backend: str
    address: str
    image: str
    container: str
    network: str

    @classmethod
    def from_config(cls, config: Any, image_pin: Callable[[], str]) -> "SecretsSettings":
        def get(key: str) -> str:
            value = config.get(f"secrets.{key}")
            return "" if value is None else str(value).strip()

        return cls(
            backend=get("backend") or BACKEND,
            address=get("address").rstrip("/") or "http://127.0.0.1:8200",
            image=get("image") or image_pin(),
            container=get("container") or "tt-openbao",
            network=get("network"),
        )


@dataclass(frozen=True)
class SecretsStatus:
    backend: str
    address: str
    image: str
    container: str
    data_dir: Path
    runtime: str | None  # "docker" / "podman", None when neither is installed
    installed: bool  # the container exists
    running: bool  # ... and is running
    reachable: bool  # something answered OpenBao's seal-status at `address`
    initialized: bool | None  # None when unreachable
    sealed: bool | None
    version: str | None  # what the server reports
    networks: tuple[str, ...] = ()
    has_keys: bool = False  # tt holds an unseal key and root token for it

    @property
    def ready(self) -> bool:
        return bool(self.reachable and self.initialized and self.sealed is False)


@dataclass(frozen=True)
class InitResult:
    status: SecretsStatus
    actions: tuple[str, ...]  # what this call changed, in order; empty = nothing to do


@dataclass(frozen=True)
class Identity:
    name: str
    policy: str
    prefixes: tuple[str, ...]
    period: str
    accessor: str = ""
    # Only set by create_identity, and only once: OpenBao never shows it again.
    token: str | None = field(default=None, repr=False)


@dataclass(frozen=True)
class _Bind:
    host: str
    port: int


# -- policy ------------------------------------------------------------------------------
def identity_policy_name(name: str) -> str:
    return IDENTITY_POLICY_PREFIX + validate_identity_name(name)


def validate_identity_name(name: str) -> str:
    if not isinstance(name, str) or not _IDENTITY_RE.match(name):
        raise TTError(
            "Identity name is not valid.",
            why="Use 1-63 lowercase letters, digits, '.', '_' or '-', starting with a "
            "letter or digit.",
            next_step="For example: `tt secrets identity create tt-studio-core --prefix tt-studio/plugins`.",
            exit_code=ExitCode.USAGE,
            reason="secrets.identity.invalid",
        )
    return name


def render_policy(name: str, prefixes: Sequence[str]) -> str:
    """The ACL policy for an identity: CRUD on its prefixes' data, read/list/delete on
    their metadata, nothing else (the token keeps OpenBao's `default` policy, which
    only covers the token itself). Prefixes are validated so they cannot carry a glob."""
    validate_identity_name(name)
    clean = _validate_prefixes(prefixes)
    lines = [
        f"# Managed by tt: identity {name!r}. `tt secrets identity revoke {name}` removes it.",
        f"# prefixes: {','.join(clean)}",
    ]
    for prefix in clean:
        lines.append(
            f'path "{MOUNT}/data/{prefix}/*" {{ capabilities = ["create", "read", "update", "delete"] }}'
        )
        lines.append(
            f'path "{MOUNT}/metadata/{prefix}/*" {{ capabilities = ["read", "delete", "list"] }}'
        )
    return "\n".join(lines) + "\n"


def _validate_prefixes(prefixes: Sequence[str]) -> tuple[str, ...]:
    if isinstance(prefixes, str):
        prefixes = [prefixes]
    clean = tuple(dict.fromkeys(validate_path(p, what="Prefix") for p in prefixes))
    if not clean:
        raise TTError(
            "An identity needs at least one prefix.",
            next_step="Pass --prefix, e.g. `--prefix tt-studio/plugins`.",
            exit_code=ExitCode.USAGE,
            reason="secrets.identity.no_prefix",
        )
    return clean


def _prefixes_from_policy(text: str) -> tuple[str, ...]:
    for line in text.splitlines():
        if line.startswith("# prefixes:"):
            return tuple(p for p in line.split(":", 1)[1].strip().split(",") if p)
    return ()


# -- file helpers ------------------------------------------------------------------------
def _write_private(path: Path, text: str, mode: int = 0o600) -> None:
    """Atomic write, created with `mode` from the start (never briefly world-readable)."""
    tmp = path.with_name(f".{path.name}.tmp")
    with contextlib.suppress(FileNotFoundError):
        tmp.unlink()
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, mode)
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise
    os.chmod(tmp, mode)
    os.replace(tmp, path)


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    os.chmod(path, 0o700)


# -- the manager -------------------------------------------------------------------------
class SecretsManager:
    """Owns tt's OpenBao: status, start/init/unseal, admin KV access and identities.

    Construct it from AppContext pieces (`SecretsManager.from_context(appctx)`) or, from
    an application with no AppContext, `SecretsManager.default()`. `transport` (an
    httpx transport) and `which` are test seams.
    """

    def __init__(
        self,
        paths: Paths,
        config: Any,
        runner: Any,
        *,
        offline: bool = False,
        transport: httpx.BaseTransport | None = None,
        which: Callable[[str], str | None] = shutil.which,
        sleep: Callable[[float], None] = time.sleep,
        port_in_use: Callable[[str, int], bool] | None = None,
        start_timeout: float = 60.0,
    ) -> None:
        self.paths = paths
        self.config = config
        self.runner = runner
        self.offline = offline
        self._transport = transport
        self._which = which
        self._sleep = sleep
        self._port_in_use = port_in_use or _port_in_use
        self.start_timeout = start_timeout

    @classmethod
    def from_context(cls, appctx: Any, **kwargs: Any) -> "SecretsManager":
        return cls(appctx.paths, appctx.config, appctx.runner, offline=appctx.offline, **kwargs)

    @classmethod
    def default(cls, **kwargs: Any) -> "SecretsManager":
        """tt's own paths and config (TT_CONFIG_DIR / TT_DATA_DIR honoured), no terminal."""
        from ..config.paths import get_paths
        from ..config.store import ConfigStore
        from ..tools.runner import Runner

        paths = get_paths()
        config = ConfigStore(paths)
        return cls(paths, config, Runner(sudo_command="", log_dir=paths.logs_dir), **kwargs)

    # -- settings and locations ------------------------------------------------------
    @property
    def settings(self) -> SecretsSettings:
        return SecretsSettings.from_config(self.config, self._pinned_image)

    def _pinned_image(self) -> str:
        from ..tools.manifest import LocalManifestSource

        return LocalManifestSource(self.paths).image_pin(BACKEND).ref

    @property
    def root(self) -> Path:
        return self.paths.data_dir / "secrets" / BACKEND

    @property
    def unseal_file(self) -> Path:
        return self.root / "tt" / "unseal.json"

    @property
    def root_token_file(self) -> Path:
        return self.root / "root.token"

    def _check_backend(self, settings: SecretsSettings) -> None:
        if settings.backend != BACKEND:
            raise TTError(
                f"Secrets backend {settings.backend!r} is not supported.",
                why="This version of tt only manages OpenBao.",
                next_step="tt config set secrets.backend openbao",
                exit_code=ExitCode.CONFIG,
                reason="secrets.backend.unsupported",
            )

    def _bind(self, settings: SecretsSettings) -> _Bind:
        parts = urlsplit(settings.address)
        problem = None
        host = parts.hostname or ""
        if parts.scheme != "http":
            problem = "it must start with http:// (tt's OpenBao serves plain HTTP on loopback)"
        elif not host:
            problem = "it has no host"
        elif parts.path not in ("", "/") or parts.query:
            problem = "it must be just scheme, host and port"
        try:
            port = parts.port or CONTAINER_PORT
        except ValueError:
            problem, port = "its port is not a number", 0
        if problem is None:
            if host == "localhost":
                host = "127.0.0.1"
            try:
                ipaddress.ip_address(host)
            except ValueError:
                problem = "the host must be an IP address or localhost, since tt publishes the port on it"
        if problem:
            raise TTError(
                f"secrets.address {settings.address!r} is not usable.",
                why=f"{problem[0].upper()}{problem[1:]}.",
                next_step="tt config set secrets.address http://127.0.0.1:8200",
                exit_code=ExitCode.CONFIG,
                reason="secrets.address.invalid",
            )
        return _Bind(host=host, port=port)

    # -- container runtime -------------------------------------------------------------
    def _runtime(self, *, required: bool) -> str | None:
        found = self._which("docker") or self._which("podman")
        if not found and required:
            raise TTError(
                "No container runtime found.",
                why="tt runs OpenBao in a container, so it needs docker or podman.",
                next_step="Install one — e.g. https://docs.docker.com/engine/install/",
                exit_code=ExitCode.TOOL_MISSING,
                reason="secrets.runtime.missing",
                details={"tool": "docker"},
            )
        return found

    def _cli(self, runtime: str, *args: str, check: bool = True, timeout: float | None = 120):
        name = os.path.basename(runtime)
        result = self.runner.capture([runtime, *args], check=False, timeout=timeout, tool=name)
        if check and result.returncode != 0:
            tail = "\n".join(result.stderr.strip().splitlines()[-4:])
            raise TTError(
                f"`{name} {args[0]}` failed while managing the OpenBao container.",
                why=tail or f"{name} exited with status {result.returncode}.",
                next_step=f"Check that {name} works for this user (`{name} ps`), then retry "
                "`tt secrets init`.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="secrets.runtime.failed",
                details={"tool": name, "returncode": result.returncode},
            )
        return result

    def _inspect(self, runtime: str, name: str) -> dict | None:
        result = self._cli(runtime, "inspect", "--type", "container", name, check=False)
        if result.returncode != 0:
            return None
        try:
            data = json.loads(result.stdout or "[]")
        except ValueError:
            return None
        return data[0] if isinstance(data, list) and data else None

    def _user_args(self, runtime: str) -> list[str]:
        """Run as the invoking user so tt's files stay theirs (see module docstring)."""
        uid, gid = os.getuid(), os.getgid()
        if os.path.basename(runtime) == "podman":
            return ["--user", f"{uid}:{gid}"] + (["--userns=keep-id"] if uid != 0 else [])
        info = self._cli(runtime, "info", "--format", "{{json .SecurityOptions}}", check=False)
        if "rootless" in (info.stdout or ""):
            return ["--user", "0:0"]  # container root is this user under rootless docker
        return ["--user", f"{uid}:{gid}"]

    def _run_argv(self, runtime: str, settings: SecretsSettings, bind: _Bind) -> list[str]:
        user = self._user_args(runtime)
        spec = hashlib.sha256(
            json.dumps(
                [_SPEC_VERSION, settings.image, bind.host, bind.port, user, str(self.root),
                 CONFIG_HCL, START_SH]
            ).encode()
        ).hexdigest()[:16]
        return [
            "run", "--detach",
            "--name", settings.container,
            "--restart", "unless-stopped",
            "--label", f"{LABEL_COMPONENT}=secrets",
            "--label", f"{LABEL_SPEC}={spec}",
            *user,
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--publish", f"{bind.host}:{bind.port}:{CONTAINER_PORT}",
            "--volume", f"{self.root / 'config'}:/openbao/config:ro",
            "--volume", f"{self.root / 'file'}:/openbao/file",
            "--volume", f"{self.root / 'tt'}:/openbao/tt:ro",
            "--entrypoint", "/usr/bin/dumb-init",
            settings.image,
            "/bin/sh", "/openbao/tt/start.sh",
        ]  # fmt: skip

    # -- HTTP ----------------------------------------------------------------------------
    def _http(self, settings: SecretsSettings, *, timeout: float = 5.0) -> httpx.Client:
        return httpx.Client(
            base_url=settings.address, timeout=timeout, transport=self._transport, trust_env=False
        )

    def _seal_status(self, settings: SecretsSettings, *, timeout: float = 2.0) -> dict | None:
        try:
            with self._http(settings, timeout=timeout) as http:
                response = http.get("/v1/sys/seal-status")
        except httpx.HTTPError:
            return None
        if response.status_code != 200:
            return None
        try:
            body = response.json()
        except ValueError:
            return None
        return body if isinstance(body, dict) and "sealed" in body else None

    def _admin_request(self, settings: SecretsSettings, method: str, url: str, *,
                       token: str | None = None, json_body: Any = None, op: str = "configure",
                       missing_ok: bool = False) -> dict | None:
        headers = {"X-Vault-Token": token} if token else {}
        try:
            with self._http(settings, timeout=15.0) as http:
                response = http.request(method, url, json=json_body, headers=headers)
        except httpx.HTTPError as exc:
            raise unreachable_error(settings.address, exc) from None
        if response.status_code == 404 and missing_ok:
            return None
        if response.status_code >= 400:
            raise http_error(response, op=op, path=url.removeprefix("/v1/"),
                             address=settings.address)
        if not response.content:
            return {}
        try:
            return response.json()
        except ValueError:
            return {}

    # -- keys ------------------------------------------------------------------------------
    def _read_unseal_key(self) -> str | None:
        try:
            return str(json.loads(self.unseal_file.read_text())["key"]) or None
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _read_root_token(self) -> str | None:
        try:
            return self.root_token_file.read_text().strip() or None
        except OSError:
            return None

    def _has_keys(self) -> bool:
        return self._read_unseal_key() is not None and self._read_root_token() is not None

    def has_keys(self) -> bool:
        """Whether tt holds this store's unseal key and root token. Reads two files and
        nothing else, so callers can check cheaply before reaching the server."""
        return self._has_keys()

    def _keys_missing_error(self, settings: SecretsSettings) -> TTError:
        return TTError(
            f"OpenBao at {settings.address} is initialised, but tt has no key for it.",
            why=f"tt keeps the unseal key and root token under {self.root}; they are "
            "missing, or this address belongs to an OpenBao tt did not set up.",
            next_step="Point secrets.address/secrets.container at tt's own instance, or "
            "restore the key files from a backup.",
            exit_code=ExitCode.CONFIG,
            reason="secrets.keys.missing",
        )

    # -- public: status ------------------------------------------------------------------
    def status(self) -> SecretsStatus:
        """Where things stand. Read-only, and never raises for a stopped or absent
        server: that is what it reports."""
        settings = self.settings
        runtime = self._runtime(required=False)
        info = self._inspect(runtime, settings.container) if runtime else None
        state = (info or {}).get("State") or {}
        networks = tuple(
            sorted(((info or {}).get("NetworkSettings") or {}).get("Networks") or {})
        )
        seal = self._seal_status(settings)
        return SecretsStatus(
            backend=settings.backend,
            address=settings.address,
            image=str(((info or {}).get("Config") or {}).get("Image") or settings.image),
            container=settings.container,
            data_dir=self.root,
            runtime=os.path.basename(runtime) if runtime else None,
            installed=info is not None,
            running=bool(state.get("Running")),
            reachable=seal is not None,
            initialized=None if seal is None else bool(seal.get("initialized")),
            sealed=None if seal is None else bool(seal.get("sealed")),
            version=(seal or {}).get("version") or None,
            networks=networks,
            has_keys=self._has_keys(),
        )

    # -- public: lifecycle -----------------------------------------------------------------
    def ensure_running(self, *, network: str | None = None, alias: str = DEFAULT_ALIAS) -> InitResult:
        """Pull, start, initialise, unseal and configure OpenBao. Idempotent.

        `network` (default: the `secrets.network` setting) also attaches the container to
        that Docker network, created if missing, reachable there as `alias`.
        """
        settings = self.settings
        self._check_backend(settings)
        bind = self._bind(settings)
        network = (settings.network if network is None else network).strip()
        if network and not _NETWORK_RE.match(network):
            raise TTError(
                f"Docker network name {network!r} is not valid.",
                exit_code=ExitCode.USAGE,
                reason="secrets.network.invalid",
            )
        if network and not _NETWORK_RE.match(alias or ""):
            raise TTError(
                f"Network alias {alias!r} is not valid.",
                exit_code=ExitCode.USAGE,
                reason="secrets.network.invalid",
            )
        runtime = self._runtime(required=True)
        actions: list[str] = []
        _private_dir(self.root.parent)
        _private_dir(self.root)
        with self._lock():
            self._write_files()
            self._ensure_container(runtime, settings, bind, actions)
            seal = self._wait_until_answering(settings)
            if not seal.get("initialized"):
                self._initialize(settings, actions)
                seal = self._seal_status(settings) or {"sealed": True}
            if seal.get("sealed"):
                self._unseal(settings)
                actions.append("unsealed")
            self._ensure_kv(settings, actions)
            if network:
                self._ensure_network(runtime, settings.container, network, alias, actions)
        return InitResult(status=self.status(), actions=tuple(actions))

    @contextlib.contextmanager
    def _lock(self) -> Iterator[None]:
        """Two concurrent inits must not both initialise the server."""
        fd = os.open(self.root / ".lock", os.O_WRONLY | os.O_CREAT, 0o600)
        with os.fdopen(fd, "w") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle, fcntl.LOCK_UN)

    def _write_files(self) -> None:
        for sub in ("config", "file", "tt"):
            _private_dir(self.root / sub)
        _write_private(self.root / "config" / "config.hcl", CONFIG_HCL)
        _write_private(self.root / "tt" / "start.sh", START_SH, mode=0o700)

    def _ensure_container(self, runtime: str, settings: SecretsSettings, bind: _Bind,
                          actions: list[str]) -> None:
        argv = self._run_argv(runtime, settings, bind)
        wanted_spec = next(a.split("=", 1)[1] for a in argv if a.startswith(f"{LABEL_SPEC}="))
        info = self._inspect(runtime, settings.container)
        if info is not None:
            labels = ((info.get("Config") or {}).get("Labels")) or {}
            if labels.get(LABEL_COMPONENT) != "secrets":
                raise TTError(
                    f"A container named {settings.container!r} exists, but tt did not create it.",
                    why="tt only manages containers it labelled itself.",
                    next_step="Pick another name: tt config set secrets.container tt-openbao-2",
                    exit_code=ExitCode.CONFIG,
                    reason="secrets.container.foreign",
                )
            if labels.get(LABEL_SPEC) != wanted_spec:
                self._cli(runtime, "rm", "--force", settings.container)
                actions.append("removed the container to apply new settings (data kept)")
                info = None
            elif not ((info.get("State") or {}).get("Running")):
                self._cli(runtime, "start", settings.container)
                actions.append("started the container")
                return
            else:
                return
        if self._port_in_use(bind.host, bind.port):
            raise TTError(
                f"Port {bind.port} on {bind.host} is already in use.",
                why="Something other than tt's OpenBao container is listening there.",
                next_step=f"Pick a free port: tt config set secrets.address http://{bind.host}:"
                f"{bind.port + 10}",
                exit_code=ExitCode.CONFIG,
                reason="secrets.port_in_use",
            )
        self._ensure_image(runtime, settings.image, actions)
        self._cli(runtime, *argv)
        actions.append(f"created container {settings.container}")

    def _ensure_image(self, runtime: str, image: str, actions: list[str]) -> None:
        if self._cli(runtime, "image", "inspect", image, check=False).returncode == 0:
            return
        if self.offline:
            raise TTError(
                f"The OpenBao image {image} is not present, and --offline forbids pulling it.",
                next_step="Run `tt secrets init` online once, or `docker load` the image.",
                exit_code=ExitCode.OFFLINE,
                reason="secrets.image.offline",
            )
        self._cli(runtime, "pull", image, timeout=900)
        actions.append(f"pulled {image}")

    def _wait_until_answering(self, settings: SecretsSettings) -> dict:
        deadline = time.monotonic() + self.start_timeout
        while True:
            seal = self._seal_status(settings)
            if seal is not None:
                return seal
            if time.monotonic() >= deadline:
                raise TTError(
                    f"OpenBao did not answer at {settings.address} within "
                    f"{int(self.start_timeout)}s.",
                    why="The container started but the server never came up.",
                    next_step=f"Look at `docker logs {settings.container}`.",
                    exit_code=ExitCode.TOOL_FAILED,
                    reason="secrets.start.timeout",
                )
            self._sleep(0.5)

    def _initialize(self, settings: SecretsSettings, actions: list[str]) -> None:
        if self.unseal_file.exists() or self.root_token_file.exists():
            # Keys for a storage that no longer exists unseal nothing; keep them aside
            # rather than delete anything.
            stamp = time.strftime("%Y%m%d-%H%M%S")
            for path in (self.unseal_file, self.root_token_file):
                if path.exists():
                    path.rename(path.with_name(f"{path.name}.stale-{stamp}"))
            actions.append("set aside key files from an earlier, uninitialised store")
        body = self._admin_request(
            settings, "PUT", "/v1/sys/init",
            json_body={"secret_shares": 1, "secret_threshold": 1}, op="initialise",
        ) or {}
        keys = body.get("keys_base64") or body.get("keys") or []
        token = body.get("root_token")
        if not keys or not token:
            raise TTError(
                "OpenBao's init response carried no key.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="secrets.init.failed",
            )
        # Written before anything else can fail: losing these would lose the store.
        _write_private(self.unseal_file, json.dumps({"key": keys[0]}) + "\n")
        _write_private(self.root_token_file, token + "\n")
        actions.append("initialised (1 key share)")

    def _unseal(self, settings: SecretsSettings) -> None:
        key = self._read_unseal_key()
        if key is None:
            raise self._keys_missing_error(settings)
        body = self._admin_request(settings, "PUT", "/v1/sys/unseal", json_body={"key": key},
                                   op="unseal") or {}
        if body.get("sealed"):
            raise TTError(
                "OpenBao is still sealed after unsealing with tt's key.",
                why="The key does not belong to this store.",
                next_step=f"Check that {self.unseal_file} matches this OpenBao.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="secrets.unseal.failed",
            )

    def _root(self, settings: SecretsSettings) -> str:
        token = self._read_root_token()
        if token is None:
            raise self._keys_missing_error(settings)
        return token

    def _ensure_kv(self, settings: SecretsSettings, actions: list[str]) -> None:
        token = self._root(settings)
        mounts = self._admin_request(settings, "GET", "/v1/sys/mounts", token=token) or {}
        mounts = mounts.get("data") or mounts
        mount = mounts.get(f"{MOUNT}/")
        if mount is None:
            self._admin_request(
                settings, "POST", f"/v1/sys/mounts/{MOUNT}", token=token,
                json_body={"type": "kv", "options": {"version": "2"},
                           "description": "tt secrets (KV v2)"},
            )
            actions.append(f"enabled kv-v2 at {MOUNT}/")
            return
        if mount.get("type") != "kv" or str((mount.get("options") or {}).get("version")) != "2":
            raise TTError(
                f"{MOUNT}/ is mounted, but not as KV version 2.",
                next_step="Move that mount; tt keeps its secrets in a KV v2 engine at secret/.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="secrets.mount.conflict",
            )

    def _ensure_network(self, runtime: str, container: str, network: str, alias: str,
                        actions: list[str]) -> None:
        if self._cli(runtime, "network", "inspect", network, check=False).returncode != 0:
            # Internal: OpenBao needs no way out, and a network with a gateway can become
            # the default route of the services that join it, so their traffic to host
            # ports would leave from an address the host firewall doesn't expect. A
            # network that already exists is used as it is.
            self._cli(runtime, "network", "create", "--internal", network)
            actions.append(f"created internal network {network}")
        info = self._inspect(runtime, container) or {}
        attached = ((info.get("NetworkSettings") or {}).get("Networks")) or {}
        if network in attached:
            return
        self._cli(runtime, "network", "connect", "--alias", alias, network, container)
        actions.append(f"attached to network {network} as {alias}")

    # -- public: KV access -----------------------------------------------------------------
    def client(self, namespace: str = "") -> SecretsClient:
        """An admin (root-token) client. Unseals the server first if it is sealed; fails
        with `secrets.not_initialized` / `secrets.unreachable` otherwise."""
        settings = self.settings
        self._check_backend(settings)
        seal = self._seal_status(settings)
        if seal is None:
            raise TTError(
                f"OpenBao is not answering at {settings.address}.",
                why="tt's secrets store is not running.",
                next_step="Run `tt secrets init` to start it.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="secrets.unreachable",
            )
        if not seal.get("initialized"):
            raise TTError(
                "OpenBao has not been initialised yet.",
                next_step="Run `tt secrets init`.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="secrets.not_initialized",
            )
        if seal.get("sealed"):
            self._unseal(settings)
        return SecretsClient(settings.address, self._root(settings), namespace=namespace,
                             transport=self._transport, auto_renew=False)

    def put(self, path: str, value: str) -> None:
        with self.client() as c:
            c.put(path, value)

    def get(self, path: str) -> str | None:
        with self.client() as c:
            return c.get(path)

    def exists(self, path: str) -> bool:
        with self.client() as c:
            return c.exists(path)

    def delete(self, path: str) -> None:
        with self.client() as c:
            c.delete(path)

    def list(self, prefix: str = "") -> list[str]:
        with self.client() as c:
            return c.list(prefix)

    # -- public: identities ----------------------------------------------------------------
    def create_identity(self, name: str, prefixes: Sequence[str], *, period: str = DEFAULT_PERIOD,
                        replace: bool = False) -> Identity:
        """Write the identity's policy and issue a periodic, orphan token for it.

        The token is in the result and nowhere else: OpenBao does not show it again.
        An existing identity is refused unless `replace`, which rewrites the policy,
        issues a new token and revokes the old ones.
        """
        policy_name = identity_policy_name(name)
        policy = render_policy(name, prefixes)
        if not _PERIOD_RE.match(period):
            raise TTError(
                f"Token period {period!r} is not valid.",
                next_step="Use a number and a unit, e.g. 768h or 30d.",
                exit_code=ExitCode.USAGE,
                reason="secrets.identity.period_invalid",
            )
        settings = self.settings
        self.client().close()  # reachability, initialisation and unseal, with good errors
        token = self._root(settings)
        existing = self._admin_request(settings, "GET", f"/v1/sys/policies/acl/{policy_name}",
                                       token=token, missing_ok=True)
        if existing is not None and not replace:
            raise TTError(
                f"Identity {name!r} already exists.",
                why="Creating it again would issue a second token for the same identity.",
                next_step=f"Pass --replace to issue a new token (the old one is revoked), or "
                f"`tt secrets identity revoke {name}` first.",
                exit_code=ExitCode.USAGE,
                reason="secrets.identity.exists",
            )
        old = self._identity_accessors(settings, token, name) if existing is not None else []
        self._admin_request(settings, "PUT", f"/v1/sys/policies/acl/{policy_name}", token=token,
                            json_body={"policy": policy})
        created = self._admin_request(
            settings, "POST", "/v1/auth/token/create-orphan", token=token,
            json_body={
                "policies": [policy_name],
                "period": period,
                "renewable": True,
                "display_name": name,
                "meta": {IDENTITY_META: name},
            },
            op="create a token for",
        ) or {}
        auth = created.get("auth") or {}
        if not auth.get("client_token"):
            raise TTError("OpenBao returned no token.", exit_code=ExitCode.TOOL_FAILED,
                          reason="secrets.identity.create_failed")
        for accessor in old:
            self._admin_request(settings, "POST", "/v1/auth/token/revoke-accessor", token=token,
                                json_body={"accessor": accessor}, op="revoke")
        return Identity(
            name=name,
            policy=policy_name,
            prefixes=_validate_prefixes(prefixes),
            period=period,
            accessor=str(auth.get("accessor") or ""),
            token=str(auth["client_token"]),
        )

    def revoke_identity(self, name: str) -> int:
        """Revoke every token issued for `name` and delete its policy. Returns how many
        tokens were revoked; an unknown name is not an error (it returns 0)."""
        policy_name = identity_policy_name(name)
        settings = self.settings
        self.client().close()
        token = self._root(settings)
        accessors = self._identity_accessors(settings, token, name)
        for accessor in accessors:
            self._admin_request(settings, "POST", "/v1/auth/token/revoke-accessor", token=token,
                                json_body={"accessor": accessor}, op="revoke")
        self._admin_request(settings, "DELETE", f"/v1/sys/policies/acl/{policy_name}",
                            token=token, missing_ok=True, op="delete policy")
        return len(accessors)

    def list_identities(self) -> list[Identity]:
        settings = self.settings
        self.client().close()
        token = self._root(settings)
        body = self._admin_request(settings, "LIST", "/v1/sys/policies/acl", token=token,
                                   missing_ok=True) or {}
        names = [k for k in (body.get("data") or {}).get("keys") or []
                 if str(k).startswith(IDENTITY_POLICY_PREFIX)]
        identities = []
        for policy_name in sorted(names):
            got = self._admin_request(settings, "GET", f"/v1/sys/policies/acl/{policy_name}",
                                      token=token, missing_ok=True) or {}
            text = str((got.get("data") or {}).get("policy") or "")
            identities.append(Identity(
                name=policy_name[len(IDENTITY_POLICY_PREFIX):],
                policy=policy_name,
                prefixes=_prefixes_from_policy(text),
                period="",
            ))
        return identities

    def _identity_accessors(self, settings: SecretsSettings, token: str, name: str) -> list[str]:
        body = self._admin_request(settings, "LIST", "/v1/auth/token/accessors", token=token,
                                   missing_ok=True) or {}
        found = []
        for accessor in (body.get("data") or {}).get("keys") or []:
            try:
                info = self._admin_request(settings, "POST", "/v1/auth/token/lookup-accessor",
                                           token=token, json_body={"accessor": accessor},
                                           missing_ok=True, op="look up") or {}
            except TTError as err:
                if err.reason == "secrets.unreachable":
                    raise
                continue  # a token that expired between the list and the lookup
            meta = ((info.get("data") or {}).get("meta")) or {}
            if meta.get(IDENTITY_META) == name:
                found.append(str(accessor))
        return found


def _port_in_use(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0
