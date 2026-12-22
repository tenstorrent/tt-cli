# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Golden-version manifest, backed by tt-sw-manifest's released golden.json.

tt-sw-manifest (github.com/tenstorrent/tt-sw-manifest) CI-validates a pinned
software stack per release. Its `golden.json` asset is a flat, distro-agnostic
component→version map — that is our source of truth for golden versions of the
installer-managed stack (smi, flash, kmd, sfpi, firmware, ...).

Nothing version-shaped is bundled: `supplement.toml` records *which release tag
we pin* (the `[golden]` table, with the asset's sha256) and `tt update` fetches
golden.json at that tag, verifies it, and caches it under TT_DATA_DIR keyed by
the tag. Every other command reads the cache and never touches the network.
Before the first successful `tt update`, golden versions are simply unknown
(empty golden_version), which only affects display — resolving installed tools
never needed them, and the registry refuses to *install* at an unknown pin.
A cache written for a different tag than the supplement records is ignored, so
upgrading tt invalidates stale pins by construction.

On the beta channel a newer set can replace the pinned one: an update check caches
tt-sw-manifest's latest golden.json next to the pinned copy, and the manifest prefers
it for as long as this tt can install it (`latest_usable`). TT_NO_UPDATE_CHECK=1
keeps tt on the pinned set.

`TT_GOLDEN_PATH` overrides the fetch/cache layer with a local golden.json
(tests, air-gapped installs); `TT_MANIFEST_PATH` overrides the supplement.
`supplement.toml` also adds the CLI-only tools golden.json doesn't cover
(tt-installer itself, tt-inference-server).

`ManifestSource` stays a protocol so a remote source can slot in later without
touching consumers.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Any, Protocol

import tomlkit

from ..config.paths import Paths
from ..errors import ExitCode, TTError

SUPPLEMENT_SCHEMA_VERSION = 1
GOLDEN_PATH_ENV = "TT_GOLDEN_PATH"

# Metadata for the tools that arrive via golden.json — the file carries only
# short-key→version, so our tool name, kind/health/sudo live here.
_TT_PYTHON_TOOL_INFO: dict[str, dict[str, Any]] = {
    "tt-smi": {"golden_key": "smi", "health": ["--version"], "needs_sudo": True},  # sudo for -r reset only
    "tt-flash": {"golden_key": "flash", "health": ["--version"]},
}

# The tools tt-installer itself puts into its managed venv (~/.tenstorrent-venv). On a
# box set up by the installer these exist before `tt update` has ever run, so the
# registry probes that venv as a last resort — for these names only.
INSTALLER_MANAGED_TOOLS = frozenset(_TT_PYTHON_TOOL_INFO)

# golden.json keys that are NOT displayed as part of the system stack:
# smi/flash are the tt-managed uv tools above, firmware is surfaced separately,
# installer is pinned in the supplement instead (deliberately allowed to be newer
# than the release's CI-validated one), test-sha is upstream CI metadata.
_GOLDEN_NON_SYSTEM_KEYS = {"smi", "flash", "firmware", "installer", "test-sha"}

# golden.json key → the install.sh option that pins that component. tt passes these
# when the set it installs is newer than the one its install.sh was cut with; they
# are the options tt-sw-manifest's CI installs a set with.
INSTALLER_VERSION_FLAGS = {
    "kmd": "--kmd-version",
    "firmware": "--fw-version",
    "hugepages": "--systools-version",
    "sfpi": "--sfpi-version",
    "smi": "--smi-version",
    "flash": "--flash-version",
}
_PLAIN_VERSION = re.compile(r"\d+(\.\d+)+")
_RELEASE_TAG_RE = re.compile(r"/releases/download/([^/]+)/")


@dataclass(frozen=True)
class ToolSpec:
    name: str
    kind: str  # "uv-tool" | "script" | "git-venv" | "docker"
    golden_version: str  # PyPI version, release tag, or git ref; "" = not yet known
    package: str | None = None  # uv-tool: PyPI package name
    url: str | None = None  # script: download URL
    url_template: str | None = None  # script: URL with a {version} slot for pinned-off fetches
    sha256: str | None = None  # script: expected digest (None = unpinned)
    repo: str | None = None  # git-venv clone URL; also a uv-tool git source (golden_version = ref)
    entry: str | None = None  # git-venv: entry script relative to repo root
    bin: str | None = None  # executable name (defaults to package/name)
    python: str | None = None  # interpreter constraint for isolated venvs
    # git-venv: PyPI requirements the entry script needs.
    # uv-tool: extra distributions installed into the tool's own venv (`--with`),
    # for a command that has to import the tool and something else from one interpreter.
    deps: tuple[str, ...] = ()
    health: tuple[str, ...] = ()  # argv suffix for a health check
    needs_sudo: bool = False
    lazy: bool = False  # Installed on first use by registry.ensure() instead of by `tt update`.
    # uv-tool: install this same tt into the tool's environment as a library. For
    # a tool that implements a tt command (tools/adapter.py) and prints with tt's
    # own output and error code, so that its lines look like tt's.
    host_library: bool = False

    @property
    def bin_name(self) -> str:
        return self.bin or self.package or self.name


@dataclass(frozen=True)
class Manifest:
    schema_version: int
    tools: dict[str, ToolSpec]
    system: dict[str, str] = field(default_factory=dict)  # golden.json system components
    firmware: str | None = None  # golden.json firmware pin
    origin: str = ""  # human-readable provenance for status/update output
    # The [golden] table from the supplement: the tt-sw-manifest release we pin.
    # golden_tag must match TTIS_GOLDEN_VERSIONS_TAG in the pinned install.sh —
    # `tt update` enforces that before running the golden installer.
    golden_tag: str | None = None
    golden_sha256: str | None = None
    golden_url_template: str | None = None  # a {tag} slot
    golden_latest_url: str | None = None  # the newest release's golden.json
    golden_data: dict[str, str] | None = None  # raw golden.json map (debugging/provenance)
    # The release the loaded map came from: golden_tag, or a newer one from the
    # latest-set cache. None for a TT_GOLDEN_PATH override or before the first fetch.
    golden_loaded_tag: str | None = None

    def spec(self, name: str) -> ToolSpec:
        try:
            return self.tools[name]
        except KeyError:
            raise TTError(
                f"Unknown tool {name!r}.",
                why="It is not listed in the golden-version manifest.",
                next_step="Run `tt self tools` to see managed tools.",
                exit_code=ExitCode.CONFIG,
            ) from None

    @property
    def golden_url(self) -> str | None:
        if self.golden_tag and self.golden_url_template:
            return self.golden_url_template.format(tag=self.golden_tag)
        return None


class ManifestSource(Protocol):
    def load(self) -> Manifest: ...


def _config_error(origin: str, problem: str, why: str | None = None) -> TTError:
    return TTError(
        f"{problem} ({origin}).",
        why=why,
        next_step="Run `tt update` to refresh goldens, or fix the override env var.",
        exit_code=ExitCode.CONFIG,
    )


def _as_golden_map(value: Any) -> dict[str, str] | None:
    if isinstance(value, dict) and all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        return value
    return None


def parse_golden(text: str, origin: str) -> dict[str, str]:
    """Parse a released golden.json: a flat JSON object of component→version."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _config_error(origin, "golden.json is not valid JSON", str(exc)) from exc
    golden = _as_golden_map(data)
    if golden is None:
        raise _config_error(
            origin, "golden.json is not a flat JSON object of component→version"
        )
    return golden


def _parse_supplement(text: str, origin: str) -> tuple[dict[str, ToolSpec], dict[str, Any]]:
    try:
        doc = tomlkit.parse(text).unwrap()
    except Exception as exc:
        raise _config_error(origin, "Tool supplement is not valid TOML", str(exc)) from exc
    if int(doc.get("schema_version", 0)) != SUPPLEMENT_SCHEMA_VERSION:
        raise _config_error(
            origin,
            f"Tool supplement has schema_version {doc.get('schema_version')!r}; "
            f"this CLI supports {SUPPLEMENT_SCHEMA_VERSION}",
        )
    tools: dict[str, ToolSpec] = {}
    for name, entry in doc.get("tools", {}).items():
        entry = dict(entry)
        entry["health"] = tuple(entry.get("health", ()))
        entry["deps"] = tuple(entry.get("deps", ()))
        try:
            tools[name] = ToolSpec(name=name, **entry)
        except TypeError as exc:
            raise _config_error(origin, f"Bad supplement entry for tool {name!r}", str(exc)) from exc
    return tools, dict(doc.get("golden", {}))


def build_manifest(
    golden: dict[str, str],
    supplement: dict[str, ToolSpec],
    origin: str,
    golden_meta: dict[str, Any] | None = None,
    loaded_tag: str | None = None,
) -> Manifest:
    tools: dict[str, ToolSpec] = {}
    for name, info in _TT_PYTHON_TOOL_INFO.items():
        tools[name] = ToolSpec(
            name=name,
            kind="uv-tool",
            golden_version=golden.get(info["golden_key"], ""),
            package=name,
            health=tuple(info.get("health", ())),
            needs_sudo=bool(info.get("needs_sudo", False)),
        )
    tools.update(supplement)  # supplement wins on collision (explicit beats derived)
    golden_meta = golden_meta or {}
    return Manifest(
        schema_version=SUPPLEMENT_SCHEMA_VERSION,
        tools=tools,
        system={k: v for k, v in golden.items() if k not in _GOLDEN_NON_SYSTEM_KEYS},
        firmware=golden.get("firmware") or None,
        origin=origin,
        golden_tag=golden_meta.get("tag") or None,
        golden_sha256=golden_meta.get("sha256") or None,
        golden_url_template=golden_meta.get("url_template") or None,
        golden_latest_url=golden_meta.get("latest_url") or None,
        golden_data=golden or None,
        golden_loaded_tag=loaded_tag,
    )


def golden_cache_read(paths: Paths, expected_tag: str | None) -> dict[str, str] | None:
    """The cached golden.json map, or None if absent, unreadable, or written for a
    different tag than the supplement pins (a stale cache from another tt version).
    Tolerant on purpose: a bad cache must degrade to 'unknown versions', never
    break unrelated commands — `tt update` rewrites it."""
    try:
        wrapper = json.loads(paths.golden_file.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(wrapper, dict) or wrapper.get("tag") != expected_tag:
        return None
    return _as_golden_map(wrapper.get("data"))


def golden_cache_write(
    paths: Paths, tag: str, golden: dict[str, str], *, file: Path | None = None
) -> None:
    file = file or paths.golden_file
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({"tag": tag, "data": golden}, indent=2) + "\n")
    os.replace(tmp, file)


# -- the newest released set (beta channel) -------------------------------------------
def latest_allowed() -> bool:
    """Whether tt may look for, and use, a golden set newer than the one it pins."""
    from ..features import enabled
    from ..selfupdate.check import DISABLE_ENV
    from ..telemetry.env import env_flag

    return enabled("update-nudge") and not env_flag(DISABLE_ENV)


def fetch_latest_golden(url: str, *, timeout: float = 10) -> tuple[str, dict[str, str]]:
    """The newest released golden.json and its tag, in one request. `url` is
    tt-sw-manifest's `releases/latest/download/golden.json`; GitHub redirects it to
    the release's own `releases/download/<tag>/golden.json`, which names the tag.
    Raises on any failure: the caller decides whether that is worth mentioning."""
    import httpx

    response = httpx.get(url, follow_redirects=True, timeout=timeout)
    response.raise_for_status()
    for hop in response.history:
        match = _RELEASE_TAG_RE.search(hop.headers.get("location", ""))
        if match:
            return match.group(1), parse_golden(response.text, url)
    raise ValueError(f"{url} did not redirect to a tagged release")


def golden_latest_read(paths: Paths) -> tuple[str, dict[str, str]] | None:
    """(tag, map) of the newest set a check has cached, or None. As tolerant as
    golden_cache_read: a bad file means "nothing newer is known"."""
    try:
        wrapper = json.loads(paths.golden_latest_file.read_text())
    except (OSError, ValueError):
        return None
    if not isinstance(wrapper, dict) or not isinstance(wrapper.get("tag"), str):
        return None
    golden = _as_golden_map(wrapper.get("data"))
    return (wrapper["tag"], golden) if golden else None


def latest_usable(
    tag: str, golden: dict[str, str], *, pinned_tag: str | None, installer_pin: str | None
) -> bool:
    """Whether this tt can install golden set `tag`: it is newer than the pinned set,
    it was validated with an installer no newer than the one tt runs, and every
    version tt hands on is plain dotted numbers, because they end up on the command
    line of a script that runs with sudo. Anything unreadable is a no: the pinned set
    is always there to fall back on."""
    from packaging.version import InvalidVersion, Version

    try:
        if pinned_tag and Version(tag) <= Version(pinned_tag):
            return False
        if Version(golden["installer"]) > Version(installer_pin or ""):
            return False
    except (InvalidVersion, KeyError):
        return False
    pins = [golden.get(key) for key in INSTALLER_VERSION_FLAGS]
    if not all(golden.get(key) for key in ("kmd", "firmware", "smi", "flash")):
        return False
    return all(_PLAIN_VERSION.fullmatch(value) for value in pins if value)


@dataclass(frozen=True)
class ImagePin:
    """A container image tt runs itself (the supplement's `[images.<name>]` tables)."""

    name: str
    repository: str
    tag: str
    digest: str | None = None  # the tag's multi-arch index digest ("sha256:...")

    @property
    def ref(self) -> str:
        """What `docker run` gets: tag for people, digest for immutability."""
        base = f"{self.repository}:{self.tag}"
        return f"{base}@{self.digest}" if self.digest else base


def parse_image_pin(text: str, origin: str, name: str) -> ImagePin:
    try:
        doc = tomlkit.parse(text).unwrap()
    except Exception as exc:
        raise _config_error(origin, "Tool supplement is not valid TOML", str(exc)) from exc
    entry = (doc.get("images") or {}).get(name)
    if not isinstance(entry, dict) or not entry.get("repository") or not entry.get("tag"):
        raise _config_error(origin, f"Tool supplement has no usable [images.{name}] pin")
    return ImagePin(
        name=name,
        repository=str(entry["repository"]),
        tag=str(entry["tag"]),
        digest=str(entry["digest"]) if entry.get("digest") else None,
    )


class LocalManifestSource:
    """Bundled supplement.toml (TT_MANIFEST_PATH overrides) + the golden.json
    layer: TT_GOLDEN_PATH override, else the tag-keyed cache written by
    `tt update`, else empty (golden versions unknown until the first update)."""

    def __init__(self, paths: Paths) -> None:
        self.paths = paths

    def _read_supplement(self) -> tuple[str, str]:
        override = os.environ.get("TT_MANIFEST_PATH")
        if override:
            path = Path(override)
            if not path.exists():
                raise TTError(
                    f"TT_MANIFEST_PATH points at {path}, which does not exist.",
                    next_step="Fix or unset TT_MANIFEST_PATH to use the bundled copy.",
                    exit_code=ExitCode.CONFIG,
                )
            return path.read_text(), str(path)
        return (
            (resources.files("tenstorrent.tools") / "supplement.toml").read_text(),
            "bundled supplement.toml",
        )

    def _load_golden(
        self, golden_meta: dict[str, Any], installer_pin: str | None
    ) -> tuple[dict[str, str], str, str | None]:
        """The golden map, where it came from, and its release tag if known."""
        override = os.environ.get(GOLDEN_PATH_ENV)
        if override:
            path = Path(override)
            if not path.exists():
                raise TTError(
                    f"{GOLDEN_PATH_ENV} points at {path}, which does not exist.",
                    next_step=f"Fix or unset {GOLDEN_PATH_ENV} to use the fetched cache.",
                    exit_code=ExitCode.CONFIG,
                )
            return parse_golden(path.read_text(), str(path)), str(path), None
        tag = golden_meta.get("tag")
        latest = golden_latest_read(self.paths) if latest_allowed() else None
        if latest and latest_usable(*latest, pinned_tag=tag, installer_pin=installer_pin):
            return latest[1], f"golden.json {latest[0]} (latest)", latest[0]
        cached = golden_cache_read(self.paths, tag)
        if cached is not None:
            return cached, f"golden.json {tag} (cached)", tag
        return {}, "golden versions not fetched yet (run `tt update`)", None

    def image_pin(self, name: str) -> ImagePin:
        """The pinned image `name` from the supplement (TT_MANIFEST_PATH honoured)."""
        text, origin = self._read_supplement()
        return parse_image_pin(text, origin, name)

    def load(self) -> Manifest:
        supp_text, supp_origin = self._read_supplement()
        supplement, golden_meta = _parse_supplement(supp_text, supp_origin)
        installer = supplement.get("tt-installer")
        golden, golden_origin, loaded_tag = self._load_golden(
            golden_meta, installer.golden_version if installer else None
        )
        return build_manifest(
            golden,
            supplement,
            origin=f"{supp_origin} + {golden_origin}",
            golden_meta=golden_meta,
            loaded_tag=loaded_tag,
        )
