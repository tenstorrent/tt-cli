# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Installers, one per ToolSpec kind.

uv-tool installs go into per-tool venvs under our data dir (UV_TOOL_DIR), which
sidesteps cross-tool pin conflicts, each from a uv cache of its own there
(UV_CACHE_DIR, Paths.tool_uv_cache) so that removing it frees its space; tools are
invoked by absolute path afterwards so the user's PATH is never touched. An install
over an installed version keeps that version until the new one is in (SetAside).
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol

from ..config.paths import Paths
from ..errors import ExitCode, TTError
from ..modelhub.hub import container_readable_umask
from ..ui.console import null_ui
from ..ui.parsers import GitCloneProgress, UvPipProgress
from ..ui.stream import run_streamed
from .manifest import ToolSpec
from .runner import Runner


@dataclass(frozen=True)
class InstallResult:
    name: str
    version: str
    path: Path


class Installer(Protocol):
    def install(self, spec: ToolSpec, *, offline: bool = False) -> InstallResult: ...


def find_uv_bin() -> str:
    """The uv binary: TT_UV_BIN (test seam) → the bundled uv wheel → PATH."""
    override = os.environ.get("TT_UV_BIN")
    if override:
        return override
    try:
        from uv import find_uv_bin as _find

        return _find()
    except (ImportError, FileNotFoundError):
        pass
    found = shutil.which("uv")
    if found:
        return found
    raise TTError(
        "The `uv` binary is missing.",
        why="It normally ships with the tenstorrent package itself.",
        next_step="Reinstall the CLI: pip install --force-reinstall tenstorrent",
        exit_code=ExitCode.TOOL_MISSING,
    )


def source_env_for(tool_name: str) -> str:
    return "TT_TOOL_SOURCE_" + tool_name.upper().replace("-", "_")


def host_requirement() -> str:
    """This tt, as something uv can install beside a tool that uses it as a
    library: the checkout it runs from when it was installed from one, else its
    released version. Either way the tool gets the code of the tt that starts it."""
    import json
    from importlib import metadata
    from urllib.parse import unquote, urlparse

    from .. import __version__

    try:
        direct = metadata.distribution("tenstorrent").read_text("direct_url.json")
        url = json.loads(direct)["url"] if direct else ""
    except (metadata.PackageNotFoundError, ValueError, KeyError):
        url = ""
    if url.startswith("file://"):
        return unquote(urlparse(url).path)
    return f"tenstorrent=={__version__}"


def _pinned(spec: ToolSpec) -> str:
    """What is being installed, for the progress row: the tool and its pin. A tool
    whose pin is another distribution's says so: `jupyterlab` is pinned as
    jupyter-core 5.9.1, the package its command comes from, and "jupyterlab 5.9.1"
    would name a JupyterLab release that does not exist."""
    package = (spec.package or spec.name).partition("[")[0]
    if package == spec.name:
        return f"{spec.name} {spec.golden_version}"
    return f"{spec.name} ({package} {spec.golden_version})"


# What uv says when --offline kept it from fetching what an install needs (uv 0.13): a
# git source, "Remote Git fetches are not allowed because network connectivity is
# disabled"; a registry package, "<name> was not found in the cache … the network was
# disabled"; a URL, "Network connectivity is disabled, but the requested data wasn't
# found in the cache". Anything else, a build that fails included, is not that.
_UV_NEEDED_NETWORK = re.compile(
    r"network connectivity is disabled|network was disabled|(?:not|n't) found in the cache",
    re.IGNORECASE,
)


def uv_needed_network(output: str) -> bool:
    """Whether uv's output says an --offline install failed for want of the network."""
    return bool(_UV_NEEDED_NETWORK.search(output))


def _uv_output(err: TTError) -> str:
    """All uv printed, from the run's log; its last lines (the error's why) without
    one. A long hint after uv's cause can push the cause out of those lines."""
    log = err.details.get("log_path")
    if log:
        try:
            return Path(log).read_text(errors="replace")
        except OSError:
            pass
    return err.why or ""


def uv_tool_dir_name(package: str) -> str:
    """The directory uv installs a tool's venv into under UV_TOOL_DIR: the package's
    normalized name (PEP 503) without extras, as `tt-robotics[robot]` → `tt-robotics`."""
    name = re.match(r"[A-Za-z0-9._-]+", package.strip())
    return re.sub(r"[-_.]+", "-", name.group(0) if name else package).lower()


@dataclass
class SetAside:
    """An installed uv tool, moved out of uv's way for the length of an install.

    `uv tool install --force` deletes a tool's venv before it builds the version it
    installs, so a build that failed (a pin without TT-Robotics' web/dist, a network
    that dropped) took the working version with it, and tt's record still named that
    version. The venv is renamed to a hidden sibling instead (same directory, so one
    rename and no copy), with the executables in the bin dir that link into it: uv then
    installs as onto a clean machine, and the install either drops what was set aside
    or puts it back."""

    venv: Path
    kept: Path
    links: dict[Path, str] = field(default_factory=dict)

    @staticmethod
    def kept_path(venv: Path) -> Path:
        return venv.with_name(f".{venv.name}.previous")

    @classmethod
    def take(cls, venv: Path, bin_dir: Path) -> SetAside | None:
        """Move the venv at `venv` aside; None when there is none (a first install) or
        it cannot be moved, which leaves uv to replace it as it always has."""
        cls.recover(venv)
        if not venv.is_dir() or venv.is_symlink():
            return None
        root = f"{os.path.realpath(venv)}{os.sep}"
        links: dict[Path, str] = {}
        try:
            entries = list(bin_dir.iterdir()) if bin_dir.is_dir() else []
        except OSError:
            entries = []
        for entry in entries:
            if entry.is_symlink() and os.path.realpath(entry).startswith(root):
                links[entry] = os.readlink(entry)
        kept = cls.kept_path(venv)
        try:
            os.rename(venv, kept)
        except OSError:
            return None
        return cls(venv, kept, links)

    @classmethod
    def recover(cls, venv: Path) -> None:
        """Settle what a tt killed mid-install left: the version set aside goes back
        unless uv finished the new one (it writes the receipt last), and is deleted if
        it did."""
        kept = cls.kept_path(venv)
        if not kept.is_dir():
            return
        if (venv / "uv-receipt.toml").is_file():
            shutil.rmtree(kept, ignore_errors=True)
            return
        if venv.is_dir() and not venv.is_symlink():
            shutil.rmtree(venv)
        os.rename(kept, venv)

    def put_back(self) -> None:
        """Restore the version set aside, over whatever uv left of the new one."""
        if self.venv.is_symlink() or self.venv.is_file():
            self.venv.unlink()
        elif self.venv.is_dir():
            shutil.rmtree(self.venv)
        os.rename(self.kept, self.venv)
        for link, target in self.links.items():
            if link.is_symlink() and os.readlink(link) == target:
                continue
            if os.path.lexists(link):
                link.unlink()
            os.symlink(target, link)

    def drop(self) -> None:
        """The new version is in: delete the one set aside."""
        shutil.rmtree(self.kept, ignore_errors=True)


class UvToolInstaller:
    def __init__(
        self,
        paths: Paths,
        runner: Runner,
        uv_bin: str | None = None,
        ui: Any | None = None,
    ) -> None:
        self.paths = paths
        self.runner = runner
        self._uv_bin = uv_bin
        # Defaults to a silent Ui so direct construction (tests, library use)
        # prints nothing and no call site has to branch on None.
        self._ui = ui if ui is not None else null_ui()

    def _requirement(self, spec: ToolSpec) -> str:
        """What uv installs: a pinned PyPI version, or a PEP 508 direct reference
        when the tool declares a `repo` (not on PyPI yet — golden_version is then
        the git ref). Publishing such a tool later is a supplement edit: drop
        `repo` and set golden_version to the released version.

        `TT_TOOL_SOURCE_<TOOL>` replaces it with anything uv can install (a
        checkout's path, another git URL), for working on a tool before a pin
        names it. What is recorded as installed is still the pin."""
        source = os.environ.get(source_env_for(spec.name))
        if source:
            return source
        if spec.repo:
            return f"{spec.package} @ git+{spec.repo}@{spec.golden_version}"
        return f"{spec.package}=={spec.golden_version}"

    def install(self, spec: ToolSpec, *, offline: bool = False) -> InstallResult:
        uv = self._uv_bin or find_uv_bin()
        argv = [
            uv,
            "tool",
            "install",
            self._requirement(spec),
            "--force",  # idempotent re-pinning
        ]
        # `deps` for a uv-tool are extra distributions that belong in the tool's own
        # venv but are not the tool itself — what `uv tool install --with` is for.
        # They land beside the tool rather than in a second environment, so a command
        # that needs both (a notebook importing the tool it ships next to) finds one
        # interpreter with everything on it.
        for dep in spec.deps:
            argv += ["--with", dep]
        if spec.host_library:
            argv += ["--with", host_requirement()]
        if spec.python:
            argv += ["--python", spec.python]
        if offline:
            argv += ["--offline"]
        env = dict(os.environ)
        env["UV_TOOL_DIR"] = str(self.paths.tools_dir)
        env["UV_TOOL_BIN_DIR"] = str(self.paths.tool_bin_dir)
        # The tool's own cache, not uv's shared one: the venv's files are hardlinks
        # into it, so only removing both gives the space back.
        env["UV_CACHE_DIR"] = str(self.paths.tool_uv_cache(spec.name))
        self.paths.tools_dir.mkdir(parents=True, exist_ok=True)
        self.paths.tool_bin_dir.mkdir(parents=True, exist_ok=True)
        # The version installed now stays until the new one is in: a failed or
        # interrupted install puts it back, venv and executables (SetAside).
        previous = SetAside.take(
            self.paths.tools_dir / uv_tool_dir_name(spec.package or spec.name),
            self.paths.tool_bin_dir,
        )
        try:
            bin_path = self._uv_install(spec, argv, env, offline=offline)
        except BaseException:
            if previous is not None:
                previous.put_back()
            raise
        if previous is not None:
            previous.drop()
        return InstallResult(spec.name, spec.golden_version, bin_path)

    def _uv_install(
        self, spec: ToolSpec, argv: list[str], env: dict[str, str], *, offline: bool
    ) -> Path:
        # Was a silent capture(): a cold install of a big tool spent minutes with
        # nothing on screen. uv's own "Resolved N packages" gives an exact
        # denominator, so the row can show a real bar.
        progress = UvPipProgress(f"Installing {_pinned(spec)}")
        try:
            run_streamed(
                self.runner,
                self._ui,
                argv,
                label=progress.label,
                parser=progress,
                env_extra={k: v for k, v in env.items() if k.startswith("UV_")},
                tool=f"uv (installing {spec.name})",
            )
        except TTError as err:
            # Only when uv says the network was what it lacked: a build that fails
            # offline (a pin without web/dist, fetched from a local mirror) is that
            # build's error, not a download --offline forbade.
            if not (offline and uv_needed_network(_uv_output(err))):
                raise
            # uv's own box ("Remote Git fetches are not allowed…") says what failed,
            # not what to do. The log keeps uv's words.
            raise TTError(
                f"{spec.name} is not installed here, and --offline forbids downloading it.",
                why="uv could not install it from its local cache.",
                next_step="Run the command once without --offline; it works offline after that.",
                exit_code=ExitCode.OFFLINE,
                reason="tool.offline_not_cached",
                details={"tool": spec.name, **{k: v for k, v in err.details.items() if k == "log_path"}},
            ) from err
        bin_path = self.paths.tool_bin_dir / spec.bin_name
        if not bin_path.exists():
            raise TTError(
                f"uv reported success but {bin_path} does not exist.",
                why="The package may not provide the expected entry point.",
                next_step="Re-run with --verbose and report this with `tt report issue`.",
                exit_code=ExitCode.TOOL_FAILED,
                details={"tool": spec.name},
            )
        return bin_path


def fetch_https(url: str) -> bytes:
    import httpx

    try:
        response = httpx.get(url, follow_redirects=True, timeout=60)
        response.raise_for_status()
    except httpx.HTTPError as exc:
        raise TTError(
            f"Failed to download {url}.",
            why=str(exc),
            next_step="Check connectivity, or use --offline with a pre-seeded cache.",
            exit_code=ExitCode.OFFLINE,
        ) from exc
    return response.content


class ScriptInstaller:
    """Downloads a release script (install.sh), verifies sha256 when pinned, and
    stores it executable under our data dir. `fetch_fn` is the network seam."""

    def __init__(
        self,
        paths: Paths,
        fetch_fn: Callable[[str], bytes] | None = None,
    ) -> None:
        self.paths = paths
        self._fetch = fetch_fn or self._fetch_https

    @staticmethod
    def _fetch_https(url: str) -> bytes:
        return fetch_https(url)

    def script_path(self, spec: ToolSpec) -> Path:
        return self.paths.data_dir / "installers" / f"{spec.name}-{spec.golden_version}.sh"

    def install(self, spec: ToolSpec, *, offline: bool = False) -> InstallResult:
        target = self.script_path(spec)
        if target.exists():  # already fetched at this exact version
            return InstallResult(spec.name, spec.golden_version, target)
        if offline:
            raise TTError(
                f"{spec.name} {spec.golden_version} is not in the local cache.",
                why="--offline forbids downloading it.",
                next_step=f"Pre-seed it: place the script at {target}",
                exit_code=ExitCode.OFFLINE,
            )
        if not spec.url:
            raise TTError(
                f"Tool {spec.name} has no download URL in the manifest.",
                exit_code=ExitCode.CONFIG,
            )
        blob = self._fetch(spec.url)
        if spec.sha256:
            digest = hashlib.sha256(blob).hexdigest()
            if digest != spec.sha256:
                raise TTError(
                    f"Checksum mismatch for {spec.name} downloaded from {spec.url}.",
                    why=f"expected sha256 {spec.sha256}, got {digest}",
                    next_step="Re-run `tt update`; if it persists, report it — do not run the script.",
                    exit_code=ExitCode.TOOL_FAILED,
                )
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(blob)
        target.chmod(target.stat().st_mode | stat.S_IXUSR)
        return InstallResult(spec.name, spec.golden_version, target)


class GitVenvInstaller:
    """Shallow-clones a repo at the golden ref and builds an isolated uv venv for
    it. Used for tools not yet on PyPI (tt-inference-server)."""

    def __init__(
        self,
        paths: Paths,
        runner: Runner,
        uv_bin: str | None = None,
        ui: Any | None = None,
    ) -> None:
        self.paths = paths
        self.runner = runner
        self._uv_bin = uv_bin
        self._ui = ui if ui is not None else null_ui()

    def _tool_dir(self, spec: ToolSpec) -> Path:
        return self.paths.tools_dir / f"{spec.name}-{spec.golden_version}"

    def install(self, spec: ToolSpec, *, offline: bool = False) -> InstallResult:
        tool_dir = self._tool_dir(spec)
        src_dir = tool_dir / "src"
        entry = src_dir / (spec.entry or "run.py")
        if entry.exists():  # already cloned at this exact ref
            return InstallResult(spec.name, spec.golden_version, entry)
        if offline:
            raise TTError(
                f"{spec.name} {spec.golden_version} is not in the local cache.",
                why="--offline forbids cloning it.",
                next_step=f"Pre-seed a checkout at {src_dir}",
                exit_code=ExitCode.OFFLINE,
            )
        if not spec.repo:
            raise TTError(
                f"Tool {spec.name} has no repo URL in the manifest.",
                exit_code=ExitCode.CONFIG,
            )
        # These four commands used to be silent captures, so a first `tt serve` on
        # a fresh box sat on a dead terminal for minutes. git and uv both report
        # exact counts, so each gets a live row with a real denominator.
        clone = GitCloneProgress(f"Cloning {spec.name} {spec.golden_version}")
        with container_readable_umask():
            tool_dir.mkdir(parents=True, exist_ok=True)
            run_streamed(
                self.runner,
                self._ui,
                [
                    "git",
                    "clone",
                    "--progress",  # git only reports progress when it isn't a tty
                    "--depth",
                    "1",
                    "--branch",
                    spec.golden_version,
                    spec.repo,
                    str(src_dir),
                ],
                label=clone.label,
                parser=clone,
                tool=f"git (cloning {spec.name})",
            )
        uv = self._uv_bin or find_uv_bin()
        venv_dir = tool_dir / "venv"
        argv = [uv, "venv", str(venv_dir)]
        if spec.python:
            argv += ["--python", spec.python]
        with self._ui.step(f"Creating a virtualenv for {spec.name}") as step:
            self.runner.capture(argv, tool=f"uv (venv for {spec.name})")
            if spec.python:
                step.detail(f"python {spec.python}")
        requirements = src_dir / "requirements.txt"
        if requirements.exists():
            deps = UvPipProgress(f"Installing {spec.name} dependencies")
            run_streamed(
                self.runner,
                self._ui,
                [uv, "pip", "install", "--python", str(venv_dir / "bin" / "python"),
                 "-r", str(requirements)],
                label=deps.label,
                parser=deps,
                tool=f"uv (deps for {spec.name})",
            )
        if spec.deps:
            # Bootstrap deps the entry script imports directly, declared in the
            # manifest — for repos with no root requirements.txt (tt-inference-server
            # manages its own heavy per-workflow venvs from inside run.py).
            extra = UvPipProgress(f"Installing {spec.name} bootstrap dependencies")
            run_streamed(
                self.runner,
                self._ui,
                [uv, "pip", "install", "--python", str(venv_dir / "bin" / "python"),
                 *spec.deps],
                label=extra.label,
                parser=extra,
                tool=f"uv (deps for {spec.name})",
            )
        if not entry.exists():
            raise TTError(
                f"Cloned {spec.name} but entry point {entry} does not exist.",
                exit_code=ExitCode.TOOL_FAILED,
            )
        return InstallResult(spec.name, spec.golden_version, entry)


class DockerInstaller:
    """Reserved slot: docker-delivered tools are out of prototype scope."""

    def __init__(self, *_args, **_kwargs) -> None:
        pass

    def install(self, spec: ToolSpec, *, offline: bool = False) -> InstallResult:
        raise TTError(
            f"Tool {spec.name} is docker-delivered, which this prototype does not manage yet.",
            next_step="Install/pull it manually; see the tool's own docs.",
            exit_code=ExitCode.UNSUPPORTED,
        )
