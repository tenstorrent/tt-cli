# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""ToolRegistry: where is tool X, and how do I get it at the golden version?

resolve() order (first hit wins):
  1. env TT_TOOL_BIN_<NAME>       (primary test seam, also power users)
  2. config [tools.override]      (persistent per-tool binary override)
  3. installed state              (what we installed via `tt update`)
  4. ~/.tenstorrent-venv/bin/<tool>  (tt-installer's managed venv; smi/flash only)
Missing everywhere → TTError(TOOL_MISSING) pointing at `tt update`.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
from collections.abc import Iterable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from pathlib import Path

from ..config.store import ConfigStore
from ..config.paths import Paths
from ..errors import ExitCode, TTError
from ..ui.console import null_ui
from .installers import (
    DockerInstaller,
    GitVenvInstaller,
    InstallResult,
    Installer,
    ScriptInstaller,
    SetAside,
    UvToolInstaller,
    find_uv_bin,
    uv_tool_dir_name,
)
from .manifest import (
    INSTALLER_MANAGED_TOOLS,
    LocalManifestSource,
    Manifest,
    ManifestSource,
    ToolSpec,
)
from .runner import Runner
from .state import ToolState, exclusive_lock


def env_var_for(tool_name: str) -> str:
    return "TT_TOOL_BIN_" + tool_name.upper().replace("-", "_")


def short_version(version: str) -> str:
    """A git pin as its 7-character commit, anything else as it is."""
    return version[:7] if re.fullmatch(r"[0-9a-f]{40}", version) else version


def installer_venv_bin(bin_name: str) -> Path:
    """Where tt-installer's managed venv puts a tool's entry point. Computed per call so
    a redirected HOME (tests, containers) is honoured."""
    return Path.home() / ".tenstorrent-venv" / "bin" / bin_name


@dataclass(frozen=True)
class ToolProcess:
    """A running process of a managed tool: its pid and a short form of its command."""

    pid: int
    command: str


def processes_under(root: Path, *, proc: Path = Path("/proc")) -> list[ToolProcess]:
    """The processes that run code from under `root`, this one aside.

    A uv tool's entry point runs on its venv's interpreter (the shebang names it, so
    the kernel makes that path argv[0]), and so does every Python child it starts
    with sys.executable: a web server, a training worker. A child on another
    interpreter can still run a script from the venv (TT-Robotics' simulator player
    runs on tt_rsl_rl's Python), so a Python whose arguments name a path under it
    counts too; a file merely open in an editor does not. Reads /proc, so it finds
    nothing where there is none (tt runs on Linux) and skips what it cannot read."""
    prefixes = tuple({f"{root}{os.sep}", f"{os.path.realpath(root)}{os.sep}"})
    found: list[ToolProcess] = []
    try:
        entries = os.listdir(proc)
    except OSError:
        return found
    for entry in entries:
        if not entry.isdigit() or int(entry) == os.getpid():
            continue
        try:
            raw = (proc / entry / "cmdline").read_bytes()
        except OSError:
            continue
        argv = [part.decode(errors="replace") for part in raw.split(b"\0") if part]
        if not argv:
            continue
        python = Path(argv[0]).name.startswith("python")
        if argv[0].startswith(prefixes) or (
            python and any(arg.startswith(prefixes) for arg in argv[1:])
        ):
            found.append(ToolProcess(int(entry), _short_command(argv)))
    return sorted(found, key=lambda p: p.pid)


def _short_command(argv: list[str]) -> str:
    """`tt-robotics ui` for `/…/bin/python /…/bin/tt-robotics ui`: the script's name
    rather than the interpreter's (after `-I` and the like), and no leading path."""
    script = next((i for i, arg in enumerate(argv[1:3], 1) if os.sep in arg), None)
    words = argv[script:] if script is not None else argv
    text = " ".join([Path(words[0]).name, *words[1:]])
    return text if len(text) <= 60 else text[:59] + "…"


def describe_processes(processes: list[ToolProcess]) -> str:
    """`pid 4242: tt-robotics ui`, and how many more there are."""
    first = processes[0]
    more = f", and {len(processes) - 1} more" if len(processes) > 1 else ""
    return f"pid {first.pid}: {first.command}{more}"


def disk_footprint(roots: Iterable[Path]) -> tuple[int, int]:
    """(freed, kept) for deleting every tree in `roots`: the bytes that gives back,
    and the bytes of their files that stay on disk because a hard link outside the
    trees still holds them. uv hardlinks a venv's files from its cache, so a venv
    whose cache is not deleted with it frees almost nothing; summing file sizes
    claimed the lot. Allocated blocks, as du and df count them, each file once."""
    seen: dict[tuple[int, int], list] = {}  # (dev, ino) -> [links found here, stat]

    def visit(path: str) -> None:
        try:
            st = os.lstat(path)
        except OSError:
            return
        entry = seen.setdefault((st.st_dev, st.st_ino), [0, st])
        entry[0] += 1

    for root in roots:
        visit(str(root))
        for parent, dirs, files in os.walk(root):
            for name in (*dirs, *files):
                visit(os.path.join(parent, name))
    freed = kept = 0
    for links, st in seen.values():
        size = st.st_blocks * 512
        if stat.S_ISDIR(st.st_mode) or links >= st.st_nlink:
            freed += size
        else:
            kept += size
    return freed, kept


@dataclass(frozen=True)
class ToolStatus:
    name: str
    kind: str
    golden_version: str
    installed_version: str | None
    path: str | None
    source: str  # "env" | "override" | "installed" | "installer" | "missing"


class ToolRegistry:
    def __init__(
        self,
        paths: Paths,
        config: ConfigStore,
        *,
        manifest_source: ManifestSource | None = None,
        runner: Runner | None = None,
        installers: dict[str, Installer] | None = None,
        ui: Any | None = None,
    ) -> None:
        self.paths = paths
        self.config = config
        self.state = ToolState(paths)
        self._ui = ui if ui is not None else null_ui()
        self._manifest_source = manifest_source or LocalManifestSource(paths)
        self._manifest: Manifest | None = None
        self._runner = runner or Runner(sudo_command=str(config.get("tools.sudo_command")))
        # Installing a tool is minutes of work, so the installers render progress;
        # without a ui they fall back to a silent one and print nothing.
        self._installers = installers or {
            "uv-tool": UvToolInstaller(paths, self._runner, ui=ui),
            "script": ScriptInstaller(paths),
            "git-venv": GitVenvInstaller(paths, self._runner, ui=ui),
            "docker": DockerInstaller(),
        }

    @property
    def manifest(self) -> Manifest:
        if self._manifest is None:
            self._manifest = self._manifest_source.load()
        return self._manifest

    def reload_manifest(self) -> None:
        """Drop the cached manifest — `tt update` calls this after refreshing the
        golden.json cache so the new pins are visible in the same process."""
        self._manifest = None

    def spec(self, name: str) -> ToolSpec:
        return self.manifest.spec(name)

    # -- resolution -----------------------------------------------------------------
    def _resolve_or_none(self, name: str) -> tuple[Path, str] | None:
        env_path = os.environ.get(env_var_for(name))
        if env_path:
            return Path(env_path), "env"
        override = self.config.get(f"tools.override.{name}")
        if override:
            return Path(str(override)), "override"
        installed = self.state.get(name)
        if installed and installed.path.exists():
            return installed.path, "installed"
        # Last resort, and only for the tools tt-installer owns: a machine set up by the
        # installer has a working tt-smi before `tt update` has run, and "not installed"
        # was simply wrong there. Anything else keeps failing closed — a stray binary in
        # that venv must never stand in for a pinned tool.
        if name in INSTALLER_MANAGED_TOOLS:
            candidate = installer_venv_bin(self.spec(name).bin_name)
            if candidate.is_file():
                return candidate, "installer"
        return None

    def resolve(self, name: str) -> Path:
        self.spec(name)  # unknown names fail with CONFIG before TOOL_MISSING
        found = self._resolve_or_none(name)
        if found is None:
            raise TTError(
                f"Required tool {name!r} is not installed.",
                next_step="Run `tt update` to install the latest Tenstorrent system software.",
                exit_code=ExitCode.TOOL_MISSING,
                # Manifest names are kebab-case; the slug grammar is snake_case.
                reason=f"tool.missing.{name.replace('-', '_')}",
                details={"tool": name},
            )
        return found[0]

    def ensure(
        self,
        name: str,
        *,
        offline: bool = False,
        reuse_concurrent: bool = False,
        keep_in_use: bool = False,
    ) -> Path:
        """Resolve, installing at the golden pin if missing or stale.

        env/override resolutions are the user's business and never touched, but a
        state-installed tool whose recorded version no longer matches the golden
        pin is reinstalled — otherwise a manifest pin bump would never take effect
        for tools installed on demand (script, git-venv). An unknown golden pin
        (golden.json not fetched yet) never triggers a reinstall. The installer-venv
        fallback is a resolve-time convenience only: `tt update` still installs the
        pinned copy, which then wins at step 3. Two tt that find a tool stale at once
        install it once: see install(), also for `reuse_concurrent`.

        `keep_in_use`, for a tool any version of which can serve the call at hand:
        while a process runs out of the stale version's venv (processes_using), that
        version is returned as it is, with a note, rather than reinstalled under the
        running process; the pin takes over on the first call after it stops."""
        spec = self.spec(name)
        found = self._resolve_or_none(name)
        if found is not None:
            path, source = found
            if source in ("env", "override"):
                return path
            if source == "installer":
                return self.install(
                    spec, offline=offline, reuse_concurrent=reuse_concurrent
                ).path
            if self._behind(spec) is None:
                return path
            users = self.processes_using(name) if keep_in_use else []
            if users:
                self._ui.note(
                    f"{name} is in use ({describe_processes(users)}): running the "
                    "installed version rather than replacing it under that process; "
                    "the update waits until it stops."
                )
                return path
        result = self.install(spec, offline=offline, reuse_concurrent=reuse_concurrent)
        return result.path

    def behind_pin(self, name: str) -> tuple[str, str] | None:
        """(installed version, golden pin) when the copy tt installed on demand is not
        at the pin, which is when `ensure` replaces it. None otherwise: not installed,
        the user's own (env or override), or the pin not known.

        For a command that answers from the installed tool without running it (help,
        say): what it shows is that version's, and the next run will be another's.
        """
        found = self._resolve_or_none(name)
        if found is None or found[1] != "installed":
            return None
        return self._behind(self.spec(name))

    def _behind(self, spec: ToolSpec) -> tuple[str, str] | None:
        installed = self.state.get(spec.name)
        if (
            installed is None
            or not spec.golden_version
            or installed.version == spec.golden_version
        ):
            return None
        return installed.version, spec.golden_version

    def uv_tool_venv(self, name: str) -> Path | None:
        """The venv tt installed uv tool `name` into (UV_TOOL_DIR/<tool>), or None
        when tt has not installed it there (not installed, another kind)."""
        installed = self.state.get(name)
        if installed is None or self.spec(name).kind != "uv-tool":
            return None
        venv = Path(os.path.realpath(installed.path)).parent.parent
        if venv.parent != Path(os.path.realpath(self.paths.tools_dir)) or not venv.is_dir():
            return None
        return venv

    def remove(self, name: str) -> None:
        """Uninstall uv tool `name` from tt's tool dir (`uv tool uninstall`), delete the
        uv cache tt installed it from (Paths.tool_uv_cache), and forget it. Under its
        install lock, so it never races an install, and never while a process runs
        from it (TTError naming the process): looked at again once the lock is held,
        since an install this waited for may have started the tool."""
        with self._install_lock(name):
            self.refuse_in_use(name)
            venv = self.uv_tool_venv(name)
            if venv is not None and venv.exists():
                self._runner.capture(
                    [find_uv_bin(), "tool", "uninstall", venv.name],
                    env={
                        **os.environ,
                        "UV_TOOL_DIR": str(self.paths.tools_dir),
                        "UV_TOOL_BIN_DIR": str(self.paths.tool_bin_dir),
                    },
                    tool=f"uv (removing {name})",
                )
            self.state.forget(name)
            # What a tt killed mid-install had set aside: the install lock is held, so
            # no install is using it.
            package = self.spec(name).package or name
            shutil.rmtree(
                SetAside.kept_path(self.paths.tools_dir / uv_tool_dir_name(package)),
                ignore_errors=True,
            )
            cache = self.paths.tool_uv_cache(name)
            try:
                shutil.rmtree(cache)
            except FileNotFoundError:
                pass
            except OSError as exc:
                raise TTError(
                    f"Removed {name}, but not all of its uv cache at {cache}.",
                    why=str(exc),
                    next_step=f"Delete what is left by hand: rm -rf {cache}",
                    exit_code=ExitCode.ERROR,
                    reason="tool.remove_cache_failed",
                ) from exc

    def refuse_in_use(self, name: str) -> None:
        """TTError naming the process when one runs from uv tool `name`'s venv, which
        removing the tool would delete from under it."""
        users = self.processes_using(name)
        if users:
            raise TTError(
                f"{name} is in use ({describe_processes(users)}), so tt leaves it in place.",
                next_step=f"Stop it, then run `tt self remove-tool {name}` again.",
                exit_code=ExitCode.ERROR,
                reason="tool.in_use",
            )

    def processes_using(self, name: str) -> list[ToolProcess]:
        """The processes running out of the venv tt installed uv tool `name` into.

        Reinstalling (`uv tool install --force`) or removing a uv tool deletes that
        venv, files a running process still loads from included. Empty for a tool tt
        did not install there (not installed, an env/config override, another kind)."""
        venv = self.uv_tool_venv(name)
        return processes_under(venv) if venv is not None else []

    def install(
        self, spec: ToolSpec, *, offline: bool = False, reuse_concurrent: bool = False
    ) -> InstallResult:
        """Install `spec` at its golden version and record it.

        Serialised per tool across tt processes, whichever path asks (`ensure()`,
        `tt update`, a requested tt-installer release). Two that find a tool stale at
        once (a pin bump, then two commands) would otherwise both run
        `uv tool install --force` into the same venv, each deleting what the other is
        writing and what the first already handed the terminal to. So once it holds
        the lock, an install of this same version that another tt finished meanwhile
        is reused, not redone.

        `reuse_concurrent` widens that to an install of any version another tt
        finished while this one waited, for a tool any version of which can serve the
        call at hand (`tt robotics` hands every argument to whatever TT-Robotics is
        there). Two tt builds with different pins, one being replaced by the other,
        then do not force one install over the other, from under the command that
        has just started it; this tt's own pin takes over again on its next call.

        That covers installs that overlap, not a tool already running: reinstalling
        a tool after a pin bump still deletes the old version's files from under a
        command using it, which only a venv per version would avoid."""
        if not spec.golden_version:
            raise TTError(
                f"No golden version is known for {spec.name}.",
                why="The pinned golden.json has not been fetched yet.",
                next_step="Run `tt update` once with network access.",
                exit_code=ExitCode.CONFIG,
                reason="tool.golden_unknown",
            )
        installer = self._installers.get(spec.kind)
        if installer is None:
            raise TTError(
                f"Tool {spec.name} has unknown kind {spec.kind!r} in the manifest.",
                exit_code=ExitCode.CONFIG,
                reason="tool.unknown_kind",
            )
        before = self.state.get(spec.name) if reuse_concurrent else None
        with self._install_lock(spec.name):
            done = self.state.get(spec.name)
            if done is not None and done.path.exists():
                if done.version == spec.golden_version:
                    return InstallResult(spec.name, done.version, done.path)
                if reuse_concurrent and done != before:
                    self._ui.note(
                        f"Using the {spec.name} {done.version} another tt command just installed."
                    )
                    return InstallResult(spec.name, done.version, done.path)
            try:
                result = installer.install(spec, offline=offline)
            except TTError as err:
                # The installer's error reads as a first install's. In an upgrade the
                # version installed is still there and still works: every installer
                # keeps it until the new one is in (uv-tool sets its venv aside, the
                # others install each version beside the last), and the record still
                # names it. Say so, rather than "not installed here".
                if not (done and done.path.exists()):
                    raise
                new, old = short_version(spec.golden_version), short_version(done.version)
                details = {**err.details, "tool": spec.name, "installed": done.version}
                if err.reason == "tool.offline_not_cached":
                    raise TTError(
                        f"{spec.name} {new} is not in the local cache, and --offline "
                        f"forbids downloading it; the installed {old} is unchanged.",
                        why="uv could not install the new version without the network.",
                        next_step="Run the command once without --offline to update it.",
                        exit_code=ExitCode.OFFLINE,
                        reason="tool.offline_update_not_cached",
                        details=details,
                    ) from err
                raise TTError(
                    f"{spec.name} {new} did not install; the installed {old} is unchanged.",
                    why=err.why,
                    next_step=err.next_step,
                    exit_code=err.exit_code,
                    reason="tool.update_failed",
                    details=details,
                ) from err
            self.state.record(spec.name, version=result.version, path=result.path)
            return result

    def _install_lock(self, name: str) -> AbstractContextManager[None]:
        """The per-tool install lock. Installing Tacit takes minutes, so a tt that has
        to wait for it says so instead of looking hung."""
        return exclusive_lock(
            self.paths.tools_dir / f".{name}.install.lock",
            on_wait=lambda: self._ui.note(
                f"Waiting for another tt command to finish installing {name}…"
            ),
        )

    # -- reporting ------------------------------------------------------------------
    def status(self) -> list[ToolStatus]:
        rows = []
        installed_state = {n: t for n, t in self.state.all().items() if t}
        for name, spec in sorted(self.manifest.tools.items()):
            found = self._resolve_or_none(name)
            installed = installed_state.get(name)
            rows.append(
                ToolStatus(
                    name=name,
                    kind=spec.kind,
                    golden_version=spec.golden_version or "unknown (run `tt update`)",
                    installed_version=installed.version if installed else None,
                    path=str(found[0]) if found else None,
                    source=found[1] if found else "missing",
                )
            )
        return rows
