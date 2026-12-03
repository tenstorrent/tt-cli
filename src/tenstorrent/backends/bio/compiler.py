# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The compiler tt-bio's kernels need, kept where a system update cannot change it.

ttnn compiles the code that runs on a chip when a device is opened, and its wheel
ships prebuilt objects whose LTO bytecode links only with the exact SFPI compiler
they were made with. The wheel names that compiler (`ttnn/tt_metal/sfpi-version`)
and looks for it in two places: `ttnn/runtime/sfpi` inside the package, then the
system package at /opt/tenstorrent/sfpi. A `runtime/sfpi` with no compiler in it
counts as absent (checked on a QuietBox 2 with ttnn 0.68.0).

The system package is the one `tt update` converges to tt's golden versions, and
those are not what an older ttnn wheel needs. Relying on it makes two tt commands
fight over one package: `tt-bio install-deps` downgrades it with sudo so folds
work, the next `tt update` by anyone on the box moves it back, and the fold after
that dies inside the compiler (`lto1: internal compiler error: in lto_read_decls`).

So tt keeps its own copy: the release archive the wheel names, checked against the
hash the wheel carries, unpacked under tt's data directory and linked at
`ttnn/runtime/sfpi`, where ttnn looks first. Nothing system-wide is changed, and
whether the system package happens to match no longer decides anything, which is
what lets `tt update` and `tt bio` stop caring about each other.

Three rules bound what this does without being asked.

* tt changes only the tt-bio it installed. An environment someone points tt at
  (`TT_TOOL_BIN_TT_BIO`, a config override) is theirs, so a run there is checked
  and, if the compiler is the wrong release, stopped with the reason. Only
  `tt bio install-deps` links into it.
* A compiler that works today is never a reason to stop, or to wait. If the
  system package matches (or does not say what it is) and tt cannot make its own
  copy, the run goes ahead on the system one and says so. tt tries for its own
  copy without holding such a run up: it does not queue behind another fetch,
  and after a failed try it leaves several hours before the next.
* A copy is replaced by renaming, never by deleting it where it stands, so a
  fold that is compiling while `tt bio install-deps --force` runs keeps a whole
  compiler under it, and a fetch that is killed leaves the old copy or the new.
"""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import os
import posixpath
import re
import shutil
import tarfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from ...config.paths import Paths
from ...errors import ExitCode, TTError

# Where the system package lives, and where ttnn falls back to. Overridable so the
# tests never read the compiler of the machine they run on (cf. TT_DEVICE_ROOT).
SYSTEM_ROOT_ENV = "TT_SFPI_ROOT"
DEFAULT_SYSTEM_ROOT = "/opt/tenstorrent/sfpi"

# A release archive already on disk, used instead of downloading. For a box with no
# route to GitHub; it is checked against the wheel's hash exactly as a download is.
ARCHIVE_ENV = "TT_BIO_SFPI_ARCHIVE"

# Which build of a release to fetch (`debian` or `fedora`), whatever package manager
# the host has. Read when a copy is fetched; a copy already unpacked is not replaced.
DISTRO_ENV = "TT_BIO_SFPI_DISTRO"

# `off` leaves the compiler to whoever set the environment up: nothing is checked,
# fetched or linked, and no run is stopped. For trying another compiler on purpose.
CHECK_ENV = "TT_BIO_SFPI_CHECK"

# tt-metal's own switch for "use this tree instead of the wheel's". When someone has
# set it, ttnn compiles with that tree's compiler and this environment's is unused.
RUNTIME_ROOT_ENV = "TT_METAL_RUNTIME_ROOT"

DEFAULT_REPO = "https://github.com/tenstorrent/sfpi"
REPAIR_COMMAND = "tt bio install-deps"

# The one file ttnn cannot do without; its presence is what makes a directory a compiler.
_GXX = Path("compiler") / "bin" / "riscv-tt-elf-g++"
# Written beside an unpacked release once it is whole and its archive matched the hash:
# the digest, then how many files and bytes were unpacked (what `intact` compares).
_VERIFIED = ".verified"
# Beside it: the `runtime/sfpi` links that point at this copy, one path per line, so
# a copy another environment still compiles with is never pruned from under it.
_USERS = ".users"
# In the compilers directory: when tt last tried, unasked, to fetch its own copy for
# a run that had a working compiler anyway, and could not.
_FAILED = ".unasked-fetch-failed"
_RETRY_AFTER = 6 * 3600

# The digests tt will take the wheel's word in. A weaker one is no check at all.
_HASHES = ("sha256", "sha384", "sha512")
_DISTROS = ("debian", "fedora")
_OFF = ("off", "0", "no", "false")

_FIELD_RE = re.compile(r"^[ \t]*(sfpi_[A-Za-z0-9_]+)[ \t]*=[ \t]*['\"]?([^'\"\n]*)", re.MULTILINE)
# The version becomes a directory name and part of a URL, so it is held to what a
# release tag looks like rather than trusted as text.
_VERSION_RE = re.compile(r"[0-9][0-9A-Za-z_+-]*(?:\.[0-9A-Za-z_+-]+)*\Z")
_README_VERSION_RE = re.compile(r"^Version:\s*(\S+)", re.MULTILINE)
_CHUNK = 1 << 20
# Seconds. The second is for a fetch nobody asked for, in front of a run that works.
_TIMEOUT = 60.0
_QUICK_TIMEOUT = (10.0, 5.0)  # (each read, the connect)


@dataclass(frozen=True)
class Required:
    """The compiler a ttnn wheel was built with, as the wheel states it."""

    version: str
    repo: str
    hashtype: str
    hashes: dict[str, str]  # "x86_64_debian_txz" -> digest

    def asset(self, arch: str, distro: str) -> str:
        return f"sfpi_{self.version}_{arch}_{distro}.txz"

    def url(self, arch: str, distro: str) -> str:
        return f"{self.repo}/releases/download/{self.version}/{self.asset(arch, distro)}"

    def digest(self, arch: str, distro: str) -> str | None:
        return self.hashes.get(f"{arch}_{distro}_txz")


@dataclass(frozen=True)
class State:
    """What a device open would compile with right now.

    `source` says where that compiler is:

    * ``private``  tt's own copy, linked into tt-bio's environment.
    * ``linked``   a link to a compiler tt does not keep (made by hand, or by a tt
      with another data directory).
    * ``bundled``  a compiler in a real directory inside the ttnn package.
    * ``system``   the system package, the one `tt update` changes.
    * ``missing``  nowhere ttnn looks.
    * ``unknown``  tt has nothing to check (`why` says what stopped it, `fix` what
      would change that) and leaves the compiler alone.
    """

    source: str
    required: str | None = None
    version: str | None = None
    path: Path | None = None
    why: str | None = None
    fix: str | None = None

    @property
    def known(self) -> bool:
        return self.source != "unknown"

    @property
    def ok(self) -> bool:
        """The compiler a device open would use is the one the kernels need."""
        return self.known and self.required is not None and self.version == self.required

    @property
    def safe(self) -> bool:
        """Right version, and not the copy a system update replaces."""
        return self.ok and self.source != "system"

    @property
    def unverified(self) -> bool:
        """A compiler tt did not unpack that does not state its version (a source
        build, say). tt cannot call it wrong, so a run is not stopped over it."""
        return self.source in ("linked", "bundled", "system") and self.version is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "required": self.required,
            "version": self.version,
            "path": str(self.path) if self.path else None,
            "source": self.source,
            "ok": self.ok if self.known else None,
            "safe": self.safe if self.known else None,
            "why": self.why,
        }


def system_root() -> Path:
    return Path(os.environ.get(SYSTEM_ROOT_ENV) or DEFAULT_SYSTEM_ROOT)


def compilers_dir(paths: Paths) -> Path:
    return paths.data_dir / "compilers"


def private_dir(paths: Paths, version: str) -> Path:
    """The unpacked release for one version. The compiler itself is `sfpi/` inside,
    the layout of the archive and of the system package."""
    return compilers_dir(paths) / f"sfpi-{version}"


def ttnn_root(binary: Path | str) -> Path | None:
    """The ttnn package in the environment `binary` belongs to, or None.

    tt-bio's entry point lives in its venv's bin/ and uv links it into tt's bin
    directory, so the link is resolved first. None is a normal answer: a tt-bio
    that is a wrapper script or lives in some other layout has no ttnn tt can
    find, and then its compiler is whoever set that up's business as well.
    """
    try:
        venv = Path(binary).resolve().parent.parent
        for candidate in sorted(venv.glob("lib/python*/site-packages/ttnn")):
            if (candidate / "tt_metal").is_dir():
                return candidate
    except (OSError, RuntimeError):  # unreadable, or a link that loops
        return None
    return None


def managed(paths: Paths, binary: Path | str) -> bool:
    """Whether `binary` is the tt-bio tt installed, as opposed to one tt was pointed at."""
    try:
        return paths.tools_dir.resolve() in Path(binary).resolve().parents
    except (OSError, RuntimeError):
        return False


def required(root: Path) -> Required | None:
    """Parse the wheel's `sfpi-version`. None when it is absent or names no version."""
    try:
        text = (root / "tt_metal" / "sfpi-version").read_text(errors="replace")
    except OSError:
        return None
    fields = dict(_FIELD_RE.findall(text))
    version = fields.get("sfpi_version", "").strip()
    if not _VERSION_RE.match(version):
        return None
    return Required(
        version=version,
        repo=(fields.get("sfpi_repo") or DEFAULT_REPO).strip().rstrip("/"),
        hashtype=(fields.get("sfpi_hashtype") or "sha256").strip().lower(),
        hashes={
            key[len("sfpi_") : -len("_hash")]: value.strip()
            for key, value in fields.items()
            if key.endswith("_hash") and value.strip()
        },
    )


def has_compiler(sfpi_dir: Path) -> bool:
    """Whether ttnn would take `sfpi_dir` as its compiler: it tests for this one file."""
    return (sfpi_dir / _GXX).is_file()


def tree_version(sfpi_dir: Path) -> str | None:
    """The version of an SFPI tree tt did not unpack, from the README each one carries.

    Read rather than run: asking the compiler would mean executing a binary just to
    print a status line. None when the directory holds no compiler or does not say.
    """
    if not has_compiler(sfpi_dir):
        return None
    try:
        match = _README_VERSION_RE.search((sfpi_dir / "README.md").read_text(errors="replace"))
    except OSError:
        return None
    return match.group(1) if match else None


def _whole(home: Path) -> bool:
    """Whether `home` (an `sfpi-<version>` directory of tt's) finished unpacking.

    The marker is the last thing written into the staging directory before the
    rename that publishes it, so a directory that has it was unpacked to the end.
    An empty one does not count: nothing is synced to disk before the rename, and
    the last file written is the first a power cut leaves empty.
    """
    marker = home / _VERIFIED
    return marker.is_file() and marker.stat().st_size > 0 and has_compiler(home / "sfpi")


def _census(sfpi_dir: Path) -> tuple[int, int]:
    """(files, bytes) under an unpacked compiler: cheap enough to take on request,
    and enough to notice a copy that lost part of itself after it was verified.

    Python's byte-code caches are left out. The release ships a few `.py` files
    (gdb's pretty-printers), and running that gdb once would otherwise make a
    whole copy look damaged.
    """
    files = size = 0
    for directory, subdirs, names in os.walk(sfpi_dir):
        if "__pycache__" in subdirs:
            subdirs.remove("__pycache__")
        for name in names:
            files += 1
            size += os.lstat(os.path.join(directory, name)).st_size
    return files, size


def intact(home: Path) -> bool:
    """Whether tt's copy at `home` still has everything it was unpacked with.

    `_whole` is the test every run can afford (two stats). This one walks the tree
    and compares how many files and bytes are there with what was unpacked. It is
    what `tt bio install-deps` runs, so that the command that says "in place" has
    looked: a copy with its marker but without, say, its `libexec` passes `_whole`
    and fails every fold. It does not read the files, so one changed in place at
    the same size passes; `--force` is for that.
    """
    try:
        if not _whole(home):
            return False
        recorded = dict(
            line.split(None, 1)
            for line in (home / _VERIFIED).read_text(encoding="utf-8").splitlines()[1:]
        )
        return _census(home / "sfpi") == (int(recorded["files"]), int(recorded["bytes"]))
    except (OSError, KeyError, ValueError):
        return False


def host_platform() -> tuple[str, str] | None:
    """(arch, distro family) as SFPI names its release assets, or None if tt cannot
    tell which build suits this host. Decided the way tt-bio's own installer decides
    it, by the package manager; `TT_BIO_SFPI_DISTRO` says it outright."""
    arch = os.uname().machine
    forced = (os.environ.get(DISTRO_ENV) or "").strip().lower()
    if forced in _DISTROS:
        return arch, forced
    if shutil.which("apt-get"):
        return arch, "debian"
    if shutil.which("dnf"):
        return arch, "fedora"
    return None


def inspect(paths: Paths, binary: Path | str) -> State:
    """Where ttnn would find its compiler right now, without changing anything."""
    try:
        return _inspect(paths, binary)
    except (OSError, RuntimeError) as exc:
        # A path tt may not read, or a link that loops. Nothing tt can check.
        return State(
            "unknown",
            why=f"tt could not read tt-bio's environment ({exc})",
            fix="Make that path readable by this user.",
        )


def _inspect(paths: Paths, binary: Path | str) -> State:
    root = ttnn_root(binary)
    if root is None:
        return State(
            "unknown",
            why="tt found no ttnn package in this tt-bio's environment",
            fix="tt looks in `lib/python*/site-packages/ttnn` beside the tt-bio it runs; "
            "`tt bio status` shows which tt-bio that is.",
        )
    need = required(root)
    if need is None:
        return State(
            "unknown",
            why="its ttnn package does not say which compiler it needs",
            fix="There is no release for tt to fetch until ttnn names one.",
        )
    if (os.environ.get(CHECK_ENV) or "").strip().lower() in _OFF:
        return State(
            "unknown",
            need.version,
            why=f"{CHECK_ENV} is off, so the compiler is left as it is",
            fix=f"Unset {CHECK_ENV} to have tt keep the compiler again.",
        )
    if os.environ.get(RUNTIME_ROOT_ENV):
        return State(
            "unknown",
            need.version,
            why=f"{RUNTIME_ROOT_ENV} is set, so ttnn compiles with that tree's compiler",
            fix=f"Unset {RUNTIME_ROOT_ENV} to use the compiler in tt-bio's environment, or "
            f"keep SFPI {need.version} in that tree yourself.",
        )

    link = root / "runtime" / "sfpi"
    if link.is_symlink():
        resolved = link.resolve()
        if has_compiler(resolved):
            if compilers_dir(paths).resolve() in resolved.parents:
                # tt's own. The directory name is the version; a copy that never
                # finished unpacking has none.
                home = resolved.parent
                version = home.name.removeprefix("sfpi-") if _whole(home) else None
                return State("private", need.version, version, resolved)
            source = "system" if resolved == system_root().resolve() else "linked"
            return State(source, need.version, tree_version(resolved), resolved)
    elif has_compiler(link):
        return State("bundled", need.version, tree_version(link), link)

    # No compiler at `runtime/sfpi` (absent, a link to nothing, or a directory
    # without one): ttnn falls back to the system package.
    system = system_root()
    if not has_compiler(system):
        return State("missing", need.version)
    return State("system", need.version, tree_version(system), system)


def _store_error(home: Path, exc: BaseException) -> TTError:
    """tt could not use its compilers directory. An OSError usually names the path."""
    named = bool(getattr(exc, "filename", None))
    return TTError(
        "tt could not use the directory it keeps tt-bio's compiler in.",
        why=str(exc) if named else f"{home}: {exc}",
        next_step=f"Check free space and permissions there, then run `{REPAIR_COMMAND}`.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="bio.compiler.store_unusable",
    )


@contextlib.contextmanager
def _locked(paths: Paths, ui: Any, *, wait: bool = True) -> Iterator[bool]:
    """One fetch at a time. Two first runs started together would otherwise unpack
    over each other, and the loser would link half a compiler.

    Yields whether the lock is held. With `wait` false it does not queue behind a
    holder: the caller has a compiler that works and has better things to do.
    """
    home = compilers_dir(paths)
    try:
        home.mkdir(parents=True, exist_ok=True)
        handle = open(home / ".lock", "a+")
    except OSError as exc:
        raise _store_error(home, exc) from exc
    with handle:
        held = _take(handle.fileno(), home, ui, wait)
        try:
            yield held
        finally:
            if held:
                with contextlib.suppress(OSError):
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _take(fileno: int, home: Path, ui: Any, wait: bool) -> bool:
    try:
        try:
            fcntl.flock(fileno, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            if not wait:
                return False
            ui.note("Another tt run is setting up the compiler; waiting for it to finish.")
            fcntl.flock(fileno, fcntl.LOCK_EX)
    except OSError as exc:
        raise TTError(
            "tt could not lock the directory it keeps tt-bio's compiler in.",
            why=str(exc),
            next_step=f"If {home} is on a network file system, point `TT_DATA_DIR` at "
            f"a local disk. Then run `{REPAIR_COMMAND}`.",
            exit_code=ExitCode.TOOL_FAILED,
            reason="bio.compiler.store_unusable",
        ) from exc
    return True


def _delete(path: Path) -> None:
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    else:
        with contextlib.suppress(OSError):
            path.unlink()


def _discard(entry: Path) -> None:
    """Delete something that is out of use: a staging tree, a retired copy, a
    partial download. A copy loses its marker first, so that a delete cut short
    never leaves something that still reads as whole."""
    with contextlib.suppress(OSError):
        (entry / _VERIFIED).unlink()
    _delete(entry)


def _sweep(home: Path) -> None:
    """Remove what a fetch that died left behind. Called with the lock held, so any
    staging directory, retired copy or partial download here belongs to no live
    run; a killed fetch is otherwise half a gigabyte nothing ever deletes.

    Only the names a fetch makes (`.sfpi-…`, `.sfpi_…`): nothing else in the
    directory is tt's to remove.
    """
    for entry in home.glob(".sfpi[-_]*"):
        _discard(entry)


def _retire(home: Path, entry: Path) -> None:
    """Take a copy out of use and delete it.

    Renamed first, in one step, to a name no link points at and `_sweep` removes.
    Deleted where it stands, a copy killed half-way keeps its marker and its
    compiler binary while its headers are gone, and every run trusts it.
    """
    aside = home / f".{entry.name}.old"
    _discard(aside)
    os.rename(entry, aside)
    _discard(aside)


def _publish(home: Path, staging: Path, final: Path) -> None:
    """Put the freshly unpacked copy at its final name, in place of what is there.

    Two renames. A process compiling from the old copy keeps a whole tree until
    the first, finds a whole tree again after the second, and between them the
    path is missing for as long as two system calls take. Stopped between them
    (an error, Ctrl-C), the old copy goes back; killed outright, `_recover` puts
    one of the two in place the next time the lock is taken.
    """
    aside = home / f".{final.name}.old"
    _discard(aside)
    try:
        if os.path.lexists(final):
            os.rename(final, aside)
        os.rename(staging, final)
    except BaseException:
        if not os.path.lexists(final) and os.path.lexists(aside):
            with contextlib.suppress(OSError):
                os.rename(aside, final)
        raise
    _discard(aside)


def _recover(home: Path, final: Path) -> None:
    """Finish a replacement that was killed between the two renames of `_publish`:
    nothing is at the final name, and a whole copy is beside it under the staging
    name (the new one) or the retired one (the old). Either is better than a
    second download, and the new one is the one that was asked for."""
    if os.path.lexists(final):
        return
    for name in (f".{final.name}.staging", f".{final.name}.old"):
        if _whole(home / name):
            os.rename(home / name, final)
            return


def _download(
    url: str,
    dest: Path,
    on_progress: Callable[[int, int | None], None],
    *,
    quick: bool = False,
) -> None:
    """Stream `url` to `dest`. Raises TTError when the release cannot be had; a
    failure to write it is the caller's (it knows the directory).

    `quick` is the fetch nobody asked for: it gives up on a server that does not
    answer in a few seconds, because the run it stands in front of works anyway.
    """
    import httpx

    elsewhere = (
        f"download {url} on a machine that can reach it and run "
        f"`{ARCHIVE_ENV}=<file> {REPAIR_COMMAND}`"
    )
    read, connect = _QUICK_TIMEOUT if quick else (_TIMEOUT, _TIMEOUT)
    try:
        with httpx.stream(
            "GET", url, follow_redirects=True, timeout=httpx.Timeout(read, connect=connect)
        ) as response:
            response.raise_for_status()
            length = response.headers.get("content-length") or ""
            total = int(length) if length.isdecimal() and int(length) else None
            done = 0
            with open(dest, "wb") as handle:
                for chunk in response.iter_bytes(_CHUNK):
                    handle.write(chunk)
                    done += len(chunk)
                    on_progress(done, total)
    except httpx.HTTPStatusError as exc:
        # The server answered, so this is not the network.
        status = exc.response.status_code
        if status >= 500 or status == 429:
            # Its trouble, not this machine's, and not for long.
            next_step = f"Run `{REPAIR_COMMAND}` again in a while."
        else:
            # The release is not where the wheel says, or this machine may not have it.
            next_step = (
                f"If that address opens in a browser, {elsewhere}. Otherwise report it "
                "with `tt report issue`."
            )
        raise TTError(
            "The compiler tt-bio needs could not be downloaded.",
            why=f"{url} answered {status}.",
            next_step=next_step,
            exit_code=ExitCode.TOOL_FAILED,
            reason="bio.compiler.download_refused",
        ) from exc
    except (httpx.HTTPError, httpx.InvalidURL) as exc:
        raise TTError(
            "tt could not download the compiler tt-bio needs.",
            why=f"{url}: {exc or type(exc).__name__}",
            next_step=f"Check the network and run `{REPAIR_COMMAND}`. With no route to "
            f"GitHub from here, {elsewhere}.",
            exit_code=ExitCode.OFFLINE,
            reason="bio.compiler.download_failed",
        ) from exc


class _Unreadable(Exception):
    """The archive someone pointed tt at could not be read (as against stored)."""


def _copy_with_digest(source: Path, dest: Path, hashtype: str) -> str:
    """Copy `source` to `dest` and return its digest, in one reading.

    A seeded archive is hashed and unpacked from tt's own copy of it, so that a
    file someone else can write cannot change between the check and the unpack.
    Raises `_Unreadable` when the trouble is their file, OSError when it is tt's
    directory.
    """
    digest = hashlib.new(hashtype)
    try:
        reader = open(source, "rb")
    except OSError as exc:
        raise _Unreadable(str(exc)) from exc
    with reader, open(dest, "wb") as writer:
        while True:
            try:
                chunk = reader.read(_CHUNK)
            except OSError as exc:
                raise _Unreadable(f"{source}: {exc}") from exc
            if not chunk:
                break
            digest.update(chunk)
            writer.write(chunk)
    return digest.hexdigest()


def _digest(path: Path, hashtype: str) -> str:
    digest = hashlib.new(hashtype)
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _has_data_filter() -> bool:
    """Whether this Python's tarfile has the extraction filters (3.12, and the later
    patch releases of 3.10 and 3.11)."""
    return hasattr(tarfile, "data_filter")


def _check_members(tar: tarfile.TarFile, into: Path) -> None:
    """Refuse an archive holding anything but what a compiler release is made of
    (files, directories, links inside the tree), or anything that would land
    outside `into`. What the `data` filter refuses, for a Python without it; that
    filter also clears the set-id bits, so this does too."""
    base = into.resolve()

    def inside(name: str) -> bool:
        target = (into / name).resolve()
        return target == base or base in target.parents

    members = tar.getmembers()
    links = {posixpath.normpath(member.name) for member in members if member.issym()}
    for member in members:
        if not (member.isfile() or member.isdir() or member.islnk() or member.issym()):
            raise tarfile.TarError(f"{member.name} is not a file, directory or link")
        if not inside(member.name):
            raise tarfile.TarError(f"{member.name} would unpack outside the archive root")
        above = posixpath.dirname(posixpath.normpath(member.name))
        while above:
            # A path that runs through a link lands wherever the link points once
            # it is unpacked, which the check above cannot see.
            if above in links:
                raise tarfile.TarError(f"{member.name} would unpack through the link {above}")
            above = posixpath.dirname(above)
        if member.islnk() and not inside(member.linkname):
            raise tarfile.TarError(f"{member.name} links outside the archive root")
        if member.issym():
            target = posixpath.join(posixpath.dirname(member.name), member.linkname)
            if posixpath.isabs(member.linkname) or not inside(posixpath.normpath(target)):
                raise tarfile.TarError(f"{member.name} links outside the archive root")
        member.mode &= 0o755


def _unpack(archive: Path, into: Path) -> None:
    """Unpack a release archive, refusing anything that would land outside `into`."""
    into.mkdir(parents=True)
    with tarfile.open(archive, "r:xz") as tar:
        if _has_data_filter():
            tar.extractall(into, filter="data")
            return
        # A Python older than the extraction filters: the same guarantee by hand.
        _check_members(tar, into)
        tar.extractall(into)  # noqa: S202 - every member checked above


def _megabytes(count: int) -> str:
    return f"{count / 1e6:.0f} MB"


def _fetch(
    paths: Paths,
    need: Required,
    *,
    ui: Any,
    offline: bool,
    force: bool = False,
    quick: bool = False,
) -> tuple[Path, str | None]:
    """Put the release `need` names under tt's data directory.

    Returns its `sfpi/`, and where it came from when it was fetched now (None when
    the copy already there was used). Called with the lock held. `force` replaces
    a copy that is already there.
    """
    home = compilers_dir(paths)
    final = private_dir(paths, need.version)
    if _whole(final) and not force:
        return (final / "sfpi").resolve(), None

    asked = (os.environ.get(DISTRO_ENV) or "").strip()
    if asked and asked.lower() not in _DISTROS:
        raise TTError(
            f"{DISTRO_ENV} is `{asked}`, and SFPI is released as `debian` and `fedora` builds.",
            why="tt fetches the build that variable names.",
            next_step="Set it to one of those, or unset it and tt picks by package manager.",
            exit_code=ExitCode.CONFIG,
            reason="bio.compiler.bad_distro",
        )
    platform = host_platform()
    if platform is None:
        raise TTError(
            f"tt cannot tell which SFPI {need.version} build suits this operating system.",
            why="It picks the build by package manager (apt-get: debian, dnf: fedora) "
            "and found neither.",
            next_step=f"Say which with `{DISTRO_ENV}=debian` (or `fedora`) in front of "
            f"`{REPAIR_COMMAND}`.",
            exit_code=ExitCode.UNSUPPORTED,
            reason="bio.compiler.no_build",
            details={"required": need.version},
        )
    expected = need.digest(*platform)
    if expected is None or need.hashtype not in _HASHES:
        raise TTError(
            f"There is no SFPI {need.version} build tt can verify for "
            f"{platform[0]} {platform[1]}.",
            why="tt-bio's ttnn wheel names the compiler it needs and a hash for each "
            "release archive, and it lists none tt can check for this host.",
            next_step="Report this with `tt report issue`.",
            exit_code=ExitCode.UNSUPPORTED,
            reason="bio.compiler.no_build",
            details={"required": need.version},
        )
    asset = need.asset(*platform)
    url = need.url(*platform)
    seeded = os.environ.get(ARCHIVE_ENV)
    if offline and not seeded:
        # With a whole copy already there, this is a request to fetch it again.
        what = (
            f"tt cannot fetch the compiler tt-bio needs (SFPI {need.version}) again."
            if _whole(final)
            else f"tt's own copy of the compiler tt-bio needs (SFPI {need.version}) is not "
            "on this machine yet."
        )
        raise TTError(
            what,
            why="--offline forbids downloading it.",
            next_step=f"Run `{REPAIR_COMMAND}` once with network access, or download {url} "
            f"elsewhere and run `{ARCHIVE_ENV}=<file> {REPAIR_COMMAND}`.",
            exit_code=ExitCode.OFFLINE,
            reason="bio.compiler.offline_uncached",
            details={"required": need.version},
        )

    staging = home / f".{final.name}.staging"
    part = home / f".{asset}.part"
    verb = "Unpacking" if seeded else "Fetching"
    label = f"{verb} the compiler tt-bio needs (SFPI {need.version})"
    # A live row while it works and one line when it is done, like the tool install
    # this follows on a first run. A failure leaves only the error.
    if not getattr(ui, "live", True):
        # No live row when the output is piped, and this takes a while: say it once.
        ui.note(f"{label}.")
    with ui.activity(label) as row:
        try:
            _discard(staging)
            if seeded:
                try:
                    try:
                        source = Path(seeded).expanduser()
                    except RuntimeError as exc:  # `~someone` with no such user
                        raise _Unreadable(f"{seeded}: {exc}") from exc
                    if source.is_dir():
                        raise _Unreadable(f"{source} is a directory, not a release archive.")
                    actual = _copy_with_digest(source, part, need.hashtype)
                except _Unreadable as exc:
                    raise TTError(
                        f"tt cannot read the archive {ARCHIVE_ENV} names.",
                        why=str(exc),
                        next_step=f"Point it at a downloaded {asset} this user can read.",
                        exit_code=ExitCode.CONFIG,
                        reason="bio.compiler.bad_archive_path",
                    ) from exc
            else:

                def progress(done: int, total: int | None) -> None:
                    of = f" of {_megabytes(total)}" if total else ""
                    row.set(f"{label}, {_megabytes(done)}{of}")

                _download(url, part, progress, quick=quick)
                actual = _digest(part, need.hashtype)
            if actual != expected.lower():
                raise TTError(
                    f"The SFPI {need.version} archive is not the one tt-bio's ttnn wheel names.",
                    why=f"{seeded if seeded else url}: {need.hashtype} is {actual}, the "
                    f"wheel expects {expected}.",
                    next_step=(
                        f"Replace that file with a fresh download of {url}, or unset "
                        f"{ARCHIVE_ENV} so tt downloads it."
                        if seeded
                        else f"Run `{REPAIR_COMMAND}` to fetch it again. If it repeats, "
                        "report it with `tt report issue`."
                    ),
                    exit_code=ExitCode.TOOL_FAILED,
                    reason="bio.compiler.checksum_mismatch",
                    details={"required": need.version, "expected": expected, "actual": actual},
                )
            size = part.stat().st_size
            row.set(f"Unpacking the compiler tt-bio needs (SFPI {need.version})")
            try:
                _unpack(part, staging)
            except tarfile.TarError as exc:
                raise TTError(
                    f"The SFPI {need.version} archive could not be unpacked.",
                    why=str(exc),
                    next_step=(
                        "This Python was built without the lzma module the archive needs. "
                        "Reinstall tt with one that has it."
                        if "lzma" in str(exc)
                        else "It matched its hash, so the release itself holds something "
                        "tt will not unpack. Report it with `tt report issue`."
                    ),
                    exit_code=ExitCode.TOOL_FAILED,
                    reason="bio.compiler.bad_archive",
                ) from exc
            if not has_compiler(staging / "sfpi"):
                raise TTError(
                    f"The SFPI {need.version} archive does not contain the compiler.",
                    why=f"It matched its hash and unpacked, but there is no sfpi/{_GXX} inside.",
                    next_step="Report this with `tt report issue`.",
                    exit_code=ExitCode.TOOL_FAILED,
                    reason="bio.compiler.unexpected_layout",
                )
            files, unpacked = _census(staging / "sfpi")
            # Whatever is at the final name is being replaced on request, or is the
            # wreckage of an interrupted run. The links that point at it keep their
            # path, so who uses it carries over, written before the copy is published.
            _write_users(staging, _users(final))
            # Last, because it is what says the copy is whole.
            (staging / _VERIFIED).write_text(
                f"{actual}  {asset}\nfiles {files}\nbytes {unpacked}\n", encoding="utf-8"
            )
            _publish(home, staging, final)
        except OSError as exc:
            raise TTError(
                f"tt could not store the compiler tt-bio needs (SFPI {need.version}).",
                why=str(exc),
                next_step=f"Check free space and permissions under {home}, then run "
                f"`{REPAIR_COMMAND}`.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="bio.compiler.unpack_failed",
            ) from exc
        finally:
            _discard(staging)
            _discard(part)
    fetched = f"from {seeded}" if seeded else f"{_megabytes(size)} download"
    return (final / "sfpi").resolve(), fetched


def _users(home: Path) -> list[Path]:
    """The `runtime/sfpi` links recorded for tt's copy at `home` that still point into it."""
    try:
        lines = (home / _USERS).read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    live = []
    try:
        base = home.resolve()
    except (OSError, RuntimeError):
        return []
    for line in filter(None, (text.strip() for text in lines)):
        link = Path(line)
        try:
            if link.is_symlink() and base in link.resolve().parents:
                live.append(link)
        except (OSError, RuntimeError, ValueError):
            continue
    return live


def _write_users(home: Path, users: list[Path]) -> None:
    """Best effort, and all or nothing: written beside the file and renamed over it,
    so a full disk leaves the old record rather than an empty one.

    A link missing from the record is added again by the next run through it
    (`_tidy`). Until then its copy can be pruned when no other link points
    at it, which costs that environment a re-download, or a stopped run when it
    is not tt's own tt-bio.
    """
    fresh = home / f"{_USERS}.new"
    try:
        fresh.write_text(
            "".join(f"{user}\n" for user in dict.fromkeys(users)), encoding="utf-8"
        )
        os.replace(fresh, home / _USERS)
    except OSError:
        with contextlib.suppress(OSError):
            fresh.unlink(missing_ok=True)


def _tidy(paths: Paths, home: Path, binary: Path | str, *, sweep: bool = False) -> None:
    """Housekeeping on the way past a copy that is already in place.

    Makes sure the link in the environment of `binary` is in the record of who
    uses the copy at `home`. A link tt made is recorded when it is made; this
    catches the others: one made by hand (as tt's own advice suggests when it may
    not write there), and one whose record was lost. With `sweep` it also removes
    what a killed fetch left beside the copy, which nothing else would until the
    pin moves.

    Never in the way: skipped when another run holds the lock (the next run
    through here does it), and no failure here is the run's problem.
    """
    try:
        root = ttnn_root(binary)
        link = root / "runtime" / "sfpi" if root is not None else None
        recorded = link is None or link in _users(home)
        if recorded and not sweep:
            return
        with _locked(paths, None, wait=False) as held:
            if not held:
                return
            if not recorded:
                _write_users(home, [*_users(home), link])
            if sweep:
                _sweep(compilers_dir(paths))
    except (TTError, OSError, ValueError, RuntimeError):
        return


def _point(root: Path, target: Path) -> None:
    """Make `ttnn/runtime/sfpi` a link to `target`, replacing any link already there.

    Called with the lock held, so the temporary name cannot belong to a live run.
    """
    runtime = root / "runtime"
    link = runtime / "sfpi"
    fresh = runtime / ".sfpi.new"
    in_the_way = link.is_dir() and not link.is_symlink()
    try:
        runtime.mkdir(parents=True, exist_ok=True)
        if in_the_way:
            # A real directory with no compiler in it (one with a compiler never
            # gets here). Empty, it is in the way and goes; otherwise it is
            # someone's, and rmdir says so.
            link.rmdir()
            in_the_way = False
        fresh.unlink(missing_ok=True)
        fresh.symlink_to(target, target_is_directory=True)
        os.replace(fresh, link)  # atomic: a run starting now sees the old link or the new
    except OSError as exc:
        with contextlib.suppress(OSError):
            fresh.unlink(missing_ok=True)
        if in_the_way:
            # Linking by hand would put the link inside that directory.
            next_step = (
                f"There is a directory at {link} with something in it and no compiler. "
                f"Move it aside, then run `{REPAIR_COMMAND}`."
            )
        else:
            next_step = (
                f"Make {runtime} writable by this user and run `{REPAIR_COMMAND}`, or make "
                f"the link as a user who may write there: ln -sfn {target} {link}"
            )
        raise TTError(
            "tt could not link the compiler into tt-bio's environment.",
            why=str(exc),
            next_step=next_step,
            exit_code=ExitCode.TOOL_FAILED,
            reason="bio.compiler.link_failed",
        ) from exc
    home = target.parent
    _write_users(home, [*_users(home), link])


def _prune(paths: Paths, keep: str) -> None:
    """Drop tt's copies no environment compiles with any more; each is ~490 MB.

    "No environment" is read from the links recorded for each copy, so a second
    tt-bio someone uses through `TT_TOOL_BIN_TT_BIO`, needing another release,
    keeps its copy. Only directories named like a copy of tt's are looked at.
    """
    home = compilers_dir(paths)
    for entry in home.glob("sfpi-*"):
        version = entry.name.removeprefix("sfpi-")
        if entry.is_symlink() or not entry.is_dir() or version == keep:
            continue
        if _VERSION_RE.match(version) and not _users(entry):
            with contextlib.suppress(OSError):
                _retire(home, entry)


def _recently_failed(paths: Paths) -> bool:
    try:
        age = time.time() - (compilers_dir(paths) / _FAILED).stat().st_mtime
    except OSError:
        return False
    return 0 <= age < _RETRY_AFTER


def _remember_failure(paths: Paths) -> None:
    with contextlib.suppress(OSError):
        home = compilers_dir(paths)
        home.mkdir(parents=True, exist_ok=True)
        (home / _FAILED).write_text("")


def _forget_failure(paths: Paths) -> None:
    with contextlib.suppress(OSError):
        (compilers_dir(paths) / _FAILED).unlink(missing_ok=True)


def _mismatch(state: State, need: Required, *, next_step: str, reason: str) -> TTError:
    kernels = f"tt-bio's kernels need the SFPI {need.version} compiler"
    linked = (
        "ttnn's prebuilt kernel objects link only with the compiler release they were made with"
    )
    where = f" ({state.path})" if state.path else ""
    if state.version:
        what = f"{kernels}, and a run would use SFPI {state.version}{where}."
        why = f"{linked}, so the run would stop inside the compiler."
    elif state.source == "missing":
        what = f"{kernels}, and there is no compiler where ttnn looks for one."
        why = f"{linked}, and with none the run stops when it builds them."
    elif state.source == "private":
        what = f"{kernels}, and tt's own copy of it is incomplete{where}."
        why = "It was not unpacked to the end, so a run would most likely stop inside it."
    else:
        what = f"{kernels}, and a run would use one that does not state its version{where}."
        why = f"{linked}. tt cannot tell whether this one is that release."
    return TTError(
        what,
        why=why,
        next_step=next_step,
        exit_code=ExitCode.TOOL_FAILED,
        reason=reason,
        details={
            "required": need.version,
            "found": state.version,
            "source": state.source,
            "path": str(state.path) if state.path else None,
        },
    )


def in_a_line(err: TTError, state: State | None = None) -> str:
    """A failure to set the compiler up as one line, for a caller that says it and
    carries on (an update, a download step, the notebook). With the `state` a run
    would find, it adds whether folds work meanwhile."""
    parts = [part.strip() for part in (err.what, err.why, err.next_step) if part and part.strip()]
    line = " ".join(part if part.endswith((".", "!", "?")) else f"{part}." for part in parts)
    if state is not None and state.source == "system" and (state.ok or state.unverified):
        line += " Until then folds use the system compiler, which `tt update` can change."
    return line


def _fallback_note(state: State, err: TTError) -> str:
    have = f"SFPI {state.version}" if state.version else "compiler (it does not state its version)"
    why = (err.why or err.what).strip()
    if not why.endswith((".", "!", "?")):
        why += "."
    return (
        f"Using the system {have} for this run, because tt could not set up its own "
        f"copy. {why} `tt update` can change the system one; `{REPAIR_COMMAND}` tries "
        "again and says what it needs."
    )


def ensure(
    paths: Paths,
    binary: Path | str,
    *,
    ui: Any,
    offline: bool = False,
    explicit: bool = False,
    force: bool = False,
    ahead: bool = False,
) -> State:
    """Make sure a device open will find the compiler its kernels need.

    The common case costs a few stats and two small reads, because the link is
    already right. Otherwise the release is fetched once (hash-checked) and linked;
    a reinstalled tt-bio only needs the link again. Raises TTError, short and with
    the way out, when the run would stop inside the compiler.

    `explicit` is `tt bio install-deps`: the user asked, so tt also links into an
    environment it did not install, looks the copy over properly (`intact`) and
    reports a failure to privatise instead of falling back. `force` fetches the
    release again whatever is there.

    A run whose compiler works today (the system package is the right release) is
    not held up for tt's own copy: tt does not queue behind another fetch, gives
    up quickly on a server that does not answer, and after a failure says so,
    runs on the system one and leaves it for some hours.

    `ahead` is a caller setting things up ahead of a run rather than standing in
    front of one (`tt update`, `preflight --download`): it waits as long as it
    takes, and a failure is raised for the caller to report, since there is no
    run to carry on with. Unlike `explicit` it changes only what a run would.
    """
    state = inspect(paths, binary)
    if not state.known:
        return state
    if state.safe and not force:
        if state.source != "private":
            return state
        home = state.path.parent
        if not explicit or intact(home):
            _tidy(paths, home, binary, sweep=explicit)
            return state
    root = ttnn_root(binary)
    need = required(root) if root is not None else None
    if root is None or need is None:  # changed underneath us; nothing to check
        return State("unknown", why="tt-bio's environment changed while tt was reading it")

    if state.source == "bundled":
        # A compiler in a real directory inside the ttnn package: ttnn uses it
        # whatever tt links elsewhere, and it is not tt's to delete.
        if state.ok or state.unverified:
            return state
        raise _mismatch(
            state,
            need,
            next_step=f"Remove that directory, then run `{REPAIR_COMMAND}`.",
            reason="bio.compiler.bundled_mismatch",
        )

    if not explicit:
        if state.source == "linked" and state.unverified:
            return state  # someone's own link to a compiler: theirs to vouch for
        if not managed(paths, binary):
            # Not the tt-bio tt installed. What is in it is its owner's choice, so
            # tt reports and changes nothing until asked.
            if state.ok:
                return state
            if state.unverified:
                ui.note(
                    f"The system compiler ({state.path}) does not state its version, so tt "
                    f"has not checked it against the SFPI {need.version} tt-bio needs. "
                    f"`{REPAIR_COMMAND}` links tt's own copy into this environment."
                )
                return state
            raise _mismatch(
                state,
                need,
                next_step=f"`{REPAIR_COMMAND}` links tt's own copy of SFPI {need.version} "
                "into that environment. tt has not changed it, because this tt-bio is "
                f"not the one tt installed. (`{CHECK_ENV}=off` runs it as it is.)",
                reason="bio.compiler.unmanaged_mismatch",
            )

    # As far as tt can tell the run works on what is there, so tt's own copy is an
    # improvement to make on the way past, not something to make the run wait for.
    works = state.ok or state.unverified
    quick = works and not explicit and not ahead
    if quick and _recently_failed(paths):
        return state
    try:
        with _locked(paths, ui, wait=not quick) as held:
            if not held:
                return state
            home = compilers_dir(paths)
            final = private_dir(paths, need.version)
            _recover(home, final)
            _sweep(home)
            # Decided under the lock, so a run that waited for another one's repair
            # finds it done. Fetch again when asked to, or when asked to look and
            # the copy with its marker turns out to have lost part of itself.
            again = force or (explicit and _whole(final) and not intact(final))
            target, fetched = _fetch(
                paths, need, ui=ui, offline=offline, force=again, quick=quick
            )
            _point(root, target)
            after = inspect(paths, binary)
            if after.known and not after.safe:
                raise _mismatch(
                    after,
                    need,
                    next_step=f"Report this with `tt report issue`: tt linked its copy at "
                    f"{root / 'runtime' / 'sfpi'} and ttnn would still not use it.",
                    reason="bio.compiler.not_in_effect",
                )
            _forget_failure(paths)
            if fetched:
                ui.milestone(
                    f"Compiler for tt-bio's kernels in place (SFPI {need.version}, {fetched})"
                )
            _prune(paths, need.version)
    except (TTError, OSError, ValueError, RuntimeError) as exc:
        # Anything the file system can throw is a failure to set the copy up, the
        # same as a download that failed, and is treated the same.
        err = exc if isinstance(exc, TTError) else _store_error(compilers_dir(paths), exc)
        if explicit or ahead or not works:
            if err is exc:
                raise
            raise err from exc
        # The system package works today; only the protection from `tt update` is
        # missing. Say so and carry on. Trying again offline costs nothing, so only
        # a try that could have waited on the network is remembered.
        if err.reason != "bio.compiler.offline_uncached":
            _remember_failure(paths)
        ui.note(_fallback_note(state, err))
        return state
    return after

