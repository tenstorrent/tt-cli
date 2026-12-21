# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Model downloads via huggingface_hub, honoring tt config and --offline."""

from __future__ import annotations

import configparser
import contextlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from ..config.store import ConfigStore
from ..errors import ExitCode, TTError
from ..models.model import ModelInfo


# Model types whose containers fetch their own weights and ignore the host HF
# cache: STT (audio) and TTS. Their hf_model_repo is a real Hub repo, so the
# cache can be populated — it just is not what the server reads.
_CONTAINER_FETCHED_TYPES = frozenset({"audio", "text_to_speech"})


def has_hub_weights(model: ModelInfo) -> bool:
    """Whether the model has weights on the Hub at all.

    Forge CNNs carry a bare label as their hf_model_repo ("resnet-50", "vit")
    instead of an org/name repo: their weights ship inside the container image,
    so there is nothing to download and no cache to miss.
    """
    return "/" in model.hf_repo


def uses_host_weight_cache(model: ModelInfo) -> bool:
    """Whether the inference server reads this model's weights from the host
    HuggingFace cache — i.e. whether populating that cache helps at all."""
    return has_hub_weights(model) and model.model_type not in _CONTAINER_FETCHED_TYPES


def hf_home_dir(config: ConfigStore) -> Path:
    """The HF cache root, with HF_HOME semantics (hub cache lives at <root>/hub):
    config override → HF_HOME env → ~/.cache/huggingface.

    This single resolution is shared by `tt model pull` (write side) and
    `tt serve` (run.py --host-hf-cache mount side) so both always agree on one
    cache and the inference server never re-downloads pulled weights.
    Limitation: an HF_HUB_CACHE env pointing outside HF_HOME is honored by
    huggingface_hub but cannot be expressed to run.py, which only takes a root."""
    configured = str(config.get("paths.hf_model_cache_directory") or "").strip()
    if configured:
        return Path(configured).expanduser()
    env_home = os.environ.get("HF_HOME", "").strip()
    if env_home:
        return Path(env_home).expanduser()
    return Path.home() / ".cache" / "huggingface"


# Where `tt model login` keeps the Hugging Face token when tt's secrets store is set
# up: one key for every tool tt runs, outside any application's prefix.
HF_TOKEN_SECRET = "huggingface/token"


def hf_secrets_manager(config: ConfigStore | None):
    """tt's secrets store when tt holds its keys, else None. Checking the key files
    costs no network call, so a machine without a store pays nothing per lookup."""
    paths = getattr(config, "paths", None)
    if paths is None:
        return None
    from ..secrets import SecretsManager
    from ..tools.runner import Runner

    manager = SecretsManager(paths, config, Runner(sudo_command="", log_dir=paths.logs_dir))
    return manager if manager.has_keys() else None


def stored_hf_token(config: ConfigStore | None) -> str | None:
    """The token `tt model login` put in tt's secrets store, or None. A store that is
    stopped or unreachable reads as no token: the lookup must never fail a pull."""
    manager = hf_secrets_manager(config)
    if manager is None:
        return None
    try:
        value = manager.get(HF_TOKEN_SECRET)
    except Exception:  # noqa: BLE001 - any store trouble means "not from here"
        return None
    return (value or "").strip() or None


def hf_whoami(token: str) -> str:
    """The Hub account a token belongs to. A token the Hub refuses is a TTError, so
    nothing stores a token that can't be used."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    try:
        info = HfApi(token=token).whoami()
    except HfHubHTTPError as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            raise TTError(
                "Hugging Face refused that token.",
                why="The Hub doesn't recognise it: it may be mistyped, revoked or expired.",
                next_step="Create a read token at https://huggingface.co/settings/tokens and "
                "log in again.",
                exit_code=ExitCode.USAGE,
                reason="model.login.token_invalid",
            ) from None
        raise TTError(
            "Could not check the token with the Hugging Face Hub.",
            why=f"The Hub answered HTTP {status}." if status else None,
            next_step="Check the connection and try again.",
            exit_code=ExitCode.ERROR,
            reason="model.login.unreachable",
        ) from None
    except OSError as exc:
        raise TTError(
            "Could not reach the Hugging Face Hub to check the token.",
            why=type(exc).__name__,
            next_step="Check the connection and try again.",
            exit_code=ExitCode.ERROR,
            reason="model.login.unreachable",
        ) from None
    return str((info or {}).get("name") or "")


def store_hf_token(config: ConfigStore, token: str) -> str:
    """Check the token with the Hub and keep it in tt's secrets store, where every
    tt pull and serve finds it (hf_token). Returns the Hub account name. Needs a
    store tt holds the keys for (hf_secrets_manager); TTError otherwise."""
    token = token.strip()
    if not token:
        raise TTError(
            "No token was given.",
            next_step="Pass the token, or run `tt model login` at a terminal to be prompted.",
            exit_code=ExitCode.USAGE,
            reason="model.login.token_empty",
        )
    manager = hf_secrets_manager(config)
    if manager is None:
        raise TTError(
            "tt's secrets store isn't set up, so tt has nowhere safe to keep the token.",
            next_step="Run `tt secrets init` first, or log in with `hf auth login`, which "
            "keeps the token in a plain file.",
            exit_code=ExitCode.CONFIG,
            reason="model.login.no_store",
        )
    name = hf_whoami(token)
    manager.put(HF_TOKEN_SECRET, token)
    return name


@dataclass(frozen=True)
class HfLogin:
    """What `tt model login` did with a token: the Hub account it belongs to, where it
    was kept ("tt-secrets" or "hf-login", hf_token's source names), the login file it
    was written to (hf-login only), and why tt secrets couldn't keep it, when it was
    there and failed."""

    account: str
    stored_in: str
    file: Path | None = None
    store_error: str | None = None
    removed_file: Path | None = None  # tt's earlier fallback file, once tt secrets kept it


def _store_error(exc: BaseException) -> str:
    """One line on why tt secrets failed, for the user. A TTError's own words; for
    anything else only its type, since its text is not ours to vouch for."""
    if isinstance(exc, TTError):
        return " ".join(str(part).strip() for part in (exc.what, exc.why) if part)
    return type(exc).__name__


def login_hf_token(config: ConfigStore, token: str) -> HfLogin:
    """Check the token with the Hub and keep it: in tt's secrets store when that works,
    else in Hugging Face's own login file, as `hf auth login` would.

    The fallback covers a store that isn't set up and one that is down, sealed,
    unreachable or refusing writes, so a broken store never leaves a valid token
    unusable. A token the Hub refuses is not kept anywhere."""
    token = token.strip()
    if not token:
        raise TTError(
            "No token was given.",
            next_step="Pass the token, or run `tt model login` at a terminal to be prompted.",
            exit_code=ExitCode.USAGE,
            reason="model.login.token_empty",
        )
    name = hf_whoami(token)
    store_error = None
    manager = hf_secrets_manager(config)
    if manager is not None:
        try:
            manager.put(HF_TOKEN_SECRET, token)
        except Exception as exc:  # noqa: BLE001 - any store trouble: keep it where HF would
            store_error = _store_error(exc)
        else:
            return HfLogin(name, "tt-secrets", removed_file=_forget_fallback_file(config))
    path = _write_hf_login_file(config, token)
    _remember_fallback_file(config, path)
    return HfLogin(name, "hf-login", file=path, store_error=store_error)


# tt notes the login file its fallback wrote, so that this login, the newest, wins
# over an older token still in tt secrets once the store answers again, and so that
# `tt model logout` and the next login that reaches tt secrets can remove the file.
# The note holds the file's path and stat, never the token: a file someone rewrote
# since (`hf auth login`) no longer matches and is left alone.
def _fallback_note(config: ConfigStore | None) -> Path | None:
    paths = getattr(config, "paths", None)
    return None if paths is None else Path(paths.data_dir) / "hf-login-fallback.json"


def _remember_fallback_file(config: ConfigStore, path: Path) -> None:
    note = _fallback_note(config)
    if note is None:
        return
    try:
        st = path.stat()
        note.parent.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps(
            {"path": str(path.absolute()), "mtime_ns": st.st_mtime_ns, "ino": st.st_ino}
        ))
    except OSError:  # the token is kept and usable; only the precedence note is lost
        pass


def fallback_login_file(config: ConfigStore | None) -> Path | None:
    """The login file `tt model login` wrote when tt secrets failed, while it still
    holds what tt wrote there, else None."""
    note = _fallback_note(config)
    if note is None:
        return None
    try:
        record = json.loads(note.read_text())
        path = Path(record["path"])
        st = path.stat()
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if (st.st_mtime_ns, st.st_ino) != (record.get("mtime_ns"), record.get("ino")):
        return None
    return path


def _forget_fallback_file(config: ConfigStore | None) -> Path | None:
    """Remove tt's fallback login file, if it is still tt's, and the note. Returns the
    file removed, or None. A file that won't go keeps its note."""
    path = fallback_login_file(config)
    removed = None
    if path is not None:
        try:
            path.unlink()
            removed = path
        except FileNotFoundError:
            pass
        except OSError:
            return None
    note = _fallback_note(config)
    if note is not None:
        with contextlib.suppress(OSError):
            note.unlink()
    return removed


def _write_hf_login_file(config: ConfigStore, token: str) -> Path:
    """Write the token where hf_token's "hf-login" source reads it (HF_TOKEN_PATH, else
    <hf_home>/token), owner-only, replacing the file in one step. Returns the path.

    The temporary file gets a fresh random name, created 0600 with O_EXCL (mkstemp),
    so nothing left over or planted next to the token can widen its mode or redirect
    the write. A file that can't be written is a TTError, with no temporary file left."""
    import tempfile

    configured = os.environ.get("HF_TOKEN_PATH", "").strip()
    path = Path(configured).expanduser() if configured else hf_home_dir(config) / "token"
    tmp = None
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
        with os.fdopen(fd, "w") as f:
            f.write(token)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except OSError as exc:
        if tmp is not None:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
        raise TTError(
            f"Could not write the Hugging Face login file {path}.",
            why=exc.strerror or type(exc).__name__,
            next_step="Check `tt secrets status`, or set HF_TOKEN_PATH to a writable file.",
            exit_code=ExitCode.ERROR,
            reason="model.login.not_kept",
        ) from None
    return path


@dataclass(frozen=True)
class HfLogout:
    """What `tt model logout` removed: the token in tt secrets, the login file tt's
    fallback wrote, why tt secrets couldn't be checked (when tt removed the file but
    the store failed), and a Hugging Face login file tt didn't write and left alone."""

    removed_secret: bool
    removed_file: Path | None = None
    store_error: str | None = None
    other_file: Path | None = None


def logout_hf_token(config: ConfigStore) -> HfLogout:
    """Remove every Hugging Face token `tt model login` kept: the one in tt secrets and
    the login file it wrote when tt secrets failed. A store that fails is a TTError
    unless the file was removed, so a logout while the store is down still works."""
    removed_file = _forget_fallback_file(config)
    removed_secret = False
    store_error = None
    manager = hf_secrets_manager(config)
    if manager is not None:
        try:
            if manager.exists(HF_TOKEN_SECRET):
                manager.delete(HF_TOKEN_SECRET)
                removed_secret = True
        except Exception as exc:  # noqa: BLE001 - reported, unless nothing was removed
            if removed_file is None:
                raise
            store_error = _store_error(exc)
    other_file = None
    if not removed_secret and removed_file is None:
        other_file = _hf_login_file(config)
    return HfLogout(removed_secret, removed_file, store_error, other_file)


def _hf_login_file(config: ConfigStore | None) -> Path | None:
    """The Hugging Face login file hf_token would read ("hf-login"), when one holds a
    token."""
    candidates = []
    token_path = os.environ.get("HF_TOKEN_PATH", "").strip()
    if token_path:
        candidates.append(Path(token_path).expanduser())
    if config is not None:
        candidates.append(hf_home_dir(config) / "token")
    for path in candidates:
        try:
            if path.read_text().strip():
                return path
        except OSError:
            continue
    return None


def hf_token(config: ConfigStore | None) -> tuple[str, str] | None:
    """(token, source) for the Hugging Face token a serving tool should inherit,
    or None. Sources, first wins: the shell's HF_TOKEN ("env"), then the login file
    `tt model login` wrote when tt secrets failed (fallback_login_file, "hf-login"):
    that login is newer than anything left in the store. Then tt's secrets store,
    where `tt model login` keeps it ("tt-secrets", HF_TOKEN_SECRET), then the login
    store written by `hf auth login` / `huggingface-cli login`
    ("hf-login": HF_TOKEN_PATH, else <hf_home>/token). The value itself is never
    printed.

    tt-inference-server reads only the environment variable and getpass-prompts
    for it when it is unset — a prompt that goes to /dev/tty, which a watched
    serve cannot show and the user cannot answer. So tt resolves the token and
    passes it down (backends/serving/inference_server.py:_env)."""
    env_token = os.environ.get("HF_TOKEN", "").strip()
    if env_token:
        return env_token, "env"
    fallback = fallback_login_file(config)  # a newer login than anything in tt secrets
    if fallback is not None:
        with contextlib.suppress(OSError):
            stored = fallback.read_text().strip()
            if stored:
                return stored, "hf-login"
    secret = stored_hf_token(config)
    if secret:
        return secret, "tt-secrets"
    path = _hf_login_file(config)
    if path is not None:
        with contextlib.suppress(OSError):
            return path.read_text().strip(), "hf-login"
    return None


def hf_stored_tokens_path(config: ConfigStore) -> Path:
    """Where huggingface_hub keeps its named tokens: `stored_tokens`, next to the
    active token file (HF_TOKEN_PATH, else <hf_home>/token)."""
    token_path = os.environ.get("HF_TOKEN_PATH", "").strip()
    if token_path:
        return Path(token_path).expanduser().parent / "stored_tokens"
    return hf_home_dir(config) / "stored_tokens"


def unparseable_stored_tokens(config: ConfigStore) -> Path | None:
    """The stored-tokens file when it exists and huggingface_hub cannot parse it,
    else None.

    huggingface_hub reads the file with configparser on every login and logs the
    parser's error when that fails. configparser quotes the offending lines in the
    message, so a file that is not an INI document (a bare token copied over it, a
    truncated write) has its contents printed to the terminal, token included.
    Callers check here first and stop before handing the terminal to a login.

    The exception is deliberately discarded: its text is the leak.
    """
    path = hf_stored_tokens_path(config)
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError) as exc:
        # Missing or unreadable is the tool's to report; undecodable is not INI.
        return path if isinstance(exc, UnicodeDecodeError) else None
    try:
        configparser.ConfigParser().read_string(text)
    except configparser.Error:
        return path
    return None


def hf_cache_dir(config: ConfigStore) -> str | None:
    """snapshot_download cache_dir for the resolved root; None defers to HF's
    own defaults/env when nothing is configured (identical outcome, but keeps
    HF_HUB_CACHE-style env overrides working for pull)."""
    configured = str(config.get("paths.hf_model_cache_directory") or "").strip()
    if not configured:
        return None
    return str(hf_home_dir(config) / "hub")


def cached_weights(hf_repo: str, config: ConfigStore) -> tuple[list[str], int]:
    """Revision hashes and total on-disk bytes for `hf_repo` in the resolved cache.

    ([], 0) when the repo is not cached, the cache does not exist, or it cannot be
    scanned — reporting "nothing to reclaim" is always safe for a caller that is
    about to delete, and `tt model rm` must not fail because of a cache hiccup."""
    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound
    except ImportError:  # pragma: no cover - hard dependency
        return [], 0
    try:
        info = scan_cache_dir(cache_dir=hf_cache_dir(config))
    except (CacheNotFound, OSError, ValueError):
        return [], 0
    wanted = hf_repo.lower()
    for repo in info.repos:
        if repo.repo_type == "model" and repo.repo_id.lower() == wanted:
            return [rev.commit_hash for rev in repo.revisions], repo.size_on_disk
    return [], 0


def cached_sizes(config: ConfigStore) -> dict[str, int]:
    """{lowercased repo id: bytes on disk} for every model in the resolved cache.

    One scan for a whole listing, mirroring catalog.scan_hf_cache(): calling
    cached_weights() per model would re-walk the cache each time (~18 ms per scan
    here, so O(N) on a bundle listing). Empty when the cache is missing or
    unreadable — "nothing cached" is always a safe answer."""
    try:
        from huggingface_hub import scan_cache_dir
        from huggingface_hub.errors import CacheNotFound
    except ImportError:  # pragma: no cover - hard dependency
        return {}
    try:
        info = scan_cache_dir(cache_dir=hf_cache_dir(config))
    except (CacheNotFound, OSError, ValueError):
        return {}
    return {
        repo.repo_id.lower(): repo.size_on_disk
        for repo in info.repos
        if repo.repo_type == "model"
    }


def delete_cached_weights(hf_repo: str, config: ConfigStore) -> int:
    """Delete every cached revision of `hf_repo`; returns the bytes reclaimed.

    Goes through huggingface_hub's own delete_revisions strategy rather than
    rmtree: the cache is content-addressed with blobs shared between revisions,
    so only the library knows what is actually safe to unlink."""
    revisions, _ = cached_weights(hf_repo, config)
    if not revisions:
        return 0
    from huggingface_hub import scan_cache_dir

    strategy = scan_cache_dir(cache_dir=hf_cache_dir(config)).delete_revisions(*revisions)
    freed = int(strategy.expected_freed_size)
    try:
        strategy.execute()
    except OSError as exc:
        raise TTError(
            f"Could not delete cached weights for {hf_repo}.",
            why=str(exc),
            next_step="Check permissions on the HF cache, or delete the repo "
            "directory by hand.",
            exit_code=ExitCode.NEEDS_SUDO if isinstance(exc, PermissionError) else ExitCode.ERROR,
        ) from exc
    return freed


def _snapshot_download_with_xet_fallback(kwargs: dict, output) -> str:
    """snapshot_download, retried once over plain HTTP if the Xet chunk backend
    fails. Seen on hardware (2026-07-20, hf-xet 1.5.2, meta-llama/Llama-3.1-8B):
    'Task error: Unable to parse string as hex hash value' at ~9MB in, while
    HF_HUB_DISABLE_XET=1 downloads the same repo fine."""
    import importlib.util

    import huggingface_hub
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError

    def xet_active() -> bool:  # mirrors hub's is_xet_available (not public API)
        if getattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", False):
            return False
        return importlib.util.find_spec("hf_xet") is not None

    try:
        return snapshot_download(**kwargs)
    except (GatedRepoError, LocalEntryNotFoundError):
        raise  # real answers, not transport trouble — no point retrying
    except Exception as exc:
        if kwargs.get("local_files_only") or not xet_active():
            raise
        if output is not None:
            reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
            output.warn(
                f"download via the Xet backend failed ({reason}); "
                "retrying over plain HTTP (HF_HUB_DISABLE_XET=1) …"
            )
        # is_xet_available() reads this constant at call time; the env var only
        # matters to child processes but is set for consistency.
        huggingface_hub.constants.HF_HUB_DISABLE_XET = True
        os.environ["HF_HUB_DISABLE_XET"] = "1"
        return snapshot_download(**kwargs)


def _honor_output_mode(output) -> None:
    """huggingface_hub draws its own tqdm bars straight to stderr, outside
    OutputManager — so `--quiet` and `--json` did not silence them. Suppress them
    in those modes (a `tt model pull --json` must emit one JSON document and
    nothing else). Only ever disables: re-enabling would clobber a user's own
    HF_HUB_DISABLE_PROGRESS_BARS, and the interactive default is left untouched
    because a live download bar genuinely earns its space.
    """
    if output is None or not (output.quiet or output.json_mode):
        return
    try:
        from huggingface_hub.utils import disable_progress_bars

        disable_progress_bars()
    except Exception:  # pragma: no cover - never fail a pull over cosmetics
        pass


@contextlib.contextmanager
def container_readable_umask() -> Iterator[None]:
    """Create files world-readable for the duration.

    The inference server bind-mounts weights from the host cache into a container
    running as uid 1000, which a restrictive umask (e.g. 007) locks out."""
    previous = os.umask(0o022)
    try:
        yield
    finally:
        os.umask(previous)


@contextlib.contextmanager
def _shared_blobs_disabled() -> Iterator[None]:
    """Keep downloads in the repo's own blobs/: huggingface_hub 1.32+ links them
    into a cache-wide store that a bind mount of the repo cannot reach."""
    from huggingface_hub import constants

    previous = getattr(constants, "HF_HUB_DISABLE_SHARED_BLOBS", False)
    constants.HF_HUB_DISABLE_SHARED_BLOBS = True
    try:
        yield
    finally:
        constants.HF_HUB_DISABLE_SHARED_BLOBS = previous


def download_weights(
    model: ModelInfo, config: ConfigStore, *, offline: bool = False, output=None
) -> Path:
    from huggingface_hub.errors import GatedRepoError, LocalEntryNotFoundError

    _honor_output_mode(output)
    kwargs = dict(
        repo_id=model.hf_repo,
        cache_dir=hf_cache_dir(config),
        local_files_only=offline,
        # skip the torch-format duplicates of the weights, matching the
        # inference server's own `hf download --exclude original/**` — for
        # Llama-class repos this halves the download.
        ignore_patterns=["original/*"],
        # huggingface_hub finds HF_TOKEN and its own login file by itself, but not
        # tt's secrets store.
        token=(hf_token(config) or (None,))[0],
    )
    try:
        # pulled weights are served from the same cache, so they must be mountable
        with container_readable_umask(), _shared_blobs_disabled():
            path = _snapshot_download_with_xet_fallback(kwargs, output)
    except LocalEntryNotFoundError as exc:
        raise TTError(
            f"Model {model.name} ({model.hf_repo}) is not in the local cache.",
            why="--offline forbids downloading it."
            if offline
            else "Download failed and no cached copy exists.",
            next_step=f"Run `tt model pull {model.name}` on a connected machine first.",
            exit_code=ExitCode.OFFLINE,
            reason="model.pull.not_cached",
        ) from exc
    except GatedRepoError as exc:
        raise TTError(
            f"Model {model.name} is gated on HuggingFace.",
            why=str(exc).splitlines()[0] if str(exc) else None,
            next_step=f"Accept the license at https://huggingface.co/{model.hf_repo} "
            "and log in with `hf auth login`.",
            exit_code=ExitCode.ERROR,
            reason="model.pull.gated",
        ) from exc
    except Exception as exc:  # huggingface_hub raises a zoo of network errors
        raise TTError(
            f"Failed to download {model.name} ({model.hf_repo}).",
            why=str(exc).splitlines()[0] if str(exc) else None,
            next_step="Check connectivity and `hf auth whoami`, then retry.",
            exit_code=ExitCode.ERROR,
            reason="model.pull.download_failed",
        ) from exc
    return Path(path)
