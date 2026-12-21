# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Community tt-model bundles published as Hugging Face repos.

tt-model-manager publishes bundles as HF model repos. Which of them the community
listing shows comes from a curated file (see _listed_repos), plus the copies
tt-model-manager's `verify` makes in the Tenstorrent org (see search_verified_copies).

Bundles deliberately do NOT go through ModelCatalog: they share no schema with
the released compat spec (no per-device status, no max_context). `tt model
list` still shows both together, but only by normalizing each into a display
row at render time — see commands/model.py:_catalog_row/_bundle_row — never by
folding a BundleInfo into a ModelInfo.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import re
import warnings
from collections.abc import Iterator
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path

from ..config.paths import get_paths
from ..config.store import ConfigStore
from ..errors import ExitCode, TTError
from . import hub

# Repo tags written by `tt-model push` (see tt_kernel/__init__.py and the push
# command). Tag vocabulary is upstream's, so treat unknown tags as informational
# rather than an error.
CATALOG_TAG = "tt-model-catalog"  # opted into the community catalog
# tt-model-manager's `verify` copies a reviewed bundle into this org. Only Tenstorrent
# can write there, so a repo in it is verified by its id alone, with no Hub request.
VERIFIED_ORG = "Tenstorrent"
# Card key `verify` writes on a copy, naming the bundle it was copied from. Renaming
# it in tt-model-manager (hub.VERIFIED_SOURCE_KEY) silently drops the link here.
VERIFIED_SOURCE_KEY = "tt_verified_source"
BUNDLE_TAG = "tt-model-cache"  # any published bundle
_KIND_TAGS = {
    "tt-model-container": "container",
    "self-contained": "self-contained",
    "thin": "thin",
}
_ENGINE_TAGS = ("vllm-plugin", "vllm", "tt-dit-server", "cohost")
_ENGINE_SUFFIXES = ("-server", "-plugin")


def _is_engine_tag(tag: str) -> bool:
    return tag in _ENGINE_TAGS or tag.endswith(_ENGINE_SUFFIXES)
_SKIP_TAG_PREFIXES = ("region:", "license:", "arxiv:", "dataset:", "base_model:")

# Architecture families only. Recognised rather than inferred by elimination: a
#
# An unrecognised tag is dropped, so a new family belongs here — one line, and
# until then its bundles show an empty arch rather than a wrong one.
_ARCH_TAGS = frozenset({"blackhole", "wormhole_b0", "grayskull"})

# Board/mesh tags: both packaging paths in tt-model-manager write these (cli.py's
# `mesh_topology.lower()`, build.py's `_card_tags`) as a board label optionally
# suffixed with the device count, e.g. "p150x4", "p300x2", "n300".
_HARDWARE_TAG_RE = re.compile(r"^(?P<base>[a-z]\d+)(?:x(?P<mult>[1-9]\d*))?$")

# Chips per board, and the board's chip family — the vocabulary of boards a tag can name.
_BOARD_CHIPS = {"p100": 1, "p150": 1, "n150": 1, "e150": 1, "p300": 2, "n300": 2}
_BOARD_ARCH = {
    "p100": "blackhole",
    "p150": "blackhole",
    "p300": "blackhole",
    "n150": "wormhole_b0",
    "n300": "wormhole_b0",
    "e150": "grayskull",
}

# Catalog device ids that name a board/mesh already covered by the grammar
# above under a different spelling (t3k is run.py's id for 4 n300 boards, see
# inference_server._BOARDS_TO_DEVICE) — resolved before comparing tags so a
# community bundle tagged "n300x4" still matches a detected/explicit --hw t3k.
_DEVICE_ALIASES = {"t3k": "n300x4"}


def is_hardware_tag(tag: str) -> bool:
    """Whether `tag` names a board/mesh we recognise (p150, p300x2, ...) —
    e.g. rejects a plausible-looking but nonexistent card like p250."""
    match = _HARDWARE_TAG_RE.match(tag)
    return bool(match and match.group("base") in _BOARD_CHIPS)


def _hardware_chips(tag: str) -> tuple[str, int] | None:
    """(chip arch, total chip count) for a board/mesh tag, or None if the tag is
    not one of ours — a bare board is one board's worth of chips, "x4" etc. is
    that many boards."""
    match = _HARDWARE_TAG_RE.match(tag)
    if not match:
        return None
    base = match.group("base")
    if base not in _BOARD_CHIPS:
        return None
    mult = int(match.group("mult") or 1)
    return _BOARD_ARCH[base], _BOARD_CHIPS[base] * mult


def _is_multi_board(tag: str) -> bool:
    """Whether `tag` names a mesh of more than one board (the "xN" suffix),
    as opposed to a single card."""
    match = _HARDWARE_TAG_RE.match(tag)
    return bool(match and match.group("mult"))


def hardware_satisfies(bundle_tag: str, target_tag: str) -> bool:
    """Whether a bundle validated for `bundle_tag` can run on `target_tag`.

    Same chip arch, and fewer chips than the target provides — a model
    authored for one p150 (1 blackhole chip) also runs on a p300x2 (4 blackhole
    chips): the board packaging differs but the chip budget is a strict
    superset, so it only uses part of the bigger target.

    An equal chip count needs the identical tag, with one exception: two
    meshes of more than one board (p150x4, p300x2) are fungible whenever
    their chip budget matches, since the fabric doesn't care which board
    contributed each chip — unlike a single card, which is a specific
    product (a p150 is not a p100 just because both are one chip).

    Falls back to an exact string match when either tag is not in our board
    grammar, so an unrecognised tag is still filterable, just not comparable."""
    if bundle_tag == target_tag:
        return True
    bundle_tag = _DEVICE_ALIASES.get(bundle_tag, bundle_tag)
    target_tag = _DEVICE_ALIASES.get(target_tag, target_tag)
    bundle = _hardware_chips(bundle_tag)
    target = _hardware_chips(target_tag)
    if bundle is None or target is None:
        return False
    (bundle_arch, bundle_chips), (target_arch, target_chips) = bundle, target
    if bundle_arch != target_arch or bundle_chips > target_chips:
        return False
    if bundle_chips < target_chips:
        return True
    return _is_multi_board(bundle_tag) and _is_multi_board(target_tag)


def runs_on(bundle: BundleInfo, hardware: str | None) -> bool:
    """Whether `bundle` runs on `hardware` by any of the boards it was validated on
    (see hardware_satisfies). No `hardware` means no filter."""
    return not hardware or any(hardware_satisfies(hw, hardware) for hw in bundle.hardware)


def drop_superseded_hardware(profiles: dict[str, object]) -> list[str]:
    """Tags to keep from `profiles` (tag -> whatever actually differs about
    running there, e.g. (max_context, impl_id)) — the model-manager
    convention: a profile already runs on any bigger board of the same chip
    arch, using only part of it, so a bigger tag is redundant once a smaller
    one already gives the identical result. Tags outside the board/mesh
    grammar (t3k, galaxy, ...) have no chip count to compare and always stay."""
    chips = {tag: _hardware_chips(tag) for tag in profiles}

    def superseded(tag: str) -> bool:
        hw = chips[tag]
        if hw is None:
            return False
        arch, count = hw
        return any(
            chips[other] is not None
            and chips[other][0] == arch
            and chips[other][1] < count
            and profiles[other] == profiles[tag]
            for other in profiles
            if other != tag
        )

    return sorted(tag for tag in profiles if not superseded(tag))


@dataclass(frozen=True)
class BundleInfo:
    """One published tt-model bundle. Field order IS the --json contract."""

    name: str  # HF repo id, namespace/name — exactly what `tt serve` takes
    source: str = "HuggingFace"
    kind: str | None = None  # container | self-contained | thin
    engine: str | None = None  # vLLM today
    arch: list[str] = field(default_factory=list)  # blackhole, wormhole_b0, 1x4, …
    hardware: list[str] = field(default_factory=list)  # board/mesh targets, e.g. p150x4
    downloads: int | None = None
    installed: bool = False  # a local install recorded by tt-model
    # Weights live in the shared HF cache, but which repo they come from is only
    # known from the bundle's manifest — which is on disk only once installed. Both
    # stay None for a bundle we have not pulled (no manifest, hence unknowable
    # without a per-repo Hub fetch this listing deliberately avoids).
    weights_repo: str | None = None
    weights_bytes: int | None = None
    verified: bool = False  # in the curated community catalog, or a Tenstorrent copy
    copy_of: str | None = None  # for a Tenstorrent copy: the bundle it was copied from
    # The Hub's pipeline_tag ("robotics", "text-generation", …). `tt robotics list`
    # takes the robotics-tagged rows as its policies and adds the perception models
    # TT-Robotics serves beside them, which are not tagged robotics. None when the
    # source does not publish one. Last: --json order.
    pipeline_tag: str | None = None


def _cache_root() -> Path:
    """tt-model's state dir: $XDG_CACHE_HOME (or ~/.cache) / tt-model, preferring an
    existing legacy tt-kernel dir the way tt-model's own compat.data_dir does."""
    base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    current, legacy = base / "tt-model", base / "tt-kernel"
    return legacy if not current.exists() and legacy.exists() else current


def installed_bundles() -> dict[str, dict]:
    """tt-model's local install index, keyed by lowercased repo id."""
    path = _cache_root() / "installed.json"
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {
        str(key).lower(): value if isinstance(value, dict) else {}
        for key, value in data.items()
    }


def installed_repo_named(name: str) -> str | None:
    """The installed bundle whose manifest is called `name` (the name tt-model
    labels its containers with), or None."""
    for key, entry in installed_bundles().items():
        repo = str(entry.get("repo_id") or key)
        manifest = _manifest_for(repo, entry) or {}
        if str(manifest.get("name") or "").lower() == name.lower():
            return repo
    return None


def installed_bundle_ids() -> set[str]:
    """Repo ids tt-model records as installed locally; empty if it never ran."""
    return set(installed_bundles())


def install_root(entry: dict) -> Path | None:
    """Where tt-model installed a thin bundle (its copy of the snapshot), or None."""
    root = entry.get("install_dir") or entry.get("bundle_path")
    if root:
        return Path(str(root))
    run_script = entry.get("run_script")
    return Path(str(run_script)).parent if run_script else None


def _manifest_for(repo_id: str, entry: dict) -> dict | None:
    """A pulled bundle's manifest, or a local package's by its own path. The
    index records its path for a container package; a thin install holds a
    copy of it. Fall back to the conventional location for an older entry that
    records neither."""
    candidates = [Path(repo_id).expanduser()] if is_manifest_path(repo_id) else []
    recorded = entry.get("manifest")
    if recorded:
        candidates.append(Path(str(recorded)))
    root = install_root(entry)
    if root is not None:
        candidates.append(root / MANIFEST_NAME)
    candidates.append(
        _cache_root() / "pulled" / repo_id.replace("/", "__") / "tt_kernel_manifest.json"
    )
    for path in candidates:
        try:
            return json.loads(path.read_text())
        except (OSError, ValueError):
            continue
    return None


def engine_for(repo_id: str, entry: dict) -> str | None:
    """The server a pulled bundle runs.

    Bundles are NOT all vLLM — an LLM package is "vllm-plugin", a diffusion one
    "tt-dit-server" — so this is read rather than assumed."""
    return engine_of(_manifest_for(repo_id, entry))


def engine_of(manifest: dict | None) -> str | None:
    """A manifest's engine: a container's `container.kind`, a thin bundle's `deps.kind`."""
    for section in ("container", "deps"):
        kind = ((manifest or {}).get(section) or {}).get("kind")
        if kind:
            return str(kind)
    return None


def kind_of(manifest: dict | None) -> str | None:
    """"container" (v5.1) or "thin" (v6), as the Hub tags name them."""
    manifest = manifest or {}
    if manifest.get("container"):
        return "container"
    return "thin" if manifest.get("deps") else None


def weights_repo_for(repo_id: str, entry: dict) -> str | None:
    """The HF weights repo a pulled bundle points at, from its own manifest.

    A bundle ships no weights, only a reference, so this is the join between a
    bundle and the shared HF cache. The index records the manifest path; fall back
    to the conventional location for an older entry that does not."""
    return _weights_repo_of(_manifest_for(repo_id, entry))


def weights_repo(repo_id: str) -> str | None:
    """The HF weights repo a bundle points at: from its pulled manifest, else the Hub's."""
    entry = installed_bundles().get(repo_id.lower())
    manifest = _manifest_for(repo_id, entry) if entry is not None else hub_manifest(repo_id)
    return _weights_repo_of(manifest)


def _weights_repo_of(manifest: dict | None) -> str | None:
    weights = (manifest or {}).get("weights")
    if isinstance(weights, dict):
        # tt-model serializes the field name (repo_id); "repo" is its JSON alias.
        found = weights.get("repo_id") or weights.get("repo")
        if found:
            return str(found)
    return None


def _hardware_from_manifest(manifest: dict) -> list[str]:
    """Board/mesh targets a manifest dict declares, from every serve profile — a
    container image can validate more than one board (see tt_kernel.build's
    _card_tags upstream, which tags each one the same way)."""
    serve = (manifest.get("container") or {}).get("serve") or {}
    default_hw = serve.get("hardware") or serve.get("mesh_device")
    found = {str(default_hw).strip().lower()} if default_hw else set()
    for profile in (manifest.get("container") or {}).get("serve_profiles") or []:
        if not isinstance(profile, dict):
            continue
        hw = profile.get("hardware") or profile.get("mesh_device") or default_hw
        if hw:
            found.add(str(hw).strip().lower())
    topology = (manifest.get("mesh") or {}).get("topology")  # a thin bundle's one board
    if topology:
        found.add(str(topology).strip().lower())
    return sorted(found)


def hardware_for(repo_id: str, entry: dict) -> list[str]:
    """Board/mesh targets a *pulled* bundle's manifest declares. [] when there is
    no manifest to read, same as engine_for/weights_repo_for."""
    return _hardware_from_manifest(_manifest_for(repo_id, entry) or {})


@contextlib.contextmanager
def _quiet_hub() -> Iterator[None]:
    """No progress bar and no Hub warning from huggingface_hub for the duration.

    hf_hub_download draws a tqdm bar for every file, and logs the Hub's
    X-HF-Warning header ("You are sending unauthenticated requests ..." when
    there is no token) straight to stderr. For a manifest of a few kB that is
    noise, and in `tt serve` it lands above the checklist, broken at the
    terminal's edge. tt-model hides its bars for its own manifest fetch the same
    way (hub.progress_bridge)."""
    from huggingface_hub.utils import (
        are_progress_bars_disabled,
        disable_progress_bars,
        enable_progress_bars,
    )

    log = logging.getLogger("huggingface_hub")
    level = log.level
    # Bars someone else turned off stay off; only the ones hidden here come back.
    hide_bars = not are_progress_bars_disabled()
    if hide_bars:
        with warnings.catch_warnings():
            # HF_HUB_DISABLE_PROGRESS_BARS=0 keeps the bars on, and says so in a
            # warning of its own.
            warnings.simplefilter("ignore")
            disable_progress_bars()
    log.setLevel(max(level, logging.ERROR))
    try:
        yield
    finally:
        log.setLevel(level)
        if hide_bars:
            enable_progress_bars()


def hub_manifest(repo_id: str) -> dict | None:
    """A bundle's manifest fetched from the Hub, or None on any failure."""
    try:
        from huggingface_hub import hf_hub_download

        # A private bundle's manifest needs the token, which may be in tt's secrets
        # store, where huggingface_hub doesn't look.
        token = (hub.hf_token(ConfigStore(get_paths())) or (None,))[0]
        with _quiet_hub():
            path = hf_hub_download(repo_id, MANIFEST_NAME, token=token)
        manifest = json.loads(Path(path).read_text())
    except Exception:  # noqa: BLE001 — network/404/auth/malformed all mean "unknown"
        return None
    return manifest if isinstance(manifest, dict) else None


def hardware_from_hub_manifest(repo_id: str) -> list[str]:
    """Board/mesh targets read straight from a bundle's manifest on the Hub — the
    fallback for a bundle whose repo tags carry none (tag_repo writes are
    best-effort in tt-model-manager's cli.py, and a container package predating
    build.py's _card_tags fix was never tagged with one at all).

    One Hub fetch, paid only by a bundle that reaches here still untagged after
    both the repo tags and (if pulled) the local manifest came up empty — not
    by the listing as a whole. [] on any failure (network, 404, private,
    malformed manifest): the tag gap this covers is rare enough that a silent
    miss is the right default, same as is_bundle_repo's None-means-unknown."""
    return _hardware_from_manifest(hub_manifest(repo_id) or {})


def serve_details(repo_id: str) -> dict | None:
    """Launch settings a *pulled* bundle records in its own manifest, or None.

    Local only, by design: a bundle that has never been pulled has no manifest on
    disk, and fetching one from the Hub to describe a serve would turn a preview
    into a download. The keys mirror what tt resolves for the tt-inference-server
    path — image, parsers, tt config, port — so `tt serve --dry-run` can say the
    same things about either backend.

    tt-model owns these values and applies them itself; tt neither passes nor
    overrides them, so this is reporting, not configuration.
    """
    # A local package is not in the index; its manifest is at the path itself.
    entry = {} if is_manifest_path(repo_id) else installed_bundles().get(repo_id.lower())
    if entry is None:
        return None
    manifest = _manifest_for(repo_id, entry)
    if manifest is None:
        return {}  # installed, but nothing on disk to read
    container = manifest.get("container") or {}
    serve = container.get("serve") or {}
    resources = manifest.get("resources") or {}  # a thin bundle's launch settings
    capabilities = serve.get("capabilities") or manifest.get("capabilities") or {}
    image = container.get("image") or {}
    profiles = [
        str(p.get("name"))
        for p in (container.get("serve_profiles") or [])
        if isinstance(p, dict) and p.get("name")
    ]
    if not profiles and manifest.get("deps"):
        profiles = ["default"]  # a thin bundle has one launch config
    return {
        "engine": engine_of(manifest),
        "image": image.get("tag") or image.get("repository"),
        "arch": manifest.get("arch"),
        "device_count": manifest.get("device_count"),
        "hardware": serve.get("hardware") or serve.get("mesh_device")
        or (manifest.get("mesh") or {}).get("topology"),
        "tool_call_parser": capabilities.get("tool_parser"),
        "reasoning_parser": capabilities.get("reasoning_parser"),
        "tt_config": (serve.get("additional_config") or {}).get("tt"),
        "port": serve.get("port"),
        "max_model_len": serve.get("max_model_len") or resources.get("max_model_len"),
        "tt_metal_version": manifest.get("tt_metal_version"),
        "weights_repo": weights_repo_for(repo_id, entry),
        "profiles": profiles,
        # The author names the default when there is more than one; otherwise the
        # only profile is it (container_manifest.resolved_default, mirrored).
        "default_profile": container.get("default_profile")
        or (profiles[0] if profiles else None),
        # A cohost group: one port per member, from the serve port, then the
        # status endpoint on the port after the last.
        **_cohost_ports(container),
    }


def _cohost_ports(container: dict) -> dict:
    """members [{name, kind, port_offset}] and status_offset of a cohost
    container, as offsets from its serve port; empty for any other kind."""
    if container.get("kind") != "cohost":
        return {"members": [], "status_offset": None}
    members = [
        {"name": str(m.get("name")), "kind": m.get("kind"), "port_offset": int(m.get("port_offset") or 0)}
        for m in ((container.get("runtime") or {}).get("members") or [])
        if isinstance(m, dict) and m.get("name")
    ]
    return {
        "members": members,
        "status_offset": max((m["port_offset"] for m in members), default=-1) + 1,
    }


def _classify(tags: list[str]) -> tuple[str | None, str | None, list[str], list[str]]:
    kind = engine = None
    arch: list[str] = []
    hardware: list[str] = []
    for tag in tags:
        if tag in _KIND_TAGS:
            kind = kind or _KIND_TAGS[tag]
        elif _is_engine_tag(tag):
            engine = engine or tag  # report upstream's own name for it
        elif tag in (CATALOG_TAG, BUNDLE_TAG) or tag.startswith(_SKIP_TAG_PREFIXES):
            continue
        elif tag in _ARCH_TAGS:
            arch.append(tag)
        elif is_hardware_tag(tag):
            hardware.append(tag)
    return kind, engine, sorted(arch), sorted(hardware)


MANIFEST_NAME = "tt_kernel_manifest.json"  # tt-model's on-disk contract, unrenamed


def is_manifest_path(name: str) -> bool:
    """Whether `name` is a path to a package's own manifest on this machine.

    tt-model serves, stops and shows the logs of a package by that path as well as
    by its Hub id; it is how an author runs a build before it is published. Only
    an existing file with the manifest's name counts, so any other path keeps the
    catalog's "unknown model" error.
    """
    path = Path(name).expanduser()
    return path.name == MANIFEST_NAME and path.is_file()


def is_bundle_repo(repo_id: str) -> bool | None:
    """Whether a Hub repo is a tt-model bundle rather than a plain weights repo.

    A bundle id and an ordinary HF model id have the same `namespace/name` shape, so
    the only honest discriminator is whether the repo carries a manifest — one small
    existence check. None means "could not tell" (offline, private, rate-limited);
    callers must not treat that as False."""
    if installed_bundles().get(repo_id.lower()) is not None:
        return True  # already pulled here, no need to ask the Hub
    try:
        from huggingface_hub import file_exists

        token = (hub.hf_token(ConfigStore(get_paths())) or (None,))[0]
        return bool(file_exists(repo_id, MANIFEST_NAME, token=token))
    except Exception:  # noqa: BLE001 — 404/auth/network all mean "unknown", not "no"
        return None


def is_thin(repo_id: str, *, offline: bool = False) -> bool:
    """Whether a bundle is a v6 thin bundle, which tt serves on the host rather
    than in a container.

    Read from the pulled manifest, else the Hub's. Unknown is False, which keeps
    the container path."""
    entry = installed_bundles().get(repo_id.lower())
    if entry is not None:
        return is_thin_entry(repo_id, entry)
    return not offline and _is_thin_manifest(hub_manifest(repo_id))


def is_thin_entry(repo_id: str, entry: dict) -> bool:
    """Whether an install-index entry is a v6 thin bundle."""
    return _is_thin_manifest(_manifest_for(repo_id, entry))


def _is_thin_manifest(manifest: dict | None) -> bool:
    # tt-model's Manifest.is_thin: only schema 6 carries a `deps` block.
    return bool((manifest or {}).get("deps"))


def _weights_state(
    repo_id: str, entry: dict, sizes: dict[str, int] | None
) -> tuple[str | None, int | None]:
    """(weights repo, bytes cached). `sizes` is one cache scan shared by the whole
    listing — see hub.cached_sizes()."""
    weights_repo = weights_repo_for(repo_id, entry)
    if not weights_repo or sizes is None:
        return weights_repo, None
    return weights_repo, sizes.get(weights_repo.lower())


def local_bundles(config: ConfigStore | None = None) -> list[BundleInfo]:
    """Bundles installed on this machine, from tt-model's own index.

    These need no network and are the only way to see a bundle whose repo is
    private, or public but never opted into the community catalog — someone shares
    an id, you pull it, and nothing on the Hub advertises it.

    Unordered: the caller merges this with the catalog listing and sorts once."""
    sizes = hub.cached_sizes(config) if config is not None else None
    verified = curated_ids()
    found = []
    for key, entry in installed_bundles().items():
        repo_id = str(entry.get("repo_id") or key)  # the index preserves the real case
        weights_repo, weights_bytes = _weights_state(repo_id, entry, sizes)
        arch = str(entry.get("arch") or "")
        found.append(
            BundleInfo(
                name=repo_id,
                source="local",
                kind="container" if entry.get("container")
                else ("thin" if is_thin_entry(repo_id, entry) else None),
                engine=engine_for(repo_id, entry),
                arch=[arch] if arch else [],
                hardware=hardware_for(repo_id, entry),
                installed=True,
                weights_repo=weights_repo,
                weights_bytes=weights_bytes,
                verified=is_verified(repo_id, verified),
                pipeline_tag=_pipeline_tag(entry.get("pipeline_tag")),
            )
        )
    return found


CURATED_SCHEMA_VERSION = 1
CURATED_PATH_ENV = "TT_COMMUNITY_CATALOG_PATH"


@dataclass(frozen=True)
class _ListedRepo:
    """One community listing row, before install state and cached weights are added."""

    id: str
    kind: str | None = None
    engine: str | None = None
    arch: list[str] = field(default_factory=list)
    hardware: list[str] = field(default_factory=list)
    downloads: int | None = None
    copy_of: str | None = None
    pipeline_tag: str | None = None


def _pipeline_tag(raw) -> str | None:
    """A Hub pipeline_tag as a clean lowercase string, or None for anything else."""
    return raw.strip().lower() or None if isinstance(raw, str) else None


def _curated_error(origin: str, what: str, why: str | None = None) -> TTError:
    return TTError(
        f"Community catalog at {origin} {what}",
        why=why,
        next_step=f"Reinstall tt, or fix {CURATED_PATH_ENV}.",
        exit_code=ExitCode.CONFIG,
    )


def _load_curated() -> list[_ListedRepo]:
    """The bundled community_catalog.json, or the file CURATED_PATH_ENV names.

    The file is generated and validated by scripts/build_community_catalog.py,
    so this is a plain read."""
    override = os.environ.get(CURATED_PATH_ENV)
    if override:
        path = Path(override)
        if not path.exists():
            raise TTError(
                f"{CURATED_PATH_ENV} points at {path}, which does not exist.",
                next_step=f"Fix or unset {CURATED_PATH_ENV} to use the bundled list.",
                exit_code=ExitCode.CONFIG,
            )
        text, origin = path.read_text(), str(path)
    else:
        text = (resources.files("tenstorrent.modelhub") / "community_catalog.json").read_text()
        origin = "bundled community_catalog.json"
    try:
        doc = json.loads(text)
    except json.JSONDecodeError as exc:
        raise _curated_error(origin, "is not valid JSON.", why=str(exc)) from exc
    if not isinstance(doc, dict) or doc.get("schema_version") != CURATED_SCHEMA_VERSION:
        raise _curated_error(origin, "has unsupported schema_version.")
    try:
        return [
            _ListedRepo(
                id=str(raw["repo"]),
                kind=raw.get("kind"),
                engine=raw.get("engine"),
                arch=[raw["arch"]] if raw.get("arch") else [],
                hardware=list(raw.get("hardware") or []),
                pipeline_tag=_pipeline_tag(raw.get("pipeline_tag")),
            )
            for raw in doc.get("bundles") or []
        ]
    except (KeyError, TypeError, AttributeError) as exc:
        raise _curated_error(origin, "has a malformed bundle entry.", why=repr(exc)) from exc


def curated_ids() -> set[str]:
    """Lowercased repo ids of the bundles the community listing shows."""
    return {repo.id.lower() for repo in _load_curated()}


def in_verified_org(repo_id: str) -> bool:
    """A copy tt-model-manager's `verify` made. Decided by the id alone."""
    return repo_id.split("/", 1)[0].lower() == VERIFIED_ORG.lower()


def is_verified(repo_id: str, curated: set[str]) -> bool:
    """In the curated catalog (`curated`, from curated_ids), or a Tenstorrent copy."""
    return in_verified_org(repo_id) or repo_id.lower() in curated


def _listed_repos(query: str | None, limit: int) -> list[_ListedRepo]:
    """The repos the community listing shows, filtered by `query` (substring of
    the id, as the Hub's `search` matches).

    Temporary: read from the curated catalog until whitelisting ships, then this
    becomes a Hub query like _hub_repos (e.g. scoped to the tenstorrent org)."""
    wanted = (query or "").lower()
    return [repo for repo in _load_curated() if wanted in repo.id.lower()][:limit]


def _transport_errors() -> tuple[type[Exception], ...]:
    """What huggingface_hub raises when it cannot reach the Hub at all.

    `huggingface_hub>=0.23` spans three HTTP stacks: requests (0.x, whose errors
    are OSErrors), httpx (1.x) and httpx2 (2.x). Neither httpx's errors nor
    httpx2's are OSErrors, so each is caught by name when it is installed;
    otherwise an outage escapes as a traceback."""
    errors: list[type[Exception]] = []
    for module in ("httpx", "httpx2"):
        try:
            errors.append(__import__(module).HTTPError)
        except (ImportError, AttributeError):
            pass
    return tuple(errors)


def _hub_repos(
    query: str | None, limit: int, *, author: str | None = None
) -> list[_ListedRepo]:
    """Every bundle opted into the Hub's community catalog (the CATALOG_TAG),
    verified or not, newest first; only `author`'s with it set."""
    from huggingface_hub import HfApi
    from huggingface_hub.errors import HfHubHTTPError

    try:
        found = list(
            HfApi().list_models(
                filter=CATALOG_TAG,
                search=query or None,
                limit=limit,
                author=author,
                # The copy's source is on its card; asking for card data here puts
                # it on this same response, so copy_of costs no extra request.
                cardData=author is not None,
            )
        )
    except (HfHubHTTPError, OSError, *_transport_errors()) as exc:
        raise TTError(
            "Could not reach the Hugging Face Hub.",
            why=str(exc),
            next_step="Check your connection, or drop --include-unverified to list "
            "only verified bundles.",
            exit_code=ExitCode.ERROR,
        ) from exc
    repos = []
    for repo in found:
        repo_id = str(getattr(repo, "id", "") or "")
        if not repo_id:
            continue
        kind, engine, arch, hardware = _classify(list(getattr(repo, "tags", None) or []))
        repos.append(
            _ListedRepo(
                id=repo_id,
                kind=kind,
                engine=engine,
                arch=arch,
                hardware=hardware,
                downloads=getattr(repo, "downloads", None),
                copy_of=_copy_of(repo_id, getattr(repo, "card_data", None)),
                pipeline_tag=_pipeline_tag(getattr(repo, "pipeline_tag", None)),
            )
        )
    return repos


def _copy_of(repo_id: str, card_data) -> str | None:
    """The `namespace/name` a Tenstorrent copy says it came from, or None.

    Ignored outside the Tenstorrent org: anyone can write this key into their own
    card, so only a repo authors cannot write may claim to be a copy of something.
    """
    if not in_verified_org(repo_id) or not hasattr(card_data, "get"):
        return None
    raw = card_data.get(VERIFIED_SOURCE_KEY)
    if not isinstance(raw, str):
        return None
    source = raw.strip()
    parts = source.split("/")
    return source if len(parts) == 2 and all(parts) else None


def _enrich(
    repos: list[_ListedRepo], *, verified: bool, config: ConfigStore | None
) -> list[BundleInfo]:
    """Listing rows with install state and cached weights folded in. `config`
    enables the weights-cache lookup (it resolves the HF cache root).

    A bundle with no hardware that was never pulled costs one Hub fetch (see
    hardware_from_hub_manifest)."""
    installed = installed_bundles()
    sizes = hub.cached_sizes(config) if config is not None else None
    bundles = []
    for repo in repos:
        repo_id, engine, hardware = repo.id, repo.engine, repo.hardware
        entry = installed.get(repo_id.lower())
        weights_repo = weights_bytes = None
        if entry is not None:
            weights_repo, weights_bytes = _weights_state(repo_id, entry, sizes)
            # The manifest is authoritative; the tag is only a hint.
            engine = engine_for(repo_id, entry) or engine
            pulled = hardware_for(repo_id, entry)
            hardware = sorted({*pulled, *hardware}) if verified and pulled else pulled or hardware
        elif not hardware:
            # Untagged and never pulled here: the only source left is the
            # bundle's own manifest on the Hub, fetched only because the tag
            # came up empty (see hardware_from_hub_manifest).
            hardware = hardware_from_hub_manifest(repo_id)
        bundles.append(
            BundleInfo(
                name=repo_id,
                kind=repo.kind,
                engine=engine,
                arch=repo.arch,
                hardware=hardware,
                downloads=repo.downloads,
                installed=entry is not None,
                weights_repo=weights_repo,
                weights_bytes=weights_bytes,
                verified=verified,
                copy_of=repo.copy_of,
                pipeline_tag=repo.pipeline_tag,
            )
        )
    return bundles


def search_community(
    *,
    limit: int = 100,
    query: str | None = None,
    config: ConfigStore | None = None,
) -> list[BundleInfo]:
    """Verified bundles in the community listing, in listing order; the caller
    sorts the merged listing."""
    return _enrich(_listed_repos(query, limit), verified=True, config=config)


def search_unverified(
    *,
    limit: int = 100,
    query: str | None = None,
    config: ConfigStore | None = None,
) -> list[BundleInfo]:
    """Bundles in the Hub's community catalog that are not verified. Needs the Hub.

    Fetches `limit` more rows than there are verified bundles, so the verified
    ones filtered out never take the unverified ones' place in the limit."""
    verified = curated_ids()
    repos = [
        r for r in _hub_repos(query, limit + len(verified)) if not is_verified(r.id, verified)
    ][:limit]
    return _enrich(repos, verified=False, config=config)


def search_verified_copies(
    *,
    limit: int = 100,
    query: str | None = None,
    config: ConfigStore | None = None,
) -> list[BundleInfo]:
    """Listed copies in the Tenstorrent org, each with the bundle it came from.
    Needs the Hub; the curated rows do not, so callers ask for these separately
    and can degrade when the Hub is down."""
    return _enrich(_hub_repos(query, limit, author=VERIFIED_ORG), verified=True, config=config)


def describe(
    repo_id: str, *, config: ConfigStore | None = None, offline: bool = False
) -> BundleInfo | None:
    """One bundle's catalog row by id (case-insensitive, the Hub's own rule), or
    None when neither the local install index nor the community catalog knows it.

    The community row wins when both exist: it is the richer record (kind, engine,
    downloads) and already folds in the install state and cached weights. The local
    row stands alone for a bundle nobody published, or under `offline`, where the
    Hub is not asked at all — the caller decides whether None then means "not a
    bundle" or merely "not installed here"."""
    wanted = repo_id.lower()
    local = next(
        (b for b in local_bundles(config=config) if b.name.lower() == wanted), None
    )
    if offline:
        return local
    # The Hub's `search` matches on the id, so narrow by the name half; the exact
    # match is decided here, not by the Hub's substring rule.
    search = search_verified_copies if in_verified_org(repo_id) else search_community
    listed = next(
        (
            b
            for b in search(query=repo_id.rsplit("/", 1)[-1], config=config)
            if b.name.lower() == wanted
        ),
        None,
    )
    return listed or local


def _community_cache_file() -> Path:
    return get_paths().cache_dir / "community-bundles.json"


def save_community_cache(names: list[str]) -> None:
    """Record the community catalog's repo ids after a successful Hub fetch.

    Shell completion reads this so `tt serve <TAB>` can offer bundle ids without a
    Hub request at tab-time (see modelhub/completions.py). Best-effort: a listing
    must never fail because the cache dir is read-only."""
    try:
        path = _community_cache_file()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"names": sorted(names)}, indent=2))
    except OSError:
        pass


def add_to_community_cache(names: list[str]) -> None:
    """Union `names` into the completion cache — for `tt model search`, whose
    results are a slice of the Hub rather than the whole catalog, so they must not
    replace what a full listing recorded."""
    save_community_cache(sorted({*cached_community_names(), *names}))


def cached_community_names() -> list[str]:
    """Repo ids from the last `tt model list --community`; [] before the first run
    (or on a corrupt cache) — fewer completions, never an error."""
    try:
        data = json.loads(_community_cache_file().read_text())
    except (OSError, ValueError):
        return []
    names = data.get("names") if isinstance(data, dict) else None
    return [str(n) for n in names] if isinstance(names, list) else []
