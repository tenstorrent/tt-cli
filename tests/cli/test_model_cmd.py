# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import json
import os
from pathlib import Path

import pytest

from tenstorrent.cli import app
from tenstorrent.errors import ExitCode, TTError

# The real Hub listings: autouse stubs replace the module attributes to keep the
# suite offline, and the outage tests need the real ones back.
from tenstorrent.modelhub.bundles import search_community as _real_community
from tenstorrent.modelhub.bundles import search_unverified as _real_unverified
from tenstorrent.modelhub.bundles import search_verified_copies as _real_copies



@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    """Rich truncates cells to the terminal width; pin it so table assertions test
    content rather than the width of whoever runs the suite."""
    monkeypatch.setenv("COLUMNS", "160")


@pytest.fixture(autouse=True)
def empty_hf_cache(monkeypatch):
    """Default: nothing cached. Tests override the scan to simulate cached models."""
    monkeypatch.setattr("tenstorrent.modelhub.catalog.scan_hf_cache", lambda: {})


SMALL_SUPPORT = (
    Path(__file__).parent.parent / "fakes" / "data" / "model_support_small.json"
)


@pytest.fixture(autouse=True)
def small_spec(monkeypatch, served_catalog_only):
    """Pin the catalog to the 4-model fixture so exact assertions stay stable when
    the shipped model_support.json is regenerated. The tt-bio entries go with it
    (`served_catalog_only`); `test_model_bio.py` is where those are asserted."""
    monkeypatch.setenv("TT_MODEL_SUPPORT_PATH", str(SMALL_SUPPORT))


@pytest.fixture(autouse=True)
def verified_test_bundle(curated_catalog):
    """`tt serve ns/bundle` here exercises tt-model, not the unverified-bundle prompt."""
    curated_catalog("ns/bundle")


@pytest.fixture(autouse=True)
def no_community_bundles_by_default(monkeypatch):
    """`tt model list` always fetches community bundles alongside the catalog — keep
    this suite network-free by default; a test that cares about the community rows
    overrides this with its own `_stub_bundles`/`_stub_local` stub."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", lambda **kw: [])
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_unverified", lambda **kw: [])


def _set_cache(monkeypatch, sizes):
    monkeypatch.setattr("tenstorrent.modelhub.catalog.scan_hf_cache", lambda: sizes)


def _names(result) -> list[str]:
    return [m["name"] for m in json.loads(result.output)["models"]]


def test_model_list_shows_catalog(runner):
    # no tt-smi wired: detection degrades to a warning and the full list.
    # Short names only — long ones truncate at the test terminal's 80 columns.
    result = runner.invoke(app, ["model", "list"])
    assert result.exit_code == 0
    assert "Qwen3-32B" in result.output
    assert "resnet-50" in result.output


def _column(output: str, index: int) -> str:
    """Every fragment of one table column, joined in order. A folded cell spans
    several lines, so a whole value is a substring of the joined column even when
    no single line holds it."""
    cells = []
    for line in output.splitlines():
        if "│" not in line:
            continue
        parts = line.split("│")[1:-1]
        if len(parts) > index:
            cells.append(parts[index].strip())
    return "".join(cells)


def test_model_list_keeps_every_name_whole_on_a_narrow_terminal(runner, monkeypatch):
    """A 40-column tmux pane used to ellipsize the widest column — the model name,
    the one value you paste into `tt serve`. Names now fold across lines instead:
    a narrow terminal costs height, never characters."""
    monkeypatch.setenv("COLUMNS", "40")
    result = runner.invoke(app, ["model", "list", "--all"])
    assert result.exit_code == 0, result.output
    assert "…" not in result.output
    names = _column(result.output, 0)
    for name in ("Llama-3.1-8B-Instruct", "Qwen3-32B", "speecht5_tts", "whisper-large-v3"):
        assert name in names, result.output
    assert all(len(line) <= 40 for line in result.output.splitlines()), result.output


def test_model_list_detection_failure_warns_and_shows_all(runner):
    result = runner.invoke(app, ["model", "list", "--json"])
    assert result.exit_code == 0
    assert "device detection skipped" in result.output
    payload_start = result.output.index("{")
    payload = json.loads(result.output[payload_start:])
    assert payload["device"] is None
    # 5 from the support list + studio's own Qwen3.5-9B
    assert len(payload["models"]) == 6


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    ("scenario", "device", "expected"),
    [
        ("normal", "p300", ["Llama-3.1-8B-Instruct"]),
        # whisper is marked broken on p300x2 in the fixture, so it is hidden
        # there while staying listed on n150 — see the test below. Qwen3.5-9B is
        # a single-chip P150 model studio runs on one chip of a P300 board.
        ("multi", "p300x2", ["Llama-3.1-8B-Instruct", "Qwen3.5-9B"]),
    ],
)
def test_model_list_filters_to_detected_device(
    runner, smi_bin, monkeypatch, scenario, device, expected
):
    monkeypatch.setenv("FAKE_SMI_SCENARIO", scenario)
    result = runner.invoke(app, ["model", "list", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["device"] == device
    assert [m["name"] for m in payload["models"]] == expected


@pytest.mark.fakes_only
def test_model_list_all_skips_detection(runner, smi_bin, monkeypatch):
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "normal")
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0
    payload = json.loads(result.output)
    assert payload["device"] is None
    assert "resnet-50" in [m["name"] for m in payload["models"]]
    assert smi_bin.exists() is False  # --all never shells tt-smi


def test_model_list_shows_every_engine_without_a_serve_column(runner):
    """n150 in the fixture has Llama (vLLM), whisper (media) and resnet (forge).
    All three are servable, so the old serve column would be a constant ✓."""
    result = runner.invoke(app, ["model", "list", "--hw", "n150"])
    assert result.exit_code == 0
    assert "serve" not in _table_header(result.output)
    for name in ("Llama-3.1-8B-Instruct", "whisper-large-v3", "resnet-50"):
        assert name in result.output


def test_model_list_hides_a_model_marked_broken_on_that_device(runner):
    """The support list exists so `tt model list` never offers something that
    will not start. --all still shows it, since a mark is per device."""
    on_board = runner.invoke(app, ["model", "list", "--hw", "p300x2", "--json"])
    assert "whisper-large-v3" not in on_board.output
    assert "whisper-large-v3" in runner.invoke(app, ["model", "list", "--hw", "n150"]).output
    assert "whisper-large-v3" in runner.invoke(app, ["model", "list", "--all"]).output


def test_model_list_hw_filter_skips_detection(runner):
    # no tt-smi wired, yet no warning: --hw bypasses detection entirely
    result = runner.invoke(app, ["model", "list", "--hw", "galaxy", "--json"])
    assert result.exit_code == 0
    assert "detection" not in result.output
    payload = json.loads(result.output)
    assert payload["device"] == "galaxy"
    assert [m["name"] for m in payload["models"]] == ["Qwen3-32B"]


def test_model_list_takes_a_board_the_catalog_lists_nothing_for(runner, monkeypatch):
    """The catalog leaves a board out until a pair is validated on it, yet the
    release spec still names it: asking for it lists nothing rather than failing."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", lambda **kw: [])
    result = runner.invoke(app, ["model", "list", "--hw", "quad_galaxy", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["device"] == "quad_galaxy"
    assert payload["models"] == []
    assert runner.invoke(app, ["model", "list", "--hw", "quad_galaxyy"]).exit_code == ExitCode.USAGE


def test_model_list_json_and_cache_merge(runner, monkeypatch):
    _set_cache(monkeypatch, {"openai/whisper-large-v3": 2_200_000_000})
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0
    models = {m["name"]: m for m in json.loads(result.output)["models"]}
    assert models["whisper-large-v3"]["cached"] is True
    assert models["whisper-large-v3"]["cache_size_bytes"] == 2_200_000_000
    assert models["Llama-3.1-8B-Instruct"]["cached"] is False


def test_model_list_drops_a_catalog_profile_superseded_by_a_smaller_one(
    runner, monkeypatch, tmp_path
):
    """A spec that lists the exact same container for a bigger board as for a
    smaller one really only uses part of it — redundant once the smaller tag
    is shown (see bundles.drop_superseded_hardware). A bespoke spec, not the
    shared fixture, so this stays isolated from the other list/serve tests."""
    support = tmp_path / "model_support.json"
    support.write_text(json.dumps({
        "schema_version": 1,
        "release_version": "0.0.0",
        "models": [{
            "name": "tts-demo",
            "hf_repo": "example/tts-demo",
            "model_type": "text_to_speech",
            "engines": ["media"],
            "devices": {
                "p150": {
                    "engines": ["media"], "status": "EXPERIMENTAL", "supported": True,
                    "docker_image": "ghcr.io/example/media:1.0", "impl_id": "tts-demo",
                },
                "p300x2": {
                    "engines": ["media"], "status": "EXPERIMENTAL", "supported": True,
                    "docker_image": "ghcr.io/example/media:1.0", "impl_id": "tts-demo",
                },
            },
        }],
    }))
    monkeypatch.setenv("TT_MODEL_SUPPORT_PATH", str(support))
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    payload = json.loads(result.output)
    row = next(m for m in payload["models"] if m["name"] == "tts-demo")
    assert row["hardware"] == ["p150"]


def test_model_list_keeps_catalog_profiles_with_their_own_tuning(runner):
    """Llama's p300 and p300x2 share a max_context but ship their own
    trace_region_size — real, distinct integrations, not a duplicate listing,
    so neither is dropped just because a smaller board exists."""
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    payload = json.loads(result.output)
    llama = next(m for m in payload["models"] if m["name"] == "Llama-3.1-8B-Instruct")
    assert llama["hardware"] == ["n150", "p150x4", "p300", "p300x2"]


def test_model_list_cached_filter(runner, monkeypatch):
    _set_cache(monkeypatch, {"openai/whisper-large-v3": 1})
    result = runner.invoke(app, ["model", "list", "--all", "--cached", "--json"])
    assert _names(result) == ["whisper-large-v3"]


def test_model_list_type_and_hw_filters(runner):
    result = runner.invoke(app, ["model", "list", "--all", "--type", "audio", "--json"])
    assert _names(result) == ["whisper-large-v3"]
    result = runner.invoke(app, ["model", "list", "--hw", "p300", "--json"])
    assert _names(result) == ["Llama-3.1-8B-Instruct"]


def test_model_info(runner):
    result = runner.invoke(app, ["model", "info", "Llama-3.1-8B-Instruct", "--json"])
    assert result.exit_code == 0
    info = json.loads(result.output)
    assert info["hf_repo"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert info["tt_model_id"] == "Llama-3.1-8B-Instruct"
    assert info["engines"] == ["vLLM"]
    assert info["devices"]["p300"]["status"] == "FUNCTIONAL"
    assert info["devices"]["p300"]["max_context"] == 131072
    assert "benchmarks" not in info


@pytest.mark.parametrize("size, label", [
    (999, "999 B"),
    (1_000, "1.0 KB"),
    (6_200_000_000, "6.2 GB"),
])
def test_model_cache_size_uses_decimal_units(runner, monkeypatch, size, label):
    _set_cache(monkeypatch, {"openai/whisper-large-v3": size})
    listing = runner.invoke(app, ["model", "list", "--all", "--cached"])
    assert listing.exit_code == 0
    assert label in listing.output

    info = runner.invoke(app, ["model", "info", "whisper-large-v3"])
    assert info.exit_code == 0
    assert f"yes ({label})" in info.output

    machine = runner.invoke(app, ["model", "info", "whisper-large-v3", "--json"])
    assert machine.exit_code == 0
    assert json.loads(machine.output)["cache_size_bytes"] == size


def test_model_info_accepts_hf_repo_alias(runner):
    result = runner.invoke(app, ["model", "info", "meta-llama/llama-3.1-8b-instruct", "--json"])
    assert result.exit_code == 0
    assert json.loads(result.output)["name"] == "Llama-3.1-8B-Instruct"


def test_model_info_unknown_is_usage_error(runner):
    result = runner.invoke(app, ["model", "info", "gpt-17"])
    assert result.exit_code == ExitCode.USAGE
    assert "tt model list" in result.output


def test_model_pull_downloads_via_hf(runner, monkeypatch, tmp_path):
    calls = {}

    def fake_snapshot_download(repo_id, **kwargs):
        calls.update(repo_id=repo_id, **kwargs)
        return str(tmp_path / "snap")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    result = runner.invoke(app, ["model", "pull", "whisper-large-v3", "--json"])
    assert result.exit_code == 0, result.output
    assert calls["repo_id"] == "openai/whisper-large-v3"
    assert calls["local_files_only"] is False
    # torch-format duplicates are skipped, matching run.py's own exclude
    assert calls["ignore_patterns"] == ["original/*"]
    # stdout, not output: the cache warning for STT models goes to stderr, and the
    # data channel has to stay parseable on its own (`tt --json | jq`).
    assert json.loads(result.stdout)["path"] == str(tmp_path / "snap")


def test_model_pull_leaves_weights_the_server_container_can_mount(
    runner, monkeypatch, tmp_path
):
    """`tt serve` bind-mounts the pulled repo into a uid-1000 container, so the
    files must be world-readable and must not link out to the shared blob store."""
    import huggingface_hub

    seen = {}

    def fake_snapshot_download(repo_id, **kwargs):
        current = os.umask(0o077)  # read it without ever opening it up
        os.umask(current)
        seen.update(
            umask=current,
            shared_blobs_disabled=huggingface_hub.constants.HF_HUB_DISABLE_SHARED_BLOBS,
        )
        return str(tmp_path / "snap")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    previous = os.umask(0o077)
    try:
        result = runner.invoke(app, ["model", "pull", "Llama-3.1-8B-Instruct", "--json"])
        after = os.umask(previous)
    finally:
        os.umask(previous)
    assert result.exit_code == 0, result.output
    assert seen == {"umask": 0o022, "shared_blobs_disabled": True}
    assert after == 0o077
    assert huggingface_hub.constants.HF_HUB_DISABLE_SHARED_BLOBS is False


def test_model_pull_of_an_image_shipped_model_is_unsupported(
    runner, monkeypatch
):
    """Forge CNNs name a model label, not a Hub repo. Downloading is impossible,
    so say so instead of making two doomed requests and reporting a 404 with
    "check connectivity" — advice that can never work."""

    def boom(repo_id, **kwargs):  # pragma: no cover - must not run
        raise AssertionError(f"no download should be attempted for {repo_id}")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    result = runner.invoke(app, ["model", "pull", "resnet-50"])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "ship inside the container image" in result.output.replace("\n", " ")


def test_model_pull_warns_when_the_host_cache_will_not_be_used(
    runner, monkeypatch, tmp_path
):
    """STT/TTS weights are real and cacheable, so the pull proceeds — but the
    serving container fetches its own copy, so it buys nothing for `tt serve`."""
    import huggingface_hub

    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", lambda repo_id, **kw: str(tmp_path / "snap")
    )
    result = runner.invoke(app, ["model", "pull", "whisper-large-v3"])
    assert result.exit_code == 0, result.output
    assert "ignores the host cache" in result.output.replace("\n", " ")


def test_model_pull_retries_without_xet_backend(runner, monkeypatch, tmp_path):
    """hf-xet chunk failures (seen on hardware) degrade to a plain-HTTP retry."""
    import huggingface_hub

    attempts = []

    def fake_snapshot_download(repo_id, **kwargs):
        attempts.append(huggingface_hub.constants.HF_HUB_DISABLE_XET)
        if len(attempts) == 1:
            raise RuntimeError("Task error: Unable to parse string as hex hash value")
        return str(tmp_path / "snap")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(huggingface_hub.constants, "HF_HUB_DISABLE_XET", False)
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "0")
    result = runner.invoke(app, ["model", "pull", "whisper-large-v3"])
    assert result.exit_code == 0, result.output
    assert "Xet backend failed" in result.output
    assert attempts == [False, True]  # second attempt ran with Xet disabled


def test_model_pull_respects_configured_cache_dir(runner, monkeypatch, tmp_path):
    calls = {}

    def fake_snapshot_download(repo_id, **kwargs):
        calls["cache_dir"] = kwargs.get("cache_dir")
        return str(tmp_path)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    assert (
        runner.invoke(
            app, ["config", "set", "paths.hf_model_cache_directory", "/data/hf"]
        ).exit_code
        == 0
    )
    assert runner.invoke(app, ["model", "pull", "whisper-large-v3"]).exit_code == 0
    # the config key has HF_HOME semantics; the hub cache lives under <root>/hub
    # (matching what run.py --host-hf-cache expects when tt serve mounts it)
    assert calls["cache_dir"] == "/data/hf/hub"


def test_model_pull_offline_miss_is_offline_error(runner, monkeypatch):
    from huggingface_hub.errors import LocalEntryNotFoundError

    def fake_snapshot_download(repo_id, **kwargs):
        assert kwargs.get("local_files_only") is True
        raise LocalEntryNotFoundError("not cached")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)
    result = runner.invoke(app, ["model", "pull", "whisper-large-v3", "--offline"])
    assert result.exit_code == ExitCode.OFFLINE
    assert "tt model pull" in result.output


def test_model_compile_is_documented_stub(runner):
    result = runner.invoke(app, ["model", "compile", "whisper-large-v3"])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "not available yet" in result.output


# -- stop / rm ---------------------------------------------------------------------
@pytest.fixture
def fake_model_manager(model_manager_bin):
    return model_manager_bin


@pytest.fixture
def always_tty(monkeypatch):
    """CliRunner replaces sys.stdin, so the confirmation seam is patched instead."""
    monkeypatch.setattr("tenstorrent.commands.model._stdin_isatty", lambda: True)


@pytest.fixture
def fake_checkout(tmp_path, monkeypatch):
    """A stand-in tt-inference-server checkout with per-model leftovers, wired
    through the TT_TOOL_BIN_* seam so nothing writes into the real one."""
    root = tmp_path / "inference-repo"
    logs = root / "workflow_logs" / "docker_server"
    logs.mkdir(parents=True)
    (logs / "vllm_2026-01-01_00-00-00_Llama-3.1-8B-Instruct_p300x2_server.log").write_text(
        "x" * 100
    )
    (logs / "vllm_2026-01-01_00-00-00_Qwen3-32B_p300x2_server.log").write_text("y" * 50)
    volume = root / "persistent_volume" / "volume_id_tt-transformers-Llama-3.1-8B-Instruct-v0.0.1"
    volume.mkdir(parents=True)
    (volume / "blob").write_text("z" * 200)
    entry = root / "run.py"
    entry.write_text("#!/usr/bin/env python3\n")
    monkeypatch.setenv("TT_TOOL_BIN_TT_INFERENCE_SERVER", str(entry))
    return root


@pytest.mark.fakes_only
def test_model_rm_bundle_delegates_to_tt_model(
    runner, fake_model_manager, always_tty, isolated_dirs
):
    result = runner.invoke(
        app, ["model", "rm", "ns/bundle", "--keep-cache", "--include-weights", "--yes"]
    )
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["rm", "ns/bundle", "--keep-cache", "--include-weights"]


@pytest.mark.fakes_only
def test_model_rm_bundle_dry_run_runs_nothing(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["model", "rm", "ns/bundle", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "would remove via tt-model: rm" in result.output
    assert not fake_model_manager.exists()  # tt-model never invoked


@pytest.mark.fakes_only
def test_model_stop_bundle_delegates_to_tt_model(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["model", "stop", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["stop", "ns/bundle"]


@pytest.fixture
def local_manifest(tmp_path):
    """A locally built package, served from its manifest path (tt serve accepts it)."""
    path = tmp_path / "cohost-vision" / "tt_kernel_manifest.json"
    path.parent.mkdir()
    path.write_text('{"name": "cohost-vision", "kind": "container"}')
    return path


@pytest.mark.fakes_only
def test_model_stop_accepts_a_local_manifest_path(
    runner, fake_model_manager, local_manifest, isolated_dirs
):
    result = runner.invoke(app, ["model", "stop", str(local_manifest)])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["stop", str(local_manifest)]


def test_model_stop_a_missing_manifest_path_is_an_unknown_model(runner, tmp_path, isolated_dirs):
    result = runner.invoke(app, ["model", "stop", str(tmp_path / "x" / "tt_kernel_manifest.json")])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output


def test_model_rm_removes_only_the_named_models_artifacts(
    runner, fake_checkout, always_tty, isolated_dirs
):
    """Underscore-delimited matching keeps one model's logs out of another's rm."""
    result = runner.invoke(
        app, ["model", "rm", "Llama-3.1-8B-Instruct", "--yes", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    kinds = sorted(r["kind"] for r in payload["artifacts"])
    assert kinds == ["logs", "volume"]
    assert payload["images_removed"] == []  # images are shared, never removed
    logs = fake_checkout / "workflow_logs" / "docker_server"
    assert not (logs / "vllm_2026-01-01_00-00-00_Llama-3.1-8B-Instruct_p300x2_server.log").exists()
    assert (logs / "vllm_2026-01-01_00-00-00_Qwen3-32B_p300x2_server.log").exists()
    assert list((fake_checkout / "persistent_volume").glob("volume_id_*")) == []


def test_model_rm_dry_run_deletes_nothing(
    runner, fake_checkout, isolated_dirs
):
    result = runner.invoke(
        app, ["model", "rm", "Llama-3.1-8B-Instruct", "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["dry_run"] is True
    logs = fake_checkout / "workflow_logs" / "docker_server"
    assert (logs / "vllm_2026-01-01_00-00-00_Llama-3.1-8B-Instruct_p300x2_server.log").exists()


def test_model_rm_keeps_weights_by_default(
    runner, fake_checkout, always_tty, isolated_dirs, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.cached_weights", lambda repo, config: (["abc"], 16_000_000_000)
    )
    deleted = []
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.delete_cached_weights",
        lambda repo, config: deleted.append(repo) or 0,
    )
    result = runner.invoke(
        app, ["model", "rm", "Llama-3.1-8B-Instruct", "--yes", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["weights_kept_bytes"] == 16_000_000_000
    assert deleted == []  # nothing touched the HF cache
    assert all(r["kind"] != "weights" for r in payload["artifacts"])


def test_model_rm_include_weights_deletes_them(
    runner, fake_checkout, always_tty, isolated_dirs, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.cached_weights", lambda repo, config: (["abc"], 16_000_000_000)
    )
    deleted = []
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.delete_cached_weights",
        lambda repo, config: (deleted.append(repo), 16_000_000_000)[1],
    )
    result = runner.invoke(
        app,
        ["model", "rm", "Llama-3.1-8B-Instruct", "--include-weights", "--yes", "--json"],
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["weights_kept_bytes"] == 0
    assert deleted == ["meta-llama/Llama-3.1-8B-Instruct"]


def test_model_rm_without_confirmation_is_usage(runner, fake_checkout, isolated_dirs, monkeypatch):
    """Non-interactive without --yes must not be a silent yes."""
    monkeypatch.setattr("tenstorrent.commands.model._stdin_isatty", lambda: False)
    result = runner.invoke(app, ["model", "rm", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.USAGE
    assert "--dry-run" in result.output


def test_model_rm_unknown_name_is_usage(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "rm", "Llama-3.1-8B-Instrukt", "--yes"])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output


@pytest.mark.fakes_only
def test_model_rm_bundle_does_not_install_tt_model(runner, uv_bin, isolated_dirs):
    """Teardown must not install the tool: a working fake uv is wired here, so an
    install *would* succeed — the point is that it is never attempted."""
    result = runner.invoke(app, ["model", "rm", "ns/bundle", "--yes"])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert "not installed" in result.output
    assert not uv_bin.exists()  # uv never ran


@pytest.mark.fakes_only
def test_model_stop_bundle_does_not_install_tt_model(runner, uv_bin, isolated_dirs):
    result = runner.invoke(app, ["model", "stop", "ns/bundle"])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert not uv_bin.exists()


@pytest.mark.fakes_only
def test_serve_still_installs_tt_model_on_demand(runner, uv_bin, isolated_dirs):
    """The contrast: serving a bundle *should* install the tool lazily."""
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert uv_bin.exists(), result.output  # uv was invoked to install tt-model
    argv = json.loads(uv_bin.read_text().splitlines()[0])
    assert argv[:2] == ["tool", "install"]
    assert argv[2].startswith("tt-model @ git+")


# -- stopping catalog-model containers ---------------------------------------------
def _container(cid, *, snapshot=None, volume=None, name=None, image="img:1"):
    mounts = []
    if snapshot:
        mounts.append({"Type": "bind", "Source": snapshot})
    if volume:
        mounts.append({"Type": "volume", "Name": volume})
    return {
        "Id": cid,
        "Name": f"/{name or 'tt-inference-server-' + cid[:4]}",
        "Config": {"Image": image},
        "Mounts": mounts,
    }


@pytest.mark.fakes_only
def test_model_stop_matches_a_container_by_its_weights_mount(
    runner, fake_docker, isolated_dirs
):
    """`tt serve` always passes --host-hf-cache, so the HF snapshot bind mount is
    what identifies the model — the container name is a random uuid."""
    set_containers, stop_log = fake_docker
    set_containers([
        _container(
            "aaaaaaaaaaaa11",
            snapshot="/hf/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/rev",
        ),
        _container("bbbbbbbbbbbb22", snapshot="/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"),
    ])
    result = runner.invoke(app, ["model", "stop", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert stop_log.read_text().split() == ["aaaaaaaaaaaa"]  # the Qwen one untouched


@pytest.mark.fakes_only
def test_model_stop_matches_a_container_by_its_named_volume(
    runner, fake_docker, isolated_dirs
):
    """Without a host HF cache the weights live in a volume named
    volume_id_<impl>-<model> — generate_docker_volume_name drops the version so an
    image upgrade reuses the volume. impl_id contains hyphens, so the match is on
    the model-name suffix."""
    set_containers, stop_log = fake_docker
    set_containers([_container("cccccccccccc33", volume="volume_id_tt-transformers-Qwen3-32B")])
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B"])
    assert result.exit_code == 0, result.output
    assert stop_log.read_text().split() == ["cccccccccccc"]


@pytest.mark.fakes_only
def test_model_stop_accepts_the_hf_repo_as_the_name(
    runner, fake_docker, isolated_dirs
):
    set_containers, stop_log = fake_docker
    set_containers([
        _container(
            "dddddddddddd44",
            snapshot="/hf/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/rev",
        )
    ])
    result = runner.invoke(app, ["model", "stop", "meta-llama/Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert stop_log.read_text().strip() == "dddddddddddd"


@pytest.mark.fakes_only
def test_model_stop_stops_every_container_for_the_model(
    runner, fake_docker, isolated_dirs
):
    """The same model served twice (different ports) means two containers."""
    set_containers, stop_log = fake_docker
    snapshot = "/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"
    set_containers([
        _container("eeeeeeeeeeee55", snapshot=snapshot),
        _container("ffffffffffff66", snapshot=snapshot),
    ])
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B", "--json"])
    assert result.exit_code == 0, result.output
    assert len(json.loads(result.output)["stopped"]) == 2
    assert sorted(stop_log.read_text().split()) == ["eeeeeeeeeeee", "ffffffffffff"]


@pytest.mark.fakes_only
def test_model_stop_when_nothing_is_running_is_ok(
    runner, fake_docker, isolated_dirs
):
    set_containers, stop_log = fake_docker
    set_containers([])
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B"])
    assert result.exit_code == ExitCode.OK
    assert not stop_log.exists()


@pytest.mark.fakes_only
def test_model_stop_reports_unidentifiable_containers_instead_of_guessing(
    runner, fake_docker, isolated_dirs
):
    """A --host-weights-dir container may encode nothing about its model. Never
    stop a server on a guess."""
    set_containers, stop_log = fake_docker
    set_containers([_container("999999999999aa", snapshot="/opt/my-weights")])
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B"])
    assert result.exit_code == ExitCode.ERROR
    assert "could not be identified" in result.output
    assert not stop_log.exists()


def test_model_stop_without_a_container_runtime_is_tool_missing(
    runner, isolated_dirs, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.shutil.which", lambda name: None
    )
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B"])
    assert result.exit_code == ExitCode.TOOL_MISSING


# -- logs --------------------------------------------------------------------------
@pytest.fixture
def docker_argv_log(fake_docker, monkeypatch, tmp_path):
    """Where tests/fakes/bin/docker records `docker logs` invocations."""
    log = tmp_path / "docker-argv.jsonl"
    monkeypatch.setenv("FAKE_DOCKER_ARGV_LOG", str(log))
    return log


def _docker_logs_calls(log: Path) -> list[list[str]]:
    if not log.exists():
        return []
    return [json.loads(line)["argv"] for line in log.read_text().splitlines()]


@pytest.mark.fakes_only
def test_model_logs_bundle_delegates_to_tt_model(
    runner, fake_model_manager, fake_docker, isolated_dirs
):
    result = runner.invoke(app, ["model", "logs", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["logs", "ns/bundle"]


@pytest.mark.fakes_only
def test_model_logs_bundle_forwards_follow_and_profile(
    runner, fake_model_manager, fake_docker, isolated_dirs
):
    result = runner.invoke(
        app, ["model", "logs", "ns/bundle", "--follow", "--profile", "fast"]
    )
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["logs", "ns/bundle", "--follow", "--profile", "fast"]


@pytest.mark.fakes_only
def test_model_logs_accepts_a_local_manifest_path(
    runner, fake_model_manager, fake_docker, local_manifest, isolated_dirs
):
    result = runner.invoke(app, ["model", "logs", str(local_manifest), "--follow"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["logs", str(local_manifest), "--follow"]


@pytest.mark.fakes_only
def test_model_logs_thin_bundle_shows_its_serve_log(
    runner, fake_model_manager, thin_bundle, isolated_dirs
):
    logs = isolated_dirs / "data" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    (logs / "serve-acme--thin-20260101-000000.log").write_text("old run\n")
    newest = logs / "serve-acme--thin-20260301-000000.log"
    newest.write_text("installing\nApplication startup complete.\n")
    os.utime(newest, (2_000_000_000, 2_000_000_000))
    result = runner.invoke(app, ["model", "logs", thin_bundle.repo_id, "--tail", "1"])
    assert result.exit_code == 0, result.output
    assert "Application startup complete." in result.output
    assert "installing" not in result.output and "old run" not in result.output
    assert not fake_model_manager.exists()  # tt-model's logs are for containers only


@pytest.mark.fakes_only
def test_model_stop_takes_the_model_id_a_thin_bundle_serves(
    runner, fake_model_manager, thin_bundle
):
    """`tt model check` and the API name the weights, not the bundle; either stops it."""
    thin_bundle.serve()
    result = runner.invoke(app, ["model", "stop", "acme/Thin-Weights"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["stop", "acme/thin"]


@pytest.mark.fakes_only
def test_model_logs_does_not_pass_off_an_old_log_for_a_server_tt_did_not_start(
    runner, thin_bundle, isolated_dirs
):
    logs = isolated_dirs / "data" / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    old = logs / "serve-acme--thin-20260101-000000.log"
    old.write_text("an earlier run\n")
    os.utime(old, (1_000_000_000, 1_000_000_000))
    thin_bundle.serve()  # started outside tt serve, after that log was written
    result = runner.invoke(app, ["model", "logs", thin_bundle.repo_id])
    assert result.exit_code == ExitCode.ERROR, result.output
    assert "not from `tt serve`" in result.output
    assert "an earlier run" not in result.output


@pytest.mark.fakes_only
def test_model_logs_thin_bundle_rejects_container_only_flags(runner, thin_bundle):
    result = runner.invoke(app, ["model", "logs", thin_bundle.repo_id, "--profile", "p150"])
    assert result.exit_code == ExitCode.USAGE


def _tt_model_container(repo: str, profile: str, *, running: bool = True) -> dict:
    return {
        "Id": f"{abs(hash((repo, profile))):012x}"[:12],
        "Name": f"/tt-model-{repo.split('/')[-1]}-{profile}",
        "Config": {"Image": "tt-model/x:1"},
        "Labels": {
            "org.tenstorrent.tt-model": repo.split("/")[-1],
            "org.tenstorrent.tt-model.repo": repo,
            "org.tenstorrent.tt-model.profile": profile,
            "org.tenstorrent.tt-model.weights": f"{repo}-weights",
        },
        "State": {"Running": running},
    }


@pytest.mark.fakes_only
def test_model_stop_and_logs_take_the_model_id_a_container_serves(
    runner, fake_model_manager, fake_docker, isolated_dirs
):
    """A container reports its weights repo as the model id; either name reaches it."""
    set_containers, _ = fake_docker
    set_containers([_tt_model_container("ns/bundle", "p150x2")])
    for argv, expected in (
        (["model", "stop", "ns/bundle-weights"], ["stop", "ns/bundle"]),
        (["model", "logs", "ns/bundle-weights"], ["logs", "ns/bundle", "--profile", "p150x2"]),
    ):
        result = runner.invoke(app, argv)
        assert result.exit_code == 0, result.output
        assert json.loads(fake_model_manager.read_text().splitlines()[-1])["argv"] == expected


@pytest.mark.fakes_only
def test_model_logs_bundle_names_the_running_profile(
    runner, fake_model_manager, fake_docker, isolated_dirs
):
    """tt-model's own default matches profile names as substrings (p150 claims the
    p150x2 container), so tt names the profile it can see running."""
    set_containers, _ = fake_docker
    set_containers(
        [
            _tt_model_container("ns/bundle", "p150x2"),
            _tt_model_container("ns/bundle", "p150", running=False),
            _tt_model_container("ns/other", "p150"),
        ]
    )
    result = runner.invoke(app, ["model", "logs", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["logs", "ns/bundle", "--profile", "p150x2"]


@pytest.mark.fakes_only
def test_model_logs_bundle_leaves_the_profile_to_tt_model_when_ambiguous(
    runner, fake_model_manager, fake_docker, isolated_dirs
):
    set_containers, _ = fake_docker
    set_containers(
        [_tt_model_container("ns/bundle", "a"), _tt_model_container("ns/bundle", "b")]
    )
    result = runner.invoke(app, ["model", "logs", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["logs", "ns/bundle"]


@pytest.mark.fakes_only
def test_model_logs_bundle_reports_a_tt_model_failure(
    runner, fake_model_manager, fake_docker, isolated_dirs, monkeypatch
):
    monkeypatch.setenv("FAKE_TT_MODEL_FAIL", "1")
    result = runner.invoke(app, ["model", "logs", "ns/bundle"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "failed (exit 1)" in result.output


@pytest.mark.fakes_only
@pytest.mark.parametrize("flag", [["--since", "10m"], ["--tail", "5"]])
def test_model_logs_bundle_rejects_since_and_tail(
    runner, fake_model_manager, isolated_dirs, flag
):
    """tt-model logs knows only --follow/--profile; say so instead of dropping the flag."""
    result = runner.invoke(app, ["model", "logs", "ns/bundle", *flag])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "docker logs" in result.output
    assert not fake_model_manager.exists()  # tt-model never invoked


@pytest.mark.fakes_only
def test_model_logs_bundle_does_not_install_tt_model(runner, uv_bin, isolated_dirs):
    result = runner.invoke(app, ["model", "logs", "ns/bundle"])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert not uv_bin.exists()


def test_model_logs_unknown_name_is_usage(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "logs", "Llama-3.1-8B-Instrukt"])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output


def test_model_logs_rejects_json(runner, fake_checkout, isolated_dirs):
    result = runner.invoke(app, ["--json", "model", "logs", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.USAGE
    assert "plain text" in result.output


def test_model_logs_profile_is_bundle_only(runner, fake_checkout, isolated_dirs):
    result = runner.invoke(
        app, ["model", "logs", "Llama-3.1-8B-Instruct", "--profile", "x"]
    )
    assert result.exit_code == ExitCode.USAGE
    assert "profiles" in result.output


@pytest.fixture
def checkout_with_log_history(fake_checkout):
    """fake_checkout plus an older Llama server log, a run.py log and a spec sidecar,
    with mtimes ordered so "newest" is unambiguous."""
    import os

    logs = fake_checkout / "workflow_logs"
    old = logs / "docker_server" / "vllm_2025-12-31_00-00-00_Llama-3.1-8B-Instruct_p300x2_server.log"
    old.write_text("old line 1\nold line 2\n")
    run_log = logs / "run_logs" / "run_2026-01-01_00-00-00_Llama-3.1-8B-Instruct_server_abcd1234.log"
    run_log.parent.mkdir()
    run_log.write_text("run.py line\n")
    spec = logs / "runtime_model_specs" / "runtime_model_spec_2026-01-02_Llama-3.1-8B-Instruct_x.json"
    spec.parent.mkdir()
    spec.write_text("{}")
    newest = logs / "docker_server" / "vllm_2026-01-01_00-00-00_Llama-3.1-8B-Instruct_p300x2_server.log"
    newest.write_text("line 1\nline 2\nline 3\n")
    for i, path in enumerate([old, run_log, newest, spec]):
        os.utime(path, (1_700_000_000 + i, 1_700_000_000 + i))
    return newest


def test_model_logs_prints_the_newest_matching_log_file(
    runner, checkout_with_log_history, isolated_dirs
):
    """Newest by mtime among *_<model>_*.log — not the newer .json sidecar, not the
    other model's file, not an older run."""
    result = runner.invoke(app, ["model", "logs", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "line 1\nline 2\nline 3\n"
    assert str(checkout_with_log_history) in result.output  # the "showing" line


def test_model_logs_tail_prints_the_last_n_lines(
    runner, checkout_with_log_history, isolated_dirs
):
    result = runner.invoke(
        app, ["model", "logs", "Llama-3.1-8B-Instruct", "--tail", "2", "--quiet"]
    )
    assert result.exit_code == 0, result.output
    assert result.stdout == "line 2\nline 3\n"


def test_model_logs_without_a_matching_file_is_an_error(
    runner, fake_checkout, isolated_dirs
):
    """A model in the catalog that was never served here: say so, point at tt serve."""
    result = runner.invoke(app, ["model", "logs", "whisper-large-v3"])
    assert result.exit_code == ExitCode.ERROR
    assert "No logs for whisper-large-v3" in result.output
    assert "tt serve whisper-large-v3" in result.output


def test_model_logs_without_a_checkout_is_an_error(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "logs", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.ERROR
    assert "No logs for" in result.output


@pytest.mark.fakes_only
def test_model_logs_since_uses_docker_logs_on_the_running_container(
    runner, fake_docker, docker_argv_log, fake_checkout, isolated_dirs
):
    set_containers, _ = fake_docker
    set_containers([
        _container(
            "aaaaaaaaaaaa11",
            snapshot="/hf/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/rev",
        ),
        _container("bbbbbbbbbbbb22", snapshot="/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"),
    ])
    result = runner.invoke(
        app,
        ["model", "logs", "Llama-3.1-8B-Instruct", "--since", "10m", "--tail", "5", "-f"],
    )
    assert result.exit_code == 0, result.output
    assert _docker_logs_calls(docker_argv_log) == [
        ["logs", "--since", "10m", "--tail", "5", "--follow", "aaaaaaaaaaaa"]
    ]


@pytest.mark.fakes_only
def test_model_logs_since_without_a_running_container_is_usage(
    runner, fake_docker, docker_argv_log, fake_checkout, isolated_dirs
):
    """The file has no time index, so --since needs the live container."""
    set_containers, _ = fake_docker
    set_containers([
        _container("bbbbbbbbbbbb22", snapshot="/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"),
    ])
    result = runner.invoke(app, ["model", "logs", "Llama-3.1-8B-Instruct", "--since", "10m"])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "--tail" in result.output
    assert _docker_logs_calls(docker_argv_log) == []


# -- combined catalog + community listing -------------------------------------------
def _stub_bundles(monkeypatch, entries):
    """Replace the Hub query; the suite must stay network-free."""
    from tenstorrent.modelhub.bundles import BundleInfo

    made = [BundleInfo(**e) for e in entries]
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.search_community", lambda **kw: made
    )
    return made


def _table_header(output: str) -> str:
    """The rendered header row. Matched on the box-drawing column separator, not
    on a column name: the caption mentions dropped columns, so searching for one
    of those names finds a wrapped caption line and asserts nothing."""
    return next(line for line in output.splitlines() if "┃" in line)


def _json_payload(output: str) -> dict:
    """Parse --json output, skipping a leading detection-warning line: with no
    tt-smi wired and neither --hw nor --all given, detection runs once for the
    combined listing and warns before the payload."""
    return json.loads(output[output.index("{"):])


_CATALOG_SOURCES = ("tt-inference-server", "tt-studio")


def _community_names(payload: dict) -> set[str]:
    return {m["name"] for m in payload["models"] if m["source"] not in _CATALOG_SOURCES}


def test_model_list_shows_catalog_and_community_together(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "kind": "container", "engine": "vLLM",
         "arch": ["blackhole"], "downloads": 3, "installed": True},
        {"name": "ns/beta", "kind": "thin", "engine": "vLLM",
         "arch": ["wormhole_b0", "1x4"], "hardware": ["n300"], "installed": False},
    ])
    result = runner.invoke(app, ["model", "list", "--all"])
    assert result.exit_code == 0, result.output
    assert "ns/alpha" in result.output and "ns/beta" in result.output
    assert "Qwen3-32B" in result.output  # a catalog model, alongside the bundles
    assert "n300" in result.output
    header = _table_header(result.output)
    assert [c.strip() for c in header.strip("┃").split("┃")] == [
        "name",
        "source",
        "engine",
        "serving profiles",
        "weights",
    ]


def test_model_list_keeps_every_name_whole_on_a_narrow_terminal(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [
        {"name": "tenstorrent/Llama-3.1-70B-Instruct-vllm-bundle", "kind": "container",
         "engine": "vLLM", "arch": ["wormhole_b0"], "hardware": ["n300"],
         "installed": False},
    ])
    monkeypatch.setenv("COLUMNS", "40")
    result = runner.invoke(app, ["model", "list", "--community", "--all"])
    assert result.exit_code == 0, result.output
    assert "…" not in result.output
    assert "tenstorrent/Llama-3.1-70B-Instruct-vllm-bundle" in _column(result.output, 0)
    assert "n300" in _column(result.output, 3)


def test_model_list_writes_the_completion_cache(runner, monkeypatch, isolated_dirs):
    # Tab completion must never query the Hub, so the listing is what teaches
    # `tt serve <TAB>` the community bundle ids.
    from tenstorrent.modelhub import bundles, completions

    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "kind": "container", "engine": "vLLM",
         "arch": ["blackhole"], "installed": False},
    ])
    result = runner.invoke(app, ["model", "list"])
    assert result.exit_code == 0, result.output
    assert bundles.cached_community_names() == ["ns/alpha"]
    assert completions.complete_model("ns/al") == ["ns/alpha"]


def test_model_list_json_contract_includes_community_rows(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "kind": "container", "engine": "vLLM",
         "arch": ["blackhole"], "downloads": 3, "installed": True},
    ])
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    payload = _json_payload(result.output)
    row = next(m for m in payload["models"] if m["name"] == "ns/alpha")
    assert row["source"] == "HuggingFace"
    assert row["type"] is None
    assert row["engines"] == ["vLLM"]


def test_model_list_normalizes_the_vllm_plugin_engine_name(
    runner, monkeypatch, isolated_dirs
):
    """A community bundle reports upstream's own engine tag (vllm-plugin); the
    catalog spells the same engine "vLLM". The table shows one name for both,
    not two spellings of the same engine."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "engine": "vllm-plugin", "installed": False},
    ])
    result = runner.invoke(app, ["model", "list"])
    assert result.exit_code == 0, result.output
    row = next(
        line for line in result.output.splitlines()
        if line.startswith("│") and "ns/alpha" in line
    )
    cells = [c.strip() for c in row.strip("│").split("│")]
    assert cells[2] == "vLLM"  # engines column


def test_model_list_json_keeps_the_raw_engine_tag(
    runner, monkeypatch, isolated_dirs
):
    """The display normalization must not change what --json reports."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "engine": "vllm-plugin", "installed": False},
    ])
    result = runner.invoke(app, ["model", "list", "--json"])
    payload = _json_payload(result.output)
    row = next(m for m in payload["models"] if m["name"] == "ns/alpha")
    assert row["engines"] == ["vllm-plugin"]


def test_model_list_cached_filters_community_to_installed(
    runner, monkeypatch, isolated_dirs
):
    """--cached means "what is on this machine": it keeps the catalog's cached
    rows and the community's local rows, dropping the Hub-only listing."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "installed": True},
        {"name": "ns/beta", "installed": False},
    ])
    _stub_local(monkeypatch, [{"name": "ns/alpha"}])
    result = runner.invoke(app, ["model", "list", "--all", "--cached", "--json"])
    payload = _json_payload(result.output)
    community = [
        (m["name"], m["source"]) for m in payload["models"] if m["source"] not in _CATALOG_SOURCES
    ]
    assert community == [("ns/alpha", "local")]


@pytest.mark.fakes_only
def test_model_list_defaults_to_this_machines_detected_hardware(
    runner, smi_bin, monkeypatch, isolated_dirs
):
    """With no --hw and no --all, community rows are filtered to what this
    machine can actually run too, not the whole Hub catalog."""
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "normal")  # detects as p300
    _stub_bundles(monkeypatch, [
        {"name": "ns/fits", "arch": ["blackhole"], "hardware": ["p150"]},
        {"name": "ns/too-big", "arch": ["blackhole"], "hardware": ["p300x2"]},
    ])
    result = runner.invoke(app, ["model", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert _community_names(json.loads(result.output)) == {"ns/fits"}


@pytest.mark.fakes_only
def test_model_list_all_skips_detection(runner, smi_bin, monkeypatch, isolated_dirs):
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "normal")  # detects as p300
    _stub_bundles(monkeypatch, [
        {"name": "ns/fits", "arch": ["blackhole"], "hardware": ["p150"]},
        {"name": "ns/too-big", "arch": ["blackhole"], "hardware": ["p300x2"]},
    ])
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert _community_names(payload) == {"ns/fits", "ns/too-big"}
    assert "resnet-50" in {m["name"] for m in payload["models"]}  # catalog, too
    assert smi_bin.exists() is False  # --all never shells tt-smi


def test_model_list_with_no_detection_tool_shows_everything(
    runner, monkeypatch, isolated_dirs
):
    """No tt-smi wired: detection degrades to a warning and the unfiltered list,
    same as the catalog side — a data gap must never hide an entry outright."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/alpha", "arch": ["blackhole"], "hardware": ["p150"]},
    ])
    result = runner.invoke(app, ["model", "list"])
    assert result.exit_code == 0, result.output
    assert "device detection skipped" in result.output
    assert "ns/alpha" in result.output


def test_model_list_hw_matches_a_bundle_needing_no_more_chips(
    runner, monkeypatch, isolated_dirs
):
    """--hw p300 (2 blackhole chips) matches a bundle needing fewer or exactly as
    many chips of the same arch, not just an identical board tag."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/fits", "arch": ["blackhole"], "hardware": ["p150"]},  # 1 chip
        {"name": "ns/exact", "arch": ["blackhole"], "hardware": ["p300"]},  # 2 chips
        {"name": "ns/too-big", "arch": ["blackhole"], "hardware": ["p150x4"]},  # 4 chips
        {"name": "ns/wrong-arch", "arch": ["wormhole_b0"], "hardware": ["n150"]},
        {"name": "ns/untagged", "arch": ["blackhole"]},
    ])
    result = runner.invoke(app, ["model", "list", "--hw", "p300", "--json"])
    assert result.exit_code == 0, result.output
    assert _community_names(json.loads(result.output)) == {"ns/fits", "ns/exact"}


def test_model_list_hw_shows_the_profiles_column(
    runner, monkeypatch, isolated_dirs
):
    """--hw keeps the profiles column, showing only the tag(s) that satisfy the
    filter — whether one uses the whole box or part of it is visible by
    comparing it to the --hw value already typed."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/whole-box", "arch": ["blackhole"], "hardware": ["p300x2"]},
        {"name": "ns/part-of-box", "arch": ["blackhole"], "hardware": ["p150"]},
    ])
    result = runner.invoke(app, ["model", "list", "--hw", "p300x2"])
    assert result.exit_code == 0, result.output
    assert "profiles" in _table_header(result.output)
    assert "p300x2" in result.output
    assert "p150" in result.output


def _hardware_cell_by_name(output: str) -> dict[str, str]:
    """The rendered profiles column, keyed by bundle name — one comma-joined
    line per row, so a straight line-by-line parse is enough."""
    rows = {}
    for line in output.splitlines():
        if line.startswith("│") and "ns/" in line:
            cells = [c.strip() for c in line.strip("│").split("│")]
            rows[cells[0]] = cells[-2]  # profiles sits before weights
    return rows


def test_model_list_hw_shows_every_satisfying_tag(
    runner, monkeypatch, isolated_dirs
):
    """A bundle tagged for several boards shows every tag that satisfies --hw,
    not just the one closest to it — a p150x4 bundle that also validates on a
    p150 shows both once --hw asks for something either one fits under, since
    both are things the target can actually run."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/multi", "arch": ["blackhole"], "hardware": ["p150", "p150x4"]},
        {"name": "ns/small-only", "arch": ["blackhole"], "hardware": ["p150"]},
    ])
    result = runner.invoke(app, ["model", "list", "--hw", "p150x4"])
    assert result.exit_code == 0, result.output
    rows = _hardware_cell_by_name(result.output)
    assert rows["ns/multi"] == "p150, p150x4"
    assert rows["ns/small-only"] == "p150"


def test_model_list_hw_shows_an_equivalent_board_alongside_a_subset(
    runner, monkeypatch, isolated_dirs
):
    """p150x4 (four 1-chip boards) and p300x2 (two 2-chip boards) both name 4
    blackhole chips, so a bundle tagged only for the other board still shows
    up under a --hw request expressed as this one. A bundle tagged for every
    size shows every one of them, not just the equivalent or the closest fit."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/tagged-p150x4", "arch": ["blackhole"], "hardware": ["p150x4"]},
        {"name": "ns/tagged-all", "arch": ["blackhole"],
         "hardware": ["p150", "p150x4", "p300x2"]},
        {"name": "ns/subset-only", "arch": ["blackhole"], "hardware": ["p150", "p150x2"]},
    ])
    result = runner.invoke(app, ["model", "list", "--hw", "p300x2"])
    assert result.exit_code == 0, result.output
    rows = _hardware_cell_by_name(result.output)
    assert rows["ns/tagged-p150x4"] == "p150x4"
    assert rows["ns/tagged-all"] == "p150, p150x4, p300x2"
    assert rows["ns/subset-only"] == "p150, p150x2"


def test_model_list_hw_is_case_insensitive(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [{"name": "ns/alpha", "hardware": ["p150x4"]}])
    result = runner.invoke(app, ["model", "list", "--hw", "P150X4", "--json"])
    assert _community_names(json.loads(result.output)) == {"ns/alpha"}


@pytest.mark.fakes_only
def test_model_list_detected_hardware_matches_the_equivalent_explicit_hw(
    runner, smi_bin, monkeypatch, isolated_dirs
):
    """The hardware cell depends only on the resolved target, not on whether it
    came from detection or from --hw: a bundle on a machine that auto-detects
    as p300x2 must read exactly like `--hw p300x2` typed by hand — same rows,
    every fitting tag shown, in both."""
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "multi")  # detects as p300x2
    _stub_bundles(monkeypatch, [
        {"name": "ns/multi", "arch": ["blackhole"],
         "hardware": ["p150", "p150x2", "p300x2"]},
    ])
    detected = runner.invoke(app, ["model", "list"])
    assert detected.exit_code == 0, detected.output
    explicit = runner.invoke(app, ["model", "list", "--hw", "p300x2"])
    assert explicit.exit_code == 0, explicit.output
    assert _hardware_cell_by_name(detected.output) == _hardware_cell_by_name(explicit.output)
    assert _hardware_cell_by_name(detected.output)["ns/multi"] == "p150, p150x2, p300x2"


def test_model_list_type_filter_drops_community_bundles(
    runner, monkeypatch, isolated_dirs
):
    """Community bundles publish no model type, so --type simply excludes them —
    same outcome as any other filter they cannot match, no dedicated error."""
    _stub_bundles(monkeypatch, [{"name": "ns/alpha"}])
    result = runner.invoke(app, ["model", "list", "--all", "--type", "llm", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert _community_names(payload) == set()
    assert "Llama-3.1-8B-Instruct" in {m["name"] for m in payload["models"]}


def test_model_list_rejects_both_scope_flags(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "list", "--community", "--catalog"])
    assert result.exit_code == ExitCode.USAGE
    assert "opposites" in result.output


def test_model_list_community_only_skips_the_catalog(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [{"name": "ns/alpha"}])
    result = runner.invoke(app, ["model", "list", "--community", "--all", "--json"])
    assert result.exit_code == 0, result.output
    payload = _json_payload(result.output)
    assert payload["scope"] == "community"
    assert {m["name"] for m in payload["models"]} == {"ns/alpha"}


def test_model_list_catalog_only_skips_the_hub(runner, monkeypatch, isolated_dirs):
    """--catalog must never query the Hub — it is the fast, network-free path."""
    def boom(**kw):  # pragma: no cover - the Hub must not be reached
        raise AssertionError("the Hub was queried under --catalog")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", boom)
    result = runner.invoke(app, ["model", "list", "--catalog", "--json"])
    assert result.exit_code == 0, result.output
    payload = _json_payload(result.output)
    assert payload["scope"] == "catalog"
    assert "Qwen3-32B" in {m["name"] for m in payload["models"]}


def test_model_list_offline_shows_local_bundles_only(
    runner, monkeypatch, isolated_dirs
):
    """Local installs are entirely on disk, so --offline degrades to them instead of
    refusing the command."""
    from tenstorrent.modelhub.bundles import BundleInfo

    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.local_bundles",
        lambda **kw: [BundleInfo(name="ns/local", source="local", installed=True, verified=True)],
    )

    def boom(**kw):  # pragma: no cover - the Hub must not be reached
        raise AssertionError("the Hub was queried under --offline")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", boom)
    result = runner.invoke(app, ["--offline", "model", "list"])
    assert result.exit_code == 0, result.output
    assert "ns/local" in result.output
    assert "only community bundles installed on this machine" in result.output


def test_model_list_cached_cell_states(runner, monkeypatch, isolated_dirs):
    """Cached with a size vs. not: everything else (referenced but absent, or the
    bundle not pulled so the reference is unknown) reads the same, a dash."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/cached", "installed": True,
         "weights_repo": "org/w", "weights_bytes": 2_000_000_000},
        {"name": "ns/nocache", "installed": True, "weights_repo": "org/w2"},
        {"name": "ns/unpulled", "installed": False},
    ])
    result = runner.invoke(app, ["model", "list"])
    assert result.exit_code == 0, result.output
    # last column is `cached`; compare that cell alone, not the whole row
    cached = {}
    for line in result.output.splitlines():
        if line.startswith("│") and "ns/" in line:
            cells = [c.strip() for c in line.strip("│").split("│")]
            cached[cells[0]] = cells[-1]
    assert cached["ns/cached"] == "✓ 2.0 GB"
    assert cached["ns/nocache"] == "—"  # referenced, but not in the cache
    assert cached["ns/unpulled"] == "—"  # not pulled, so the reference is unknown


def _stub_local(monkeypatch, entries, *, verified=True):
    from tenstorrent.modelhub.bundles import BundleInfo

    made = [
        BundleInfo(source="local", installed=True, verified=verified, **e) for e in entries
    ]
    monkeypatch.setattr("tenstorrent.modelhub.bundles.local_bundles", lambda **kw: made)
    return made


def test_model_list_lists_curated_local_bundles(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [{"name": "ns/published"}])
    _stub_local(monkeypatch, [{"name": "someone/private", "kind": "container"}])
    result = runner.invoke(app, ["model", "list", "--json"])
    assert result.exit_code == 0, result.output
    payload = _json_payload(result.output)
    rows = {
        m["name"]: m["source"] for m in payload["models"] if m["source"] not in _CATALOG_SOURCES
    }
    assert rows == {"ns/published": "HuggingFace", "someone/private": "local"}


def test_model_list_hides_uncurated_local_bundles(runner, monkeypatch, isolated_dirs):
    """An installed bundle outside the community catalog still serves, but is not listed."""
    _stub_bundles(monkeypatch, [])
    _stub_local(monkeypatch, [{"name": "someone/private"}], verified=False)
    result = runner.invoke(app, ["model", "list", "--json"])
    assert result.exit_code == 0, result.output
    assert "someone/private" not in {m["name"] for m in _json_payload(result.output)["models"]}


def _stub_unverified(monkeypatch, entries):
    from tenstorrent.modelhub.bundles import BundleInfo

    made = [BundleInfo(verified=False, **e) for e in entries]
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_unverified", lambda **kw: made)
    return made


_COMMUNITY_SOURCES = ("HuggingFace", "local")


def _community(result) -> dict[str, bool]:
    return {
        m["name"]: m["verified"]
        for m in _json_payload(result.output)["models"]
        if m["source"] in _COMMUNITY_SOURCES
    }


def test_model_list_hides_unverified_bundles_by_default(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [{"name": "ns/good", "verified": True}])
    _stub_unverified(monkeypatch, [{"name": "ns/hub-only"}])
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output
    assert _community(result) == {"ns/good": True}


def test_model_list_include_unverified_adds_them_and_local_installs(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [{"name": "ns/good", "verified": True}])
    _stub_unverified(monkeypatch, [{"name": "ns/hub-only"}])
    _stub_local(monkeypatch, [{"name": "someone/private"}], verified=False)
    result = runner.invoke(app, ["model", "list", "--all", "--include-unverified", "--json"])
    assert result.exit_code == 0, result.output
    assert _community(result) == {"ns/good": True, "ns/hub-only": False, "someone/private": False}
    catalog = [
        m for m in _json_payload(result.output)["models"] if m["source"] not in _COMMUNITY_SOURCES
    ]
    assert {m["source"] for m in catalog} == {"tt-inference-server", "tt-studio"}
    assert all(m["verified"] for m in catalog)


def test_model_list_shows_the_verified_column_only_with_the_flag(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [{"name": "ns/good", "verified": True}])
    _stub_unverified(monkeypatch, [{"name": "ns/hub-only"}])
    plain = runner.invoke(app, ["model", "list", "--all", "--community"])
    assert "verified" not in _table_header(plain.output)
    assert "ns/hub-only" not in plain.output
    flagged = runner.invoke(app, ["model", "list", "--all", "--community", "--include-unverified"])
    assert "verified" in _table_header(flagged.output)
    assert "ns/hub-only" in flagged.output


def test_model_list_include_unverified_degrades_when_the_hub_is_down(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [{"name": "ns/good", "verified": True}])

    def boom(**kw):
        raise TTError("Could not reach the Hugging Face Hub.")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_unverified", boom)
    result = runner.invoke(app, ["model", "list", "--all", "--include-unverified", "--json"])
    assert result.exit_code == 0, result.output
    assert "unverified bundles skipped" in result.output
    assert _community(result) == {"ns/good": True}


def _stub_copies(monkeypatch, entries):
    from tenstorrent.modelhub.bundles import BundleInfo

    made = [BundleInfo(verified=True, **e) for e in entries]
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_verified_copies", lambda **kw: made)
    return made


def test_model_list_shows_tenstorrent_copies_as_verified_by_default(
    runner, monkeypatch, isolated_dirs
):
    """A copy tt-model-manager's `verify` made needs no entry in the curated
    catalog, and --json links it to the bundle it came from."""
    _stub_bundles(monkeypatch, [{"name": "ns/good", "verified": True}])
    _stub_copies(monkeypatch, [{"name": "Tenstorrent/Qwen3-32B", "copy_of": "ns/qwen"}])
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output
    assert _community(result) == {"ns/good": True, "Tenstorrent/Qwen3-32B": True}
    rows = {m["name"]: m for m in _json_payload(result.output)["models"]}
    assert rows["Tenstorrent/Qwen3-32B"]["copy_of"] == "ns/qwen"
    assert rows["ns/good"]["copy_of"] is None


def test_model_list_keeps_the_curated_rows_when_the_copies_cannot_be_fetched(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [{"name": "ns/good", "verified": True}])

    def boom(**kw):
        raise TTError("Could not reach the Hugging Face Hub.")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_verified_copies", boom)
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output
    assert "Tenstorrent copies skipped" in result.output
    assert _community(result) == {"ns/good": True}


def test_model_list_lists_a_curated_copy_once(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [{"name": "Tenstorrent/x", "verified": True}])
    _stub_copies(monkeypatch, [{"name": "tenstorrent/X", "copy_of": "ns/x"}])
    result = runner.invoke(app, ["model", "list", "--all", "--json"])
    names = [m["name"] for m in _json_payload(result.output)["models"]]
    assert [n for n in names if n.lower() == "tenstorrent/x"] == ["Tenstorrent/x"]


@pytest.mark.parametrize("module", ["httpx", "httpx2"])
@pytest.mark.parametrize("flags", [[], ["--include-unverified"]])
def test_model_list_survives_a_hub_outage(
    runner, monkeypatch, curated_catalog, isolated_dirs, flags, module
):
    """huggingface_hub raises httpx (1.x) or httpx2 (2.x) errors, not OSErrors,
    when the Hub is unreachable. The listing keeps the catalog and the curated
    rows and warns."""
    lib = pytest.importorskip(module)

    from tenstorrent.modelhub import bundles

    def down(self, **kw):
        raise lib.ConnectError("[Errno 111] Connection refused")

    curated_catalog("ns/good")
    monkeypatch.setattr(bundles, "search_community", _real_community)
    monkeypatch.setattr(bundles, "search_unverified", _real_unverified)
    monkeypatch.setattr(bundles, "search_verified_copies", _real_copies)
    monkeypatch.setattr("huggingface_hub.HfApi.list_models", down)
    result = runner.invoke(app, ["model", "list", "--all", *flags, "--json"])
    assert result.exit_code == 0, result.output
    assert "Could not reach the Hugging Face Hub" in result.output
    assert _community(result) == {"ns/good": True}
    assert any(m["source"] == "tt-inference-server" for m in _json_payload(result.output)["models"])


def test_model_list_offline_does_not_ask_for_copies(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [])

    def boom(**kw):  # pragma: no cover - must not be reached
        raise AssertionError("asked the Hub for copies under --offline")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_verified_copies", boom)
    result = runner.invoke(app, ["--offline", "model", "list", "--all", "--json"])
    assert result.exit_code == 0, result.output


def test_model_list_include_unverified_conflicts_with_catalog(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "list", "--catalog", "--include-unverified"])
    assert result.exit_code == ExitCode.USAGE


def test_model_list_lists_a_bundle_once_per_source(
    runner, monkeypatch, isolated_dirs
):
    """Published and installed are two different facts about a bundle. Collapsing
    them to one row loses whichever one the merge did not pick."""
    _stub_bundles(monkeypatch, [{"name": "ns/both", "downloads": 7}])
    _stub_local(monkeypatch, [{"name": "ns/both"}])
    result = runner.invoke(app, ["model", "list", "--json"])
    payload = [m for m in _json_payload(result.output)["models"] if m["name"] == "ns/both"]
    assert [m["source"] for m in payload] == ["HuggingFace", "local"]
    assert payload[0]["downloads"] == 7  # only the Hub publishes this


def test_model_list_marks_local_rows_in_the_table(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [])
    _stub_local(monkeypatch, [{"name": "someone/private"}])
    result = runner.invoke(app, ["model", "list"])
    assert "someone/private" in result.output
    assert "local" in result.output
    # the installed column is gone — source carries it now
    assert "installed" not in _table_header(result.output)


# -- pulling things the released spec does not list --------------------------------
@pytest.fixture
def no_hub_probe(monkeypatch):
    """Default: the bundle probe says "not a bundle" without touching the network."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", lambda name: False)


@pytest.mark.fakes_only
def test_model_pull_bundle_delegates_to_tt_model(
    runner, fake_model_manager, monkeypatch, isolated_dirs
):
    """A bundle id installs the bundle, with weights, into the shared HF cache."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", lambda name: True)
    result = runner.invoke(app, ["model", "pull", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["pull", "ns/bundle", "--with-weights"]
    assert record["hf_home"]  # same cache everything else uses


def test_model_pull_plain_hf_repo_fetches_weights_with_a_warning(
    runner, no_hub_probe, monkeypatch, isolated_dirs
):
    """An ordinary HF repo is pullable, but must not imply it is servable."""
    seen = {}

    def fake_download(model, config, *, offline, output):
        seen["repo"] = model.hf_repo
        return Path("/tmp/weights")

    monkeypatch.setattr("tenstorrent.modelhub.hub.download_weights", fake_download)
    result = runner.invoke(app, ["model", "pull", "microsoft/phi-4", "--json"])
    assert result.exit_code == 0, result.output
    assert seen["repo"] == "microsoft/phi-4"
    # Rich wraps warnings at the terminal width, so compare on normalized whitespace
    assert "cannot serve it" in " ".join(result.output.split())  # the warning, on stderr
    # CliRunner merges stderr into output, so parse the JSON document itself
    assert json.loads(result.output[result.output.index("{"):])["kind"] == "weights"


@pytest.mark.fakes_only
def test_model_pull_weights_only_skips_the_bundle_install(
    runner, fake_model_manager, monkeypatch, isolated_dirs
):
    """--weights-only never invokes tt-model, even for a real bundle id."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", lambda name: True)
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.download_weights",
        lambda model, config, **kw: Path("/tmp/w"),
    )
    result = runner.invoke(app, ["model", "pull", "ns/bundle", "--weights-only"])
    assert result.exit_code == 0, result.output
    assert not fake_model_manager.exists()


def test_model_pull_offline_does_not_probe_the_hub(runner, monkeypatch, isolated_dirs):
    def boom(name):  # pragma: no cover - must not run
        raise AssertionError("the Hub was probed under --offline")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", boom)
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.download_weights",
        lambda model, config, **kw: Path("/tmp/w"),
    )
    result = runner.invoke(app, ["--offline", "model", "pull", "ns/whatever"])
    assert result.exit_code == 0, result.output


def test_model_pull_unknown_non_repo_name_is_usage(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "pull", "Llama-3.1-8B-Instrukt"])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output


def test_model_pull_catalog_model_is_unchanged(
    runner, monkeypatch, isolated_dirs
):
    """The spec path must not be disturbed by the new routing."""
    seen = {}
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.download_weights",
        lambda model, config, **kw: seen.setdefault("repo", model.hf_repo) or Path("/tmp/w"),
    )
    result = runner.invoke(app, ["model", "pull", "Llama-3.1-8B-Instruct", "--json"])
    assert result.exit_code == 0, result.output
    assert seen["repo"] == "meta-llama/Llama-3.1-8B-Instruct"
    assert json.loads(result.output)["hf_repo"] == "meta-llama/Llama-3.1-8B-Instruct"


@pytest.mark.fakes_only
def test_model_pull_bundle_flag_skips_detection(
    runner, fake_model_manager, monkeypatch, isolated_dirs
):
    """--bundle is a claim about the name, so no Hub probe happens — the point is a
    private or unreachable repo that detection cannot answer for."""
    def boom(name):  # pragma: no cover - must not run
        raise AssertionError("the Hub was probed despite --bundle")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", boom)
    result = runner.invoke(app, ["model", "pull", "ns/private", "--bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["pull", "ns/private", "--with-weights"]


@pytest.mark.fakes_only
def test_model_pull_bundle_flag_overrides_a_catalog_match(
    runner, fake_model_manager, isolated_dirs
):
    """A spec entry's hf_repo is also repo-shaped; --bundle says which one is meant."""
    result = runner.invoke(
        app, ["model", "pull", "meta-llama/Llama-3.1-8B-Instruct", "--bundle"]
    )
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"][:2] == ["pull", "meta-llama/Llama-3.1-8B-Instruct"]


def test_model_pull_bundle_flag_rejects_a_non_repo_name(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "pull", "Llama-3.1-8B-Instruct", "--bundle"])
    assert result.exit_code == ExitCode.USAGE
    assert "not a bundle id" in result.output


def test_model_pull_rejects_both_direction_flags(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "pull", "ns/x", "--bundle", "--weights-only"])
    assert result.exit_code == ExitCode.USAGE
    assert "opposites" in result.output


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    "argv",
    [
        ["serve", "ns/bundle"],
        ["model", "pull", "ns/bundle", "--bundle"],
        ["model", "stop", "ns/bundle"],
        ["model", "rm", "ns/bundle", "--yes"],
        ["model", "logs", "ns/bundle"],
    ],
    ids=["serve", "pull", "stop", "rm", "logs"],
)
def test_every_tt_model_call_gets_the_configured_hf_cache(
    runner, fake_model_manager, always_tty, isolated_dirs, tmp_path, argv
):
    """A configured cache must reach teardown too: `tt-model rm --include-weights`
    deletes from whatever cache its own process resolves, so a stop/rm that skipped
    HF_HOME would act on the default cache and orphan the real weights."""
    configured = tmp_path / "elsewhere"
    assert runner.invoke(
        app, ["config", "set", "paths.hf_model_cache_directory", str(configured)]
    ).exit_code == 0
    result = runner.invoke(app, argv)
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["hf_home"] == str(configured)


@pytest.mark.fakes_only
def test_model_pull_bundle_flag_honours_offline(
    runner, fake_model_manager, isolated_dirs
):
    """--offline means never download; installing a bundle inherently downloads, and
    tt-model's pull has no local-only mode. Refuse rather than reaching the network."""
    result = runner.invoke(app, ["--offline", "model", "pull", "ns/x", "--bundle"])
    assert result.exit_code == ExitCode.OFFLINE
    assert not fake_model_manager.exists()  # tt-model never invoked


# -- studio models in the listing -----------------------------------------------------


def test_model_list_shows_which_backend_serves_each_model(runner):
    result = runner.invoke(app, ["model", "list", "--hw", "p300x2", "--json"])
    assert result.exit_code == 0, result.output
    by_name = {m["name"]: m for m in json.loads(result.output)["models"]}
    assert by_name["Qwen3.5-9B"]["backends"] == ["studio"]
    # in both catalogs: tt-inference-server is the default, studio is offered too
    assert by_name["Llama-3.1-8B-Instruct"]["backends"] == ["inference-server", "studio"]
    table = runner.invoke(app, ["model", "list", "--hw", "p300x2"]).output
    assert "via" not in table


def test_model_list_offers_single_chip_studio_models_on_bigger_boards(runner):
    result = runner.invoke(app, ["model", "list", "--hw", "p150x4", "--type", "llm", "--json"])
    assert result.exit_code == 0, result.output
    names = [m["name"] for m in json.loads(result.output)["models"]]
    assert "Qwen3.5-9B" in names  # a P150 model, run on one chip of the mesh


def test_model_info_for_a_studio_only_model(runner):
    result = runner.invoke(app, ["model", "info", "Qwen3.5-9B"])
    assert result.exit_code == 0, result.output
    assert "studio" in result.output
    assert "tt serve Qwen3.5-9B" in result.output
    assert "one chip" in result.output  # the widened p300x2 row explains itself


@pytest.mark.fakes_only
def test_model_stop_routes_a_studio_only_model_to_studio(runner, studio_bin, fakes_dir):
    """Stopping a studio model stops the model (resetting its chips) and then
    studio's own containers and services, so nothing of studio's is left up."""
    result = runner.invoke(app, ["model", "stop", "Qwen3.5-9B"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in studio_bin.read_text().splitlines()]
    assert calls == [["--stop-model", "Qwen3.5-9B"], ["--stop"]]


@pytest.mark.fakes_only
def test_model_stop_reports_a_studio_teardown_that_fails(runner, studio_bin, monkeypatch):
    monkeypatch.setenv("FAKE_STUDIO_STOP_FAIL", "1")
    result = runner.invoke(app, ["model", "stop", "Qwen3.5-9B"])
    assert result.exit_code == 0, result.output  # the model itself did stop
    assert "`tt-studio --stop` exited with status 1" in result.output


@pytest.mark.fakes_only
def test_model_stop_tears_studio_down_even_when_stop_model_fails(
    runner, studio_bin, monkeypatch
):
    """A model that already died (or never finished deploying) makes
    `--stop-model` fail; studio's stack is up regardless and must still come
    down, and the failure is still reported."""
    monkeypatch.setenv("FAKE_STUDIO_STOP_MODEL_FAIL", "1")
    result = runner.invoke(app, ["model", "stop", "Qwen3.5-9B"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "`tt-studio --stop-model Qwen3.5-9B` exited with status 1" in result.output
    calls = [json.loads(line) for line in studio_bin.read_text().splitlines()]
    assert calls == [["--stop-model", "Qwen3.5-9B"], ["--stop"]]


def test_model_stop_for_studio_does_not_install_studio(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "stop", "Qwen3.5-9B"])
    assert result.exit_code == ExitCode.TOOL_MISSING, result.output
    assert not (isolated_dirs / "data" / "tools").exists()


def test_model_info_for_a_model_both_paths_offer(runner):
    result = runner.invoke(app, ["model", "info", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert "inference-server, studio" in result.output
    assert "--studio" in result.output


def test_model_info_still_says_every_board_a_model_runs_on(runner):
    """Boards whose entry reads identically now share a row, so that a model that
    runs the same way everywhere stops printing ten copies of one line. A board
    that is on the box and absent from this table reads as one the model does not
    run on, so the sharing must name all of them and must not merge two entries
    that differ."""
    result = runner.invoke(app, ["model", "info", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    # p300 and p300x2 say the same thing: one row, both named.
    assert "on p300, p300x2" in result.output
    # n150's context and p150x4's serve_overrides differ from it and from each
    # other, so all three rows are still there.
    assert "on n150" in result.output
    assert "COMPLETE, max context 65536" in result.output
    assert result.output.count("max context 131072") == 2
    assert "served as p300x2" in result.output


@pytest.mark.fakes_only
def test_model_stop_asks_studio_when_studio_deployed_a_shared_model(
    runner, studio_bin, fake_docker
):
    """`tt serve Llama-3.1-8B-Instruct --studio` leaves a container named after
    the model that is not tt-inference-server's; its owner stops it."""
    set_containers, stop_log = fake_docker
    set_containers([
        _container(
            "cccccccccccc33",
            name="Llama-3.1-8B-Instruct",
            image="ghcr.io/tenstorrent/tt-inference-server/vllm-tt-metal-src-release:0.19.0",
        ),
    ])
    result = runner.invoke(app, ["model", "stop", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in studio_bin.read_text().splitlines()]
    assert calls == [["--stop-model", "Llama-3.1-8B-Instruct"], ["--stop"]]
    assert not stop_log.exists()  # docker stop was not used


@pytest.mark.fakes_only
def test_model_stop_keeps_the_inference_server_path_when_studio_is_not_involved(
    runner, studio_bin, fake_docker
):
    set_containers, stop_log = fake_docker
    set_containers([
        _container(
            "dddddddddddd44",
            snapshot="/hf/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/rev",
        ),
    ])
    result = runner.invoke(app, ["model", "stop", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert stop_log.read_text().split() == ["dddddddddddd"]
    assert not studio_bin.exists()


# -- tt model stop --studio -------------------------------------------------------------
def _studio_service(cid, name):
    """One of studio's compose-managed services (backend, frontend, …)."""
    return {
        **_container(cid, name=name, image=f"ghcr.io/tenstorrent/tt-studio/{name}:v2.12.0"),
        "Config": {
            "Image": f"ghcr.io/tenstorrent/tt-studio/{name}:v2.12.0",
            "Labels": {"com.docker.compose.project": "app"},
        },
        "NetworkSettings": {"Networks": {"tt_studio_network": {}}},
    }


def _studio_model(cid, name, image="ghcr.io/tenstorrent/tt-inference-server/vllm:0.25.0"):
    """A model studio deployed: on its network, no compose label."""
    return {
        **_container(cid, name=name, image=image),
        "NetworkSettings": {"Networks": {"tt_studio_network": {}}},
    }


@pytest.fixture(autouse=True)
def studio_host_models(monkeypatch):
    """Models studio runs on the host, as its backend lists them; none unless a
    test sets some, so no test asks a studio that happens to run on the box."""
    found: list[str] = []
    from tenstorrent.backends.serving.studio import StudioBackend

    monkeypatch.setattr(StudioBackend, "_host_models", lambda self: list(found))
    return found


@pytest.fixture
def studio_gone(monkeypatch, tmp_path):
    """Let the fake studio's `--stop-model` remove the container from fake docker."""
    monkeypatch.setenv("FAKE_DOCKER_GONE", str(tmp_path / "docker-gone.log"))


def _studio_calls(log: Path) -> list:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


@pytest.mark.fakes_only
def test_stop_studio_stops_each_model_through_studio_then_its_services(
    runner, studio_bin, fake_docker, studio_gone
):
    set_containers, stop_log = fake_docker
    set_containers([
        _studio_service("eeeeeeeeeeee01", "tt_studio_backend_api_prod"),
        _studio_model("eeeeeeeeeeee02", "tt-inference-server-ab12"),
        _studio_model(
            "eeeeeeeeeeee03", "Qwen3.5-9B", image="ghcr.io/tenstorrent/tt-studio/studio_images:q"
        ),
        _container("ffffffffffff04"),  # tt-inference-server's own: not studio's
    ])
    result = runner.invoke(app, ["model", "stop", "--studio"])
    assert result.exit_code == 0, result.output
    assert _studio_calls(studio_bin) == [
        ["--stop-model", "tt-inference-server-ab12"],
        ["--stop-model", "Qwen3.5-9B"],
        ["--stop"],
    ]
    assert not stop_log.exists()  # studio stopped them, and the other one is untouched
    assert "Stopped TT-Studio (2 model(s), and its services)." in result.output


@pytest.mark.fakes_only
def test_stop_studio_stops_a_model_it_runs_on_the_host(
    runner, studio_bin, fake_docker, studio_gone, studio_host_models
):
    """A v6 bundle runs on the host, where docker cannot see it: studio's own
    deployment list names it, and it is stopped before studio's services."""
    set_containers, stop_log = fake_docker
    set_containers([_studio_service("eeeeeeeeeeee01", "tt_studio_backend_api_prod")])
    studio_host_models.append("tt-model-qwen3.8-27b-qb2-regen-default")
    result = runner.invoke(app, ["model", "stop", "--studio"])
    assert result.exit_code == 0, result.output
    assert _studio_calls(studio_bin) == [
        ["--stop-model", "tt-model-qwen3.8-27b-qb2-regen-default"],
        ["--stop"],
    ]
    assert not stop_log.exists()


@pytest.mark.fakes_only
def test_stop_studio_docker_stops_a_model_studio_could_not(
    runner, studio_bin, fake_docker, studio_gone, monkeypatch
):
    """`--stop` keeps model containers, so one `--stop-model` missed (e.g. still
    loading) must not be left on the chips."""
    monkeypatch.setenv("FAKE_STUDIO_STOP_MODEL_FAIL", "1")
    set_containers, stop_log = fake_docker
    set_containers([
        _studio_service("eeeeeeeeeeee01", "tt_studio_backend_api_prod"),
        _studio_model("eeeeeeeeeeee02", "tt-inference-server-ab12"),
    ])
    result = runner.invoke(app, ["model", "stop", "--studio"])
    assert result.exit_code == 0, result.output
    assert stop_log.read_text().split() == ["eeeeeeeeeeee"]
    assert _studio_calls(studio_bin)[-1] == ["--stop"]
    assert "tt-smi -r" in result.output


@pytest.mark.fakes_only
def test_stop_studio_with_its_backend_down_stops_the_models_with_docker(
    runner, studio_bin, fake_docker, studio_gone
):
    set_containers, stop_log = fake_docker
    set_containers([_studio_model("eeeeeeeeeeee02", "tt-inference-server-ab12")])
    result = runner.invoke(app, ["model", "stop", "--studio"])
    assert result.exit_code == 0, result.output
    assert stop_log.read_text().split() == ["eeeeeeeeeeee"]
    assert _studio_calls(studio_bin) == []  # no services, so nothing for tt-studio to do


@pytest.mark.fakes_only
def test_stop_studio_when_it_is_not_running(runner, studio_bin, fake_docker):
    set_containers, _ = fake_docker
    set_containers([_container("ffffffffffff04")])
    result = runner.invoke(app, ["model", "stop", "--studio"])
    assert result.exit_code == 0, result.output
    assert "TT-Studio is not running." in result.output
    assert _studio_calls(studio_bin) == []


@pytest.mark.fakes_only
def test_stop_studio_reports_a_failed_teardown(
    runner, studio_bin, fake_docker, studio_gone, monkeypatch
):
    monkeypatch.setenv("FAKE_STUDIO_STOP_FAIL", "1")
    set_containers, _ = fake_docker
    set_containers([_studio_service("eeeeeeeeeeee01", "tt_studio_backend_api_prod")])
    result = runner.invoke(app, ["model", "stop", "--studio"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output


@pytest.mark.parametrize("extra", [["Qwen3.5-9B"], ["--profile", "p"]])
def test_stop_studio_takes_no_names_or_profile(runner, extra):
    result = runner.invoke(app, ["model", "stop", "--studio", *extra])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "--studio" in result.output


def test_stop_without_names_or_studio_is_a_usage_error(runner):
    result = runner.invoke(app, ["model", "stop", "--json"])
    assert result.exit_code == ExitCode.USAGE, result.output


# -- tt-model parity: search / profiles / check / login / publish / authoring ------------
def _last_argv(log: Path) -> list[str]:
    return json.loads(log.read_text().splitlines()[-1])["argv"]


@pytest.mark.fakes_only
def test_model_search_delegates_to_tt_model_json(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(
        app, ["model", "search", "acme", "--catalog", "--arch", "blackhole", "--limit", "3"]
    )
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == [
        "search", "acme", "--limit", "3", "--json", "--catalog", "--arch", "blackhole",
    ]
    assert "acme/demo" in result.output
    assert "private-thing" not in result.output  # the fake's --catalog drops private repos


@pytest.mark.fakes_only
def test_model_search_json_is_tts_contract(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(app, ["model", "search", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["query"] == "" and payload["catalog"] is False
    assert [b["name"] for b in payload["bundles"]] == ["acme/demo", "acme/private-thing"]
    assert set(payload["bundles"][0]) == {
        "name", "private", "downloads", "last_modified", "installed",
    }
    assert _last_argv(fake_model_manager) == ["search", "", "--limit", "50", "--json"]


@pytest.mark.fakes_only
def test_model_search_marks_installed_bundles(
    runner, fake_model_manager, isolated_dirs, tmp_path, monkeypatch
):
    root = tmp_path / "tt-model"
    root.mkdir()
    (root / "installed.json").write_text(json.dumps({"acme/demo": {"container": True}}))
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    payload = json.loads(runner.invoke(app, ["model", "search", "--json"]).stdout)
    assert {b["name"]: b["installed"] for b in payload["bundles"]} == {
        "acme/demo": True, "acme/private-thing": False,
    }


@pytest.mark.fakes_only
def test_model_search_non_json_shows_tool_output_only_under_verbose(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    monkeypatch.setenv("FAKE_TT_MODEL_SEARCH_NOT_JSON", "1")
    quiet = runner.invoke(app, ["model", "search"])
    assert quiet.exit_code == ExitCode.TOOL_FAILED
    assert "something other than JSON" in quiet.output
    assert "Traceback" not in quiet.output
    verbose = runner.invoke(app, ["model", "search", "x", "--verbose"])
    assert verbose.exit_code == ExitCode.TOOL_FAILED
    assert "Traceback (most recent call last):" in verbose.output
    assert "fake tt-model: search warning" in verbose.output


@pytest.mark.fakes_only
def test_model_search_feeds_shell_completion(runner, fake_model_manager, isolated_dirs):
    from tenstorrent.modelhub import bundles

    bundles.save_community_cache(["zeta/other"])
    assert runner.invoke(app, ["model", "search"]).exit_code == 0
    assert bundles.cached_community_names() == ["acme/demo", "acme/private-thing", "zeta/other"]


@pytest.mark.fakes_only
def test_model_search_offline_is_refused_without_calling_tt_model(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["--offline", "model", "search"])
    assert result.exit_code == ExitCode.OFFLINE
    assert "list --community --cached" in result.output
    assert not fake_model_manager.exists()


@pytest.mark.fakes_only
def test_model_search_installs_tt_model_when_missing(runner, uv_bin, isolated_dirs, monkeypatch):
    """A search needs the Hub anyway, so a missing tt-model is installed first."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL", raising=False)
    result = runner.invoke(app, ["model", "search", "--json"])
    assert uv_bin.exists(), result.output  # uv was invoked to install tt-model
    argv = json.loads(uv_bin.read_text().splitlines()[0])
    assert argv[:2] == ["tool", "install"]
    assert argv[2].startswith("tt-model @ git+")


@pytest.fixture
def pulled_demo(tmp_path, monkeypatch):
    """acme/demo pulled by tt-model, with two profiles and an authored default."""
    root = tmp_path / "tt-model"
    (root / "pulled" / "acme__demo").mkdir(parents=True)
    (root / "installed.json").write_text(json.dumps({"acme/demo": {"container": True}}))
    (root / "pulled" / "acme__demo" / "tt_kernel_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "5.1",
                "arch": "blackhole",
                "weights": {"repo_id": "acme/demo-weights"},
                "container": {
                    "kind": "vllm-plugin",
                    "image": {"tag": "tt-model/demo:abc"},
                    "serve": {"hardware": "p150x2", "port": 20000},
                    "serve_profiles": [{"name": "p150x2"}, {"name": "p150x4"}],
                    "default_profile": "p150x4",
                },
            }
        )
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return root


@pytest.mark.fakes_only
def test_model_profiles_delegates_for_a_pulled_bundle(
    runner, fake_model_manager, isolated_dirs, pulled_demo
):
    result = runner.invoke(app, ["model", "profiles", "acme/demo"])
    assert result.exit_code == 0, result.output
    # tt-model's own checklist is what the user sees (streamed, so not in CliRunner's
    # capture); tt adds nothing of its own on the human path.
    assert _last_argv(fake_model_manager) == ["profiles", "acme/demo"]


@pytest.mark.fakes_only
def test_model_profiles_json_reads_the_manifest_without_tt_model(
    runner, fake_model_manager, isolated_dirs, pulled_demo
):
    result = runner.invoke(app, ["model", "profiles", "acme/demo", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "model": "acme/demo", "profiles": ["p150x2", "p150x4"], "default": "p150x4",
    }
    assert not fake_model_manager.exists()


@pytest.mark.fakes_only
def test_model_profiles_needs_a_pulled_bundle(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(app, ["model", "profiles", "acme/demo"])
    assert result.exit_code == ExitCode.ERROR
    assert "not pulled" in result.output
    assert not fake_model_manager.exists()


def test_model_profiles_rejects_a_catalog_model(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "profiles", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.USAGE
    assert "tt model info Llama-3.1-8B-Instruct" in result.output


def test_model_profiles_catalog_typo_is_a_catalog_error(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "profiles", "Llama-3.1-8B-Instrukt"])
    assert result.exit_code == ExitCode.USAGE
    assert "tt model list" in result.output


@pytest.mark.fakes_only
def test_model_check_forwards_prompt_body_options_and_the_port(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(
        app, ["model", "check", "hi there", "--port", "8100", "--max-tokens", "8", "--print"]
    )
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == [
        "check", "hi there", "--base-url", "http://127.0.0.1:8100", "--print",
        "--max-tokens", "8",
    ]


@pytest.mark.fakes_only
def test_model_check_defaults_to_the_served_port(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    """With one server running, tt finds its port the way `tt launch` does."""
    monkeypatch.setattr("tenstorrent.commands.launch._local_candidate_ports", lambda appctx: [20010])
    result = runner.invoke(app, ["model", "check"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == ["check", "--base-url", "http://127.0.0.1:20010"]


@pytest.mark.fakes_only
def test_model_check_falls_back_to_tt_models_default_port(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    monkeypatch.setattr("tenstorrent.commands.launch._local_candidate_ports", lambda appctx: [])
    assert runner.invoke(app, ["model", "check", "--model", "acme/w"]).exit_code == 0
    assert _last_argv(fake_model_manager) == [
        "check", "--base-url", "http://127.0.0.1:20000", "--model", "acme/w",
    ]


@pytest.mark.fakes_only
def test_model_check_with_several_servers_asks_for_a_port(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.commands.launch._local_candidate_ports", lambda appctx: [8100, 20000]
    )
    result = runner.invoke(app, ["model", "check"])
    assert result.exit_code == ExitCode.USAGE
    assert "--port" in result.output
    assert not fake_model_manager.exists()


@pytest.mark.fakes_only
def test_only_a_cohost_groups_vllm_ports_are_offered_to_clients(
    runner, fake_model_manager, fake_docker, isolated_dirs, monkeypatch, answering
):
    """A co-host group publishes a port per member plus its status port, and only
    a vLLM member speaks the OpenAI API: `tt model check` (and `tt launch`) must
    find that one server, not refuse with "Several model servers are running"."""
    monkeypatch.setattr(
        "tenstorrent.backends.serving.model_manager.shutil.which",
        lambda name: str(Path(__file__).parent.parent / "fakes" / "bin" / "docker")
        if name == "docker" else None,
    )
    members: dict = {}
    status = answering({"members": members})  # read on each request
    chat, asr = status - 2, status - 1  # the status port is the group's highest
    members["asr"] = {"kind": "app", "port": asr, "ready": True}
    members["chat"] = {"kind": "vllm", "port": chat, "ready": True}
    set_containers, _ = fake_docker
    set_containers([{
        "Id": "dddddddddddd",
        "Name": "/tt-model-assistant-p150",
        "Labels": {"org.tenstorrent.tt-model": "assistant", "tt.model.kind": "cohost"},
        # docker collapses consecutive ports into one range
        "Ports": f"0.0.0.0:{chat}-{status}->{chat}-{status}/tcp, "
                 f"[::]:{chat}-{status}->{chat}-{status}/tcp",
    }])
    result = runner.invoke(app, ["model", "check"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == ["check", "--base-url", f"http://127.0.0.1:{chat}"]


@pytest.mark.fakes_only
def test_model_check_url_strips_a_v1_suffix(runner, fake_model_manager, isolated_dirs):
    assert runner.invoke(
        app, ["model", "check", "--url", "http://box:9000/v1/"]
    ).exit_code == 0
    assert _last_argv(fake_model_manager) == ["check", "--base-url", "http://box:9000"]


def test_model_check_url_and_port_conflict(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "check", "--url", "http://x", "--port", "1"])
    assert result.exit_code == ExitCode.USAGE


@pytest.mark.fakes_only
def test_model_check_never_installs_tt_model(runner, isolated_dirs, monkeypatch):
    """Asking a running server a question must not fetch a git repo first."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL", raising=False)
    result = runner.invoke(app, ["model", "check", "--port", "1"])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert "tt update" in result.output


@pytest.mark.fakes_only
def test_model_login_with_a_token_streams_tt_model(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(app, ["model", "login", "--token", "hf_abc"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == ["login", "--token", "hf_abc"]


@pytest.mark.fakes_only
def test_model_login_without_a_token_hands_over_the_terminal(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    execs = []

    def fake_exec(path, argv, env):
        execs.append(argv)
        raise SystemExit(0)  # the process would be replaced here

    # The Runner's exec seam defaults to os.execvpe; the app builds its Runner
    # lazily, so patching the module attribute is enough.
    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_exec)
    result = runner.invoke(app, ["model", "login"])
    assert result.exit_code == 0, result.output
    assert execs and execs[0][1:] == ["login"]
    assert not fake_model_manager.exists()  # exec'd, never spawned



class _Store:
    """tt's secrets store, as a dict."""

    def __init__(self):
        self.values = {}

    down = False

    def get(self, path):
        if self.down:
            raise RuntimeError("down")
        return self.values.get(path)

    def put(self, path, value):
        if self.down:
            from tenstorrent.errors import TTError

            raise TTError("OpenBao is sealed.", why="The unseal key was refused.",
                          reason="secrets.unseal_failed")
        self.values[path] = value

    def exists(self, path):
        if self.down:
            raise RuntimeError("down")
        return path in self.values

    def delete(self, path):
        if self.down:
            raise RuntimeError("down")
        self.values.pop(path, None)


@pytest.fixture
def secrets_store(monkeypatch):
    from tenstorrent.modelhub import hub

    store = _Store()
    monkeypatch.setattr(hub, "hf_secrets_manager", lambda config: store)
    monkeypatch.setattr(hub, "hf_whoami", lambda token: "ada")
    return store


@pytest.mark.fakes_only
def test_model_login_keeps_the_token_in_tt_secrets_when_there_is_a_store(
    runner, fake_model_manager, secrets_store
):
    result = runner.invoke(app, ["model", "login"], input="hf_abc\n")
    assert result.exit_code == 0, result.output
    assert secrets_store.values == {"huggingface/token": "hf_abc"}
    assert "as ada" in result.output and "hf_abc" not in result.output
    assert not fake_model_manager.exists()  # Hugging Face's plain-file login never ran


@pytest.mark.fakes_only
def test_model_login_with_a_token_flag_uses_the_store_too(runner, fake_model_manager, secrets_store):
    result = runner.invoke(app, ["model", "login", "--token", "hf_abc"])
    assert result.exit_code == 0, result.output
    assert secrets_store.values == {"huggingface/token": "hf_abc"}
    assert not fake_model_manager.exists()


@pytest.mark.fakes_only
def test_model_login_falls_back_to_the_hf_file_when_tt_secrets_fails(
    runner, fake_model_manager, secrets_store, isolated_dirs, monkeypatch, tmp_path
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    monkeypatch.setenv("HF_HOME", str(tmp_path / "hf"))
    secrets_store.down = True
    result = runner.invoke(app, ["model", "login", "--token", "hf_abc"])
    assert result.exit_code == 0, result.output
    assert (tmp_path / "hf" / "token").read_text() == "hf_abc"
    assert "Hugging Face's own login" in " ".join(result.output.split())
    assert secrets_store.values == {}


@pytest.mark.fakes_only
def test_model_login_fallback_says_why_and_names_the_file(
    runner, fake_model_manager, secrets_store, isolated_dirs, monkeypatch, tmp_path
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "custom" / "tok"))
    secrets_store.down = True
    result = runner.invoke(app, ["model", "login", "--token", "hf_abc"])
    assert result.exit_code == 0, result.output
    said = "".join(result.output.split())  # Rich wraps long lines, even inside the path
    assert "OpenBaoissealed.Theunsealkeywasrefused." in said
    assert "".join(str(tmp_path / "custom" / "tok").split()) in said
    assert "hf_abc" not in result.output


@pytest.mark.fakes_only
def test_after_a_fallback_login_an_older_token_in_tt_secrets_no_longer_wins(
    runner, fake_model_manager, secrets_store, isolated_dirs, monkeypatch
):
    from tenstorrent.config.paths import get_paths
    from tenstorrent.config.store import ConfigStore
    from tenstorrent.modelhub import hub

    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    secrets_store.values["huggingface/token"] = "hf_old"
    secrets_store.down = True
    result = runner.invoke(app, ["model", "login", "--token", "hf_new"])
    assert result.exit_code == 0, result.output
    secrets_store.down = False  # `tt secrets init` brought the store back
    assert hub.hf_token(ConfigStore(get_paths())) == ("hf_new", "hf-login")

    again = runner.invoke(app, ["model", "login", "--token", "hf_newer"])
    assert again.exit_code == 0, again.output
    assert "Removed the login file tt wrote earlier" in " ".join(again.output.split())
    assert hub.hf_token(ConfigStore(get_paths())) == ("hf_newer", "tt-secrets")


def test_model_logout_removes_the_stored_token(runner, secrets_store):
    secrets_store.values["huggingface/token"] = "hf_abc"
    result = runner.invoke(app, ["model", "logout"])
    assert result.exit_code == 0, result.output
    assert secrets_store.values == {} and "Removed" in result.output
    again = runner.invoke(app, ["model", "logout", "--json"])
    assert again.exit_code == 0 and json.loads(again.output)["removed"] is False


@pytest.mark.fakes_only
def test_model_logout_removes_the_file_a_fallback_login_wrote(
    runner, fake_model_manager, secrets_store, isolated_dirs, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    secrets_store.values["huggingface/token"] = "hf_old"
    secrets_store.down = True
    assert runner.invoke(app, ["model", "login", "--token", "hf_new"]).exit_code == 0
    token_file = isolated_dirs / "hf" / "token"
    assert token_file.exists()
    secrets_store.down = False
    result = runner.invoke(app, ["model", "logout", "--json"])
    assert result.exit_code == 0, result.output
    out = json.loads(result.output)
    assert out["removed"] and out["removed_secret"] and out["removed_file"] == str(token_file)
    assert not token_file.exists() and secrets_store.values == {}


@pytest.mark.fakes_only
def test_model_logout_works_while_tt_secrets_is_down(
    runner, fake_model_manager, secrets_store, isolated_dirs, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    secrets_store.down = True
    assert runner.invoke(app, ["model", "login", "--token", "hf_new"]).exit_code == 0
    result = runner.invoke(app, ["model", "logout"])
    assert result.exit_code == 0, result.output
    said = " ".join(result.output.split())
    assert "Removed the Hugging Face login file tt wrote" in said
    assert "run `tt model logout` again once it works" in said
    assert not (isolated_dirs / "hf" / "token").exists()


def test_model_logout_names_a_login_file_it_leaves_alone(
    runner, secrets_store, isolated_dirs, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN_PATH", raising=False)
    token_file = isolated_dirs / "hf" / "token"
    token_file.parent.mkdir(parents=True, exist_ok=True)
    token_file.write_text("hf_theirs")
    result = runner.invoke(app, ["model", "logout"])
    assert result.exit_code == 0, result.output
    assert "".join(str(token_file).split()) in "".join(result.output.split())
    assert "hf auth logout" not in result.output
    assert token_file.read_text() == "hf_theirs"

# Stands in for a token left in the file. Deliberately not token-shaped, so secret
# scanners do not mistake the fixture for a credential.
STORED_TOKEN_PLACEHOLDER = "placeholder-standing-in-for-a-stored-token"


@pytest.mark.parametrize(
    "contents",
    [
        f"{STORED_TOKEN_PLACEHOLDER}\n",  # a bare token, no section header
        f"[work]\nhf_token = hf_ok\n{STORED_TOKEN_PLACEHOLDER}\n",  # stray line
    ],
)
def test_model_login_stops_before_a_broken_token_store_can_be_printed(
    runner, fake_model_manager, isolated_dirs, monkeypatch, contents
):
    """huggingface_hub logs configparser's error for an unparseable stored_tokens
    file, and that error quotes the file's lines. tt must not start the login."""
    store = isolated_dirs / "hf" / "stored_tokens"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text(contents)
    execs = []
    monkeypatch.setattr(
        "tenstorrent.tools.runner.os.execvpe", lambda *args: execs.append(args)
    )
    for argv in (["model", "login"], ["model", "login", "--token", "hf_abc"]):
        result = runner.invoke(app, argv)
        assert result.exit_code == ExitCode.CONFIG, result.output
        assert STORED_TOKEN_PLACEHOLDER not in result.output
        assert str(store) in result.output.replace("\n", "")
    assert not execs
    assert not fake_model_manager.exists()  # neither exec'd nor spawned


@pytest.mark.fakes_only
def test_model_login_accepts_a_well_formed_token_store(
    runner, fake_model_manager, isolated_dirs
):
    store = isolated_dirs / "hf" / "stored_tokens"
    store.parent.mkdir(parents=True, exist_ok=True)
    store.write_text("[work]\nhf_token = hf_ok\n")
    result = runner.invoke(app, ["model", "login", "--token", "hf_abc"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == ["login", "--token", "hf_abc"]


def test_stored_tokens_path_follows_hf_token_path(isolated_dirs, monkeypatch, tmp_path):
    from tenstorrent.config.paths import get_paths
    from tenstorrent.config.store import ConfigStore
    from tenstorrent.modelhub import hub

    config = ConfigStore(get_paths())
    assert hub.hf_stored_tokens_path(config) == isolated_dirs / "hf" / "stored_tokens"
    monkeypatch.setenv("HF_TOKEN_PATH", str(tmp_path / "elsewhere" / "token"))
    assert hub.hf_stored_tokens_path(config) == tmp_path / "elsewhere" / "stored_tokens"


def test_model_login_offline_is_refused(runner, isolated_dirs):
    assert runner.invoke(app, ["--offline", "model", "login"]).exit_code == ExitCode.OFFLINE


@pytest.mark.fakes_only
def test_model_publish_asks_then_delegates(
    runner, fake_model_manager, isolated_dirs, always_tty
):
    result = runner.invoke(app, ["model", "publish", "acme/demo"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "makes the repo public" in result.output
    assert _last_argv(fake_model_manager) == ["publish", "acme/demo"]
    assert "listed in the community catalog" in result.output


@pytest.mark.fakes_only
def test_model_publish_declined_does_nothing(
    runner, fake_model_manager, isolated_dirs, always_tty
):
    result = runner.invoke(app, ["model", "publish", "acme/demo"], input="n\n")
    assert result.exit_code == 0
    assert "Nothing was published" in result.output
    assert not fake_model_manager.exists()


@pytest.mark.fakes_only
def test_model_publish_non_interactive_needs_yes(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(app, ["model", "publish", "acme/demo", "--json"])
    assert result.exit_code == ExitCode.USAGE
    assert not fake_model_manager.exists()
    result = runner.invoke(app, ["model", "publish", "acme/demo", "--json", "--yes"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"model": "acme/demo", "listed": True}


@pytest.mark.fakes_only
def test_model_unpublish_needs_no_confirmation(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(app, ["model", "unpublish", "acme/demo"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == ["unpublish", "acme/demo"]
    assert "no longer listed" in result.output


def test_model_publish_rejects_a_non_bundle_id(runner, isolated_dirs):
    assert runner.invoke(app, ["model", "publish", "Llama-3.1-8B-Instruct", "--yes"]).exit_code == ExitCode.USAGE
    assert runner.invoke(app, ["--offline", "model", "unpublish", "acme/demo"]).exit_code == ExitCode.OFFLINE


@pytest.mark.fakes_only
@pytest.mark.parametrize("verb", ["package", "package-thin", "push"])
def test_model_authoring_verbs_pass_everything_through(
    runner, fake_model_manager, isolated_dirs, verb
):
    """The author's flags are tt-model's; tt forwards them verbatim, --help included."""
    result = runner.invoke(
        app, ["model", verb, "--container", "tt-model.yaml", "--out", "build", "--private"]
    )
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == [
        verb, "--container", "tt-model.yaml", "--out", "build", "--private",
    ]
    result = runner.invoke(app, ["model", verb, "--help"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == [verb, "--help"]  # tt-model's help, not tt's
    result = runner.invoke(app, ["model", verb, "-h"])
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == [verb, "--help"]


@pytest.mark.fakes_only
def test_model_authoring_verbs_return_tt_models_exit_code(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    monkeypatch.setenv("FAKE_TT_MODEL_FAIL", "1")
    result = runner.invoke(app, ["model", "push", "build/x"])
    assert result.exit_code == 1  # tt-model's own code, not a tt TOOL_FAILED card
    assert "exited with status" not in result.output


@pytest.mark.fakes_only
def test_model_pull_bundle_force_and_no_weights(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(
        app, ["model", "pull", "acme/demo", "--bundle", "--force", "--no-weights", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == ["pull", "acme/demo", "--force"]
    payload = json.loads(result.stdout)
    assert payload["with_weights"] is False and payload["force"] is True


@pytest.mark.fakes_only
def test_model_pull_bundle_default_still_asks_for_weights(
    runner, fake_model_manager, isolated_dirs
):
    assert runner.invoke(app, ["model", "pull", "acme/demo", "--bundle"]).exit_code == 0
    assert _last_argv(fake_model_manager) == ["pull", "acme/demo", "--with-weights"]


def test_model_pull_bundle_flags_are_refused_for_catalog_and_weights_only(runner, isolated_dirs):
    result = runner.invoke(app, ["model", "pull", "Llama-3.1-8B-Instruct", "--force"])
    assert result.exit_code == ExitCode.USAGE
    assert "--force only applies" in result.output
    result = runner.invoke(
        app, ["model", "pull", "acme/demo", "--weights-only", "--force", "--no-weights"]
    )
    assert result.exit_code == ExitCode.USAGE
    assert "--force and --no-weights only apply" in result.output


def test_model_help_lists_every_tt_model_verb(runner):
    result = runner.invoke(app, ["model", "--help"])
    for verb in ("serve", "search", "profiles", "check", "login", "publish", "unpublish",
                 "package", "package-thin", "push"):
        assert f" {verb} " in result.output or f" {verb}\n" in result.output, verb


# -- info on a tt-model bundle id --------------------------------------------------
# `tt model info` was the one model verb that rejected an id the community listing,
# `tt model pull` and `tt serve` all accept ("Unknown model … run tt model list").
def _pull_bundle_to_disk(tmp_path, repo_id, manifest):
    """What tt-model leaves behind after `pull`: its index entry and the manifest."""
    root = Path(tmp_path) / "xdg-cache" / "tt-model"  # isolated_dirs' XDG_CACHE_HOME
    pulled = root / "pulled" / repo_id.replace("/", "__")
    pulled.mkdir(parents=True, exist_ok=True)
    (pulled / "tt_kernel_manifest.json").write_text(json.dumps(manifest))
    (root / "installed.json").write_text(
        json.dumps({repo_id: {"repo_id": repo_id, "container": True, "arch": "blackhole"}})
    )


@pytest.mark.fakes_only
def test_model_info_bundle_delegates_to_tt_model_when_installed(
    runner, fake_model_manager, isolated_dirs
):
    """tt-model prints the manifest and the compatibility verdict; tt parses them
    into a human-readable table rather than dumping raw JSON."""
    result = runner.invoke(app, ["model", "info", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["info", "ns/bundle"]
    assert record["hf_home"]  # same cache everything else uses
    assert "tt-model bundle" in result.output
    assert "compatibility" in result.output
    assert "Compatible: target architecture matches system" in result.output
    assert not result.output.strip().startswith("{")


@pytest.mark.fakes_only
def test_model_info_bundle_does_not_install_tt_model(
    runner, uv_bin, monkeypatch, isolated_dirs
):
    """Inspection must not clone-and-build a tool: with tt-model absent the catalog
    row is rendered instead, and uv (which *would* succeed here) never runs."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/bundle", "kind": "container", "engine": "vllm-plugin",
         "arch": ["blackhole"], "downloads": 7, "installed": False},
    ])
    result = runner.invoke(app, ["model", "info", "ns/bundle"])
    assert result.exit_code == 0, result.output
    assert not uv_bin.exists()
    assert "tt-model bundle (container)" in result.output
    assert "blackhole" in result.output and "vllm-plugin" in result.output
    assert "tt model pull ns/bundle" in result.output  # not installed → how to get it
    assert "tt serve ns/bundle --dry-run" in result.output


@pytest.mark.fakes_only
def test_model_info_bundle_json_is_the_catalog_row_even_with_tt_model_installed(
    runner, fake_model_manager, monkeypatch, isolated_dirs
):
    """tt-model's info output is a manifest followed by prose, not one JSON document,
    so --json always carries tt's own contract."""
    _stub_bundles(monkeypatch, [
        {"name": "ns/bundle", "kind": "container", "engine": "vllm-plugin",
         "arch": ["blackhole"], "downloads": 7, "installed": False},
    ])
    result = runner.invoke(app, ["model", "info", "ns/bundle", "--json"])
    assert result.exit_code == 0, result.output
    assert not fake_model_manager.exists()  # tt-model never invoked
    payload = json.loads(result.output)
    assert payload["source"] == "tt-model-catalog"
    assert payload["bundle"]["name"] == "ns/bundle"
    assert payload["bundle"]["engine"] == "vllm-plugin"
    assert payload["in_catalog"] is True
    assert payload["serve"] is None  # not pulled: no manifest on disk
    assert payload["tt_model_installed"] is True


def test_model_info_bundle_matches_the_id_case_insensitively(
    runner, monkeypatch, isolated_dirs
):
    _stub_bundles(monkeypatch, [{"name": "NS/Bundle", "arch": ["blackhole"]}])
    result = runner.invoke(app, ["model", "info", "ns/bundle", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["bundle"]["name"] == "NS/Bundle"


def test_model_info_unpulled_bundle_shows_its_catalog_hardware_tags(
    runner, monkeypatch, isolated_dirs
):
    """Without a pulled manifest there are no launch settings, so the catalog's
    hardware tags stand in (the same ones `tt model list --community` shows)."""
    _stub_bundles(
        monkeypatch,
        [{"name": "ns/bundle", "arch": ["blackhole"], "hardware": ["p300x2", "p150x4"]}],
    )
    result = runner.invoke(app, ["model", "info", "ns/bundle"])
    assert result.exit_code == 0, result.output
    assert "p150x4, p300x2" in result.output
    assert "docker image" not in result.output


def test_model_info_pulled_bundle_shows_its_launch_settings(
    runner, monkeypatch, tmp_path, isolated_dirs
):
    """Once pulled, the manifest on disk says what `tt serve` will run — the same
    facts `tt serve --dry-run` reports — so info shows them without a Hub fetch."""
    _pull_bundle_to_disk(tmp_path, "ns/dit", {
        "arch": "blackhole", "device_count": 1,
        "tt_metal_version": "0.65.2",
        "container": {
            "kind": "tt-dit-server",
            "image": {"repository": "tt-model/dit", "tag": "tt-model/dit:abc"},
            "serve": {"port": 8000},
            "serve_profiles": [{"name": "p150"}, {"name": "p300"}],
        },
        "weights": {"repo_id": "org/w"},
    })
    _stub_bundles(monkeypatch, [])  # unpublished: the local index is the only source
    result = runner.invoke(app, ["model", "info", "ns/dit"])
    assert result.exit_code == 0, result.output
    assert "installed here" in result.output
    assert "tt-model/dit:abc" in result.output
    assert "tt-dit-server" in result.output
    assert "p150, p300" in result.output
    assert "1 chip" in result.output and "1 chips" not in result.output
    assert "org/w" in result.output


def test_model_info_bundle_offline_reads_only_the_local_index(
    runner, monkeypatch, tmp_path, isolated_dirs
):
    _pull_bundle_to_disk(tmp_path, "ns/dit", {"container": {"kind": "tt-dit-server"}})

    def boom(**kw):  # pragma: no cover - must never run
        raise AssertionError("the Hub was queried under --offline")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", boom)
    result = runner.invoke(app, ["--offline", "model", "info", "ns/dit", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["bundle"]["source"] == "local"
    assert payload["in_catalog"] is None  # not asked, so neither yes nor no
    assert payload["offline"] is True


def test_model_info_bundle_offline_and_not_installed_is_an_offline_error(
    runner, monkeypatch, isolated_dirs
):
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.search_community",
        lambda **kw: pytest.fail("the Hub was queried under --offline"),
    )
    result = runner.invoke(app, ["--offline", "model", "info", "ns/absent"])
    assert result.exit_code == ExitCode.OFFLINE
    assert "tt model pull ns/absent" in result.output


def test_model_info_unlisted_published_bundle_warns_and_shows_the_id(
    runner, monkeypatch, isolated_dirs
):
    """Pushed to the Hub but never `tt-model publish`ed: still a bundle, still
    servable, so info says so rather than calling it unknown."""
    _stub_bundles(monkeypatch, [])
    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", lambda name: True)
    result = runner.invoke(app, ["model", "info", "someone/private", "--json"])
    assert result.exit_code == 0, result.output
    assert "not in the community catalog" in result.output  # the warning
    payload = json.loads(result.output[result.output.index("{"):])
    assert payload["bundle"]["name"] == "someone/private"
    assert payload["in_catalog"] is False


def test_model_info_plain_hf_repo_is_not_a_bundle(runner, no_hub_probe, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [])
    result = runner.invoke(app, ["model", "info", "org/plain-weights"])
    assert result.exit_code == ExitCode.USAGE
    assert "not a tt-model bundle" in result.output
    assert "--weights-only" in result.output


def test_model_info_unreachable_hub_is_not_a_usage_error(runner, monkeypatch, isolated_dirs):
    _stub_bundles(monkeypatch, [])
    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", lambda name: None)
    result = runner.invoke(app, ["model", "info", "org/maybe"])
    assert result.exit_code == ExitCode.ERROR
    assert "Could not check" in result.output


def test_model_info_catalog_typo_is_still_unknown_model(runner, isolated_dirs):
    """Only a Hub-shaped name may fall through to the bundle path; a spec typo
    keeps the catalog error it always had."""
    result = runner.invoke(app, ["model", "info", "Llama-3.1-8B-Instrukt"])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output and "tt model list" in result.output


def test_model_info_spec_hf_repo_alias_still_wins_over_the_bundle_path(
    runner, fake_model_manager, isolated_dirs
):
    """A spec entry's hf_repo is also namespace/name; the spec wins, as for serve."""
    result = runner.invoke(app, ["model", "info", "meta-llama/Llama-3.1-8B-Instruct", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["name"] == "Llama-3.1-8B-Instruct"
    assert not fake_model_manager.exists()


@pytest.mark.parametrize("argv", [["model", "check", "hi"], ["model", "login"]])
def test_plain_text_model_verbs_refuse_json_clearly(runner, argv):
    # They declare --json so it reaches this error rather than "No such option".
    result = runner.invoke(app, [*argv, "--json"])
    assert result.exit_code == 2, result.output
    assert "No such option" not in result.output
    assert "Drop --json" in result.output


@pytest.mark.fakes_only
def test_model_stop_takes_several_names(runner, fake_docker, isolated_dirs):
    set_containers, stop_log = fake_docker
    set_containers([
        _container("aaaaaaaaaaaa11", snapshot="/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"),
        _container(
            "bbbbbbbbbbbb22",
            snapshot="/hf/hub/models--meta-llama--Llama-3.1-8B-Instruct/snapshots/rev",
        ),
    ])
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert sorted(stop_log.read_text().split()) == ["aaaaaaaaaaaa", "bbbbbbbbbbbb"]


@pytest.mark.fakes_only
def test_model_stop_with_an_unknown_name_stops_nothing(runner, fake_docker, isolated_dirs):
    set_containers, stop_log = fake_docker
    set_containers([
        _container("aaaaaaaaaaaa11", snapshot="/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"),
    ])
    result = runner.invoke(app, ["model", "stop", "Qwen3-32B", "not-a-model"])
    assert result.exit_code != 0
    assert not stop_log.exists()


@pytest.mark.fakes_only
def test_model_stop_keeps_going_past_one_it_cannot_stop(runner, fake_docker, isolated_dirs):
    set_containers, stop_log = fake_docker
    set_containers([
        _container("aaaaaaaaaaaa11", snapshot="/hf/hub/models--Qwen--Qwen3-32B/snapshots/rev"),
        _container("cccccccccccc33"),  # unidentifiable: Llama cannot be matched safely
    ])
    result = runner.invoke(app, ["model", "stop", "Llama-3.1-8B-Instruct", "Qwen3-32B"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert stop_log.read_text().split() == ["aaaaaaaaaaaa"]
    assert "Could not stop Llama-3.1-8B-Instruct" in result.output


@pytest.mark.fakes_only
def test_model_check_forwards_task_tools_and_output(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(
        app,
        ["model", "check", "--port", "8100", "--task", "text-to-image", "--no-tools",
         "-o", "out.png", "--print"],
    )
    assert result.exit_code == 0, result.output
    assert _last_argv(fake_model_manager) == [
        "check", "--base-url", "http://127.0.0.1:8100", "--print",
        "--task", "text-to-image", "--no-tools", "--output", "out.png",
    ]


@pytest.mark.fakes_only
def test_model_curl_is_a_hidden_alias_for_check(runner, fake_model_manager, isolated_dirs):
    assert "curl" not in runner.invoke(app, ["model", "--help"]).output
    assert runner.invoke(app, ["model", "curl", "hi", "--port", "8100"]).exit_code == 0
    assert _last_argv(fake_model_manager) == ["check", "hi", "--base-url", "http://127.0.0.1:8100"]


def _serving(monkeypatch, served_id):
    from tenstorrent.launchers.discovery import RunningModel

    monkeypatch.setattr(
        "tenstorrent.commands.model.discover",
        lambda base: [RunningModel(served_id=served_id, base_url=base, entry=None)],
    )


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    "served, extra",
    [
        ("meta-llama/Llama-3.1-8B-Instruct", ["--task", "text-generation", "--tools"]),
        ("openai/whisper-large-v3", ["--task", "automatic-speech-recognition"]),
        ("resnet-50", ["--task", "image-classification"]),
        ("Qwen/Qwen3-32B", ["--task", "text-generation", "--tools"]),
    ],
)
def test_model_check_infers_task_and_tools_for_a_catalog_model(
    runner, fake_model_manager, isolated_dirs, monkeypatch, served, extra
):
    """A catalog model has no manifest, so tt supplies what the support list knows."""
    _serving(monkeypatch, served)
    assert runner.invoke(app, ["model", "check", "--port", "8100"]).exit_code == 0
    assert _last_argv(fake_model_manager) == ["check", "--base-url", "http://127.0.0.1:8100", *extra]


@pytest.mark.fakes_only
def test_model_check_leaves_unknown_models_to_tt_model(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    """A community bundle is not in the catalog: tt-model reads its own manifest."""
    _serving(monkeypatch, "acme/community-bundle")
    assert runner.invoke(app, ["model", "check", "--port", "8100"]).exit_code == 0
    assert _last_argv(fake_model_manager) == ["check", "--base-url", "http://127.0.0.1:8100"]


@pytest.mark.fakes_only
def test_model_check_explicit_task_beats_the_catalog(
    runner, fake_model_manager, isolated_dirs, monkeypatch
):
    _serving(monkeypatch, "meta-llama/Llama-3.1-8B-Instruct")
    runner.invoke(app, ["model", "check", "--port", "8100", "--no-tools"])
    assert _last_argv(fake_model_manager) == [
        "check", "--base-url", "http://127.0.0.1:8100", "--no-tools",
    ]
