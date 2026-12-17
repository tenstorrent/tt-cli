# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import json
import os
import stat
import time
from pathlib import Path

import pytest

from tenstorrent.cli import app
from tenstorrent.errors import ExitCode, TTError
from tenstorrent.modelhub.bundles import BundleInfo


SMALL_SUPPORT = (
    Path(__file__).parent.parent / "fakes" / "data" / "model_support_small.json"
)


@pytest.fixture(autouse=True)
def small_spec(monkeypatch, served_catalog_only):
    """Pin the catalog to the fixture: these tests assert on the exact flags a
    model's support entry produces, and none of them is a tt-bio model
    (`served_catalog_only`)."""
    monkeypatch.setenv("TT_MODEL_SUPPORT_PATH", str(SMALL_SUPPORT))


@pytest.fixture(autouse=True)
def empty_hf_cache(monkeypatch):
    monkeypatch.setattr("tenstorrent.modelhub.catalog.scan_hf_cache", lambda: {})


@pytest.fixture(autouse=True)
def nothing_is_serving(monkeypatch):
    """No health probe reaches the machine running the tests.

    `tt serve` waits for `GET /v1/models` on the port it asked for, so without
    this a real server on 20000 — another test box, or a model someone left
    up — makes a failing serve look like a successful one.
    """
    monkeypatch.setattr(
        "tenstorrent.backends.serving.boot.discovery.probe", lambda url, timeout_s=0: None
    )


@pytest.fixture(autouse=True)
def hf_token_present(monkeypatch):
    """The ordinary case: the machine has a Hugging Face login.

    tt-inference-server requires a token for every containerized serve, so
    without one preflight refuses — see test_serve_refuses_when_there_is_no_hf_token.
    """
    monkeypatch.setenv("HF_TOKEN", "hf_token_for_tests")


@pytest.fixture
def docker_present(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.shutil.which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )


@pytest.fixture
def fake_server(inference_bin):
    """Recorded-argv log for the fake run.py. Only wired in fake mode; under
    --hardware the shared inference_bin fixture skips (serving is covered by the
    hardware smoke suite, not by these argv assertions)."""
    return inference_bin


@pytest.mark.fakes_only
def test_serve_streams_run_py(runner, docker_present, fake_server, isolated_dirs, monkeypatch):
    # without tt-smi available, auto-detect degrades to a warning and no --device
    monkeypatch.delenv("SERVICE_PORT", raising=False)  # else --service-port below is a guess
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert "auto-detect skipped" in result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    # --model takes the tt-inference-server model id, not the HF repo; the
    # server workflow must pick a backend mode and containers are ours; the
    # host HF cache is always mounted so pulled weights are reused; and with no
    # --port or SERVICE_PORT, tt serve's own default port is passed explicitly
    assert argv == [
        "--model", "Llama-3.1-8B-Instruct", "--workflow", "server", "--docker-server",
        "--no-auth", "--host-hf-cache", str(isolated_dirs / "hf"),
        "--service-port", "20000",
    ]


@pytest.mark.fakes_only
def test_serve_shows_progress_and_where_the_raw_output_went(
    runner, docker_present, fake_server, isolated_dirs
):
    """The checklist replaces the server's wall of output, so the run has to say
    where that output is — and it must be there. No flag: this is the default."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert "Raw output: tt model logs Llama-3.1-8B-Instruct --follow" in result.output
    logs = sorted((isolated_dirs / "data" / "logs").glob("serve-Llama-3.1-8B-Instruct-*.log"))
    assert logs and "listening" in logs[-1].read_text()


@pytest.mark.fakes_only
def test_serve_benchmarks_keeps_the_tools_own_output(runner, docker_present, fake_server):
    """A checklist suits a boot with known steps; a benchmark run's own output
    is the result, so it is streamed through untouched."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--workflow", "benchmarks"])
    assert result.exit_code == 0, result.output
    assert "Raw output:" not in result.output


@pytest.mark.fakes_only
def test_serve_host_hf_cache_honors_config(runner, docker_present, fake_server):
    assert (
        runner.invoke(
            app, ["config", "set", "paths.hf_model_cache_directory", "/data/hf"]
        ).exit_code
        == 0
    )
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--host-hf-cache") + 1] == "/data/hf"


@pytest.mark.fakes_only
def test_serve_creates_a_missing_hf_cache_before_run_py_mounts_it(
    runner, docker_present, fake_server, tmp_path
):
    """run.py refuses a mount source that does not exist, and a fresh box has no
    HF cache until `hf auth login` or a first pull creates one."""
    cache = tmp_path / "fresh" / "hf"
    assert runner.invoke(
        app, ["config", "set", "paths.hf_model_cache_directory", str(cache)]
    ).exit_code == 0
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--host-hf-cache") + 1] == str(cache)
    assert cache.is_dir()


@pytest.mark.fakes_only
def test_serve_runs_with_repo_root_as_cwd(
    runner, docker_present, fake_server, tmp_path, monkeypatch
):
    # run.py reads Path("VERSION") etc. relative to CWD; the real repo root is
    # the entry script's directory (the official wrapper script cd's there too).
    cwd_log = tmp_path / "inference-cwd.log"
    monkeypatch.setenv("FAKE_INFERENCE_CWD_LOG", str(cwd_log))
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    recorded = cwd_log.read_text().strip()
    assert recorded == str((tmp_path / "inference-repo").resolve())


@pytest.mark.fakes_only
def test_serve_autodetects_device_from_tt_smi(
    runner, docker_present, fake_server, fake_bin, monkeypatch
):
    # run.py's own detection is broken on fresh checkouts (v0.18.0 bootstrap
    # ordering bug), so serve derives --device from our tt-smi snapshot.
    monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(fake_bin / "tt-smi"))
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "multi")  # 2x P300 QuietBox capture
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert "p300x2" in result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--device") + 1] == "p300x2"


@pytest.mark.fakes_only
def test_serve_benchmarks_workflow(runner, docker_present, fake_server):
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--workflow", "benchmarks"])
    assert result.exit_code == 0
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--workflow") + 1] == "benchmarks"
    assert "--docker-server" not in argv  # only the server workflow needs it


@pytest.mark.fakes_only
def test_serve_device_override_passthrough(runner, docker_present, fake_server):
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p300x2"])
    assert result.exit_code == 0
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--device") + 1] == "p300x2"


@pytest.mark.fakes_only
def test_serve_drives_media_models_too(runner, docker_present, fake_server):
    """run.py builds its --model choices from every MODEL_SPECS entry, and
    run_docker_server has media/forge branches, so a media model is served the
    same way a vLLM one is. whisper-large-v3 is media-only in the bundled spec."""
    result = runner.invoke(app, ["serve", "whisper-large-v3"])
    assert result.exit_code == 0
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--model") + 1] == "whisper-large-v3"


@pytest.mark.fakes_only
def test_serve_warns_when_model_not_cached(runner, docker_present, fake_server):
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert "not in the local model cache" in result.output


@pytest.fixture
def no_hf_token(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.hf_token", lambda config: None
    )


def test_serve_refuses_when_there_is_no_hf_token(
    runner, docker_present, fake_server, no_hf_token
):
    """run.py getpass-prompts for a missing HF_TOKEN on every --docker-server
    run, and that prompt goes to /dev/tty — behind the progress view, where it
    can be neither seen nor answered. Refuse up front instead of hanging."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.CONFIG
    assert "hf auth login" in result.output
    assert "✓ Container runtime" in result.output
    assert "✗ Hugging Face token" in result.output
    assert "✗ Container runtime" not in result.output
    assert not fake_server.exists()  # refused before anything was started


@pytest.mark.fakes_only
def test_serve_accepts_a_token_the_checkout_already_recorded(
    runner, docker_present, fake_server, no_hf_token, tmp_path
):
    """run.py writes the token it was given to <checkout>/.env and reads it back
    on later runs, so a checkout holding one never asks again."""
    checkout = tmp_path / "inference-repo"  # the fake_server fixture's copy
    (checkout / ".env").write_text("JWT_SECRET=x\nHF_TOKEN=hf_recorded\n")
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output


@pytest.mark.fakes_only
def test_serve_client_side_workflows_need_no_token_up_front(
    runner, docker_present, fake_server, no_hf_token
):
    """Benchmarks and evals run without --docker-server, so run.py does not
    require the token — and they stream on the inherited terminal anyway, where
    a prompt would be visible."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--workflow", "evals"])
    assert result.exit_code == 0, result.output


@pytest.mark.fakes_only
def test_serve_passes_a_stored_hf_token_so_setup_host_never_prompts(
    runner, docker_present, fake_server, tmp_path, monkeypatch
):
    """`hf auth login` is enough: tt resolves the stored token and exports it,
    because setup_host reads the environment variable and nothing else."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.hf_token",
        lambda config: ("hf_stored", "hf-login"),
    )
    env_log = tmp_path / "inference-env.jsonl"
    monkeypatch.setenv("FAKE_INFERENCE_ENV_LOG", str(env_log))
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert json.loads(env_log.read_text().splitlines()[-1])["HF_TOKEN"] == "hf_stored"


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    "model",
    [
        "resnet-50",  # forge CNN: weights ship in the container image
        "whisper-large-v3",  # STT: the container fetches its own weights
        "speecht5_tts",  # TTS: same
    ],
)
def test_serve_does_not_warn_when_the_host_cache_is_not_used(
    runner, docker_present, fake_server, model
):
    """A cache-miss warning has to be actionable. These models never read the
    host HF cache, so `tt model pull` would not change anything."""
    result = runner.invoke(app, ["serve", model])
    assert result.exit_code == 0
    assert "not in the local model cache" not in result.output


def test_serve_without_container_runtime(runner, fake_server, monkeypatch):
    monkeypatch.setattr("tenstorrent.backends.serving.inference_server.shutil.which", lambda name: None)
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert "container runtime" in result.output
    assert "✗ Container runtime" in result.output
    assert "✗ Hugging Face token" not in result.output
    assert not fake_server.exists()  # preflight stopped before launching anything


@pytest.mark.fakes_only
def test_serve_tool_failure_surfaces(runner, docker_present, fake_server, monkeypatch):
    monkeypatch.setenv("FAKE_INFERENCE_FAIL", "1")
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.TOOL_FAILED


def test_serve_unknown_model(runner, docker_present):
    result = runner.invoke(app, ["serve", "gpt-17"])
    assert result.exit_code == ExitCode.USAGE
    assert "tt model list" in result.output


def test_serve_not_installed_clone_failure_surfaces(
    runner, docker_present, tmp_path, monkeypatch
):
    # no env override and nothing installed: ensure() clones the pinned ref.
    # Point the supplement at a local nonexistent repo so the failure is hermetic.
    supplement = tmp_path / "supplement.toml"
    supplement.write_text(
        'schema_version = 1\n'
        '[tools.tt-inference-server]\n'
        'kind = "git-venv"\n'
        'golden_version = "v0.0.1"\n'
        f'repo = "file://{tmp_path}/does-not-exist"\n'
        'entry = "run.py"\n'
    )
    monkeypatch.setenv("TT_MANIFEST_PATH", str(supplement))
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "git" in result.output


@pytest.fixture(autouse=True)
def verified_test_bundles(curated_catalog):
    """The bundle ids these tests serve are verified, so the unverified-bundle prompt
    stays out of the way; the tests for that prompt write their own catalog."""
    curated_catalog(
        "ns/bundle", "acme/demo", "acme/never-pulled", "acme/some-bundle",
        "raahemnabeel/qwen3-coder-30b-a3b",
    )


@pytest.fixture(autouse=True)
def _no_hub(monkeypatch):
    """The studio picker lists community bundles; keep tests off the Hub."""
    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", lambda **kw: [])


@pytest.fixture
def fake_model_manager(model_manager_bin):
    """Recorded-argv log for the fake tt-model binary (fake mode)."""
    return model_manager_bin


@pytest.mark.fakes_only
def test_serve_falls_back_to_tt_model_for_a_bundle_id(
    runner, fake_model_manager, isolated_dirs
):
    """A Hub-style id the released spec does not know is served by tt-model, with
    our HF cache root passed through so both paths share one copy of the weights."""
    result = runner.invoke(app, ["serve", "raahemnabeel/qwen3-coder-30b-a3b"])
    assert result.exit_code == 0, result.output
    assert "is in the community catalog — serving it with tt-model" in result.output
    # The build that runs, not the golden pin: the suite points TT_TOOL_BIN_TT_MODEL at a fake.
    assert "(from TT_TOOL_BIN_TT_MODEL)" in " ".join(result.output.split())
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "raahemnabeel/qwen3-coder-30b-a3b", "--detach"]
    assert record["hf_home"]  # HF_HOME exported for the child


@pytest.mark.fakes_only
def test_serve_renders_a_bundle_the_same_way_as_a_catalog_model(
    runner, fake_model_manager, isolated_dirs
):
    """Same checklist, same raw-output pointer, same everything: tt renders
    both backends, so this is the one assertion that keeps them together."""
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert result.exit_code == 0, result.output
    assert "Raw output: tt model logs ns/bundle --follow" in result.output
    logs = sorted((isolated_dirs / "data" / "logs").glob("serve-ns--bundle-*.log"))
    assert logs, "the bundle's output was not teed"


@pytest.mark.fakes_only
def test_serve_asks_tt_model_for_events_and_not_to_watch_the_boot(
    runner, fake_model_manager, isolated_dirs
):
    """--detach so only one process waits on the boot, and the env var (not a
    flag — tt-model forwards unknown flags to vLLM) to ask for structured
    steps. A tt-model that ignores the variable still works."""
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"][:2] == ["--verbose", "serve"]  # global opts precede it
    assert "--detach" in record["argv"]
    assert record.get("progress") == "ndjson"


@pytest.mark.fakes_only
def test_serve_prefers_the_inference_server_on_a_catalog_match(
    runner, docker_present, fake_server, fake_model_manager, isolated_dirs
):
    """A catalog name wins even though tt-model is installed: the spec is checked
    first, and only an unknown name falls through."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert fake_server.read_text().strip()  # run.py ran
    assert not fake_model_manager.exists()  # tt-model did not


@pytest.mark.fakes_only
def test_serve_offline_makes_tt_model_use_the_local_bundle(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--offline"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "ns/bundle", "--detach", "--local-only"]


@pytest.fixture
def already_serving(fake_model_manager, monkeypatch):
    """tt-model refuses: the bundle's container is up, on chip 1, publishing 20000.
    docker's answers about it are stubbed where tt asks them (boot.py)."""
    from tenstorrent.backends.serving import boot

    monkeypatch.setenv("FAKE_TT_MODEL_ALREADY_RUNNING", "tt-model-bundle-default")
    monkeypatch.setattr(boot, "_inspect_ports", lambda runner, runtime, name: (True, {20000}))
    monkeypatch.setattr(boot, "_held_chips", lambda runner, runtime, name: (True, (1,)))
    monkeypatch.setattr(boot, "_labels", lambda runner, runtime, name: {})
    monkeypatch.setattr(boot, "_answering", lambda *args, **kwargs: True)
    return fake_model_manager


@pytest.mark.fakes_only
def test_serving_a_bundle_that_is_already_serving_says_where_and_exits_0(
    runner, already_serving, isolated_dirs
):
    """A second `tt serve` of a running bundle is not a failure (tt-cli#176): it
    says where the first one is, and names no tt-model command."""
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert result.exit_code == 0, result.output
    text = " ".join(result.output.split())
    assert "ns/bundle is already serving" in text
    assert "chip 1" in text
    assert "http://127.0.0.1:20000/v1" in text
    assert "Nothing new was started" in text
    assert "tt model stop ns/bundle" in text
    assert "tt-model stop" not in text
    assert "TOOL_FAILED" not in text


@pytest.mark.fakes_only
def test_already_serving_in_json_names_the_container_and_chips(
    runner, already_serving, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["already_serving"] is True
    assert payload["container"] == "tt-model-bundle-default"
    assert payload["chips"] == [1]
    assert payload["endpoint"] == "http://127.0.0.1:20000/v1"


@pytest.mark.fakes_only
@pytest.mark.parametrize("json_flag", [[], ["--json"]])
def test_a_bundle_that_is_already_up_but_not_answering_is_never_reported_ready(
    runner, already_serving, monkeypatch, isolated_dirs, json_flag
):
    """Up but not answering (stuck at the device open, say): tt follows it like
    a fresh boot, so exit 0 still means the endpoint answers. Here the fake
    docker has no such container to follow, so the serve fails: what matters is
    that it is not a ready card, nor `"already_serving": true` on stdout.
    (Following it to ready is in tests/unit/test_serve_boot_watch.py.)"""
    from tenstorrent.backends.serving import boot

    monkeypatch.setattr(boot, "_answering", lambda *args, **kwargs: False)
    result = runner.invoke(app, ["serve", "ns/bundle", *json_flag])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    text = " ".join(result.output.split())
    if not json_flag:
        assert "following its boot" in text
    assert "is already serving" not in text
    assert "already_serving" not in result.stdout
    assert "tt-model stop" not in text


@pytest.mark.fakes_only
def test_a_refusal_for_a_container_that_is_not_running_is_still_an_error(
    runner, fake_model_manager, monkeypatch, isolated_dirs
):
    from tenstorrent.backends.serving import boot

    monkeypatch.setenv("FAKE_TT_MODEL_ALREADY_RUNNING", "tt-model-bundle-default")
    monkeypatch.setattr(boot, "_inspect_ports", lambda runner, runtime, name: (False, set()))
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    text = " ".join(result.output.split())
    assert "Stop it first: tt model stop" in text  # the panel may wrap the name
    assert "tt-model stop" not in text


@pytest.fixture
def local_manifest(tmp_path):
    """A locally built package: its manifest on disk, not on the Hub or in the catalog."""
    path = tmp_path / "cohost-vision" / "tt_kernel_manifest.json"
    path.parent.mkdir()
    path.write_text('{"name": "cohost-vision", "kind": "container"}')
    return path


@pytest.mark.fakes_only
def test_serve_accepts_a_local_manifest_path_and_passes_device_id(
    runner, fake_model_manager, local_manifest, isolated_dirs
):
    """A package built on this machine is served from its manifest path, and
    tt-model's own --device-id still passes through to pin it to a chip."""
    result = runner.invoke(
        app,
        ["serve", str(local_manifest), "--device-id", "1", "--port", "21000", "--detach"],
    )
    assert result.exit_code == 0, result.output
    assert _served(fake_model_manager) == [
        ["serve", str(local_manifest), "--port", "21000", "--detach", "--device-id", "1"]
    ]


@pytest.mark.fakes_only
def test_serve_a_local_manifest_is_not_checked_against_the_catalog(
    runner, fake_model_manager, local_manifest, curated_catalog, isolated_dirs
):
    """No catalog row can vouch for the author's own build, so there is nothing
    to warn about or confirm, even without a terminal to ask on."""
    curated_catalog("ns/other")
    result = runner.invoke(app, ["serve", str(local_manifest), "--detach"])
    assert result.exit_code == 0, result.output
    assert "not a verified community bundle" not in result.output
    assert "not in the model catalog" not in result.output
    assert f"local package {local_manifest}" in result.output
    assert len(_served(fake_model_manager)) == 1


@pytest.mark.fakes_only
def test_serve_watched_local_manifest_names_its_log_after_the_package(
    runner, fake_model_manager, local_manifest, isolated_dirs
):
    result = runner.invoke(app, ["serve", str(local_manifest)])
    assert result.exit_code == 0, result.output
    assert f"tt model logs {local_manifest} --follow" in result.output
    assert sorted((isolated_dirs / "data" / "logs").glob("serve-cohost-vision-*.log"))


@pytest.mark.parametrize("name", ["notes.json", "missing/tt_kernel_manifest.json"])
def test_serve_a_path_that_is_not_a_local_manifest_is_an_unknown_model(
    runner, tmp_path, isolated_dirs, name
):
    """Only an existing tt_kernel_manifest.json is a package; any other path keeps
    the catalog's error rather than reaching tt-model."""
    (tmp_path / "notes.json").write_text("{}")
    result = runner.invoke(app, ["serve", str(tmp_path / name)])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output


def test_serve_unknown_name_that_is_not_a_bundle_id_is_usage(runner, isolated_dirs):
    """A catalog typo must keep the catalog's error rather than becoming a Hub 404."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instrukt"])
    assert result.exit_code == ExitCode.USAGE
    assert "Unknown model" in result.output
    assert "tt model list" in result.output


@pytest.mark.fakes_only
def test_serve_tt_model_rejects_inference_server_workflows(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--workflow", "benchmarks"])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "benchmarks" in result.output


@pytest.mark.fakes_only
def test_serve_tt_model_warns_that_device_is_not_its_flag(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--device", "p300x2"])
    assert result.exit_code == 0, result.output
    assert "--device is a tt-inference-server option" in result.output
    # what pins a bundle to a chip instead, so the warning is a way forward
    assert "--device-id" in result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert "--device" not in record["argv"]


@pytest.fixture
def unverified(curated_catalog, monkeypatch):
    """ns/bundle is unverified and stdin is a terminal, so serving it prompts."""
    curated_catalog("ns/other")
    monkeypatch.setattr("tenstorrent.commands.serve._stdin_isatty", lambda: True)


SERVED_NS_BUNDLE = ["--verbose", "serve", "ns/bundle", "--detach"]


def _served(log) -> list[list[str]]:
    records = [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []
    return [r["argv"] for r in records if "serve" in r["argv"]]


@pytest.mark.fakes_only
def test_serve_tt_model_serves_an_unverified_bundle_once_confirmed(
    runner, fake_model_manager, unverified, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "ns/bundle is not a verified community bundle" in result.output
    assert "Untested" in result.output and "security issues" in result.output
    assert "[y/N]" in result.output
    assert _served(fake_model_manager) == [SERVED_NS_BUNDLE]


@pytest.mark.fakes_only
def test_serve_tt_model_declining_the_prompt_serves_nothing(
    runner, fake_model_manager, unverified, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle"], input="n\n")
    assert result.exit_code == 0, result.output
    assert "Nothing was served" in result.output
    assert _served(fake_model_manager) == []


@pytest.mark.fakes_only
def test_serve_tt_model_yes_skips_the_prompt(
    runner, fake_model_manager, unverified, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--yes"])
    assert result.exit_code == 0, result.output
    assert "[y/N]" not in result.output
    assert _served(fake_model_manager) == [SERVED_NS_BUNDLE]  # --yes is tt's, not passed on


@pytest.mark.fakes_only
def test_serve_tt_model_refuses_an_unverified_bundle_without_a_terminal(
    runner, fake_model_manager, curated_catalog, isolated_dirs
):
    curated_catalog("ns/other")  # CliRunner's stdin is not a TTY
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert result.exit_code == ExitCode.USAGE
    assert "--yes" in result.output
    assert _served(fake_model_manager) == []


@pytest.mark.fakes_only
@pytest.mark.parametrize("flag", ["--dry-run", "--print"])
def test_serve_tt_model_does_not_prompt_when_nothing_starts(
    runner, fake_model_manager, unverified, isolated_dirs, flag
):
    result = runner.invoke(app, ["serve", "ns/bundle", flag])
    assert result.exit_code == 0, result.output
    assert "not a verified community bundle" in result.output
    assert "[y/N]" not in result.output


@pytest.mark.fakes_only
def test_serve_tt_model_does_not_warn_about_a_curated_bundle(
    runner, fake_model_manager, curated_catalog, isolated_dirs
):
    curated_catalog("NS/Bundle")
    result = runner.invoke(app, ["serve", "ns/bundle"])
    assert result.exit_code == 0, result.output
    assert "not a verified community bundle" not in result.output


@pytest.mark.fakes_only
def test_serve_tt_model_does_not_ask_about_a_tenstorrent_copy(
    runner, fake_model_manager, isolated_dirs
):
    """Verified by its id: no prompt, without needing a catalog entry."""
    result = runner.invoke(app, ["serve", "Tenstorrent/bundle"])
    assert result.exit_code == 0, result.output
    assert "unverified" not in result.output


@pytest.mark.fakes_only
def test_serve_tt_model_treats_a_broken_catalog_as_unverified(
    runner, fake_model_manager, tmp_path, monkeypatch, isolated_dirs
):
    """Fail closed: a catalog that cannot be read must not skip the confirmation."""
    monkeypatch.setenv("TT_COMMUNITY_CATALOG_PATH", str(tmp_path / "absent.json"))
    refused = runner.invoke(app, ["serve", "ns/bundle"])
    assert refused.exit_code == ExitCode.USAGE
    assert "treating ns/bundle as unverified" in refused.output
    assert "security issues" in refused.output
    assert _served(fake_model_manager) == []
    confirmed = runner.invoke(app, ["serve", "ns/bundle", "--yes"])
    assert confirmed.exit_code == 0, confirmed.output
    assert _served(fake_model_manager) == [SERVED_NS_BUNDLE]


@pytest.mark.fakes_only
def test_serve_passes_unknown_flags_through_to_tt_model(
    runner, fake_model_manager, isolated_dirs
):
    """tt-model's own flags (--port, --follow) and its vLLM passthrough reach it
    verbatim, after the bundle id where it expects them."""
    result = runner.invoke(
        app, ["serve", "ns/bundle", "--", "--port", "8080", "--follow"]
    )
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "ns/bundle", "--detach", "--port", "8080", "--follow"]


@pytest.mark.fakes_only
def test_serve_passthrough_works_without_the_separator(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--port", "8080"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "ns/bundle", "--detach", "--port", "8080"]


@pytest.mark.fakes_only
def test_serve_offline_keeps_local_only_before_the_passthrough(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--offline", "--", "--port", "9"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "ns/bundle", "--detach", "--local-only", "--port", "9"]


def test_serve_rejects_passthrough_for_a_catalog_model(runner, isolated_dirs):
    """tt-inference-server takes its options from tt serve itself, so extra args
    there are a mistake rather than a passthrough."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--", "--port", "8080"])
    assert result.exit_code == ExitCode.USAGE
    assert "Unrecognized arguments" in result.output


@pytest.mark.fakes_only
def test_serve_port_becomes_service_port_for_a_catalog_model(
    runner, docker_present, fake_server, isolated_dirs
):
    """run.py takes the host port as --service-port (it publishes
    <bind_host>:<service_port>:8000 on the docker path)."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--port", "8080"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--service-port") + 1] == "8080"


@pytest.mark.fakes_only
def test_serve_port_is_tt_models_own_flag_for_a_bundle(
    runner, fake_model_manager, isolated_dirs
):
    """The same tt flag on the other path: tt-model declares --port itself."""
    result = runner.invoke(app, ["serve", "ns/bundle", "--port", "8080"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "ns/bundle", "--detach", "--port", "8080"]


@pytest.mark.fakes_only
def test_serve_passthrough_port_wins_over_the_tt_flag(
    runner, fake_model_manager, isolated_dirs
):
    """Ours is emitted first so an explicit passthrough --port still wins
    (tt-model's launch command is last-wins)."""
    result = runner.invoke(
        app, ["serve", "ns/bundle", "--port", "8080", "--", "--port", "9999"]
    )
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "ns/bundle", "--detach", "--port", "8080", "--port", "9999"]


def test_serve_rejects_an_out_of_range_port(runner, isolated_dirs):
    result = runner.invoke(app, ["serve", "ns/bundle", "--port", "70000"])
    assert result.exit_code == ExitCode.USAGE


# -- launch settings forwarded from the model support list -----------------------------
def _argv(fake_server):
    return json.loads(fake_server.read_text().splitlines()[-1])


@pytest.mark.fakes_only
def test_serve_enables_tool_calling_from_the_spec_parsers(
    runner, docker_present, fake_server
):
    """Nothing in tt-inference-server reads tool_call_parser_name, so a container
    started without these flags answers `tool_choice: "auto"` with nothing."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "n150"])
    assert result.exit_code == 0, result.output
    argv = _argv(fake_server)
    overrides = json.loads(argv[argv.index("--vllm-override-args") + 1])
    assert overrides == {
        "enable-auto-tool-choice": True,
        "tool-call-parser": "llama3_json",
    }


@pytest.mark.fakes_only
def test_serve_adds_the_reasoning_parser_when_the_spec_has_one(
    runner, docker_present, fake_server
):
    result = runner.invoke(app, ["serve", "Qwen3-32B", "--device", "galaxy"])
    assert result.exit_code == 0, result.output
    argv = _argv(fake_server)
    overrides = json.loads(argv[argv.index("--vllm-override-args") + 1])
    assert overrides["reasoning-parser"] == "qwen3"
    assert overrides["tool-call-parser"] == "hermes"


@pytest.mark.fakes_only
def test_serve_sends_no_vllm_overrides_for_a_media_model(
    runner, docker_present, fake_server
):
    """run_docker_server only reads --vllm-override-args on the vLLM branch, and a
    media entry has no parser to send anyway."""
    result = runner.invoke(app, ["serve", "whisper-large-v3", "--device", "n150"])
    assert result.exit_code == 0, result.output
    assert "--vllm-override-args" not in _argv(fake_server)


@pytest.mark.fakes_only
def test_serve_forwards_a_forced_docker_image(runner, docker_present, fake_server):
    """The spec pins an image tt cannot drive on this board; the support list
    records the replacement and serve has to pass it."""
    result = runner.invoke(app, ["serve", "whisper-large-v3", "--device", "n150"])
    assert result.exit_code == 0, result.output
    argv = _argv(fake_server)
    assert argv[argv.index("--override-docker-image") + 1] == "ghcr.io/example/media:0.17.0"


@pytest.mark.fakes_only
def test_serve_never_passes_back_the_specs_own_tt_config(
    runner, docker_present, fake_server
):
    """DeviceModelSpec.__post_init__ already folds override_tt_config into
    vllm_args, so tt passes the flag only where it is correcting one."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "n150"])
    assert result.exit_code == 0, result.output
    assert "--override-tt-config" not in _argv(fake_server)


@pytest.mark.fakes_only
def test_serve_sends_the_device_name_the_spec_actually_has(
    runner, docker_present, fake_server
):
    """Llama has no p150x4 spec in the fixture; it is reached through the p300x2
    one, and asking for p150x4 would 404 on the server's spec lookup."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p150x4"])
    assert result.exit_code == 0, result.output
    assert "serving it through the p300x2 one" in result.output
    argv = _argv(fake_server)
    assert argv[argv.index("--device") + 1] == "p300x2"


def test_serve_refuses_a_board_the_model_is_known_to_fail_on(
    runner, docker_present, fake_server
):
    result = runner.invoke(app, ["serve", "whisper-large-v3", "--device", "p300x2"])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "does not run on p300x2" in result.output
    assert "healthy state" in result.output  # the recorded reason, not just a refusal
    assert not fake_server.exists()


@pytest.mark.fakes_only
def test_serve_force_overrides_a_known_failure(runner, docker_present, fake_server):
    result = runner.invoke(
        app, ["serve", "whisper-large-v3", "--device", "p300x2", "--force"]
    )
    assert result.exit_code == 0, result.output
    assert _argv(fake_server)[0] == "--model"  # it reached run.py


# -- --dry-run -------------------------------------------------------------------------
def test_serve_dry_run_reports_the_resolved_configuration(runner, fake_server):
    result = runner.invoke(
        app, ["serve", "Llama-3.1-8B-Instruct", "--device", "n150", "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["device_sent"] == "n150"
    assert plan["tool_call_parser"] == "llama3_json"
    assert "--vllm-override-args" in plan["argv"]
    assert not fake_server.exists()  # nothing was run


def test_model_serve_is_the_same_command_as_serve(runner, fake_server):
    args = ["Llama-3.1-8B-Instruct", "--device", "n150", "--dry-run", "--json"]
    serve = runner.invoke(app, ["serve", *args])
    model_serve = runner.invoke(app, ["model", "serve", *args])
    assert model_serve.exit_code == 0, model_serve.output
    assert json.loads(model_serve.stdout) == json.loads(serve.stdout)


def test_serve_dry_run_needs_no_container_runtime(runner, fake_server, monkeypatch):
    """A dry run describes what would happen; requiring docker to do that would
    make it useless on exactly the machines where you want to check first."""
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.shutil.which", lambda name: None
    )
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--dry-run"])
    assert result.exit_code == 0, result.output


def test_serve_dry_run_shows_the_substituted_device(runner, fake_server):
    result = runner.invoke(
        app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p150x4", "--dry-run", "--json"]
    )
    plan = json.loads(result.stdout)
    assert plan["device_requested"] == "p150x4"
    assert plan["device_sent"] == "p300x2"
    assert plan["served_through"] == "p300x2"


def test_serve_dry_run_distinguishes_a_forced_setting_from_the_specs_own(
    runner, fake_server
):
    """The spec's tt config is applied by the server itself; only a forced one is
    passed as a flag. The dry run has to show which is which or it misleads."""
    forced = json.loads(
        runner.invoke(
            app, ["serve", "whisper-large-v3", "--device", "n150", "--dry-run", "--json"]
        ).stdout
    )
    assert forced["docker_image"] == "ghcr.io/example/media:0.17.0"
    assert forced["spec_docker_image"] == "ghcr.io/example/media:0.10.0"
    assert forced["forced_tt_config"] is None


def test_serve_dry_run_still_refuses_a_known_bad_board(runner, fake_server):
    result = runner.invoke(
        app, ["serve", "whisper-large-v3", "--device", "p300x2", "--dry-run"]
    )
    assert result.exit_code == ExitCode.UNSUPPORTED


@pytest.mark.fakes_only
def test_serve_dry_run_for_a_bundle_does_not_install_tt_model(
    runner, isolated_dirs, monkeypatch
):
    """Describing a serve must not fetch tt-model's git ref when it is not installed."""
    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("tt-model was installed for a dry run")

    monkeypatch.setattr("tenstorrent.tools.registry.ToolRegistry.ensure", boom)
    result = runner.invoke(app, ["serve", "acme/some-bundle", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["backend"] == "tt-model"
    assert plan["installed"] is False
    assert plan["argv"][:4] == ["<tt-model>", "--verbose", "serve", "acme/some-bundle"]


def test_serve_dry_run_names_the_image_even_without_an_override(runner, fake_server):
    """"from the model spec" is not an answer to "which image will this run" —
    the spec's own ref is in the support list, so name it."""
    plan = json.loads(
        runner.invoke(
            app,
            ["serve", "Llama-3.1-8B-Instruct", "--device", "n150", "--dry-run", "--json"],
        ).stdout
    )
    assert plan["docker_image"] is None  # nothing forced
    assert plan["spec_docker_image"] == "ghcr.io/example/vllm:0.17.0"


def test_serve_dry_run_reports_the_effective_default_port(runner, fake_server, monkeypatch):
    """tt serve defaults --service-port to SERVICE_PORT or 20000, and it inherits
    our environment — so 20000 is not always what a plain serve would use."""
    monkeypatch.delenv("SERVICE_PORT", raising=False)
    argv = ["serve", "Llama-3.1-8B-Instruct", "--device", "n150", "--dry-run", "--json"]
    assert json.loads(runner.invoke(app, argv).stdout)["default_port"] == "20000"
    monkeypatch.setenv("SERVICE_PORT", "7777")
    plan = json.loads(runner.invoke(app, argv).stdout)
    assert plan["default_port"] == "7777"
    assert plan["default_port_from_env"] is True


@pytest.mark.fakes_only
def test_serve_honors_service_port_from_the_environment(
    runner, docker_present, fake_server, monkeypatch
):
    """The dry-run plan's default_port is only a preview; this is what actually
    reaches run.py's argv when SERVICE_PORT is the one setting the port."""
    monkeypatch.setenv("SERVICE_PORT", "7777")
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "n150"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--service-port") + 1] == "7777"


@pytest.fixture
def pulled_bundle(monkeypatch, tmp_path):
    """A bundle tt-model has pulled: its index entry plus the on-disk manifest."""
    root = tmp_path / "tt-model"
    (root / "pulled" / "acme__demo").mkdir(parents=True)
    (root / "installed.json").write_text(json.dumps({"acme/demo": {}}))
    (root / "pulled" / "acme__demo" / "tt_kernel_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": "5.1",
                "arch": "blackhole",
                "device_count": 4,
                "tt_metal_version": "0.65.2",
                "weights": {"repo_id": "acme/demo-weights"},
                "container": {
                    "kind": "vllm-plugin",
                    "image": {"tag": "tt-model/demo:abc123"},
                    "serve": {
                        "hardware": "p300x2",
                        "port": 8000,
                        "max_model_len": 256000,
                        "capabilities": {"tool_parser": "qwen3_coder"},
                        "additional_config": {"tt": {"trace_region_size": 50331648}},
                    },
                    "serve_profiles": [{"name": "default"}],
                },
            }
        )
    )
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    return root


def test_serve_dry_run_reads_a_pulled_bundles_own_manifest(runner, pulled_bundle):
    """tt passes no launch flags on this path, but a pulled bundle records the same
    settings on disk — so the preview can say as much as it does for the other
    backend instead of being empty."""
    result = runner.invoke(app, ["serve", "acme/demo", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    bundle = json.loads(result.stdout)["bundle"]
    assert bundle["engine"] == "vllm-plugin"
    assert bundle["image"] == "tt-model/demo:abc123"
    assert bundle["tool_call_parser"] == "qwen3_coder"
    assert bundle["tt_config"] == {"trace_region_size": 50331648}
    assert bundle["weights_repo"] == "acme/demo-weights"
    assert bundle["hardware"] == "p300x2"


COHOST_MANIFEST = {
    "schema_version": "5.1",
    "name": "cohost-vision",
    "arch": "blackhole",
    "device_count": 1,
    "weights": {"repo_id": "changh95/hamer-weights"},
    "container": {
        "kind": "cohost",
        "image": {"tag": "tt-model/cohost-vision:003ea810f61d"},
        "runtime": {"members": [
            {"name": "hamer", "kind": "app", "port_offset": 0},
            {"name": "gaze", "kind": "app", "port_offset": 1},
            {"name": "rfdetr", "kind": "app", "port_offset": 2},
            {"name": "vggt", "kind": "app", "port_offset": 3},
        ]},
        "serve": {"port": 20000},
        "serve_profiles": [{"name": "p150"}],
    },
}


def test_serve_dry_run_reads_a_local_manifest_and_names_every_members_port(
    runner, tmp_path, isolated_dirs, monkeypatch
):
    """A local package has no index entry, but its manifest is right there: a
    cohost group's dry run says where each member and the status endpoint will
    listen."""
    path = tmp_path / "cohost-vision" / "tt_kernel_manifest.json"
    path.parent.mkdir()
    path.write_text(json.dumps(COHOST_MANIFEST))
    result = runner.invoke(app, ["serve", str(path), "--port", "21000", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    bundle = json.loads(result.stdout)["bundle"]
    assert bundle["engine"] == "cohost"
    assert bundle["image"] == "tt-model/cohost-vision:003ea810f61d"
    assert [m["name"] for m in bundle["members"]] == ["hamer", "gaze", "rfdetr", "vggt"]
    assert bundle["status_offset"] == 4
    monkeypatch.setenv("COLUMNS", "200")
    table = runner.invoke(app, ["serve", str(path), "--port", "21000", "--dry-run"])
    assert "hamer 21000, gaze 21001, rfdetr 21002, vggt 21003 · status 21004" in table.output


def test_serve_dry_run_does_not_fetch_a_manifest_for_an_unpulled_bundle(
    runner, isolated_dirs, monkeypatch
):
    """No manifest on disk means no preview — fetching one from the Hub would turn
    a dry run into a download."""
    def boom(*a, **k):  # pragma: no cover - must not run
        raise AssertionError("the Hub was queried for a dry run")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.is_bundle_repo", boom)
    plan = json.loads(
        runner.invoke(app, ["serve", "acme/never-pulled", "--dry-run", "--json"]).stdout
    )
    assert plan["bundle"] is None


# -- pre-seeded persistent volumes -----------------------------------------------------
@pytest.fixture
def volume_root(tmp_path):
    """A root laid out the way tt-inference-server expects, with a volume for
    Qwen3-32B only. The server appends volume_id_<impl>-<model>-v<version> itself,
    so the directory name carries an impl and a version tt never computes."""
    root = tmp_path / "tt-cache"
    (root / "volume_id_tt_transformers-Qwen3-32B-v0.17.0" / "weights").mkdir(parents=True)
    return root


VOLUME_DIR = "volume_id_tt_transformers-Qwen3-32B-v0.17.0"


def _configure_volume(runner, path):
    assert (
        runner.invoke(
            app, ["config", "set", "paths.preloaded_volume_directory", str(path)]
        ).exit_code
        == 0
    )


def _plan(runner, model, device="galaxy"):
    result = runner.invoke(app, ["serve", model, "--device", device, "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    return json.loads(result.stdout)


@pytest.mark.fakes_only
def test_serve_uses_a_preloaded_volume_when_one_is_there(runner, volume_root):
    """Passing the root lets the server reuse both the weights and the far more
    expensive tt_metal_cache instead of rebuilding them in a docker volume."""
    _configure_volume(runner, volume_root)
    plan = _plan(runner, "Qwen3-32B")
    assert plan["host_volume"] == str(volume_root)
    assert plan["argv"][plan["argv"].index("--host-volume") + 1] == str(volume_root)
    # the plan is the dry run's contract: reporting a cache the argv does not
    # pass would tell a --json consumer the wrong thing
    assert plan["host_hf_cache"] is None
    # setup_host.check_setup() returns on host_hf_cache before it ever looks at
    # host_model_volume_root, so passing both leaves the volume unconsulted and
    # re-downloads the weights. They are alternatives, not layers.
    assert "--host-hf-cache" not in plan["argv"]


@pytest.mark.fakes_only
def test_serve_skips_the_volume_when_the_model_has_none_there(runner, volume_root):
    """Preloading is per model. Passing the root for a model with no directory in
    it would redirect that model's storage there as a side effect, which is a
    bigger change than declining to use a cache."""
    _configure_volume(runner, volume_root)
    (volume_root / VOLUME_DIR).rename(
        volume_root / "volume_id_tt_transformers-Something-Else-v0.17.0"
    )
    plan = _plan(runner, "Qwen3-32B")
    assert plan["host_volume"] is None
    assert "--host-volume" not in plan["argv"]
    assert "--host-hf-cache" in plan["argv"]  # back to the normal path


@pytest.mark.fakes_only
def test_serve_ignores_a_volume_belonging_to_another_model(runner, volume_root):
    """The directory is Qwen3-32B's; Llama has none there, so it stays on the
    server's own docker volume."""
    _configure_volume(runner, volume_root)
    plan = _plan(runner, "Llama-3.1-8B-Instruct", device="n150")
    assert plan["host_volume"] is None


@pytest.mark.fakes_only
def test_serve_passes_no_volume_by_default(runner, volume_root):
    """Unconfigured is the default and must be byte-identical to before: the
    server keeps using its own docker volume."""
    plan = _plan(runner, "Qwen3-32B")
    assert plan["host_volume"] is None
    assert "--host-volume" not in plan["argv"]


@pytest.mark.fakes_only
def test_serve_tolerates_a_configured_root_that_does_not_exist(runner, tmp_path):
    _configure_volume(runner, tmp_path / "nope")
    assert _plan(runner, "Qwen3-32B")["host_volume"] is None


@pytest.mark.fakes_only
def test_serve_skips_a_volume_seeded_for_a_different_version(runner, volume_root):
    """The server derives volume_id_<impl>-<model>-v<version> and each board has
    its own impl and version — Qwen3-32B spans four names across its devices. A
    match on the model alone would pass the flag, find nothing under the name the
    server actually wants, and build a second copy inside the user's directory."""
    _configure_volume(runner, volume_root)
    (volume_root / VOLUME_DIR).rename(
        volume_root / "volume_id_tt_transformers-Qwen3-32B-v0.9.0"
    )
    plan = _plan(runner, "Qwen3-32B")
    assert plan["host_volume"] is None
    assert "--host-volume" not in plan["argv"]


# -- models whose container fetches its own weights ------------------------------------
@pytest.mark.fakes_only
@pytest.mark.parametrize(
    "model",
    [
        "whisper-large-v3",  # STT
        "speecht5_tts",  # TTS
        "resnet-50",  # forge: weights ship in the image
    ],
)
def test_serve_does_not_make_the_host_download_unused_weights(
    runner, docker_present, fake_server, model
):
    """setup_host with MODEL_SOURCE=huggingface downloads the whole repo to the
    host and mounts it readonly — 12 GB for distil-large-v3 — and these containers
    then ignore it and fetch their own copy. `noaction` skips the host download;
    HF_TOKEN still reaches the container, since run.py writes it to the env-file
    for any --docker-server run regardless of the model source."""
    result = runner.invoke(app, ["serve", model, "--device", "n150"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert "--host-hf-cache" not in argv


@pytest.mark.fakes_only
def test_serve_still_shares_the_host_cache_for_models_that_read_it(
    runner, docker_present, fake_server
):
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "n150"])
    assert result.exit_code == 0, result.output
    assert "--host-hf-cache" in json.loads(fake_server.read_text().splitlines()[-1])


@pytest.mark.fakes_only
@pytest.mark.parametrize(
    ("model", "device"),
    [("Qwen3-32B", "galaxy"), ("Llama-3.1-8B-Instruct", "n150"), ("resnet-50", "n150")],
)
def test_serve_dry_run_reports_the_weights_source_it_actually_passes(
    runner, volume_root, model, device
):
    """host_hf_cache and host_volume are what --json consumers read; either one
    set without the matching flag in argv is a lie about what would run."""
    _configure_volume(runner, volume_root)
    plan = _plan(runner, model, device=device)
    assert (plan["host_hf_cache"] is not None) == ("--host-hf-cache" in plan["argv"])
    assert (plan["host_volume"] is not None) == ("--host-volume" in plan["argv"])
    assert not (plan["host_hf_cache"] and plan["host_volume"])


@pytest.mark.fakes_only
def test_serve_runs_the_server_unauthenticated(runner, docker_present, fake_server):
    """One flag covers both schemes: it drops the JWT_SECRET requirement on the
    vLLM path — and with it the getpass prompt and the secret run.py persists in
    the checkout — and sets NO_AUTH for media/forge, which would otherwise fall
    back to a bearer token baked into the image."""
    for model, device in (("Llama-3.1-8B-Instruct", "n150"), ("whisper-large-v3", "n150")):
        assert runner.invoke(app, ["serve", model, "--device", device]).exit_code == 0
        assert "--no-auth" in json.loads(fake_server.read_text().splitlines()[-1])


@pytest.mark.fakes_only
def test_serve_does_not_disable_auth_for_client_side_workflows(
    runner, docker_present, fake_server
):
    """--no-auth is about the server tt starts; benchmarks and evals run against
    one and never take it."""
    result = runner.invoke(
        app, ["serve", "Llama-3.1-8B-Instruct", "--device", "n150", "--workflow", "benchmarks"]
    )
    assert result.exit_code == 0
    assert "--no-auth" not in json.loads(fake_server.read_text().splitlines()[-1])


@pytest.mark.fakes_only
def test_serve_accepts_a_device_in_any_casing(runner, docker_present, fake_server):
    """Spec device keys are lowercase and every per-device lookup uses them, so an
    uppercase --device used to resolve to no support entry: the parsers, the image
    override and a pre-seeded volume were all silently skipped."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "N150"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--device") + 1] == "n150"
    assert "--vllm-override-args" in argv


def test_serve_rejects_a_device_the_model_has_no_entry_for(runner, docker_present, fake_server):
    """run.py would reject it as an unknown choice anyway, but only after tt had
    quietly dropped everything keyed on the device."""
    result = runner.invoke(app, ["serve", "Qwen3-32B", "--device", "n300"])
    assert result.exit_code == ExitCode.USAGE
    assert "no support entry for n300" in result.output
    assert "galaxy" in result.output  # it lists what the model does have
    assert not fake_server.exists()


# -- path flags: --inference-server | --studio | --model | none (auto) -----------------


@pytest.fixture
def studio_docker(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.backends.serving.studio.shutil.which",
        lambda name: "/usr/bin/docker" if name == "docker" else None,
    )


@pytest.fixture
def fake_studio(studio_bin):
    """Recorded-argv log for the fake tt-studio (fake mode only)."""
    return studio_bin


@pytest.fixture
def serve_tty(monkeypatch):
    monkeypatch.setattr("tenstorrent.commands.serve._stdin_isatty", lambda: True)


def _studio_argv(log) -> list[str]:
    return json.loads(log.read_text().splitlines()[-1])


@pytest.mark.fakes_only
def test_auto_routes_a_studio_only_model_to_studio(runner, studio_docker, fake_studio):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B"])
    assert result.exit_code == 0, result.output
    assert _studio_argv(fake_studio) == ["run", "Qwen3.5-9B"]
    assert "stops the model" in result.output


@pytest.mark.fakes_only
def test_auto_prefers_the_inference_server_when_both_know_the_model(
    runner, docker_present, fake_server, fake_studio, isolated_dirs
):
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert json.loads(fake_server.read_text().splitlines()[-1])[:2] == [
        "--model", "Llama-3.1-8B-Instruct",
    ]
    assert not fake_studio.exists()


@pytest.mark.fakes_only
def test_studio_deploys_a_model_the_inference_server_also_serves(
    runner, studio_docker, fake_studio, fake_server
):
    """Studio's catalog carries tt-inference-server's models and deploys them from
    the same images, so --studio is honoured for them; only the default differs."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--studio"])
    assert result.exit_code == 0, result.output
    assert _studio_argv(fake_studio) == ["run", "Llama-3.1-8B-Instruct"]
    assert not fake_server.exists()


def test_studio_serves_any_support_list_model(
    runner, studio_docker, fake_studio, fake_server
):
    # Studio builds its catalog from tt's model_support.json, so a model only the
    # support list names (Qwen3-32B in the fixture) is still a studio model.
    result = runner.invoke(app, ["serve", "Qwen3-32B", "--studio"])
    assert result.exit_code == 0, result.output
    assert fake_studio.exists() and not fake_server.exists()


def test_inference_server_refuses_a_studio_only_model(runner, docker_present, fake_server):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B", "--inference-server"])
    assert result.exit_code == ExitCode.UNSUPPORTED, result.output
    assert "--studio" in result.output
    assert not fake_server.exists()


def test_model_manager_refuses_a_catalog_model(runner, fake_model_manager):
    result = runner.invoke(
        app, ["serve", "Llama-3.1-8B-Instruct", "--model-manager"]
    )
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "bundle" in result.output
    assert "Drop --model-manager" in result.output
    assert not fake_model_manager.exists()


def test_path_flags_are_exclusive(runner, fake_studio, fake_server):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B", "--studio", "--inference-server"])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "--inference-server and --studio" in result.output
    assert not fake_studio.exists() and not fake_server.exists()


def test_studio_refuses_a_non_bundle_name(runner, fake_studio):
    result = runner.invoke(app, ["serve", "Qwen3-8b", "--studio"])
    assert result.exit_code == ExitCode.UNSUPPORTED, result.output
    assert not fake_studio.exists()


@pytest.mark.fakes_only
def test_studio_serves_a_community_id_through_studio(
    runner, studio_docker, fake_studio, fake_model_manager
):
    result = runner.invoke(app, ["serve", "acme/demo", "--studio"])
    assert result.exit_code == 0, result.output
    assert _studio_argv(fake_studio) == ["run", "acme/demo"]
    assert not fake_model_manager.exists()


@pytest.mark.fakes_only
def test_explicit_model_manager_still_serves_a_bundle(runner, fake_model_manager):
    result = runner.invoke(app, ["serve", "acme/demo", "--model-manager"])
    assert result.exit_code == 0, result.output
    assert json.loads(fake_model_manager.read_text().splitlines()[-1])["argv"] == [
        "--verbose", "serve", "acme/demo", "--detach",
    ]


def test_studio_only_serves_the_server_workflow(runner, studio_docker, fake_studio):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B", "--workflow", "benchmarks"])
    assert result.exit_code == ExitCode.UNSUPPORTED, result.output
    assert not fake_studio.exists()


@pytest.mark.fakes_only
def test_studio_warns_that_device_and_port_are_not_its_options(
    runner, studio_docker, fake_studio
):
    result = runner.invoke(
        app, ["serve", "Qwen3.5-9B", "--device", "p300x2", "--port", "9000"]
    )
    assert result.exit_code == 0, result.output
    assert "studio allocates" in result.output
    assert _studio_argv(fake_studio) == ["run", "Qwen3.5-9B"]  # nothing forwarded


def test_studio_needs_docker(runner, fake_studio, monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.backends.serving.studio.shutil.which", lambda name: None
    )
    result = runner.invoke(app, ["serve", "Qwen3.5-9B"])
    assert result.exit_code == ExitCode.TOOL_MISSING, result.output
    assert not fake_studio.exists()


@pytest.mark.fakes_only
def test_studio_failure_is_tool_failed_and_tears_the_stack_down(
    runner, studio_docker, fake_studio, monkeypatch
):
    """A deploy that dies must not leave studio's containers and services up
    behind the error: `tt-studio --stop` follows the failed `run`."""
    monkeypatch.setenv("FAKE_STUDIO_FAIL", "1")
    result = runner.invoke(app, ["serve", "Qwen3.5-9B"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    calls = [json.loads(line) for line in fake_studio.read_text().splitlines()]
    assert calls == [["run", "Qwen3.5-9B"], ["--stop"]]
    assert "Stopping TT-Studio" in result.output


@pytest.mark.fakes_only
def test_studio_teardown_failure_does_not_mask_the_deploy_error(
    runner, studio_docker, fake_studio, monkeypatch
):
    monkeypatch.setenv("FAKE_STUDIO_FAIL", "1")
    monkeypatch.setenv("FAKE_STUDIO_STOP_FAIL", "1")
    result = runner.invoke(app, ["serve", "Qwen3.5-9B"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "`tt-studio --stop` exited with status 1" in result.output
    calls = [json.loads(line) for line in fake_studio.read_text().splitlines()]
    assert calls == [["run", "Qwen3.5-9B"], ["--stop"]]


@pytest.mark.fakes_only
def test_studio_success_leaves_the_stack_up(runner, studio_docker, fake_studio):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in fake_studio.read_text().splitlines()]
    assert calls == [["run", "Qwen3.5-9B"]]


def test_studio_dry_run_needs_neither_docker_nor_an_install(
    runner, isolated_dirs, no_shell_hf_token
):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    plan = json.loads(result.output)
    assert plan["backend"] == "studio"
    assert plan["model"] == "Qwen3.5-9B"
    assert plan["installed"] is False and plan["path"] is None
    assert plan["argv"] == ["<tt-studio>", "run", "Qwen3.5-9B"]
    assert plan["hf_token_source"] is None
    assert not (isolated_dirs / "data" / "tools").exists()  # nothing installed


@pytest.mark.fakes_only
def test_studio_dry_run_reports_the_installed_binary(runner, fake_studio, fakes_dir):
    result = runner.invoke(app, ["serve", "Qwen3.5-9B", "--studio", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "TT-Studio" in result.output
    assert str(fakes_dir / "bin" / "tt-studio") in result.output
    assert not fake_studio.exists()  # a dry run never launches


# -- the picker: `tt serve --studio` (or another path flag) with no model -------------


@pytest.mark.fakes_only
def test_picker_lists_the_backends_models_and_serves_the_choice(
    runner, serve_tty, studio_docker, fake_studio
):
    # no tt-smi wired → no device filter → studio's whole catalog is offered:
    # the support list plus studio's own Qwen3.5-9B; "3" is Qwen3.5-9B
    result = runner.invoke(app, ["serve", "--studio"], input="3\n")
    assert result.exit_code == 0, result.output
    assert "1. Llama-3.1-8B-Instruct" in result.output
    assert "2. Qwen3-32B" in result.output
    assert "3. Qwen3.5-9B" in result.output
    assert "6. whisper-large-v3" in result.output
    assert _studio_argv(fake_studio) == ["run", "Qwen3.5-9B"]


@pytest.mark.fakes_only
@pytest.mark.parametrize("bad", ["0", "7", "-1", "two", "1.5"])
def test_picker_asks_again_on_an_answer_outside_the_list(
    runner, serve_tty, studio_docker, fake_studio, bad
):
    # six models are offered; anything but 1-6 re-prompts instead of aborting
    result = runner.invoke(app, ["serve", "--studio"], input=f"{bad}\n3\n")
    assert result.exit_code == 0, result.output
    assert "enter a number from 1 to 6" in result.output
    assert _studio_argv(fake_studio) == ["run", "Qwen3.5-9B"]


def test_picker_defaults_to_the_first_model(runner, serve_tty, studio_docker, fake_studio):
    result = runner.invoke(app, ["serve", "--studio"], input="\n")
    assert result.exit_code == 0, result.output
    assert _studio_argv(fake_studio) == ["run", "Llama-3.1-8B-Instruct"]


@pytest.mark.fakes_only
def test_picker_filters_to_the_detected_device(
    runner, serve_tty, studio_docker, fake_studio, fake_bin, monkeypatch
):
    monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(fake_bin / "tt-smi"))
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "multi")  # p300x2
    result = runner.invoke(app, ["serve", "--studio"], input="2\n")
    assert result.exit_code == 0, result.output
    assert "Models for p300x2" in result.output
    # the support list's marks apply to the shared entries: whisper is broken there
    assert "whisper" not in result.output
    assert _studio_argv(fake_studio) == ["run", "Qwen3.5-9B"]


@pytest.mark.fakes_only
def test_studio_unverified_bundle_is_confirmed_by_tt_first(
    runner, serve_tty, studio_docker, fake_studio, unverified, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--studio"], input="y\n")
    assert result.exit_code == 0, result.output
    assert "ns/bundle is not a verified community bundle" in result.output
    assert "[y/N]" in result.output
    assert _studio_argv(fake_studio) == ["run", "ns/bundle"]


@pytest.mark.fakes_only
def test_studio_declining_an_unverified_bundle_never_starts_studio(
    runner, serve_tty, studio_docker, fake_studio, unverified, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--studio"], input="n\n")
    assert result.exit_code == 0, result.output
    assert "Nothing was served" in result.output
    assert not fake_studio.exists()


@pytest.mark.fakes_only
@pytest.mark.parametrize("extra", [[], ["--yes"]])
def test_studio_refuses_an_unverified_bundle_without_a_terminal(
    runner, studio_docker, fake_studio, curated_catalog, isolated_dirs, extra
):
    curated_catalog("ns/other")  # CliRunner's stdin is not a TTY
    # studio asks for itself and cannot be answered by --yes, so fail before its stack-up
    result = runner.invoke(app, ["serve", "ns/bundle", "--studio", *extra])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "--model-manager" in result.output
    assert not fake_studio.exists()


@pytest.mark.fakes_only
def test_studio_dry_run_warns_about_an_unverified_bundle(
    runner, unverified, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--studio", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "not a verified community bundle" in result.output
    assert "[y/N]" not in result.output


@pytest.mark.fakes_only
def test_studio_verified_bundle_is_not_warned_about(
    runner, studio_docker, fake_studio, curated_catalog, isolated_dirs
):
    curated_catalog("ns/bundle")
    result = runner.invoke(app, ["serve", "ns/bundle", "--studio"])
    assert result.exit_code == 0, result.output
    assert "not a verified community bundle" not in result.output
    assert _studio_argv(fake_studio) == ["run", "ns/bundle"]


@pytest.mark.fakes_only
def test_picker_for_studio_lists_community_bundles(
    runner, serve_tty, studio_docker, fake_studio, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.search_community",
        lambda **kw: [BundleInfo(name="acme/demo", hardware=["p150"])],
    )
    result = runner.invoke(app, ["serve", "--studio"], input="7\n")
    assert result.exit_code == 0, result.output
    assert "7. acme/demo" in result.output
    assert _studio_argv(fake_studio) == ["run", "acme/demo"]


@pytest.mark.fakes_only
def test_picker_for_studio_offers_the_bundles_tt_model_list_shows_for_the_device(
    runner, serve_tty, studio_docker, fake_studio, fake_bin, monkeypatch
):
    """Same hardware rule as `tt model list`: a bundle validated on a smaller board
    of the same chip family runs on a subset of the p300x2's chips."""
    monkeypatch.setenv("TT_TOOL_BIN_TT_SMI", str(fake_bin / "tt-smi"))
    monkeypatch.setenv("FAKE_SMI_SCENARIO", "multi")  # p300x2
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.search_community",
        lambda **kw: [
            BundleInfo(name="acme/exact", hardware=["p300x2"]),
            BundleInfo(name="acme/one-chip", hardware=["p150"]),
            BundleInfo(name="acme/mesh", hardware=["p150x4"]),
            BundleInfo(name="acme/too-big", hardware=["p150x8"]),
            BundleInfo(name="acme/wormhole", hardware=["n300"]),
        ],
    )
    result = runner.invoke(app, ["serve", "--studio"], input="1\n")
    for shown in ("acme/exact", "acme/one-chip", "acme/mesh"):
        assert shown in result.output
    for hidden in ("acme/too-big", "acme/wormhole"):
        assert hidden not in result.output


@pytest.mark.fakes_only
def test_picker_for_studio_survives_an_unreachable_hub(
    runner, serve_tty, studio_docker, fake_studio, monkeypatch
):
    def down(**kw):
        raise TTError("Hub unreachable")

    monkeypatch.setattr("tenstorrent.modelhub.bundles.search_community", down)
    result = runner.invoke(app, ["serve", "--studio"], input="1\n")
    assert result.exit_code == 0, result.output
    assert "Could not fetch community bundles" in result.output


@pytest.mark.fakes_only
def test_picker_for_auto_shows_which_backend_serves_each(
    runner, serve_tty, docker_present, fake_server
):
    # no path flag = every path; bare `tt serve` is help, so any other option
    # (here the default workflow) reaches the picker
    result = runner.invoke(app, ["serve", "--workflow", "server"], input="1\n")
    assert result.exit_code == 0, result.output
    assert "Llama-3.1-8B-Instruct  inference-server" in result.output
    assert "Qwen3.5-9B" in result.output and "studio" in result.output
    assert json.loads(fake_server.read_text().splitlines()[-1])[1] == "Llama-3.1-8B-Instruct"


def test_picker_is_a_usage_error_without_a_terminal(runner):
    result = runner.invoke(app, ["serve", "--studio"])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "needs a terminal" in result.output


def test_picker_is_a_usage_error_under_json(runner, serve_tty):
    result = runner.invoke(app, ["serve", "--studio", "--json"])
    assert result.exit_code == ExitCode.USAGE, result.output


def test_bare_serve_still_shows_help(runner):
    result = runner.invoke(app, ["serve"])
    assert result.exit_code == 0
    assert "Usage" in result.output


def test_model_manager_picker_needs_a_pulled_bundle(runner, serve_tty, fake_model_manager):
    result = runner.invoke(app, ["serve", "--model-manager"])
    assert result.exit_code == ExitCode.ERROR, result.output
    assert "tt model list --community" in result.output


@pytest.mark.fakes_only
def test_model_manager_picker_offers_pulled_bundles(
    runner, serve_tty, fake_model_manager, pulled_bundle
):
    result = runner.invoke(app, ["serve", "--model-manager"], input="1\n")
    assert result.exit_code == 0, result.output
    assert "1. acme/demo" in result.output
    assert json.loads(fake_model_manager.read_text().splitlines()[-1])["argv"] == [
        "--verbose", "serve", "acme/demo", "--detach",
    ]


# -- tt-model's own serve options, declared on tt serve -------------------------------
@pytest.mark.fakes_only
def test_serve_declares_tt_models_serve_options(runner, fake_model_manager, isolated_dirs):
    result = runner.invoke(
        app,
        ["serve", "ns/bundle", "--profile", "p150x2", "--detach", "--print", "--refresh",
         "--no-update-check", "--no-weights", "--port", "20010", "--", "--max-model-len", "4096"],
    )
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == [
        "serve", "ns/bundle", "--port", "20010", "--profile", "p150x2", "--detach",
        "--print", "--refresh", "--no-update-check", "--no-weights",
        "--max-model-len", "4096",
    ]


@pytest.mark.fakes_only
def test_serve_offline_and_options_keep_tt_models_order(
    runner, fake_model_manager, isolated_dirs
):
    result = runner.invoke(app, ["serve", "ns/bundle", "--offline", "--detach"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["serve", "ns/bundle", "--local-only", "--detach"]


def test_serve_dry_run_shows_the_tt_model_options(runner, isolated_dirs):
    result = runner.invoke(
        app, ["serve", "acme/some-bundle", "--profile", "x", "--detach", "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    plan = json.loads(result.stdout)
    assert plan["serve_flags"] == ["--profile", "x", "--detach"]
    assert plan["argv"][-4:] == ["acme/some-bundle", "--profile", "x", "--detach"]
    human = runner.invoke(app, ["serve", "acme/some-bundle", "--profile", "x", "--dry-run"])
    assert "tt-model options" in human.output and "--profile x" in human.output


def test_serve_tt_model_options_are_refused_for_a_catalog_model(runner, isolated_dirs):
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--profile", "x", "--dry-run"])
    assert result.exit_code == ExitCode.USAGE
    assert "--profile only applies to a tt-model bundle" in result.output
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--detach", "--refresh"])
    assert result.exit_code == ExitCode.USAGE
    assert "--detach and --refresh only apply" in result.output


def test_serve_help_documents_the_bundle_options(runner):
    result = runner.invoke(app, ["serve", "--help"])
    for flag in ("--profile", "--detach", "--print", "--refresh", "--no-update-check", "--no-weights"):
        assert flag in result.output, flag


# -- phase structure and the hand-off ------------------------------------------
def test_serve_declares_three_phases_for_the_work_it_owns():
    """Checks and Prepare are tt's work, and so is Start: tt watches the boot
    until the endpoint answers rather than handing run.py the terminal."""
    from tenstorrent.commands.serve import PHASES

    assert PHASES == ["Checks", "Prepare", "Start"]


def test_a_foreground_workflow_skips_start_instead_of_holding_it_open(monkeypatch):
    """Benchmarks own the terminal, so Start is skipped (the count stays 3) and
    the stepper completes before the hand-off."""
    from tenstorrent.backends.serving.inference_server import (
        InferenceServerBackend,
        ServeLaunch,
    )
    from tenstorrent.output import OutputManager

    class FakeRunner:
        def stream(self, argv, **kwargs):
            return 0

    output = OutputManager()
    output.ui.register_phases(["Checks", "Prepare", "Start"])
    backend = InferenceServerBackend.__new__(InferenceServerBackend)
    backend.output = output
    backend.runner = FakeRunner()
    backend.launch(
        ServeLaunch(argv=["run.py"], env={}, cwd="/tmp", workflow="benchmarks", model_name="m")
    )
    assert [p["status"] for p in output.ui._phases] == ["pending", "pending", "skipped"]


def test_prepare_and_launch_are_separable():
    """The split is what lets the phase close before the hand-off."""
    from tenstorrent.backends.serving.inference_server import (
        InferenceServerBackend,
        ServeLaunch,
    )

    assert hasattr(InferenceServerBackend, "prepare")
    assert hasattr(InferenceServerBackend, "launch")
    # serve() stays as the combined entry point for callers that want it.
    assert hasattr(InferenceServerBackend, "serve")
    assert {"argv", "env", "cwd", "workflow", "model_name"} <= set(
        ServeLaunch.__dataclass_fields__
    )


def test_launch_releases_the_ui_before_the_child_takes_the_terminal(monkeypatch):
    """A spinner thread still painting would fight run.py's own output."""
    from tenstorrent.backends.serving.inference_server import (
        InferenceServerBackend,
        ServeLaunch,
    )
    from tenstorrent.output import OutputManager

    events = []

    class FakeRunner:
        def stream(self, argv, **kwargs):
            events.append("stream")
            return 0

    output = OutputManager()
    monkeypatch.setattr(
        type(output.ui), "handoff", lambda self: events.append("handoff")
    )
    backend = InferenceServerBackend.__new__(InferenceServerBackend)
    backend.output = output
    backend.runner = FakeRunner()
    backend.launch(
        ServeLaunch(argv=["run.py"], env={}, cwd="/tmp", workflow="server", model_name="m")
    )
    # Order matters: release, then hand over.
    assert events == ["handoff", "stream"]


def test_studio_releases_the_ui_before_tt_studio_takes_the_terminal(tmp_path, monkeypatch):
    """Same contract on the studio path: tt-studio owns the terminal once it starts."""
    from tenstorrent.backends.serving import studio as studio_mod
    from tenstorrent.models.model import ModelInfo
    from tenstorrent.output import OutputManager

    events = []

    class FakeRegistry:
        paths = type("P", (), {"tools_dir": tmp_path / "tools"})()

        def ensure(self, tool, **kwargs):
            return str(tmp_path / "tt-studio")

    class FakeRunner:
        def stream(self, argv, **kwargs):
            events.append("stream")
            return 0

    output = OutputManager()
    monkeypatch.setattr(
        type(output.ui), "handoff", lambda self: events.append("handoff")
    )
    monkeypatch.setattr(studio_mod, "hf_token", lambda config: None)
    backend = studio_mod.StudioBackend(FakeRegistry(), FakeRunner(), None, output)
    backend.serve(ModelInfo(name="Qwen3.5-9B", hf_repo="Qwen/Qwen3.5-9B", model_type="llm"))
    assert events == ["handoff", "stream"]


# -- HF_TOKEN / JWT_SECRET seeding ------------------------------------------------------


@pytest.fixture
def inference_env_log(tmp_path, monkeypatch):
    log = tmp_path / "inference-env.jsonl"
    monkeypatch.setenv("FAKE_INFERENCE_ENV_LOG", str(log))
    return log


def _seen_token(log) -> str | None:
    return json.loads(log.read_text().splitlines()[-1])["HF_TOKEN"]


@pytest.fixture
def no_shell_hf_token(monkeypatch):
    """Undo hf_token_present: the shell exports no HF_TOKEN, so any token tt
    passes down came from the login store."""
    monkeypatch.delenv("HF_TOKEN", raising=False)


@pytest.mark.fakes_only
def test_shell_hf_token_reaches_run_py(
    runner, docker_present, fake_server, inference_env_log, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", "hf_from_shell")
    assert runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"]).exit_code == 0
    assert _seen_token(inference_env_log) == "hf_from_shell"


@pytest.mark.fakes_only
def test_login_store_token_is_seeded_when_the_shell_has_none(
    runner, docker_present, fake_server, inference_env_log, isolated_dirs, no_shell_hf_token
):
    hf_home = isolated_dirs / "hf"
    hf_home.mkdir(parents=True, exist_ok=True)
    (hf_home / "token").write_text("hf_from_login\n")
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert _seen_token(inference_env_log) == "hf_from_login"


@pytest.mark.fakes_only
def test_no_token_anywhere_seeds_nothing(
    runner, docker_present, fake_server, inference_env_log, no_shell_hf_token
):
    # The server workflow refuses without a token (see
    # test_serve_refuses_when_there_is_no_hf_token); evals runs without one.
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--workflow", "evals"])
    assert result.exit_code == 0, result.output
    assert _seen_token(inference_env_log) is None


@pytest.mark.fakes_only
def test_login_store_token_reaches_studio_and_tt_model(
    runner, studio_docker, fake_studio, fake_model_manager, isolated_dirs, tmp_path, monkeypatch,
    no_shell_hf_token,
):
    hf_home = isolated_dirs / "hf"
    hf_home.mkdir(parents=True, exist_ok=True)
    (hf_home / "token").write_text("hf_from_login")
    env_log = tmp_path / "studio-env.jsonl"
    monkeypatch.setenv("FAKE_STUDIO_ENV_LOG", str(env_log))
    assert runner.invoke(app, ["serve", "Qwen3.5-9B"]).exit_code == 0
    assert json.loads(env_log.read_text())["HF_TOKEN"] == "hf_from_login"
    assert runner.invoke(app, ["serve", "acme/demo"]).exit_code == 0
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["hf_token"] == "hf_from_login"


def test_dry_run_names_the_token_source_but_never_the_token(
    runner, isolated_dirs, monkeypatch, no_shell_hf_token
):
    hf_home = isolated_dirs / "hf"
    hf_home.mkdir(parents=True, exist_ok=True)
    (hf_home / "token").write_text("hf_secret_value")
    result = runner.invoke(
        app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p300x2", "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    assert json.loads(result.output)["hf_token_source"] == "hf-login"
    assert "hf_secret_value" not in result.output
    monkeypatch.setenv("HF_TOKEN", "hf_other_secret")
    human = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p300x2", "--dry-run"])
    assert "from the shell" in human.output
    assert "hf_other_secret" not in human.output


def _seen_jwt(log) -> str | None:
    return json.loads(log.read_text().splitlines()[-1])["JWT_SECRET"]


@pytest.mark.fakes_only
def test_serve_seeds_a_jwt_secret_so_setup_host_never_prompts(
    runner, docker_present, fake_server, inference_env_log, monkeypatch
):
    """run.py's setup_host getpass-prompts for JWT_SECRET even under --no-auth and
    dies with EOFError off a terminal; tt hands it a throwaway value."""
    monkeypatch.delenv("JWT_SECRET", raising=False)
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    seen = _seen_jwt(inference_env_log)
    assert seen and len(seen) >= 32


@pytest.mark.fakes_only
def test_serve_runs_the_server_unbuffered_so_the_checklist_can_follow_it(
    runner, docker_present, fake_server, inference_env_log
):
    """run.py logs to sys.stdout, which Python block-buffers at 8 KB when it is
    a pipe. Watched serves saw nothing for minutes and sat on the first row."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    record = json.loads(inference_env_log.read_text().splitlines()[-1])
    assert record["PYTHONUNBUFFERED"] == "1"


@pytest.mark.fakes_only
def test_serve_asks_the_server_not_to_wait_on_the_boot_itself(
    runner, docker_present, fake_server, inference_env_log
):
    """From v0.21.0 run.py blocks polling /health until the model is warm, and
    tears the container down if its own gate runs out. tt already owns both —
    the container log drives the checklist and the same endpoint decides ready —
    so leaving the gate on means two processes waiting on one boot and two
    deciding when to destroy it."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    record = json.loads(inference_env_log.read_text().splitlines()[-1])
    assert record["TT_SERVER_BOOT_ATTEMPTS"] == "1"


@pytest.mark.fakes_only
def test_serve_keeps_a_boot_attempt_count_the_user_asked_for(
    runner, docker_present, fake_server, inference_env_log, monkeypatch
):
    """The watcher reads the boot correctly either way, so the retry is the
    user's to keep."""
    monkeypatch.setenv("TT_SERVER_BOOT_ATTEMPTS", "3")
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    record = json.loads(inference_env_log.read_text().splitlines()[-1])
    assert record["TT_SERVER_BOOT_ATTEMPTS"] == "3"


@pytest.fixture
def hardened_umask():
    """What os_hardening-style hosts give their users: no access for "other"."""
    previous = os.umask(0o077)
    yield
    os.umask(previous)


def _current_umask() -> int:
    # Read by swapping in the most restrictive mask, never an open one.
    current = os.umask(0o077)
    os.umask(current)
    return current


@pytest.mark.fakes_only
def test_serve_runs_the_server_under_a_container_readable_umask(
    runner, docker_present, fake_server, inference_env_log, hardened_umask
):
    """run.py downloads the weights the container bind-mounts and reads as uid
    1000; under the user's own umask they would be unreadable to it."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    record = json.loads(inference_env_log.read_text().splitlines()[-1])
    assert record["umask"] == "0o22"
    assert _current_umask() == 0o077  # tt's own files keep the user's umask


@pytest.mark.fakes_only
def test_serve_keeps_the_servers_downloads_out_of_the_shared_blob_store(
    runner, docker_present, fake_server, inference_env_log
):
    """huggingface_hub 1.32+ links downloads into a cache-wide store that run.py
    does not mount, so the server would find its weight files missing."""
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    record = json.loads(inference_env_log.read_text().splitlines()[-1])
    assert record["HF_HUB_DISABLE_SHARED_BLOBS"] == "1"


@pytest.mark.fakes_only
def test_serve_keeps_the_checkouts_token_file_private(
    runner, docker_present, fake_server, tmp_path
):
    """run.py saves HF_TOKEN to <checkout>/.env; under the looser umask it would
    create that file world-readable."""
    dotenv = tmp_path / "inference-repo" / ".env"
    assert runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"]).exit_code == 0
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o600
    assert dotenv.read_text() == "HF_TOKEN=hf_token_for_tests\n"

    dotenv.chmod(0o640)  # one the user set up themselves is left alone
    assert runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"]).exit_code == 0
    assert stat.S_IMODE(dotenv.stat().st_mode) == 0o640
    assert dotenv.read_text() == "HF_TOKEN=hf_token_for_tests\n"


@pytest.mark.fakes_only
def test_serve_saves_the_token_to_an_empty_checkout_dotenv(
    runner, docker_present, fake_server, tmp_path
):
    """run.py saves HF_TOKEN only when <checkout>/.env is missing, and the container
    reads the token from that file alone, so an empty one (as 1.2.0 left behind)
    would serve gated models without it."""
    dotenv = tmp_path / "inference-repo" / ".env"
    dotenv.touch()
    assert runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"]).exit_code == 0
    assert dotenv.read_text() == "HF_TOKEN=hf_token_for_tests\n"


@pytest.mark.fakes_only
def test_serve_keeps_the_users_jwt_secret(
    runner, docker_present, fake_server, inference_env_log, monkeypatch
):
    monkeypatch.setenv("JWT_SECRET", "mine")
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert _seen_jwt(inference_env_log) == "mine"


@pytest.mark.fakes_only
def test_serve_walks_past_a_port_another_model_holds(
    runner, docker_present, fake_server, monkeypatch
):
    """A second model beside the first: the default port is taken, so the next
    free one is used rather than asking docker for one it will refuse."""
    from tenstorrent.backends.serving import boot

    monkeypatch.delenv("SERVICE_PORT", raising=False)
    monkeypatch.setattr(boot, "port_is_free", lambda port: port != 20000)
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct"])
    assert result.exit_code == 0, result.output
    assert "serving on 20001 instead" in result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[-2:] == ["--service-port", "20001"]


@pytest.mark.fakes_only
def test_serve_refuses_a_port_the_user_chose_that_is_taken(
    runner, docker_present, fake_server, monkeypatch
):
    from tenstorrent.backends.serving import boot

    monkeypatch.setattr(boot, "port_is_free", lambda port: False)
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--port", "20000"])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "Port 20000 is already in use" in result.output
    assert not fake_server.exists() or not fake_server.read_text().strip()


@pytest.fixture
def four_chips(monkeypatch, tmp_path):
    root = tmp_path / "dev-tenstorrent"
    root.mkdir()
    for i in range(4):
        (root / str(i)).touch()
    monkeypatch.setenv("TT_DEVICE_ROOT", str(root))

    def held(*taken):
        from tenstorrent.backends.serving import chips

        monkeypatch.setattr(chips, "claimed", lambda runner, runtime, ids: set(taken))

    return held


@pytest.mark.fakes_only
def test_serve_puts_a_single_chip_model_on_a_free_chip(
    runner, docker_present, fake_server, four_chips
):
    four_chips(0)
    result = runner.invoke(app, ["serve", "whisper-large-v3", "--device", "n150"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--device") + 1] == "n150"
    assert argv[argv.index("--device-id") + 1] == "1"


@pytest.mark.fakes_only
def test_serve_steers_around_a_chip_tt_bio_is_folding_on(
    runner, fake_docker, fake_server, monkeypatch, tmp_path, tt_bio_lease
):
    """No container holds chip 0, but a live tt-bio run does: serve must see it."""
    root = tmp_path / "dev-tenstorrent"
    root.mkdir()
    for i in range(4):
        (root / str(i)).touch()
    monkeypatch.setenv("TT_DEVICE_ROOT", str(root))
    tt_bio_lease(0)
    result = runner.invoke(app, ["serve", "whisper-large-v3", "--device", "n150"])
    assert result.exit_code == 0, result.output
    argv = json.loads(fake_server.read_text().splitlines()[-1])
    assert argv[argv.index("--device-id") + 1] == "1"


@pytest.mark.fakes_only
def test_serve_refuses_when_every_chip_is_held(runner, docker_present, fake_server, four_chips):
    four_chips(0, 1, 2, 3)
    result = runner.invoke(app, ["serve", "whisper-large-v3", "--device", "n150"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "All 4 chips are in use" in result.output


@pytest.mark.fakes_only
def test_serve_refuses_the_whole_board_while_a_chip_is_held(
    runner, docker_present, fake_server, four_chips
):
    four_chips(2)
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p300x2"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "needs the whole board" in result.output


@pytest.mark.fakes_only
def test_serve_counts_the_chips_a_thin_bundle_server_holds(
    runner, docker_present, fake_server, four_chips, thin_bundle, monkeypatch
):
    four_chips()
    thin_bundle.serve()
    monkeypatch.setattr(
        "tenstorrent.backends.serving.chips.held_by_process", lambda pid: {1}
    )
    result = runner.invoke(app, ["serve", "Llama-3.1-8B-Instruct", "--device", "p300x2"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "chip(s) 1 are in use" in result.output


# -- v6 thin bundles: served on the host, no container ----------------------------------
def _wait_for_record(log: Path, timeout_s: float = 10.0) -> dict:
    """The fake tt-model's argv record; a detached serve writes it after tt returns."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if log.exists() and log.read_text().strip():
            return json.loads(log.read_text().splitlines()[-1])
        time.sleep(0.05)
    raise AssertionError("tt-model was never started")


@pytest.mark.fakes_only
def test_serve_thin_bundle_starts_in_the_background_without_docker(
    runner, fake_model_manager, thin_bundle, isolated_dirs, monkeypatch
):
    def no_docker(self):
        raise TTError("No container runtime found.", exit_code=ExitCode.TOOL_MISSING)

    monkeypatch.setattr(
        "tenstorrent.backends.serving.model_manager.ModelManagerBackend._docker", no_docker
    )
    result = runner.invoke(app, ["serve", thin_bundle.repo_id, "--yes", "--detach", "--port", "20011"])
    assert result.exit_code == 0, result.output
    assert "not needed: the bundle runs from its own venv" in result.output
    shown = " ".join(result.output.split())
    assert "tt model logs acme/thin --follow" in shown
    assert "(pid" not in shown  # the launcher's pid is not the server's
    record = _wait_for_record(fake_model_manager)
    # No --detach for tt-model: tt itself runs the serve in the background.
    assert record["argv"] == ["serve", "acme/thin", "--port", "20011"]
    logs = (isolated_dirs / "data" / "logs").glob("serve-acme--thin-*.log")
    assert list(logs), "the serve's output has no log file"


@pytest.mark.fakes_only
def test_serve_thin_bundle_follows_a_passthrough_port(
    runner, fake_model_manager, thin_bundle
):
    result = runner.invoke(
        app,
        ["serve", thin_bundle.repo_id, "--yes", "--detach", "--port", "20011", "--", "--port", "20012"],
    )
    assert result.exit_code == 0, result.output
    assert "on port 20012" in result.output
    assert _wait_for_record(fake_model_manager)["argv"][-1] == "20012"


@pytest.mark.fakes_only
def test_serve_unpulled_thin_bundle_is_recognised_from_its_hub_manifest(
    runner, fake_model_manager, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.modelhub.bundles.hub_manifest",
        lambda repo_id: {"schema_version": "6", "deps": {"python": "3.12"}},
    )
    result = runner.invoke(app, ["serve", "ns/thin", "--yes", "--detach", "--port", "20013"])
    assert result.exit_code == 0, result.output
    assert "--detach" not in _wait_for_record(fake_model_manager)["argv"]


def test_serve_dry_run_previews_a_thin_bundle_without_detach(runner, thin_bundle):
    result = runner.invoke(app, ["serve", thin_bundle.repo_id, "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    assert "--detach" not in json.loads(result.stdout)["argv"]


@pytest.mark.fakes_only
def test_serve_v5_bundle_keeps_the_container_path(runner, fake_model_manager, thin_bundle):
    """Only v6 is served on bare metal; anything else goes to tt-model as before."""
    (thin_bundle.install / "tt_kernel_manifest.json").write_text(json.dumps({"schema_version": "5"}))
    result = runner.invoke(app, ["serve", thin_bundle.repo_id, "--yes"])
    assert result.exit_code == 0, result.output
    record = json.loads(fake_model_manager.read_text().splitlines()[-1])
    assert record["argv"] == ["--verbose", "serve", "acme/thin", "--detach"]


@pytest.mark.fakes_only
def test_serve_refuses_a_second_copy_of_a_running_thin_bundle(
    runner, fake_model_manager, thin_bundle
):
    thin_bundle.serve(port=20014)
    result = runner.invoke(app, ["serve", thin_bundle.repo_id, "--yes"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "already being served on port 20014" in result.output
    assert not fake_model_manager.exists()  # tt-model was never started
