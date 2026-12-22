# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tenstorrent.cli import app
from tenstorrent.errors import ExitCode, TTError


LAUNCH_SUPPORT = (
    Path(__file__).parent.parent / "fakes" / "data" / "model_support_launch.json"
)
FAKE_BIN_DIR = Path(__file__).parent.parent / "fakes" / "bin"


@pytest.fixture
def fake_docker_containers(monkeypatch):
    """Point both serving backends' docker lookup at the fake docker binary, for
    the no-port/--url discovery path that reads ports off running containers."""
    for module in ("inference_server", "model_manager"):
        monkeypatch.setattr(
            f"tenstorrent.backends.serving.{module}.shutil.which",
            lambda name, _bin=str(FAKE_BIN_DIR / "docker"): _bin if name == "docker" else None,
        )

    def set_containers(entries):
        monkeypatch.setenv("FAKE_DOCKER_CONTAINERS", json.dumps(entries))

    set_containers([])
    return set_containers


@pytest.fixture(autouse=True)
def launch_support(monkeypatch):
    """Pin the catalog to the launch fixture: these tests assert on exact verdicts."""
    monkeypatch.setenv("TT_MODEL_SUPPORT_PATH", str(LAUNCH_SUPPORT))


@pytest.fixture(autouse=True)
def approve_prompts(monkeypatch):
    """Answer yes at the confirmation. Tests for the prompt itself patch these back."""
    monkeypatch.setattr("tenstorrent.commands.launch._stdin_isatty", lambda: True)
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: True)


@pytest.fixture(autouse=True)
def container_side_effects(monkeypatch):
    """Ports are free and containers answer at once, so no test waits on a poll."""
    monkeypatch.setattr("tenstorrent.launchers.container.port_is_free", lambda port: True)
    monkeypatch.setattr(
        "tenstorrent.launchers.container.wait_until_ready", lambda url, timeout_s: True
    )


@pytest.fixture
def fake_client(monkeypatch, tmp_path):
    """An installed `opencode`, reached through the TT_TOOL_BIN_* seam."""
    exe = tmp_path / "opencode"
    exe.write_text("#!/bin/sh\nexit 0\n")
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_OPENCODE", str(exe))
    return exe


@pytest.fixture(autouse=True)
def execed(monkeypatch):
    """Capture the exec hand-off instead of replacing the test process.

    Autouse deliberately: a test that reaches hand-off without this would exec the
    fake client over the pytest process, ending the run with no failure reported.
    """
    calls: list[list[str]] = []

    def fake_execvpe(file, argv, env):
        calls.append(list(argv))
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    return calls


def opencode_config() -> Path:
    import os

    return Path(os.environ["XDG_CONFIG_HOME"]) / "opencode" / "opencode.json"


@pytest.mark.fakes_only
def test_configures_and_hands_over(runner, served, fake_client, execed):
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "opencode", "--url", base])
    assert result.exit_code == 0, result.output
    # The served id is what the API expects (an HF repo here), not the short name.
    assert execed == [[str(fake_client), "--model", "tenstorrent/Qwen/Qwen3-32B"]]
    doc = json.loads(opencode_config().read_text())
    provider = doc["provider"]["tenstorrent"]
    assert provider["npm"] == "@ai-sdk/openai-compatible"
    assert provider["options"]["baseURL"] == base
    assert provider["models"] == {
        "Qwen/Qwen3-32B": {
            "name": "Qwen/Qwen3-32B",
            "limit": {"context": 131072, "output": 32768},
        }
    }


@pytest.mark.fakes_only
def test_opencode_2_runs_standalone_with_the_model_in_its_environment(
    runner, served, fake_client, monkeypatch
):
    """OpenCode 2 rejects --model and its background service keeps a stale config."""
    fake_client.write_text("#!/bin/sh\necho 'opencode v2.3.2'\n")
    handed: list[tuple[list[str], dict]] = []

    def fake_execvpe(file, argv, env):
        handed.append((list(argv), env))
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == 0, result.output
    [(argv, env)] = handed
    assert argv == [str(fake_client), "--standalone"]
    assert json.loads(env["OPENCODE_CONFIG_CONTENT"]) == {"model": "tenstorrent/Qwen/Qwen3-32B"}
    # The user's own default model is left alone.
    assert "model" not in json.loads(opencode_config().read_text())


@pytest.mark.fakes_only
@pytest.mark.parametrize(("version", "warned"), [("2.3.2", False), ("3.0.0", True)])
def test_opencode_newer_than_tested_warns_before_hand_off(
    runner, served, fake_client, execed, version, warned
):
    """Once OpenCode has the terminal tt cannot explain a failure, so it says so first."""
    fake_client.write_text(f"#!/bin/sh\necho 'opencode v{version}'\n")
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == 0, result.output
    assert (f"OpenCode {version} is newer than tt supports" in result.output) is warned


@pytest.mark.fakes_only
def test_dry_run_changes_nothing_and_needs_no_client(runner, served, execed):
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "opencode", "--url", base, "--dry-run"])
    assert result.exit_code == 0, result.output
    assert not opencode_config().exists()
    assert execed == []
    assert "@ai-sdk/openai-compatible" in result.output


@pytest.mark.fakes_only
def test_existing_config_is_merged_not_replaced(runner, served, fake_client, execed):
    config = opencode_config()
    config.parent.mkdir(parents=True)
    config.write_text(
        json.dumps(
            {
                "theme": "tokyonight",
                "provider": {
                    "tenstorrent": {"models": {"Old-Model": {"name": "Old-Model"}}},
                    "other": {"name": "Someone else"},
                },
            }
        )
    )
    result = runner.invoke(
        app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")]
    )
    assert result.exit_code == 0, result.output
    doc = json.loads(config.read_text())
    assert doc["theme"] == "tokyonight"  # unrelated settings survive
    assert doc["provider"]["other"] == {"name": "Someone else"}
    assert set(doc["provider"]["tenstorrent"]["models"]) == {
        "Old-Model",
        "Qwen/Qwen3-32B",
    }


@pytest.mark.fakes_only
def test_refuses_a_model_without_tool_calling(runner, served, fake_client, execed):
    base = served("mistralai/Mistral-7B-Instruct-v0.3")
    result = runner.invoke(app, ["launch", "opencode", "--url", base])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "cannot do tool calling" in result.output
    # The refusal names a model that can, rather than only saying no.
    assert "Qwen3-32B" in result.output
    assert not opencode_config().exists()
    assert execed == []


@pytest.mark.fakes_only
def test_force_configures_despite_no_tool_calling(runner, served, fake_client, execed):
    base = served("mistralai/Mistral-7B-Instruct-v0.3")
    result = runner.invoke(app, ["launch", "opencode", "--url", base, "--force"])
    assert result.exit_code == 0, result.output
    assert opencode_config().exists()
    assert execed


@pytest.mark.fakes_only
def test_refuses_a_model_that_is_not_a_language_model(runner, served, fake_client):
    base = served("openai/whisper-large-v3")
    result = runner.invoke(app, ["launch", "opencode", "--url", base])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "not a language model" in result.output


@pytest.mark.fakes_only
def test_unknown_served_id_warns_but_proceeds(runner, served, fake_client, execed):
    """A tt-model bundle is not in the catalog, so capability cannot be checked."""
    base = served("acme/some-bundle")
    result = runner.invoke(app, ["launch", "opencode", "--url", base])
    assert result.exit_code == 0, result.output
    assert "not in the model catalog" in result.output
    assert execed


@pytest.mark.fakes_only
def test_selects_among_several_served_models(runner, served, fake_client, execed):
    base = served("openai/whisper-large-v3", "Qwen/Qwen3-32B")
    result = runner.invoke(
        app, ["launch", "opencode", "--url", base, "--model", "Qwen3-32B"]
    )
    assert result.exit_code == 0, result.output
    assert execed == [[str(fake_client), "--model", "tenstorrent/Qwen/Qwen3-32B"]]


@pytest.mark.fakes_only
def test_model_that_is_not_served_is_a_usage_error(runner, served, fake_client):
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(
        app, ["launch", "opencode", "--url", base, "--model", "Llama-3.1-8B-Instruct"]
    )
    assert result.exit_code == ExitCode.USAGE
    assert "is not being served" in result.output


@pytest.mark.fakes_only
def test_missing_client_points_at_its_own_installer(runner, served, monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == ExitCode.TOOL_MISSING
    assert "opencode.ai" in result.output
    assert "tt update" not in result.output


@pytest.mark.fakes_only
def test_no_server_says_how_to_start_one(runner, fake_client):
    # Port 1 is privileged and never listening; discovery must fail cleanly.
    result = runner.invoke(app, ["launch", "opencode", "--port", "1"])
    assert result.exit_code == ExitCode.ERROR
    assert "tt serve" in result.output


@pytest.mark.fakes_only
def test_launch_finds_a_model_via_its_inference_server_container_port(
    runner, served, fake_client, execed, fake_docker_containers
):
    """No --port/--url: the port comes off the running container's own published
    port, exactly like `tt model stop` finds a container to stop."""
    base = served("Qwen/Qwen3-32B")
    port = base.rsplit(":", 1)[1].split("/")[0]
    fake_docker_containers([
        {
            "Id": "aaaaaaaaaaaa",
            "Name": "/tt-inference-server-aaaa",
            "Config": {"Image": "img:1"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8000/tcp": [{"HostPort": port}]}},
        }
    ])
    result = runner.invoke(app, ["launch", "opencode"])
    assert result.exit_code == 0, result.output
    doc = json.loads(opencode_config().read_text())
    assert doc["provider"]["tenstorrent"]["options"]["baseURL"] == base


@pytest.mark.fakes_only
def test_launch_finds_a_model_via_its_tt_model_container_port(
    runner, served, fake_client, execed, fake_docker_containers
):
    """Same, for a tt-model bundle: its container carries the org.tenstorrent.tt-model
    label instead, and publishes host:container on the same port number."""
    base = served("Qwen/Qwen3-32B")
    port = base.rsplit(":", 1)[1].split("/")[0]
    fake_docker_containers([
        {
            "Id": "bbbbbbbbbbbb",
            "Name": "/tt-model-demo-default",
            "Labels": {"org.tenstorrent.tt-model": "demo"},
            "Ports": f"0.0.0.0:{port}->{port}/tcp",
        }
    ])
    result = runner.invoke(app, ["launch", "opencode"])
    assert result.exit_code == 0, result.output
    doc = json.loads(opencode_config().read_text())
    assert doc["provider"]["tenstorrent"]["options"]["baseURL"] == base


@pytest.mark.fakes_only
def test_launch_selects_a_model_from_a_container_other_than_the_first_found(
    runner, served, fake_client, execed, fake_docker_containers
):
    """Two containers running at once: --model must be able to find the one
    that isn't whichever port discovery happens to reach first."""
    first = served("mistralai/Mistral-7B-Instruct-v0.3")
    second = served("Qwen/Qwen3-32B")
    first_port = first.rsplit(":", 1)[1].split("/")[0]
    second_port = second.rsplit(":", 1)[1].split("/")[0]
    fake_docker_containers([
        {
            "Id": "aaaaaaaaaaaa",
            "Name": "/tt-inference-server-aaaa",
            "Config": {"Image": "img:1"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8000/tcp": [{"HostPort": first_port}]}},
        },
        {
            "Id": "cccccccccccc",
            "Name": "/tt-inference-server-cccc",
            "Config": {"Image": "img:1"},
            "Mounts": [],
            "NetworkSettings": {"Ports": {"8000/tcp": [{"HostPort": second_port}]}},
        },
    ])
    result = runner.invoke(app, ["launch", "opencode", "--model", "Qwen/Qwen3-32B"])
    assert result.exit_code == 0, result.output
    doc = json.loads(opencode_config().read_text())
    assert doc["provider"]["tenstorrent"]["options"]["baseURL"] == second


@pytest.mark.fakes_only
def test_launch_falls_back_to_the_default_port_when_docker_finds_nothing(
    runner, fake_client, fake_docker_containers, monkeypatch
):
    """No matching container (or no docker at all) must not crash discovery — it
    falls back to tt's plain default port. `discover` is faked rather than relying
    on nothing actually listening on 20000, which the host running this suite
    cannot guarantee (e.g. a real `tt serve` left running on its own default)."""
    attempted = []

    def fake_discover(base_url):
        attempted.append(base_url)
        raise TTError("no server", exit_code=ExitCode.ERROR)

    monkeypatch.setattr("tenstorrent.commands.launch.discover", fake_discover)
    result = runner.invoke(app, ["launch", "opencode"])
    assert result.exit_code == ExitCode.ERROR
    assert attempted == ["http://127.0.0.1:20000/v1"]


@pytest.mark.fakes_only
def test_launch_falls_back_when_docker_itself_is_not_installed(
    runner, fake_client, monkeypatch
):
    monkeypatch.setattr(
        "tenstorrent.backends.serving.inference_server.shutil.which", lambda name: None
    )
    monkeypatch.setattr(
        "tenstorrent.backends.serving.model_manager.shutil.which", lambda name: None
    )
    attempted = []

    def fake_discover(base_url):
        attempted.append(base_url)
        raise TTError("no server", exit_code=ExitCode.ERROR)

    monkeypatch.setattr("tenstorrent.commands.launch.discover", fake_discover)
    result = runner.invoke(app, ["launch", "opencode"])
    assert result.exit_code == ExitCode.ERROR
    assert attempted == ["http://127.0.0.1:20000/v1"]


@pytest.mark.fakes_only
def test_unparseable_client_config_is_never_overwritten(runner, served, fake_client):
    config = opencode_config()
    config.parent.mkdir(parents=True)
    config.write_text("{ not json ")
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == ExitCode.CONFIG
    assert config.read_text() == "{ not json "


@pytest.mark.fakes_only
def test_a_json_config_that_is_not_an_object_is_a_clean_error(runner, served, fake_client):
    """Valid JSON, wrong shape: must be a CONFIG error, not an AttributeError crash."""
    config = opencode_config()
    config.parent.mkdir(parents=True)
    config.write_text("[]")
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == ExitCode.CONFIG
    assert "not a JSON object" in result.output
    assert config.read_text() == "[]"


@pytest.mark.fakes_only
def test_url_and_port_together_is_a_usage_error(runner):
    result = runner.invoke(
        app, ["launch", "opencode", "--url", "http://x/v1", "--port", "8000"]
    )
    assert result.exit_code == ExitCode.USAGE


@pytest.mark.fakes_only
def test_unknown_client_is_a_usage_error(runner):
    """An unknown client is now an unknown subcommand, so click rejects it."""
    result = runner.invoke(app, ["launch", "notacoder"])
    assert result.exit_code == ExitCode.USAGE


@pytest.mark.fakes_only
def test_unknown_client_for_a_subcommand_names_the_supported_ones(runner):
    result = runner.invoke(app, ["launch", "stop", "notacoder"])
    assert result.exit_code == ExitCode.USAGE
    assert "opencode" in result.output


@pytest.mark.fakes_only
def test_json_mode_emits_the_payload_and_does_not_exec(
    runner, served, fake_client, execed
):
    base = served("Qwen/Qwen3-32B")
    # --json cannot ask, so a config edit needs --yes; without it, see
    # test_json_mode_without_yes_refuses_to_edit_the_config.
    result = runner.invoke(app, ["launch", "opencode", "--url", base, "--json", "--yes"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["model"] == "Qwen/Qwen3-32B"
    assert payload["catalog_name"] == "Qwen3-32B"
    assert payload["tool_call_parser"] == "hermes"
    assert payload["base_url"] == base
    assert payload["applied"] is True
    assert execed == []


@pytest.mark.fakes_only
def test_no_exec_writes_config_only(runner, served, fake_client, execed):
    result = runner.invoke(
        app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B"), "--no-exec"]
    )
    assert result.exit_code == 0, result.output
    assert opencode_config().exists()
    assert execed == []


# -- openwebui: a service, pulled and run only with consent ----------------------
@pytest.fixture
def fake_docker(monkeypatch, tmp_path):
    """A `docker` whose argv is recorded. `inspect` fails, i.e. no container yet."""
    log = tmp_path / "docker-argv.jsonl"
    exe = tmp_path / "docker"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "open(os.environ['FAKE_DOCKER_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(1 if sys.argv[1:2] == ['inspect'] else 0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_OPENWEBUI", str(exe))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    return log




@pytest.mark.fakes_only
def test_openwebui_pulls_and_runs_pointed_at_the_host(
    runner, served, fake_docker
):
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(
        app, ["launch", "openwebui", "--url", base, "--web-port", "3080"]
    )
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in fake_docker.read_text().splitlines()]
    assert calls[0][:1] == ["inspect"]
    assert calls[1] == ["pull", "ghcr.io/open-webui/open-webui:main"]
    run = calls[2]
    assert run[:2] == ["run", "-d"]
    assert "3080:8080" in run
    # 127.0.0.1 would be Open WebUI itself inside the container.
    assert "OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1" not in run
    port = base.rsplit(":", 1)[1].split("/")[0]
    assert f"OPENAI_API_BASE_URL=http://host.docker.internal:{port}/v1" in run
    assert "http://localhost:3080" in result.output


@pytest.mark.fakes_only
def test_openwebui_does_not_need_tool_calling(
    runner, served, fake_docker
):
    """A chat-only client works with a model opencode would be refused for."""
    base = served("mistralai/Mistral-7B-Instruct-v0.3")
    result = runner.invoke(app, ["launch", "openwebui", "--url", base])
    assert result.exit_code == 0, result.output


@pytest.mark.fakes_only
def test_openwebui_declining_the_prompt_starts_nothing(
    runner, served, fake_docker, monkeypatch
):
    monkeypatch.setattr("tenstorrent.commands.launch._stdin_isatty", lambda: True)
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: False)
    result = runner.invoke(app, ["launch", "openwebui", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == ExitCode.OK
    calls = [json.loads(line) for line in fake_docker.read_text().splitlines()]
    assert [c for c in calls if c[:1] in (["pull"], ["run"])] == []


@pytest.mark.fakes_only
def test_openwebui_non_interactive_needs_yes(runner, served, fake_docker, monkeypatch):
    monkeypatch.setattr("tenstorrent.commands.launch._stdin_isatty", lambda: False)
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "openwebui", "--url", base])
    assert result.exit_code == ExitCode.USAGE
    assert "--yes" in result.output
    assert runner.invoke(app, ["launch", "openwebui", "--url", base, "--yes"]).exit_code == 0


@pytest.mark.fakes_only
def test_openwebui_dry_run_needs_no_container_runtime(runner, served, monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    result = runner.invoke(
        app, ["launch", "openwebui", "--url", served("Qwen/Qwen3-32B"), "--dry-run"]
    )
    assert result.exit_code == 0, result.output
    assert "docker pull" in result.output.replace("\n", " ")


@pytest.mark.fakes_only
def test_anythingllm_runs_its_own_container(runner, served, monkeypatch, tmp_path):
    log = tmp_path / "docker-argv.jsonl"
    exe = tmp_path / "docker"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "open(os.environ['FAKE_DOCKER_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "sys.exit(1 if sys.argv[1:2] == ['inspect'] else 0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_ANYTHINGLLM", str(exe))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    result = runner.invoke(app, ["launch", "anythingllm", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert calls[1] == ["pull", "mintplexlabs/anythingllm:latest"]
    run = calls[2]
    assert run[run.index("--name") + 1] == "tt-anythingllm"
    assert "GENERIC_OPEN_AI_MODEL_PREF=Qwen/Qwen3-32B" in run


# -- pi and aider: installed clients, like opencode -------------------------------
@pytest.fixture
def fake_client_named(monkeypatch, tmp_path):
    def make(tool: str):
        exe = tmp_path / tool
        exe.write_text("#!/bin/sh\nexit 0\n")
        exe.chmod(0o755)
        monkeypatch.setenv(f"TT_TOOL_BIN_{tool.upper()}", str(exe))
        return exe

    return make


@pytest.mark.fakes_only
def test_pi_writes_its_models_json_and_hands_over(
    runner, served, fake_client_named, execed, isolated_dirs
):
    exe = fake_client_named("pi")
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "pi", "--url", base])
    assert result.exit_code == 0, result.output
    assert execed == [[str(exe), "--provider", "tenstorrent", "--model", "Qwen/Qwen3-32B"]]
    doc = json.loads((isolated_dirs / "home" / ".pi" / "agent" / "models.json").read_text())
    provider = doc["providers"]["tenstorrent"]
    assert provider["baseUrl"] == base
    assert provider["api"] == "openai-completions"
    # Qwen3-32B publishes a reasoning parser, so pi is told the model thinks.
    assert provider["models"][0]["reasoning"] is True


@pytest.mark.fakes_only
def test_aider_passes_the_endpoint_in_the_environment(
    runner, served, fake_client_named, monkeypatch
):
    exe = fake_client_named("aider")
    passed: dict = {}

    def fake_execvpe(file, argv, env):
        passed["argv"] = list(argv)
        passed["env"] = env
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "aider", "--url", base])
    assert result.exit_code == 0, result.output
    assert passed["argv"] == [str(exe), "--model", "openai/Qwen/Qwen3-32B"]
    assert passed["env"]["OPENAI_API_BASE"] == base
    # exec_tty merges rather than replaces, so the child keeps the real environment.
    assert "PATH" in passed["env"]


@pytest.mark.fakes_only
def test_qwencode_passes_the_endpoint_as_cli_arguments_and_writes_its_limits(
    runner, served, fake_client_named, execed, isolated_dirs
):
    exe = fake_client_named("qwencode")
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "qwencode", "--url", base])
    assert result.exit_code == 0, result.output
    assert execed == [
        [
            str(exe),
            "--auth-type",
            "openai",
            "--openai-api-key",
            "tt-local",
            "--openai-base-url",
            base,
            "--model",
            "Qwen/Qwen3-32B",
        ]
    ]
    doc = json.loads((isolated_dirs / "home" / ".qwen" / "settings.json").read_text())
    (entry,) = doc["modelProviders"]["openai"]
    assert entry["id"] == "Qwen/Qwen3-32B" and entry["baseUrl"] == base
    assert entry["generationConfig"] == {
        "contextWindowSize": 131072,
        "samplingParams": {"max_tokens": 32768},
    }


@pytest.mark.fakes_only
def test_disconnect_qwencode_removes_its_entry(runner, served, fake_client_named, isolated_dirs):
    fake_client_named("qwencode")
    base = served("Qwen/Qwen3-32B")
    assert runner.invoke(app, ["launch", "qwencode", "--url", base]).exit_code == 0
    result = runner.invoke(app, ["launch", "disconnect", "qwencode"])
    assert result.exit_code == 0, result.output
    doc = json.loads((isolated_dirs / "home" / ".qwen" / "settings.json").read_text())
    assert doc["modelProviders"]["openai"] == []


@pytest.mark.fakes_only
def test_hermes_passes_the_endpoint_in_the_environment(
    runner, served, fake_client_named, monkeypatch
):
    exe = fake_client_named("hermes")
    passed: dict = {}

    def fake_execvpe(file, argv, env):
        passed["argv"] = list(argv)
        passed["env"] = env
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "hermes", "--url", base])
    assert result.exit_code == 0, result.output
    assert passed["argv"] == [
        str(exe), "chat", "--provider", "tenstorrent", "--model", "Qwen/Qwen3-32B"
    ]
    assert passed["env"]["OPENAI_BASE_URL"] == base
    assert passed["env"]["OPENAI_API_KEY"] == "tt-local"


@pytest.mark.fakes_only
def test_hermes_web_starts_the_dashboard_on_the_same_endpoint(
    runner, served, fake_client_named, monkeypatch
):
    exe = fake_client_named("hermes")
    passed: dict = {}

    def fake_execvpe(file, argv, env):
        passed["argv"] = list(argv)
        passed["env"] = env
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(
        app, ["launch", "hermes", "--url", base, "--web", "--web-port", "9200"]
    )
    assert result.exit_code == 0, result.output
    assert passed["argv"] == [str(exe), "dashboard", "--port", "9200"]
    assert passed["env"]["OPENAI_BASE_URL"] == base
    assert passed["env"]["HERMES_TUI_PROVIDER"] == "tenstorrent"
    assert passed["env"]["HERMES_MODEL"] == "Qwen/Qwen3-32B"


@pytest.mark.fakes_only
def test_web_is_refused_for_a_client_without_a_web_ui(
    runner, served, fake_client_named
):
    fake_client_named("aider")
    result = runner.invoke(app, ["launch", "aider", "--url", served("Qwen/Qwen3-32B"), "--web"])
    assert result.exit_code == ExitCode.USAGE
    assert "no web UI" in result.output


@pytest.mark.fakes_only
def test_pi_refuses_a_model_without_tool_calling(runner, served, fake_client_named):
    fake_client_named("pi")
    base = served("mistralai/Mistral-7B-Instruct-v0.3")
    result = runner.invoke(app, ["launch", "pi", "--url", base])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert "cannot do tool calling" in result.output


@pytest.mark.fakes_only
def test_group_help_lists_every_client(runner):
    result = runner.invoke(app, ["launch", "--help"])
    assert result.exit_code == 0
    for tool in ("opencode", "pi", "aider", "qwencode", "hermes", "openwebui", "anythingllm"):
        assert tool in result.output
    for subcommand in ("list", "stop", "disconnect"):
        assert subcommand in result.output


# -- listing and teardown ---------------------------------------------------------
@pytest.mark.fakes_only
def test_list_shows_every_client_without_a_server(runner, monkeypatch):
    """--list must work with nothing serving and nothing installed."""
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    result = runner.invoke(app, ["launch", "list"])
    assert result.exit_code == 0, result.output
    for tool in ("opencode", "pi", "aider", "qwencode", "hermes", "openwebui", "anythingllm"):
        assert tool in result.output
    # Rich wraps the column, so match on a fragment rather than the whole phrase.
    assert "needs docker" in result.output.replace("\n", " ")


@pytest.mark.fakes_only
def test_list_json_reports_availability(runner, fake_client_named, monkeypatch):
    fake_client_named("opencode")
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    result = runner.invoke(app, ["launch", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = {row["tool"]: row for row in json.loads(result.stdout)}
    assert rows["opencode"]["available"] is True
    assert rows["aider"]["available"] is False
    assert rows["openwebui"]["kind"] == "web service"
    assert rows["aider"]["requires_tool_calling"] is True
    assert rows["anythingllm"]["requires_tool_calling"] is False




@pytest.mark.fakes_only
def test_stop_stops_a_running_container(runner, monkeypatch, tmp_path):
    log = tmp_path / "docker.jsonl"
    exe = tmp_path / "docker"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "open(os.environ['FAKE_DOCKER_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:2] == ['inspect']:\n"
        "    print(json.dumps({'State': {'Running': True}, 'Config': {'Env': []}}))\n"
        "sys.exit(0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_OPENWEBUI", str(exe))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    result = runner.invoke(app, ["launch", "stop", "openwebui"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    # stop, not rm: the volume holds the user's chats.
    assert ["stop", "tt-open-webui"] in calls
    assert not [c for c in calls if c[:1] == ["rm"]]


@pytest.mark.fakes_only
def test_stop_is_a_usage_error_for_a_terminal_client(runner, fake_client_named):
    fake_client_named("opencode")
    result = runner.invoke(app, ["launch", "stop", "opencode"])
    assert result.exit_code == ExitCode.USAGE
    assert "not something tt runs" in result.output


def _fake_hermes(monkeypatch, tmp_path, status: str = "", config: dict | None = None):
    """A `hermes` that logs its argv and keeps `config get/set` in a JSON file. Its
    active profile lives below the Hermes home, as after `hermes profile use coder`."""
    fake = SimpleNamespace(
        log=tmp_path / "hermes.jsonl",
        config=tmp_path / "hermes-config.json",
        home=tmp_path / ".hermes" / "profiles" / "coder",
    )
    fake.config.write_text(json.dumps(config or {}))
    exe = tmp_path / "hermes"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "args = sys.argv[1:]\n"
        "open(os.environ['FAKE_HERMES_LOG'], 'a').write(json.dumps(args) + '\\n')\n"
        "state = os.environ['FAKE_HERMES_CONFIG']\n"
        "config = json.load(open(state))\n"
        "if '--status' in args:\n"
        f"    print({status!r})\n"
        "elif args[:2] == ['config', 'path']:\n"
        "    print(os.path.join(os.environ['FAKE_HERMES_HOME'], 'config.yaml'))\n"
        "elif args[:2] == ['config', 'get']:\n"
        "    if args[2] not in config:\n"
        "        sys.exit(1)\n"
        "    print(config[args[2]])\n"
        "elif args[:2] == ['config', 'set']:\n"
        "    config[args[2]] = args[3]\n"
        "    json.dump(config, open(state, 'w'))\n"
        "elif args[:2] == ['config', 'unset']:\n"
        "    config = {k: v for k, v in config.items() if k.split('.')[:2] != args[2].split('.')}\n"
        "    json.dump(config, open(state, 'w'))\n"
        "sys.exit(0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_HERMES", str(exe))
    monkeypatch.setenv("FAKE_HERMES_LOG", str(fake.log))
    monkeypatch.setenv("FAKE_HERMES_CONFIG", str(fake.config))
    monkeypatch.setenv("FAKE_HERMES_HOME", str(fake.home))
    return fake


def _hermes_calls(fake) -> list[list[str]]:
    return [json.loads(line) for line in fake.log.read_text().splitlines()]


@pytest.mark.fakes_only
def test_hermes_saves_the_endpoint_as_a_provider(runner, served, monkeypatch, tmp_path, execed):
    fake = _fake_hermes(monkeypatch, tmp_path)
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "hermes", "--url", base])
    assert result.exit_code == 0, result.output
    assert json.loads(fake.config.read_text())["providers.tenstorrent.base_url"] == base
    assert execed[0][1:] == ["chat", "--provider", "tenstorrent", "--model", "Qwen/Qwen3-32B"]


@pytest.mark.fakes_only
def test_hermes_leaves_an_unchanged_provider_alone(runner, served, monkeypatch, tmp_path):
    base = served("Qwen/Qwen3-32B")
    fake = _fake_hermes(monkeypatch, tmp_path, config={"providers.tenstorrent.base_url": base})
    monkeypatch.setattr(
        "tenstorrent.commands.launch.confirm", lambda _: pytest.fail("asked without a change")
    )
    result = runner.invoke(app, ["launch", "hermes", "--url", base])
    assert result.exit_code == 0, result.output
    sets = [c for c in _hermes_calls(fake) if c[:2] == ["config", "set"]]
    assert ["config", "set", "providers.tenstorrent.base_url", base] not in sets


@pytest.mark.fakes_only
def test_hermes_switches_a_default_profile_to_the_tenstorrent_look(
    runner, served, monkeypatch, tmp_path
):
    fake = _fake_hermes(monkeypatch, tmp_path, config={"display.skin": "default"})
    result = runner.invoke(app, ["launch", "hermes", "--url", served("Qwen/Qwen3-32B"), "--web"])
    assert result.exit_code == 0, result.output
    assert (fake.home / "skins" / "tenstorrent.yaml").is_file()
    assert (fake.home / "dashboard-themes" / "tenstorrent.yaml").is_file()
    config = json.loads(fake.config.read_text())
    assert config["display.skin"] == "tenstorrent"
    assert config["dashboard.theme"] == "tenstorrent"
    assert "Tenstorrent theme" in result.output


@pytest.mark.fakes_only
def test_hermes_leaves_a_skin_the_user_chose(runner, served, monkeypatch, tmp_path):
    fake = _fake_hermes(monkeypatch, tmp_path, config={"display.skin": "ares"})
    result = runner.invoke(app, ["launch", "hermes", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == 0, result.output
    assert (fake.home / "skins" / "tenstorrent.yaml").is_file()
    assert not (fake.home / "dashboard-themes").exists()
    assert json.loads(fake.config.read_text())["display.skin"] == "ares"
    assert ["config", "set", "display.skin", "tenstorrent"] not in _hermes_calls(fake)
    assert "Tenstorrent theme" not in result.output


@pytest.mark.fakes_only
def test_disconnect_hermes_removes_the_provider_and_keeps_the_look(
    runner, monkeypatch, tmp_path
):
    fake = _fake_hermes(
        monkeypatch,
        tmp_path,
        config={
            "providers.tenstorrent.base_url": "http://127.0.0.1:8000/v1",
            "display.skin": "tenstorrent",
        },
    )
    result = runner.invoke(app, ["launch", "disconnect", "hermes"])
    assert result.exit_code == 0, result.output
    assert json.loads(fake.config.read_text()) == {"display.skin": "tenstorrent"}


@pytest.mark.fakes_only
def test_stop_stops_a_running_hermes_dashboard(runner, monkeypatch, tmp_path):
    fake = _fake_hermes(monkeypatch, tmp_path, "dashboard pid 4242 on port 9119")
    result = runner.invoke(app, ["launch", "stop", "hermes"])
    assert result.exit_code == 0, result.output
    assert ["dashboard", "--stop"] in _hermes_calls(fake)


@pytest.mark.fakes_only
def test_stop_leaves_hermes_alone_when_no_dashboard_runs(runner, monkeypatch, tmp_path):
    fake = _fake_hermes(monkeypatch, tmp_path, "No hermes dashboard or serve processes running.")
    result = runner.invoke(app, ["launch", "stop", "hermes"])
    assert result.exit_code == 0, result.output
    assert "not running" in result.output
    assert ["dashboard", "--stop"] not in _hermes_calls(fake)


@pytest.mark.fakes_only
def test_listing_does_not_call_hermes_stopped_because_its_dashboard_is_down(
    runner, monkeypatch, tmp_path
):
    """Hermes' `service_state` is about its optional web dashboard, not about whether
    `tt launch hermes` works -- so the listing must not read it. Only an adapter whose
    service *is* the client (jupyter) says `service_is_the_client`."""
    log = _fake_hermes(
        monkeypatch, tmp_path, "No hermes dashboard or serve processes running."
    ).log
    result = runner.invoke(app, ["launch", "list", "--json"])
    assert result.exit_code == 0, result.output
    rows = {row["tool"]: row for row in json.loads(result.output[result.output.index("[") :])}
    assert rows["hermes"]["available"] is True
    assert rows["hermes"]["state"] is None
    # ...and a listing does not shell out to it at all.
    assert not log.exists() or ["dashboard", "--status"] not in [
        json.loads(line) for line in log.read_text().splitlines()
    ]


@pytest.mark.fakes_only
def test_stop_does_not_need_a_model_server(runner, monkeypatch, tmp_path):
    """Teardown must work after the served model is long gone."""
    exe = tmp_path / "docker"
    exe.write_text("#!/bin/sh\nexit 1\n")  # inspect fails: no container
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_ANYTHINGLLM", str(exe))
    result = runner.invoke(app, ["launch", "stop", "anythingllm"])
    assert result.exit_code == 0, result.output
    assert "not running" in result.output


# -- asking before editing a config tt does not own -------------------------------
@pytest.mark.fakes_only
def test_the_prompt_names_the_file_it_would_edit(runner, served, fake_client, monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr(
        "tenstorrent.commands.launch.confirm", lambda q: asked.append(q) or True
    )
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == 0, result.output
    assert len(asked) == 1
    assert str(opencode_config()) in asked[0]
    assert "provider.tenstorrent" in asked[0]


@pytest.mark.fakes_only
def test_declining_leaves_the_config_untouched(runner, served, fake_client, monkeypatch, execed):
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: False)
    result = runner.invoke(app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B")])
    assert result.exit_code == ExitCode.OK  # declining is not a failure
    assert not opencode_config().exists()
    assert execed == []


@pytest.mark.fakes_only
def test_no_prompt_when_the_entry_is_already_what_we_would_write(
    runner, served, fake_client, monkeypatch, execed
):
    """Re-launching an already-configured client must not nag."""
    base = served("Qwen/Qwen3-32B")
    assert runner.invoke(app, ["launch", "opencode", "--url", base]).exit_code == 0
    asked: list[str] = []
    monkeypatch.setattr(
        "tenstorrent.commands.launch.confirm", lambda q: asked.append(q) or True
    )
    result = runner.invoke(app, ["launch", "opencode", "--url", base])
    assert result.exit_code == 0, result.output
    assert asked == []


@pytest.mark.fakes_only
def test_json_mode_without_yes_refuses_to_edit_the_config(runner, served, fake_client):
    base = served("Qwen/Qwen3-32B")
    result = runner.invoke(app, ["launch", "opencode", "--url", base, "--json"])
    assert result.exit_code == ExitCode.USAGE
    assert "--yes" in result.output
    assert not opencode_config().exists()


@pytest.mark.fakes_only
def test_dry_run_never_asks(runner, served, monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.commands.launch.confirm",
        lambda _: pytest.fail("a dry run must not ask"),
    )
    result = runner.invoke(
        app, ["launch", "opencode", "--url", served("Qwen/Qwen3-32B"), "--dry-run"]
    )
    assert result.exit_code == 0, result.output


# -- disconnect -------------------------------------------------------------------
@pytest.mark.fakes_only
def test_disconnect_removes_only_our_block(runner, served, fake_client):
    base = served("Qwen/Qwen3-32B")
    assert runner.invoke(app, ["launch", "opencode", "--url", base]).exit_code == 0
    config = opencode_config()
    doc = json.loads(config.read_text())
    doc["theme"] = "tokyonight"
    doc["provider"]["other"] = {"name": "Someone else"}
    config.write_text(json.dumps(doc))

    result = runner.invoke(app, ["launch", "disconnect", "opencode"])
    assert result.exit_code == 0, result.output
    doc = json.loads(config.read_text())
    assert "tenstorrent" not in doc["provider"]
    assert doc["provider"]["other"] == {"name": "Someone else"}
    assert doc["theme"] == "tokyonight"


@pytest.mark.fakes_only
def test_disconnect_with_nothing_configured_is_not_an_error(runner, fake_client):
    result = runner.invoke(app, ["launch", "disconnect", "opencode"])
    assert result.exit_code == 0, result.output
    assert "Nothing to undo" in result.output


@pytest.mark.fakes_only
def test_disconnect_dry_run_changes_nothing(runner, served, fake_client):
    base = served("Qwen/Qwen3-32B")
    assert runner.invoke(app, ["launch", "opencode", "--url", base]).exit_code == 0
    result = runner.invoke(app, ["launch", "disconnect", "opencode", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Would undo" in result.output
    assert "tenstorrent" in json.loads(opencode_config().read_text())["provider"]


@pytest.mark.fakes_only
def test_disconnect_asks_first(runner, served, fake_client, monkeypatch):
    base = served("Qwen/Qwen3-32B")
    assert runner.invoke(app, ["launch", "opencode", "--url", base]).exit_code == 0
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: False)
    result = runner.invoke(app, ["launch", "disconnect", "opencode"])
    assert result.exit_code == ExitCode.OK
    assert "tenstorrent" in json.loads(opencode_config().read_text())["provider"]


@pytest.mark.fakes_only
def test_disconnect_aider_has_nothing_to_undo(runner, fake_client_named):
    fake_client_named("aider")
    result = runner.invoke(app, ["launch", "disconnect", "aider"])
    assert result.exit_code == 0, result.output
    assert "Nothing to undo" in result.output


@pytest.mark.fakes_only
def test_disconnect_removes_a_container_but_not_its_volume(runner, monkeypatch, tmp_path):
    log = tmp_path / "docker.jsonl"
    exe = tmp_path / "docker"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "open(os.environ['FAKE_DOCKER_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if sys.argv[1:2] == ['inspect']:\n"
        "    print(json.dumps({'State': {'Running': True}, 'Config': {'Env': []}}))\n"
        "sys.exit(0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_OPENWEBUI", str(exe))
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(log))
    result = runner.invoke(app, ["launch", "disconnect", "openwebui"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert ["stop", "tt-open-webui"] in calls  # stopped before removal
    assert ["rm", "tt-open-webui"] in calls
    # The volume is the user's data and is never touched.
    assert not [c for c in calls if c[:1] == ["volume"]]
    assert not [c for c in calls if "-f" in c]


@pytest.mark.fakes_only
def test_bare_launch_shows_help(runner):
    result = runner.invoke(app, ["launch"])
    assert result.exit_code == 0
    assert "opencode" in result.output


# -- a server that is not up yet --------------------------------------------------
@pytest.mark.fakes_only
def test_no_server_blames_loading_first_because_serve_returns_early(runner, fake_client):
    """`tt serve` returns once the container is listed, minutes before a large model
    answers, so a still-loading server is the likelier cause than a missing one."""
    result = runner.invoke(app, ["launch", "opencode", "--port", "1"])
    assert result.exit_code == ExitCode.ERROR
    flat = result.output.replace("\n", " ")
    assert "still loading" in flat
    assert "docker logs" in flat


@pytest.mark.fakes_only
def test_plugin_dry_run_builds_and_runs_standalone(runner, served, monkeypatch, tmp_path):
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    folder = tmp_path / "chat"
    (folder / "app").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"id": "com.example.chat", "version": "0.2.0", "ui": {"port": 8000, "path": "/"}}))
    (folder / "Dockerfile").write_text("FROM scratch\n")
    (folder / "app" / "tt_plugin_sdk.py").write_text('SDK_VERSION = "1.7.0"\n')
    result = runner.invoke(
        app, ["launch", "plugin", str(folder), "--url", served("Qwen/Qwen3-32B"), "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["tool"] == "plugin" and payload["applied"] is False
    assert payload["steps"][0][1:3] == ["build", "-t"]
    assert "TT_PLUGIN_HOST=standalone" in payload["steps"][1]
    assert payload["settings"].endswith("/_tt/configure")


@pytest.mark.fakes_only
def test_plugin_refuses_an_old_sdk(runner, served, tmp_path):
    folder = tmp_path / "old"
    (folder / "app").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps({"id": "com.example.old", "version": "1.0.0"}))
    (folder / "Dockerfile").write_text("FROM scratch\n")
    (folder / "app" / "tt_plugin_sdk.py").write_text('SDK_VERSION = "1.6.2"\n')
    result = runner.invoke(app, ["launch", "plugin", str(folder), "--url", served("Qwen/Qwen3-32B"), "--dry-run"])
    assert result.exit_code != 0
    assert "1.7.0" in result.output


@pytest.mark.fakes_only
def test_plugin_refuses_hardware_it_does_not_run_on(runner, served, monkeypatch, tmp_path):
    monkeypatch.setattr("tenstorrent.commands.launch._detected_hardware", lambda appctx: "n300")
    folder = tmp_path / "big"
    (folder / "app").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"id": "com.example.big", "version": "1.0.0", "requires": {"hardware": ["p150x4"]}}))
    (folder / "Dockerfile").write_text("FROM scratch\n")
    (folder / "app" / "tt_plugin_sdk.py").write_text('SDK_VERSION = "1.8.0"\n')
    result = runner.invoke(app, ["launch", "plugin", str(folder), "--url", served("Qwen/Qwen3-32B"), "--dry-run"])
    assert result.exit_code != 0
    assert "p150x4" in result.output and "n300" in result.output


@pytest.mark.fakes_only
def test_plugin_secrets_row_says_when_the_store_is_unreadable(runner, served, monkeypatch, tmp_path):
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    monkeypatch.setattr("tenstorrent.commands.launch._secret_source", lambda appctx: (None, "no store here"))
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    folder = tmp_path / "keyed"
    (folder / "app").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"id": "com.example.keyed", "version": "1.0.0", "secrets": [{"name": "API_KEY", "description": "k"}]}))
    (folder / "Dockerfile").write_text("FROM scratch\n")
    (folder / "app" / "tt_plugin_sdk.py").write_text('SDK_VERSION = "1.8.0"\n')
    result = runner.invoke(
        app, ["launch", "plugin", str(folder), "--url", served("Qwen/Qwen3-32B"), "--dry-run", "--json"]
    )
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert "no store here" in payload["secrets"] and "TT_SECRETS_FROM=tt" in payload["steps"][-1]


@pytest.mark.fakes_only
def test_plugin_lan_dry_run_shows_the_shared_port(runner, served, monkeypatch, tmp_path):
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    folder = tmp_path / "shared"
    (folder / "app").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(
        {"id": "com.example.shared", "version": "1.0.0", "ui": {"port": 8000, "path": "/"}}))
    (folder / "Dockerfile").write_text("FROM scratch\n")
    (folder / "app" / "tt_plugin_sdk.py").write_text('SDK_VERSION = "1.8.2"\n')
    result = runner.invoke(app, ["launch", "plugin", str(folder), "--url", served("Qwen/Qwen3-32B"), "--lan",
                                 "--lan-port", "8099", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert ":8099" in payload["shared_on_lan"] and "0.0.0.0:8099:8081" in payload["steps"][-1]
