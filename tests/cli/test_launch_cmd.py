# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import json
from pathlib import Path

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
        str(exe), "chat", "--provider", "openai", "--model", "Qwen/Qwen3-32B"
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
    assert passed["env"]["HERMES_TUI_PROVIDER"] == "openai"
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
    for tool in (
        "opencode", "pi", "aider", "qwencode", "hermes", "openwebui", "anythingllm",
        "deep-research",
    ):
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
    for tool in (
        "opencode", "pi", "aider", "qwencode", "hermes", "openwebui", "anythingllm",
        "deep-research",
    ):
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


def _fake_hermes(monkeypatch, tmp_path, status: str):
    log = tmp_path / "hermes.jsonl"
    exe = tmp_path / "hermes"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "open(os.environ['FAKE_HERMES_LOG'], 'a').write(json.dumps(sys.argv[1:]) + '\\n')\n"
        "if '--status' in sys.argv:\n"
        f"    print({status!r})\n"
        "sys.exit(0)\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_HERMES", str(exe))
    monkeypatch.setenv("FAKE_HERMES_LOG", str(log))
    return log


@pytest.mark.fakes_only
def test_stop_stops_a_running_hermes_dashboard(runner, monkeypatch, tmp_path):
    log = _fake_hermes(monkeypatch, tmp_path, "dashboard pid 4242 on port 9119")
    result = runner.invoke(app, ["launch", "stop", "hermes"])
    assert result.exit_code == 0, result.output
    calls = [json.loads(line) for line in log.read_text().splitlines()]
    assert ["dashboard", "--stop"] in calls


@pytest.mark.fakes_only
def test_stop_leaves_hermes_alone_when_no_dashboard_runs(runner, monkeypatch, tmp_path):
    log = _fake_hermes(monkeypatch, tmp_path, "No hermes dashboard or serve processes running.")
    result = runner.invoke(app, ["launch", "stop", "hermes"])
    assert result.exit_code == 0, result.output
    assert "not running" in result.output
    assert ["dashboard", "--stop"] not in [json.loads(l) for l in log.read_text().splitlines()]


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


# -- deep-research: an app tt installs, run from its own home folder --------------
COHOST = "raahemnabeel/cohost-ornith-35b-qwen3vl"


@pytest.fixture
def deep_research(monkeypatch, tmp_path, fake_docker_containers, model_manager_bin):
    """A fake `ttdr` that lists the recipes in fakes/data/ttdr_recipes.json and records
    anything else it ran with its TTDR_HOME, the endpoints answering (`serve.answering`),
    `serve.installs` (what tt asked the registry to install), `serve.installed()` (as if
    installed before), and `serve(*bundles, app_running=False)` to set what docker reports."""
    from tenstorrent.launchers.base import RunningModel

    home = tmp_path / ".tt-deep-research"
    log = tmp_path / "ttdr.jsonl"
    exe = tmp_path / "ttdr"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "if sys.argv[1:] == ['recipes', '--json']:\n"
        "    sys.exit(print(open(os.environ['FAKE_TTDR_RECIPES']).read()))\n"
        "open(os.environ['FAKE_TTDR_LOG'], 'a').write(\n"
        "    json.dumps({'argv': sys.argv[1:], 'home': os.environ.get('TTDR_HOME')}) + '\\n')\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TTDR_HOME", str(home))
    monkeypatch.setenv("FAKE_TTDR_LOG", str(log))
    recipes_json = Path(__file__).parents[1] / "fakes" / "data" / "ttdr_recipes.json"
    monkeypatch.setenv("FAKE_TTDR_RECIPES", str(recipes_json))
    installs: list[str] = []

    def ensure(self, name, **_):
        installs.append(name)
        return exe

    # Not installed until tt installs it, which the registry records.
    monkeypatch.delenv("TT_TOOL_BIN_TT_DEEP_RESEARCH", raising=False)
    monkeypatch.setattr("tenstorrent.tools.registry.ToolRegistry.ensure", ensure)
    # Each port answers with the model the default recipe expects there.
    recipes = json.loads(recipes_json.read_text())
    served = {m["url"]: RunningModel(served_id=m["model"], base_url=m["url"])
              for m in recipes[0]["models"]}
    monkeypatch.setattr("tenstorrent.launchers.recipe_app.probe", lambda url, **_: (
        [served[url]] if serve.answering and url in served else None
    ))

    def tt_model_calls() -> list[list[str]]:
        if not model_manager_bin.exists():
            return []
        return [json.loads(line)["argv"] for line in model_manager_bin.read_text().splitlines()]

    def serve(*bundles: str, app_running: bool = False):
        containers = [
            {"Id": f"{i:012d}", "Labels": {
                "org.tenstorrent.tt-model": bundle.split("/")[1],
                "org.tenstorrent.tt-model.repo": bundle,
            }}
            for i, bundle in enumerate(bundles)
        ]
        if app_running:
            installed()  # since it is running
            containers += [
                {"Id": f"c0ffee00000{i}", "Labels": {
                    "com.docker.compose.project": "ttdr",
                    "com.docker.compose.service": service,
                    "com.docker.compose.project.working_dir": str(home),
                }}
                for i, service in enumerate(("engine", "ui-deepagents"))
            ]
        fake_docker_containers(containers)

    def installed() -> None:
        monkeypatch.setenv("TT_TOOL_BIN_TT_DEEP_RESEARCH", str(exe))

    def started_with(recipe_path: str) -> None:
        """What `ttdr up` last recorded in the home's .env."""
        home.mkdir(exist_ok=True)
        (home / ".env").write_text(f"TTDR_RECIPE={recipe_path}\n")

    def calls() -> list[dict]:
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    serve.home, serve.calls, serve.tt_model_calls = home, calls, tt_model_calls
    serve.installs, serve.installed, serve.started_with = installs, installed, started_with
    serve.answering = True
    return serve


@pytest.mark.fakes_only
def test_deep_research_installs_ttdr_and_runs_up_with_the_recipe_for_the_served_bundle(
    runner, deep_research
):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["launch", "deep-research"])
    assert result.exit_code == 0, result.output
    assert deep_research.installs == ["tt-deep-research"]
    assert deep_research.calls() == [{
        "argv": ["up", "--recipe", "recipes/cohost-ornith-35b.toml"],
        "home": str(deep_research.home),
    }]
    assert "connected" not in result.output  # ttdr up reported; tt adds no table


@pytest.mark.fakes_only
def test_deep_research_default_is_separate_chips_and_ttdr_serves_them(runner, deep_research):
    """Nothing running: the default recipe starts, with no tt-model serve and no cohost."""
    deep_research()
    deep_research.answering = False
    result = runner.invoke(app, ["launch", "deep-research", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.tt_model_calls() == []
    assert deep_research.calls() == [{
        "argv": ["up", "--recipe", "recipe.toml"],
        "home": str(deep_research.home),
    }]
    assert "cohost" not in result.output
    assert "connected" not in result.output  # ttdr up reported; tt adds no table


@pytest.mark.fakes_only
def test_deep_research_asks_once_and_warns_a_cold_start_is_slow(
    runner, deep_research, monkeypatch
):
    deep_research()
    deep_research.answering = False
    asked: list[str] = []
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda q: asked.append(q) or True)
    result = runner.invoke(app, ["launch", "deep-research", "--recipe", "default"])
    assert result.exit_code == 0, result.output
    assert len(asked) == 1
    assert "ttdr up --recipe recipe.toml" in asked[0] and "10-15 minutes" in asked[0]
    assert "cohost" not in asked[0]


@pytest.mark.fakes_only
def test_deep_research_declining_starts_nothing_when_none_is_running(
    runner, deep_research, monkeypatch
):
    deep_research()
    deep_research.answering = False
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: False)
    result = runner.invoke(app, ["launch", "deep-research", "--recipe", "default"])
    assert result.exit_code == 0, result.output
    assert deep_research.tt_model_calls() == [] and deep_research.calls() == []


def _answer(monkeypatch, text: str) -> list[dict]:
    """Answer the recipe picker with `text`; returns how it was asked."""
    asked: list[dict] = []

    def prompt(question, **kwargs):
        asked.append({"question": question, "default": kwargs["default"]})
        return kwargs["value_proc"](text or kwargs["default"])

    monkeypatch.setattr("tenstorrent.commands.launch.prompt", prompt)
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: pytest.fail("asked twice"))
    return asked


@pytest.mark.fakes_only
def test_deep_research_offers_its_recipes_on_a_free_board(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    asked = _answer(monkeypatch, "3")  # 2 is the sandboxed variant
    result = runner.invoke(app, ["launch", "deep-research"])
    assert result.exit_code == 0, result.output
    assert asked == [{"question": "Start which recipe", "default": "1"}]  # 1 is default
    assert deep_research.calls()[0]["argv"] == [
        "up", "--recipe", "recipes/cohost-ornith-35b.toml"
    ]


@pytest.mark.fakes_only
def test_deep_research_asks_which_when_several_recipes_fit_what_is_running(
    runner, deep_research, monkeypatch
):
    deep_research(COHOST)
    asked = _answer(monkeypatch, "2")
    result = runner.invoke(app, ["launch", "deep-research"])
    assert result.exit_code == 0, result.output
    assert len(asked) == 1
    assert deep_research.calls()[0]["argv"] == ["up", "--recipe", "recipes/cohost-ornith-35b.toml"]


@pytest.mark.fakes_only
def test_deep_research_without_a_terminal_names_the_recipes_that_fit(runner, deep_research):
    deep_research(COHOST)
    result = runner.invoke(app, ["launch", "deep-research", "--yes"])
    assert result.exit_code == ExitCode.USAGE
    assert "cohost-ornith-35b-sandboxed-python" in result.output.replace("\n", "")
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_list_recipes_starts_the_one_picked(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    _answer(monkeypatch, "1")
    result = runner.invoke(app, ["launch", "deep-research", "--list-recipes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == ["up", "--recipe", "recipe.toml"]


@pytest.mark.fakes_only
def test_deep_research_list_recipes_starts_nothing_on_enter(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    _answer(monkeypatch, "")
    result = runner.invoke(app, ["launch", "deep-research", "--list-recipes"])
    assert result.exit_code == 0, result.output
    assert "deep-research recipes" in result.output  # the table it picked from
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_says_what_to_stop_when_other_models_hold_the_board(runner, deep_research):
    deep_research("someone/else")
    deep_research.answering = False
    result = runner.invoke(app, ["launch", "deep-research"])
    assert result.exit_code == ExitCode.ERROR
    output = result.output.replace("\n", " ")
    assert "tt model stop someone/else" in output and "--list-recipes" in output
    assert deep_research.tt_model_calls() == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_starts_a_named_recipe_on_a_free_board(runner, deep_research):
    deep_research()
    deep_research.answering = False
    result = runner.invoke(app, ["launch", "deep-research", "--recipe", "cohost-ornith-35b", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == [
        "up", "--recipe", "recipes/cohost-ornith-35b.toml"
    ]


@pytest.mark.fakes_only
def test_deep_research_lists_its_recipes(runner, deep_research):
    deep_research(COHOST)
    deep_research.answering = False
    result = runner.invoke(app, ["launch", "deep-research", "--list-recipes", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert [r["recipe"] for r in rows] == [
        "ornith-35b", "cohost-ornith-35b-sandboxed-python", "cohost-ornith-35b"
    ]
    assert set(rows[0]) == {"recipe", "default", "serves", "about"}
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_does_not_serve_over_another_model(runner, deep_research, monkeypatch):
    from tenstorrent.launchers.base import RunningModel

    deep_research()  # nothing of its own running, but another model answers on 8000
    other = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://localhost:8000/v1")
    monkeypatch.setattr("tenstorrent.launchers.recipe_app.probe", lambda url, **_: (
        [other] if ":8000/" in url else None
    ))
    # A cohost bundle's ports are fixed; ttdr moves only a bundle of its own.
    result = runner.invoke(app, ["launch", "deep-research", "--recipe", "cohost-ornith-35b"])
    assert result.exit_code == ExitCode.ERROR
    assert "Qwen/Qwen3-32B" in result.output.replace("\n", " ")
    assert deep_research.tt_model_calls() == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_dry_run_shows_the_default_recipe(runner, deep_research):
    deep_research()
    deep_research.installed()
    deep_research.answering = False
    result = runner.invoke(app, ["launch", "deep-research", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["recipe"] == "recipe.toml"
    assert payload["steps"][0][1:] == ["up", "--recipe", "recipe.toml"]
    assert "cohost" not in result.stdout
    assert deep_research.installs == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_dry_run_before_it_is_installed_installs_nothing(runner, deep_research):
    deep_research()
    result = runner.invoke(app, ["launch", "deep-research", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"tool": "deep-research", "installed": False}
    assert deep_research.installs == []


@pytest.mark.fakes_only
def test_deep_research_recipe_override_skips_matching(runner, deep_research):
    deep_research()  # nothing matched by bundle, but the endpoints answer
    result = runner.invoke(app, ["launch", "deep-research", "--recipe", "rerank-qwen3-vl"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"][-1] == "recipes/rerank-qwen3-vl.toml"


@pytest.mark.fakes_only
def test_deep_research_dry_run_starts_nothing(runner, deep_research, monkeypatch):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    deep_research.installed()
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: pytest.fail("asked"))
    result = runner.invoke(app, ["launch", "deep-research", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []
    payload = json.loads(result.stdout)
    assert payload["steps"][0][1:] == ["up", "--recipe", "recipes/cohost-ornith-35b.toml"]
    assert payload["applied"] is False
    assert payload["url"] == "http://localhost:3000"


@pytest.mark.fakes_only
def test_deep_research_declining_starts_nothing(runner, deep_research, monkeypatch):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: False)
    result = runner.invoke(app, ["launch", "deep-research"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_already_running_is_not_restarted(runner, deep_research):
    deep_research(COHOST, app_running=True)
    deep_research.home.mkdir()
    (deep_research.home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    result = runner.invoke(app, ["launch", "deep-research"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []
    assert "http://localhost:3000" in result.output


@pytest.mark.fakes_only
def test_deep_research_aiq_runs_up_with_it(runner, deep_research):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["launch", "deep-research", "--aiq", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == [
        "up", "--recipe", "recipes/cohost-ornith-35b.toml", "--aiq"
    ]


@pytest.mark.fakes_only
def test_deep_research_aiq_adds_it_to_an_app_running_without(runner, deep_research):
    deep_research(COHOST, app_running=True)  # ui-deepagents only
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["launch", "deep-research", "--aiq", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"][-1] == "--aiq"


@pytest.mark.fakes_only
def test_deep_research_starts_over_a_checkouts_leftover_ui(
    runner, deep_research, fake_docker_containers
):
    """A UI left running from a git checkout, with no engine, is not the app running."""
    deep_research(COHOST)
    deep_research.installed()
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    fake_docker_containers([
        {"Id": "000000000000", "Labels": {
            "org.tenstorrent.tt-model": COHOST.split("/")[1],
            "org.tenstorrent.tt-model.repo": COHOST,
        }},
        {"Id": "c0ffee000000", "Labels": {
            "com.docker.compose.project": "ttdr",
            "com.docker.compose.service": "ui-deepagents",
            "com.docker.compose.project.working_dir": "/home/someone/tt-deep-research",
        }},
    ])
    result = runner.invoke(app, ["launch", "deep-research", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"][0] == "up"
    assert "already running" not in result.output


@pytest.mark.fakes_only
def test_stop_deep_research_runs_ttdr_down_where_it_was_started(runner, deep_research, monkeypatch):
    deep_research(COHOST, app_running=True)
    monkeypatch.setenv("TTDR_HOME", "/somewhere/else")
    result = runner.invoke(app, ["launch", "stop", "deep-research"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == [{"argv": ["down"], "home": str(deep_research.home)}]


@pytest.mark.fakes_only
def test_stop_deep_research_keep_models_tells_ttdr(runner, deep_research):
    deep_research(COHOST, app_running=True)
    result = runner.invoke(app, ["launch", "stop", "deep-research", "--keep-models"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == ["down", "--keep-models"]
    assert deep_research.tt_model_calls() == []  # ttdr stops its models, not tt


@pytest.mark.fakes_only
def test_stop_deep_research_stops_models_that_outlived_the_app(runner, deep_research):
    deep_research(COHOST)
    deep_research.installed()
    result = runner.invoke(app, ["launch", "stop", "deep-research"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == ["down"]


@pytest.mark.fakes_only
def test_stop_keep_models_is_a_usage_error_for_other_clients(runner, fake_client_named):
    fake_client_named("hermes")
    result = runner.invoke(app, ["launch", "stop", "hermes", "--keep-models"])
    assert result.exit_code == ExitCode.USAGE


@pytest.mark.fakes_only
def test_stop_deep_research_when_it_is_not_running_installs_nothing(runner, deep_research):
    deep_research(COHOST)
    result = runner.invoke(app, ["launch", "stop", "deep-research"])
    assert result.exit_code == 0, result.output
    assert "not running" in result.output
    assert deep_research.installs == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_disconnect_deep_research_has_nothing_to_undo(runner, deep_research):
    result = runner.invoke(app, ["launch", "disconnect", "deep-research"])
    assert result.exit_code == 0, result.output
    assert "Nothing to undo" in result.output


@pytest.mark.fakes_only
def test_list_offers_deep_research_before_it_is_installed(runner, deep_research):
    deep_research()
    listed = json.loads(runner.invoke(app, ["launch", "list", "--json"]).stdout)
    row = next(r for r in listed if r["tool"] == "deep-research")
    assert row["available"] is True
    assert row["container_state"] == "absent"
    assert deep_research.installs == []



@pytest.mark.fakes_only
def test_a_client_defaults_to_deep_researchs_llm_among_its_models(
    runner, deep_research, fake_client_named, monkeypatch
):
    """The recipe also serves an embedder and a reranker; a chat client wants its LLM."""
    from tenstorrent.launchers.base import RunningModel

    deep_research(COHOST)
    deep_research.installed()
    fake_client_named("hermes")
    served = [
        RunningModel(served_id=m, base_url=f"http://127.0.0.1:{port}/v1")
        for m, port in [("Qwen/Qwen3-VL-Embedding-8B", 8002), ("ornith-ai/Ornith-1.5-35B-A3B", 8000),
                        ("Qwen/Qwen3-VL-Reranker-8B", 8004)]
    ]
    monkeypatch.setattr("tenstorrent.commands.launch._discover_local", lambda appctx: served)
    passed: dict = {}

    def fake_execvpe(file, argv, env):
        passed["argv"] = list(argv)
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    result = runner.invoke(app, ["launch", "hermes"])
    assert result.exit_code == 0, result.output
    assert passed["argv"][-1] == "ornith-ai/Ornith-1.5-35B-A3B"
    assert "choose with --model" not in result.output


# -- tacit: an app tt installs that serves nine models on four chips ------------------
TACIT_DATA = Path(__file__).parents[1] / "fakes" / "data"
# Where Tacit's default recipe lives in its installed package (Tacit's contract fixture).
TACIT_RECIPE = json.loads((TACIT_DATA / "tacit_recipes.json").read_text())[0]["path"]
TACIT_GROUPS = {  # container name -> (repo label as the image carries it, chip)
    "tt-model-cohost-vision-p150": ("tacit/cohost-vision", "0"),
    # r3's image was built FROM the S2 Pro package's, so it inherits that repo label
    "tt-model-cohost-speech-blackhole-p150": ("jashansinghTT/s2-pro-blackhole", "1"),
    "tt-model-gpt-oss-20b-blackhole-fast-p150": ("jashansinghTT/gpt-oss-20b-blackhole-fast", "2"),
    "tt-model-gr00t-n1.7-3b-p150-default": ("changh95/GR00T-N1.7-3B-p150", "3"),
}


@pytest.fixture
def tacit_app(monkeypatch, tmp_path, fake_docker_containers, tacit_bin, model_manager_bin):
    """The fake `tacit` installed (tacit_bin), docker reporting the containers
    `tacit_app(*names)` names, `tacit_app.status(**changes)` for what `tacit
    status --json` says, and `tacit_app.listening` for ports a foreign server holds."""
    listening: set[int] = set()
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.tacit._listening", lambda port: int(port) in listening
    )
    monkeypatch.setenv("TACIT_HOME", str(tmp_path / ".tacit"))

    def serve(*names: str, others: tuple = ()):
        entries = [
            {"Id": f"{i:012d}", "Name": f"/{name}", "Labels": {
                "org.tenstorrent.tt-model": name,
                "org.tenstorrent.tt-model.repo": TACIT_GROUPS[name][0],
                "org.tenstorrent.tt-model.devices": TACIT_GROUPS[name][1],
            }}
            for i, name in enumerate(names)
        ]
        entries += [
            {"Id": f"ab{i:010d}", "Name": f"/tt-model-{repo.split('/')[1]}-p150", "Labels": {
                "org.tenstorrent.tt-model": repo.split("/")[1],
                "org.tenstorrent.tt-model.repo": repo,
            }}
            for i, repo in enumerate(others)
        ]
        fake_docker_containers(entries)

    def status(base: str = "down", **changes):
        data = json.loads((TACIT_DATA / f"tacit_status_{base}.json").read_text())
        data.update(changes)
        path = tmp_path / f"status-{len(list(tmp_path.glob('status-*')))}.json"
        path.write_text(json.dumps(data))
        monkeypatch.setenv("FAKE_TACIT_STATUS", str(path))

    def calls() -> list[dict]:
        if not tacit_bin.exists():
            return []
        return [json.loads(line) for line in tacit_bin.read_text().splitlines()]

    def ran(verb: str) -> list[list[str]]:
        return [c["argv"] for c in calls() if c["argv"][:1] == [verb]]

    status()
    serve.status, serve.calls, serve.ran, serve.listening = status, calls, ran, listening
    return serve


@pytest.mark.fakes_only
def test_tacit_runs_up_with_tts_environment_on_a_free_board(runner, tacit_app, isolated_dirs):
    result = runner.invoke(app, ["launch", "tacit", "--yes"])
    assert result.exit_code == 0, result.output
    assert tacit_app.ran("up") == [["up", "--recipe", TACIT_RECIPE]]
    env = next(c["env"] for c in tacit_app.calls() if c["argv"][:1] == ["up"])
    assert env["TACIT_FRONTEND"] == "tt" and env["PYTHONUNBUFFERED"] == "1"
    assert env["HF_HOME"] == str(isolated_dirs / "hf")
    import os

    assert env["TACIT_TT_MODEL"] == os.environ["TT_TOOL_BIN_TT_MODEL"]
    assert env["TACIT_HOME"] == os.environ["TACIT_HOME"]


@pytest.mark.fakes_only
def test_tacit_installs_tts_pinned_tt_model_before_up_rather_than_use_the_one_on_path(
    runner, tacit_app, monkeypatch, tmp_path
):
    """tt has not installed tt-model yet (a clean box, or a pin bump): `tacit up` must
    get tt's pinned tt-model, not fall back to an older `tt-model` on PATH."""
    from tenstorrent.tools.registry import ToolRegistry

    pinned = tmp_path / "tools" / "tt-model" / "bin" / "tt-model"
    ensured: list[str] = []
    real_ensure = ToolRegistry.ensure

    def ensure(self, name, **kw):
        if name != "tt-model":
            return real_ensure(self, name, **kw)
        ensured.append(name)
        return pinned

    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL", raising=False)
    monkeypatch.setattr(ToolRegistry, "ensure", ensure)
    result = runner.invoke(app, ["launch", "tacit", "--yes"])
    assert result.exit_code == 0, result.output
    assert ensured == ["tt-model"]
    env = next(c["env"] for c in tacit_app.calls() if c["argv"][:1] == ["up"])
    assert env["TACIT_TT_MODEL"] == str(pinned)


@pytest.mark.fakes_only
def test_tacit_dry_run_never_installs_tt_model(runner, tacit_app, monkeypatch):
    from tenstorrent.tools.registry import ToolRegistry

    real_ensure = ToolRegistry.ensure
    ensured: list[str] = []

    def ensure(self, name, **kw):
        ensured.append(name)
        return real_ensure(self, name, **kw)

    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL", raising=False)
    monkeypatch.setattr(ToolRegistry, "ensure", ensure)
    result = runner.invoke(app, ["launch", "tacit", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "tt-model" not in ensured


@pytest.mark.fakes_only
def test_tacit_asks_once_and_says_the_first_run_is_slow(runner, tacit_app, monkeypatch):
    """One recipe, so no picker: the consent prompt is the only question."""
    monkeypatch.setattr("tenstorrent.commands.launch._stdin_isatty", lambda: True)
    asked: list[str] = []
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda q: asked.append(q) or False)
    result = runner.invoke(app, ["launch", "tacit"])
    assert result.exit_code == 0, result.output
    (question,) = asked
    assert f"tacit up --recipe {TACIT_RECIPE}" in question
    assert "30-60 minutes" in question
    assert tacit_app.ran("up") == []  # declining starts nothing


@pytest.mark.fakes_only
def test_tacit_already_running_returns_without_running_up(runner, tacit_app):
    """Every group's container is up (speech recognised by its container name, not its
    inherited repo label) and Tacit says it is ready: nothing restarts."""
    tacit_app(*TACIT_GROUPS)
    tacit_app.status("up", ready=True)
    result = runner.invoke(app, ["launch", "tacit"])
    assert result.exit_code == 0, result.output
    assert "Tacit is already running at http://127.0.0.1:8710." in result.output
    assert tacit_app.ran("up") == []


@pytest.mark.fakes_only
def test_tacit_with_an_optional_group_down_is_already_running_and_says_so(runner, tacit_app):
    """GR00T is optional (its group may be booting or absent): Tacit reports ready
    from the required groups, and tt neither restarts it nor hides the gap."""
    tacit_app(*list(TACIT_GROUPS)[:3])
    tacit_app.status("degraded")  # Tacit's own status while GR00T is booting
    result = runner.invoke(app, ["launch", "tacit"])
    assert result.exit_code == 0, result.output
    assert "already running at http://127.0.0.1:8710 (optional: gr00t booting)" in result.output
    assert tacit_app.ran("up") == []


@pytest.mark.fakes_only
def test_tacit_partial_board_runs_up_to_start_the_rest(runner, tacit_app):
    names = list(TACIT_GROUPS)
    tacit_app(names[0], names[2], names[3])  # speech was stopped by hand
    result = runner.invoke(app, ["launch", "tacit", "--yes"])
    assert result.exit_code == 0, result.output
    assert tacit_app.ran("up") == [["up", "--recipe", TACIT_RECIPE]]


@pytest.mark.fakes_only
def test_tacit_blocked_by_another_bundle_runs_nothing_and_names_the_stop(runner, tacit_app):
    tacit_app(others=("jashansinghTT/s2-pro-blackhole",))
    result = runner.invoke(app, ["launch", "tacit", "--yes"])
    assert result.exit_code == ExitCode.ERROR
    flat = " ".join(result.output.split())
    assert "Tacit can't start its default recipe" in flat
    assert "tt model stop jashansinghTT/s2-pro-blackhole" in flat
    assert tacit_app.ran("up") == []


@pytest.mark.fakes_only
def test_tacit_foreign_server_on_a_group_port_is_refused(runner, tacit_app):
    """Tacit's ports are fixed: a plain HTTP server on the LLM's port blocks it, even
    though it answers no /v1/models."""
    tacit_app.listening.add(21020)
    result = runner.invoke(app, ["launch", "tacit", "--yes"])
    assert result.exit_code == ExitCode.ERROR
    flat = " ".join(result.output.split()).lower()
    assert "port 21020" in flat and "llm group" in flat
    assert tacit_app.ran("up") == []


@pytest.mark.fakes_only
def test_tacit_port_option_reaches_up(runner, tacit_app):
    result = runner.invoke(app, ["launch", "tacit", "--port", "8800", "--yes"])
    assert result.exit_code == 0, result.output
    assert tacit_app.ran("up") == [["up", "--recipe", TACIT_RECIPE, "--port", "8800"]]


@pytest.mark.fakes_only
def test_tacit_dry_run_starts_nothing_and_shows_the_command(runner, tacit_app):
    result = runner.invoke(app, ["launch", "tacit", "--dry-run"])
    assert result.exit_code == 0, result.output
    # the command wraps across lines; without whitespace it reads the same
    assert f"tacitup--recipe{TACIT_RECIPE}" in "".join(result.output.split())
    assert tacit_app.ran("up") == []


@pytest.mark.fakes_only
def test_tacit_dry_run_installs_nothing_when_not_installed(runner, isolated_dirs, monkeypatch):
    monkeypatch.delenv("TT_TOOL_BIN_TACIT", raising=False)
    installs = []
    monkeypatch.setattr(
        "tenstorrent.tools.registry.ToolRegistry.ensure",
        lambda self, name, **_: installs.append(name),
    )
    result = runner.invoke(app, ["launch", "tacit", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "tacit is not installed yet" in result.output
    assert installs == []


@pytest.mark.fakes_only
def test_tacit_list_recipes_json(runner, tacit_app):
    result = runner.invoke(app, ["launch", "tacit", "--list-recipes", "--json"])
    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.stdout)
    assert row["recipe"] == "default" and row["default"] is True
    assert "gpt-oss-20b (chip 2)" in row["serves"]


@pytest.mark.fakes_only
def test_stop_tacit_runs_down(runner, tacit_app):
    tacit_app.status("up")
    result = runner.invoke(app, ["launch", "stop", "tacit"])
    assert result.exit_code == 0, result.output
    assert tacit_app.ran("down") == [["down"]]


@pytest.mark.fakes_only
def test_stop_tacit_keep_models_runs_down_keep_models(runner, tacit_app):
    tacit_app.status("up")
    result = runner.invoke(app, ["launch", "stop", "tacit", "--keep-models"])
    assert result.exit_code == 0, result.output
    assert tacit_app.ran("down") == [["down", "--keep-models"]]


@pytest.mark.fakes_only
def test_stop_tacit_when_not_running_is_clean(runner, tacit_app):
    result = runner.invoke(app, ["launch", "stop", "tacit", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"tool": "tacit", "stopped": False}
    assert tacit_app.ran("down") == []


def test_launch_list_shows_tacit_as_available_before_install(runner, isolated_dirs, monkeypatch):
    monkeypatch.delenv("TT_TOOL_BIN_TACIT", raising=False)
    result = runner.invoke(app, ["launch", "list", "--json"])
    assert result.exit_code == 0, result.output
    row = next(r for r in json.loads(result.stdout) if r["tool"] == "tacit")
    assert row["available"] is True
    assert row["model"] == "its own recipe (9 models, 4 chips)"
    assert row["kind"] == "web service"


def test_aiq_is_deep_researchs_option_not_tacits(runner, isolated_dirs):
    result = runner.invoke(app, ["launch", "tacit", "--aiq"])
    assert result.exit_code == ExitCode.USAGE
    assert "--aiq" in runner.invoke(app, ["launch", "deep-research", "--help"]).output


def test_group_help_lists_tacit_with_its_own_summary(runner):
    result = runner.invoke(app, ["launch", "--help"])
    assert "tacit" in result.output
    assert "Install and start Tacit" in result.output
