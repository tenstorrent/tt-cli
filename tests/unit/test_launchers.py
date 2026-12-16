# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import json
import os
import socket
from pathlib import Path

import pytest

from tenstorrent.errors import ExitCode, TTError
from tenstorrent.launchers import LAUNCHERS
from tenstorrent.launchers.base import (
    VLLM_ENGINE,
    LaunchEnv,
    LaunchOptions,
    RunningModel,
    read_json_config,
    resolve_executable,
    tool_call_parser,
    write_json_config,
)
from tenstorrent.launchers.container import container_base_url, port_is_free
from tenstorrent.launchers.discovery import DEFAULT_BASE_URL, base_url_for, probe
from tenstorrent.launchers.apps.openwebui import IMAGE
from tenstorrent.modelhub.catalog import ModelCatalog
from tenstorrent.output import OutputManager
from tenstorrent.tools.runner import CaptureResult


@pytest.fixture(autouse=True)
def container_side_effects(monkeypatch):
    """Assume the host port is free and the service answers at once. The tests for
    those two behaviours patch them back."""
    monkeypatch.setattr("tenstorrent.launchers.container.port_is_free", lambda port: True)
    monkeypatch.setattr(
        "tenstorrent.launchers.container.wait_until_ready", lambda url, timeout_s: True
    )


def test_port_is_free_sees_a_bound_port(monkeypatch):
    monkeypatch.undo()  # the real implementation, not the autouse stand-in
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen(1)
        assert port_is_free(taken.getsockname()[1]) is False
    # A port nothing listens on is bindable again.
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        free = probe.getsockname()[1]
    assert port_is_free(free) is True


def test_container_refuses_a_taken_port_before_pulling(monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.container.port_is_free", lambda port: False)

    class Absent:
        def capture(self, argv, **kwargs):
            return CaptureResult(returncode=1, stdout="", stderr="")

    with pytest.raises(TTError) as err:
        LAUNCHERS["openwebui"].plan(
            RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1"),
            LaunchOptions(web_port=3000),
            executable="/usr/bin/docker",
            runner=Absent(),
        )
    assert err.value.exit_code == ExitCode.CONFIG
    # The next step has to offer a way out, not just the complaint.
    assert "--web-port" in (err.value.next_step or "")


def test_an_already_running_container_does_not_check_the_port(monkeypatch):
    """Adopting our own container must not fail on the port it is itself using."""
    monkeypatch.setattr("tenstorrent.launchers.container.port_is_free", lambda port: False)
    launcher = LAUNCHERS["openwebui"]
    prep = launcher.plan(
        RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1"),
        LaunchOptions(web_port=3000),
        executable="/usr/bin/docker",
        runner=_Existing(launcher, running=True),
    )
    assert prep.steps == [] and prep.consent is None


class _Existing:
    """An inspect record for a container created with -p 3080:<port>, set up for
    `model` unless `env` says otherwise."""

    def __init__(
        self, launcher, *, running: bool, model=None, env=None, podman: bool = False
    ):
        self.launcher, self.running, self.podman = launcher, running, podman
        if env is None:
            model = model or RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
            env = launcher.container_env(model, container_base_url(model.base_url))
        self.env = env

    def capture(self, argv, **kwargs):
        doc = {
            "State": {"Running": self.running},
            "Config": {"Env": [f"{key}={value}" for key, value in self.env.items()]},
            "HostConfig": {
                "PortBindings": {
                    f"{self.launcher.container_port}/tcp": [{"HostPort": "3080"}]
                }
            },
        }
        # podman ignores the format and pretty-prints a one-element array
        stdout = json.dumps([doc], indent=4) if self.podman else json.dumps(doc)
        return CaptureResult(returncode=0, stdout=stdout, stderr="")


@pytest.mark.parametrize("podman", [False, True])
@pytest.mark.parametrize("running", [True, False])
def test_an_existing_container_reports_the_port_it_actually_publishes(running, podman):
    """--web-port cannot move a container's published port: it was fixed at create
    time. Reporting the requested one would print a URL that answers nothing."""
    launcher = LAUNCHERS["openwebui"]
    prep = launcher.plan(
        RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1"),
        LaunchOptions(web_port=9999),
        executable="/usr/bin/docker",
        runner=_Existing(launcher, running=running, podman=podman),
    )
    assert prep.url == "http://localhost:3080"


def test_starting_a_stopped_container_checks_its_own_port(monkeypatch):
    """Something else may have taken the port while it was down, and `docker start`
    would fail — so the guard covers the start path too, on the container's port."""
    checked: list[int] = []
    monkeypatch.setattr(
        "tenstorrent.launchers.container.port_is_free",
        lambda port: checked.append(port) or False,
    )
    launcher = LAUNCHERS["openwebui"]
    with pytest.raises(TTError) as err:
        launcher.plan(
            RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1"),
            LaunchOptions(web_port=9999),
            executable="/usr/bin/docker",
            runner=_Existing(launcher, running=False),
        )
    assert checked == [3080]  # its own port, not the requested one
    assert err.value.exit_code == ExitCode.CONFIG
    # --web-port cannot move an existing binding, so the advice must not offer it
    # as the whole fix.
    assert "docker rm" in (err.value.next_step or "")


def test_no_client_is_named_after_a_subcommand():
    """Clients are registered as subcommands of `tt launch`, so a client called
    "list" or "stop" would shadow the group's own command."""
    from tenstorrent.commands.launch import SUBCOMMANDS

    assert not set(LAUNCHERS) & set(SUBCOMMANDS)


def test_every_client_can_be_asked_what_disconnect_would_undo(tmp_path, monkeypatch):
    # Point every config location at an empty dir: under --hardware the real HOME
    # is not redirected, and a client the developer configured would fail this.
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.delenv("PI_CODING_AGENT_DIR", raising=False)
    for launcher in LAUNCHERS.values():
        # Nothing configured and no runtime resolved: never an error, just None.
        assert launcher.disconnect_plan(None, None) is None


def test_every_client_says_what_it_configures():
    for launcher in LAUNCHERS.values():
        assert launcher.target()


def test_tool_call_parser_does_not_vary_by_device():
    """`tt launch` reads tool calling as a per-model property, with no board
    detection. That is only sound while the support list agrees, so pin it: if a
    regenerated list ever publishes different parsers per device, this fails and
    the capability check has to take a device."""
    for model in ModelCatalog().list(cached_sizes={}):
        parsers = {
            support.tool_call_parser
            for support in model.devices.values()
            if VLLM_ENGINE in support.engines
        }
        assert len(parsers) <= 1, f"{model.name} publishes {parsers}"


def test_every_launcher_has_the_fields_the_command_reads():
    for name, launcher in LAUNCHERS.items():
        assert launcher.id == name
        assert launcher.binaries and launcher.install_hint
        assert isinstance(launcher.requires_tool_calling, bool)
        assert isinstance(launcher.hands_over_terminal, bool)
        # A miss must send the user to the tool's own installer, never to tt update.
        assert "tt update" not in launcher.install_hint


def test_base_url_defaults_and_port_shorthand():
    assert base_url_for(None, None) == DEFAULT_BASE_URL
    assert base_url_for(None, 8123) == "http://127.0.0.1:8123/v1"
    assert base_url_for("http://box:9000/v1/", None) == "http://box:9000/v1"
    with pytest.raises(TTError) as err:
        base_url_for("http://box/v1", 8000)
    assert err.value.exit_code == ExitCode.USAGE


def test_resolve_executable_prefers_env_then_override(tmp_path, monkeypatch):
    class Config:
        def __init__(self, value=None):
            self.value = value

        def get(self, key):
            assert key == "tools.override.opencode"
            return self.value

    output = OutputManager()
    launcher = LAUNCHERS["opencode"]
    monkeypatch.setenv("TT_TOOL_BIN_OPENCODE", "/from/env")
    assert resolve_executable(launcher, Config("/from/config"), output) == "/from/env"
    monkeypatch.delenv("TT_TOOL_BIN_OPENCODE")
    assert resolve_executable(launcher, Config("/from/config"), output) == "/from/config"
    monkeypatch.setattr("tenstorrent.launchers.base.shutil.which", lambda name, **_: None)
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: None)
    with pytest.raises(TTError) as err:
        resolve_executable(launcher, Config(), output)
    assert err.value.exit_code == ExitCode.TOOL_MISSING


def test_resolve_executable_retries_with_a_freshly_sourced_path(tmp_path, monkeypatch):
    """A client just installed by a script often isn't on this process's PATH yet
    — only a shell that re-reads its rc files sees it. One retry with a fresh
    shell's PATH must find it without the user opening a new terminal."""
    exe = tmp_path / "opencode"
    exe.write_text("#!/bin/sh\n")
    exe.chmod(0o755)

    class Config:
        def get(self, key):
            return None

    launcher = LAUNCHERS["opencode"]
    monkeypatch.delenv("TT_TOOL_BIN_OPENCODE", raising=False)
    monkeypatch.setenv("PATH", str(tmp_path.parent))  # opencode is not here yet
    monkeypatch.setattr("tenstorrent.launchers.base._shell_path", lambda: str(tmp_path))
    assert resolve_executable(launcher, Config(), OutputManager()) == str(exe)
    # A tool found this way may itself need PATH at run time (a `#!/usr/bin/env
    # node` shebang, or a subprocess it shells out to) — not just this lookup.
    assert os.environ["PATH"] == str(tmp_path)


def test_write_json_config_creates_parents_and_leaves_no_temp(tmp_path):
    path = tmp_path / "nested" / "client.json"
    write_json_config(path, {"a": 1})
    assert json.loads(path.read_text()) == {"a": 1}
    assert [p.name for p in path.parent.iterdir()] == ["client.json"]


def test_read_json_config_reports_a_new_file_and_an_empty_one(tmp_path):
    assert read_json_config(tmp_path / "missing.json") == ({}, True)
    empty = tmp_path / "empty.json"
    empty.write_text("")
    assert read_json_config(empty) == ({}, False)


@pytest.mark.parametrize("content", ["[]", '"a string"', "42", "null"])
def test_read_json_config_refuses_valid_json_that_is_not_an_object(tmp_path, content):
    """Callers merge with .get()/.setdefault(), so a non-object top level has to be a
    controlled CONFIG error rather than an AttributeError."""
    path = tmp_path / "client.json"
    path.write_text(content)
    with pytest.raises(TTError) as err:
        read_json_config(path)
    assert err.value.exit_code == ExitCode.CONFIG
    assert path.read_text() == content  # never rewritten


def test_opencode_plan_has_no_side_effects(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    launcher = LAUNCHERS["opencode"]
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.config is not None
    assert prep.config.created is True
    assert not prep.config.path.exists()
    assert prep.config.block["options"]["baseURL"] == model.base_url
    # Editing a file tt does not own is asked about, and the question names it.
    assert prep.consent and str(prep.config.path) in prep.consent
    assert prep.steps == [["opencode", "--model", "tenstorrent/Qwen/Qwen3-32B"]]

    launcher.apply(model, prep, LaunchEnv("/usr/bin/opencode", None, None))
    doc = json.loads(prep.config.path.read_text())
    assert doc["$schema"]  # only stamped on a file tt created
    assert doc["provider"]["tenstorrent"]["models"] == {
        "Qwen/Qwen3-32B": {"name": "Qwen/Qwen3-32B"}
    }


def test_opencode_sizes_output_from_the_served_window(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    model = RunningModel(
        served_id="m", base_url="http://127.0.0.1:8000/v1", max_context=262144
    )
    prep = LAUNCHERS["opencode"].plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.config.block["models"]["m"]["limit"] == {"context": 262144, "output": 65536}


def test_openwebui_rewrites_a_loopback_endpoint_for_the_container():
    # localhost inside the container is Open WebUI itself, not the model server.
    assert (
        container_base_url("http://127.0.0.1:8000/v1")
        == "http://host.docker.internal:8000/v1"
    )
    assert (
        container_base_url("http://localhost:8123/v1")
        == "http://host.docker.internal:8123/v1"
    )
    # A real host is already reachable from inside; leave it alone.
    assert container_base_url("http://quietbox:8000/v1") == "http://quietbox:8000/v1"


def test_openwebui_plans_a_pull_and_a_run_and_asks_first():
    launcher = LAUNCHERS["openwebui"]
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")

    class Absent:
        def capture(self, argv, **kwargs):
            return CaptureResult(returncode=1, stdout="", stderr="no such container")

    prep = launcher.plan(
        model, LaunchOptions(web_port=3080), executable="/usr/bin/docker", runner=Absent()
    )
    assert prep.consent and "Pull" in prep.consent
    assert prep.url == "http://localhost:3080"
    pull, run = prep.steps
    assert pull == ["/usr/bin/docker", "pull", IMAGE]
    assert run[:3] == ["/usr/bin/docker", "run", "-d"]
    assert "3080:8080" in run
    assert f"OPENAI_API_BASE_URL=http://host.docker.internal:8000/v1" in run
    # Otherwise the first run's settings are baked into its database.
    assert "ENABLE_PERSISTENT_CONFIG=false" in run
    assert "WEBUI_AUTH=False" in run


@pytest.mark.parametrize("running", [True, False])
def test_a_container_set_up_for_another_model_is_recreated_on_its_port(running):
    launcher = LAUNCHERS["anythingllm"]
    old = RunningModel(served_id="Old/Model", base_url="http://127.0.0.1:8000/v1")
    new = RunningModel(served_id="New/Model", base_url="http://127.0.0.1:8001/v1")
    prep = launcher.plan(
        new,
        LaunchOptions(web_port=9999),
        executable="/usr/bin/docker",
        runner=_Existing(launcher, running=running, model=old),
    )
    stop = [["/usr/bin/docker", "stop", "tt-anythingllm"]] if running else []
    assert prep.steps[:-1] == [*stop, ["/usr/bin/docker", "rm", "tt-anythingllm"]]
    run = prep.steps[-1]
    assert "3080:3001" in run  # the port it had, so an open tab keeps working
    assert "GENERIC_OPEN_AI_MODEL_PREF=New/Model" in run
    assert "-f" not in prep.steps[-2]  # the volume holds the user's chats
    assert "Recreate" in prep.consent and "Old/Model" in prep.consent
    assert prep.rows["container"].endswith("to be recreated)")

    class Streams(_Existing):
        def stream(self, argv, **kwargs):
            pass

    runner = Streams(launcher, running=running)
    launcher.apply(new, prep, LaunchEnv("/usr/bin/docker", runner, None))
    # What the "connected" table shows once it is done, not what was planned.
    assert prep.rows["container"] == "tt-anythingllm (running)"


def test_a_container_set_up_for_this_model_is_reused():
    launcher = LAUNCHERS["openwebui"]
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(
        model,
        LaunchOptions(),
        executable="/usr/bin/docker",
        runner=_Existing(launcher, running=True, model=model),
    )
    assert prep.steps == [] and prep.consent is None


def test_pi_provider_block_matches_its_documented_shape(tmp_path, monkeypatch):
    """Shape from pi's own docs/models.json reference (docs/models.md)."""
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    launcher = LAUNCHERS["pi"]
    model = RunningModel(
        served_id="Qwen/Qwen3-32B",
        base_url="http://127.0.0.1:8000/v1",
        max_context=131072,
    )
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    block = prep.config.block
    assert block["api"] == "openai-completions"
    assert block["baseUrl"] == model.base_url
    assert block["apiKey"]  # keyless servers still need a placeholder
    # pi's docs name vLLM among the servers that reject both of these.
    assert block["compat"] == {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": False,
    }
    (entry,) = block["models"]
    assert entry["id"] == "Qwen/Qwen3-32B"
    assert entry["contextWindow"] == 131072
    assert entry["maxTokens"] == 32768
    assert entry["input"] == ["text"]  # image input only for a vlm entry
    # --provider/--model rather than "provider/id", which a repo-shaped id breaks.
    assert prep.steps == [["pi", "--provider", "tenstorrent", "--model", "Qwen/Qwen3-32B"]]


def test_pi_merges_models_instead_of_replacing_the_provider_list(tmp_path, monkeypatch):
    """pi's `models` key replaces the list, so the adapter has to merge by id."""
    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    (tmp_path / "models.json").write_text(
        json.dumps(
            {
                "providers": {
                    "tenstorrent": {"models": [{"id": "Old-Model", "name": "Old"}]},
                    "ollama": {"baseUrl": "http://localhost:11434/v1"},
                }
            }
        )
    )
    launcher = LAUNCHERS["pi"]
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert [m["id"] for m in prep.config.block["models"]] == ["Old-Model", "Qwen/Qwen3-32B"]
    assert prep.config.document["providers"]["ollama"]["baseUrl"]  # untouched


def test_pi_declares_image_input_for_a_vision_model(tmp_path, monkeypatch):
    from tenstorrent.models.model import DeviceSupport, ModelInfo

    monkeypatch.setenv("PI_CODING_AGENT_DIR", str(tmp_path))
    vlm = ModelInfo(
        name="Qwen3-VL-32B-Instruct",
        hf_repo="Qwen/Qwen3-VL-32B-Instruct",
        model_type="vlm",
        engines=["vLLM"],
        devices={"p300x2": DeviceSupport(engines=["vLLM"], status="FUNCTIONAL")},
    )
    model = RunningModel(
        served_id="Qwen/Qwen3-VL-32B-Instruct",
        base_url="http://127.0.0.1:8000/v1",
        entry=vlm,
    )
    prep = LAUNCHERS["pi"].plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.config.block["models"][0]["input"] == ["text", "image"]


def test_aider_configures_by_environment_and_writes_nothing(tmp_path, monkeypatch):
    home = tmp_path / "aider-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    launcher = LAUNCHERS["aider"]
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.config is None
    assert prep.env == {
        "OPENAI_API_BASE": "http://127.0.0.1:8000/v1",
        "OPENAI_API_KEY": "tt-local",
    }
    # litellm reaches an OpenAI-compatible endpoint through the openai/ prefix.
    assert prep.steps == [["aider", "--model", "openai/Qwen/Qwen3-32B"]]
    assert list(home.iterdir()) == []


_QWEN_ARGV = [
    "qwen",
    "--auth-type",
    "openai",
    "--openai-api-key",
    "tt-local",
    "--openai-base-url",
    "http://127.0.0.1:8000/v1",
    "--model",
    "Qwen/Qwen3-32B",
]


def test_qwencode_writes_nothing_without_a_served_window(tmp_path, monkeypatch):
    """The CLI flags reach the model on their own; with no window to size, the
    user's settings are not worth touching."""
    home = tmp_path / "qwencode-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    launcher = LAUNCHERS["qwencode"]
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.config is None and prep.consent is None
    assert prep.env == {}
    assert prep.steps == [_QWEN_ARGV]
    launcher.apply(model, prep, LaunchEnv("/usr/bin/qwen", None, None))
    assert list(home.iterdir()) == []


def test_qwencode_entry_matches_its_documented_shape(tmp_path, monkeypatch):
    """Shape from Qwen Code's docs/configuration/model-providers.md: a bare
    ModelConfig[] per auth type, limits under generationConfig."""
    home = tmp_path / "qwencode-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    launcher = LAUNCHERS["qwencode"]
    model = RunningModel(
        served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1", max_context=131072
    )
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.config is not None
    assert prep.config.created is True
    assert not prep.config.path.exists()
    assert prep.config.path == home / ".qwen" / "settings.json"
    assert prep.consent and str(prep.config.path) in prep.consent
    assert prep.steps == [_QWEN_ARGV]
    entry = prep.config.block
    assert entry["id"] == "Qwen/Qwen3-32B"
    assert entry["baseUrl"] == model.base_url
    assert entry["generationConfig"] == {
        "contextWindowSize": 131072,
        "samplingParams": {"max_tokens": 32768},
    }
    assert "envKey" not in entry

    launcher.apply(model, prep, LaunchEnv("/usr/bin/qwen", None, None))
    doc = json.loads(prep.config.path.read_text())
    assert doc == {"modelProviders": {"openai": [entry]}}
    again = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert again.consent is None and again.config.created is False


def test_qwencode_merges_by_id_and_base_url(tmp_path, monkeypatch):
    """Qwen Code identifies a model by id and baseUrl, so a re-launch replaces its
    own entry and leaves the user's other models and providers alone."""
    home = tmp_path / "qwencode-home"
    (home / ".qwen").mkdir(parents=True)
    (home / ".qwen" / "settings.json").write_text(
        json.dumps(
            {
                "ui": {"theme": "Dark"},
                "modelProviders": {
                    "openai": [
                        {"id": "gpt-4o", "envKey": "OPENAI_API_KEY"},
                        {
                            "id": "Qwen/Qwen3-32B",
                            "baseUrl": "http://127.0.0.1:8000/v1",
                            "description": "added by tt launch",
                            "generationConfig": {"contextWindowSize": 4096},
                        },
                        {"id": "Qwen/Qwen3-32B", "baseUrl": "http://elsewhere:8000/v1"},
                    ],
                    "anthropic": [{"id": "claude"}],
                },
            }
        )
    )
    monkeypatch.setenv("HOME", str(home))
    launcher = LAUNCHERS["qwencode"]
    model = RunningModel(
        served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1", max_context=131072
    )
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.consent and prep.consent.startswith("Update ")
    entries = prep.config.document["modelProviders"]["openai"]
    assert [(e["id"], e.get("baseUrl")) for e in entries] == [
        ("gpt-4o", None),
        ("Qwen/Qwen3-32B", "http://elsewhere:8000/v1"),
        ("Qwen/Qwen3-32B", "http://127.0.0.1:8000/v1"),
    ]
    assert entries[-1]["generationConfig"]["contextWindowSize"] == 131072
    assert prep.config.document["modelProviders"]["anthropic"] == [{"id": "claude"}]
    assert prep.config.document["ui"] == {"theme": "Dark"}


def test_qwencode_refuses_a_provider_block_it_does_not_recognise(tmp_path, monkeypatch):
    """The wrapped {protocol, models} form is one Qwen Code itself skips; tt must
    not silently replace it with a list."""
    home = tmp_path / "qwencode-home"
    (home / ".qwen").mkdir(parents=True)
    (home / ".qwen" / "settings.json").write_text(
        json.dumps({"modelProviders": {"openai": {"protocol": "openai", "models": []}}})
    )
    monkeypatch.setenv("HOME", str(home))
    model = RunningModel(
        served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1", max_context=131072
    )
    with pytest.raises(TTError) as err:
        LAUNCHERS["qwencode"].plan(model, LaunchOptions(), executable=None, runner=None)
    assert err.value.exit_code == ExitCode.CONFIG
    assert LAUNCHERS["qwencode"].disconnect_plan(None, None) is None


def test_qwencode_disconnect_removes_only_its_own_entries(tmp_path, monkeypatch):
    home = tmp_path / "qwencode-home"
    monkeypatch.setenv("HOME", str(home))
    launcher = LAUNCHERS["qwencode"]
    assert launcher.disconnect_plan(None, None) is None
    model = RunningModel(
        served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1", max_context=131072
    )
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    doc = prep.config.document
    doc["modelProviders"]["openai"].insert(0, {"id": "gpt-4o", "envKey": "OPENAI_API_KEY"})
    doc["ui"] = {"theme": "Dark"}
    launcher.apply(model, prep, LaunchEnv("/usr/bin/qwen", None, None))

    assert "modelProviders.openai" in (launcher.disconnect_plan(None, None) or "")
    launcher.disconnect(LaunchEnv("/usr/bin/qwen", None, None))
    doc = json.loads(prep.config.path.read_text())
    assert doc["modelProviders"]["openai"] == [{"id": "gpt-4o", "envKey": "OPENAI_API_KEY"}]
    assert doc["ui"] == {"theme": "Dark"}
    assert launcher.disconnect_plan(None, None) is None


def test_anythingllm_pins_the_model_because_it_has_no_discovery():
    launcher = LAUNCHERS["anythingllm"]
    model = RunningModel(
        served_id="Qwen/Qwen3-32B",
        base_url="http://127.0.0.1:8000/v1",
        max_context=131072,
    )

    class Absent:
        def capture(self, argv, **kwargs):
            return CaptureResult(returncode=1, stdout="", stderr="")

    prep = launcher.plan(
        model, LaunchOptions(web_port=3081), executable="/usr/bin/docker", runner=Absent()
    )
    _, run = prep.steps
    assert "LLM_PROVIDER=generic-openai" in run
    assert "GENERIC_OPEN_AI_BASE_PATH=http://host.docker.internal:8000/v1" in run
    assert "GENERIC_OPEN_AI_MODEL_PREF=Qwen/Qwen3-32B" in run
    assert "GENERIC_OPEN_AI_MODEL_TOKEN_LIMIT=131072" in run
    assert "GENERIC_OPEN_AI_MAX_TOKENS=32768" in run  # 131072 // 4
    assert "3081:3001" in run
    # Required for the bundled LanceDB and native embedder.
    assert run[run.index("--cap-add") + 1] == "SYS_ADMIN"


def test_anythingllm_falls_back_when_the_server_publishes_no_context():
    launcher = LAUNCHERS["anythingllm"]
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    env = launcher.container_env(model, "http://host.docker.internal:8000/v1")
    assert env["GENERIC_OPEN_AI_MODEL_TOKEN_LIMIT"] == "32768"
    assert env["GENERIC_OPEN_AI_MAX_TOKENS"] == "8192"


def test_container_clients_do_not_share_a_container_name():
    containers = [
        launcher.container for launcher in LAUNCHERS.values() if hasattr(launcher, "container")
    ]
    assert len(containers) == len(set(containers))


def test_tool_call_parser_reads_only_vllm_devices():
    from tenstorrent.models.model import DeviceSupport, ModelInfo

    media_only = ModelInfo(
        name="m",
        hf_repo="o/m",
        model_type="audio",
        engines=["media"],
        devices={"p300x2": DeviceSupport(engines=["media"], status="FUNCTIONAL",
                                         tool_call_parser="hermes")},
    )
    assert tool_call_parser(media_only) is None


# -- discovery.probe: the non-raising view `tt model ps` uses -----------------------------
def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_probe_returns_none_for_a_dead_port():
    assert probe(f"http://127.0.0.1:{_free_port()}/v1", timeout_s=0.5) is None


def test_probe_returns_models_from_a_live_server(served):
    got = probe(served("Qwen/Qwen3.5-9B"))
    assert [m.served_id for m in got] == ["Qwen/Qwen3.5-9B"]
    assert got[0].max_context == 131072


def test_probe_returns_none_for_a_404_html_server(served):
    assert probe(served.reject()) is None


def test_probe_returns_none_for_foreign_json(loopback):
    # a JSON array where an object is expected used to raise AttributeError
    assert probe(loopback(b"[]"), timeout_s=1) is None
    assert probe(loopback(b'{"data": "nope"}'), timeout_s=1) is None
    assert probe(loopback(b'{"data": [1, {"name": "no id"}]}'), timeout_s=1) is None


def test_probe_honours_its_timeout(loopback):
    import time

    t0 = time.monotonic()
    assert probe(loopback(b"{}", delay_s=3), timeout_s=0.5) is None
    assert time.monotonic() - t0 < 2


@pytest.fixture
def loopback():
    """A loopback server answering every GET with a fixed body, optionally slowly."""
    import threading
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

    servers = []

    def start(body: bytes, *, delay_s: float = 0) -> str:
        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                import time

                time.sleep(delay_s)
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        servers.append(server)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        return f"http://127.0.0.1:{server.server_port}/v1"

    yield start
    for server in servers:
        server.shutdown()


def test_hermes_plans_a_provider_and_writes_nothing_until_applied(tmp_path, monkeypatch):
    home = tmp_path / "hermes-home"
    home.mkdir()
    monkeypatch.setenv("HOME", str(home))
    launcher = LAUNCHERS["hermes"]
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable=None, runner=None)
    assert prep.consent == "Add providers.tenstorrent in Hermes's config.yaml"
    assert prep.rows["config_block"] == {"base_url": "http://127.0.0.1:8000/v1"}
    assert prep.env == {
        "OPENAI_BASE_URL": "http://127.0.0.1:8000/v1",
        "OPENAI_API_KEY": "tt-local",
    }
    assert prep.steps == [
        ["hermes", "chat", "--provider", "tenstorrent", "--model", "Qwen/Qwen3-32B"]
    ]
    assert launcher.disconnect_plan(None, None) is None
    assert list(home.iterdir()) == []


def test_hermes_web_plans_the_dashboard_and_pins_the_model_by_environment():
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    options = LaunchOptions(web_port=9200, web=True)
    prep = LAUNCHERS["hermes"].plan(model, options, executable=None, runner=None)
    assert prep.steps == [["hermes", "dashboard", "--port", "9200"]]
    assert prep.url == "http://localhost:9200"
    assert prep.env["OPENAI_BASE_URL"] == "http://127.0.0.1:8000/v1"
    assert prep.env["HERMES_TUI_PROVIDER"] == "tenstorrent"
    assert prep.env["HERMES_INFERENCE_MODEL"] == "Qwen/Qwen3-32B"


def test_hermes_web_moves_to_the_next_free_port_unless_pinned(monkeypatch):
    monkeypatch.setattr("tenstorrent.backends.serving.boot.port_is_free", lambda p: p != 3000)
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    plan = lambda options: LAUNCHERS["hermes"].plan(  # noqa: E731
        model, options, executable=None, runner=None
    )
    assert plan(LaunchOptions(web=True)).url == "http://localhost:3001"
    pinned = plan(LaunchOptions(web=True, web_port=3000, web_port_pinned=True))
    assert pinned.url == "http://localhost:3000"



# -- deep-research: an app tt installs, run from its own home folder --------------
RECIPES = json.loads(
    (Path(__file__).parents[1] / "fakes" / "data" / "ttdr_recipes.json").read_text()
)
BY_NAME = {r["name"]: r for r in RECIPES}
DEFAULT = "raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl"  # the default recipe's one bundle
SEPARATE = BY_NAME["ornith-35b"]["bundles"]  # LLM, embedder and reranker on their own chips
COHOST = "raahemnabeel/cohost-ornith-35b-qwen3vl"
# A second recipe on COHOST that is not the default: what makes tt ask which.
AMBIGUOUS = [*RECIPES, {
    **BY_NAME["cohost-ornith-35b"],
    "name": "cohost-ornith-35b-variant",
    "path": "recipes/cohost-ornith-35b-variant.toml",
}]
deep_research = LAUNCHERS["deep-research"]


@pytest.fixture(autouse=True)
def ttdr_home(tmp_path, monkeypatch):
    home = tmp_path / ".tt-deep-research"
    monkeypatch.setenv("TTDR_HOME", str(home))
    return home


@pytest.fixture
def nothing_answers(monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.apps.deep_research.probe", lambda url, **_: None)


class _Ttdr:
    """`ttdr recipes --json`, `ttdr image-tag` (TAG) and `docker ps` for the ttdr Compose
    project (one service<TAB>working_dir<TAB>image per line)."""

    def __init__(self, lines: str = "", returncode: int = 0, tag: str = "316389bba082"):
        self.lines, self.returncode, self.tag, self.calls = lines, returncode, tag, []

    def capture(self, argv, **kwargs):
        self.calls.append(list(argv))
        if argv[1:] == ["recipes", "--json"]:
            return CaptureResult(returncode=0, stdout=json.dumps(RECIPES), stderr="")
        if argv[1:] == ["image-tag"]:
            return CaptureResult(returncode=0, stdout=self.tag + "\n", stderr="")
        return CaptureResult(returncode=self.returncode, stdout=self.lines, stderr="")


@pytest.fixture
def with_docker(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.deep_research.shutil.which",
        lambda name, **_: "/usr/bin/docker" if name == "docker" else None,
    )


def _deep_research_plan(home, runner, recipe="recipes/cohost-ornith-35b.toml", serves=False):
    return deep_research.plan(
        RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1"),
        LaunchOptions(home=home, recipe=recipe, serves_models=serves, hf_home=Path("/hf-cache")),
        executable="/usr/bin/ttdr",
        runner=runner,
    )


def test_deep_research_reads_its_recipes_from_ttdr(ttdr_home):
    runner = _Ttdr()
    assert deep_research.recipes("/usr/bin/ttdr", runner) == RECIPES
    assert runner.calls == [["/usr/bin/ttdr", "recipes", "--json"]]


@pytest.mark.parametrize(
    ("bundles", "recipe"),
    [
        (SEPARATE, "ornith-35b"),
        ([COHOST, "other/bundle"], "cohost-ornith-35b"),
        ([DEFAULT], "cohost-qwen38-27b-dflash"),
    ],
)
def test_deep_research_uses_the_recipe_whose_bundles_are_running(ttdr_home, bundles, recipe):
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    choice = deep_research.choose(RECIPES, None, bundles)
    assert (choice.recipe["name"], choice.serves_models) == (recipe, False)


def test_deep_research_asks_which_when_several_recipes_fit_what_is_running(ttdr_home):
    """Two listed recipes use the cohost bundle: the one the app last started with settles
    it; without that, tt asks rather than guess."""
    with pytest.raises(TTError) as err:
        deep_research.choose(AMBIGUOUS, None, [COHOST])
    assert err.value.exit_code == ExitCode.USAGE
    assert "cohost-ornith-35b, cohost-ornith-35b-variant" in err.value.why
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b-variant.toml\n")
    assert deep_research.choose(AMBIGUOUS, None, [COHOST]).recipe["name"] == (
        "cohost-ornith-35b-variant"
    )


def test_deep_research_settles_a_shared_bundle_on_the_last_recipe_else_the_default(ttdr_home):
    """web-search-tavily serves the default's bundle: the default, unless the app was last
    started with it."""
    assert deep_research.choose(RECIPES, None, [DEFAULT]).recipe["name"] == (
        "cohost-qwen38-27b-dflash"
    )
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/web-search-tavily.toml\n")
    choice = deep_research.choose(RECIPES, None, [DEFAULT])
    assert (choice.recipe["name"], choice.serves_models) == ("web-search-tavily", False)


def test_deep_research_serves_the_default_or_the_named_recipe_on_a_free_board(nothing_answers):
    choice = deep_research.choose(RECIPES, None, [])
    assert (choice.recipe["name"], choice.serves_models) == ("cohost-qwen38-27b-dflash", True)
    assert deep_research.choose(RECIPES, "default", []).recipe["name"] == (
        "cohost-qwen38-27b-dflash"
    )
    choice = deep_research.choose(RECIPES, "ornith-35b", [])
    assert (choice.recipe["name"], choice.serves_models) == ("ornith-35b", True)
    assert deep_research.choose(
        RECIPES, "recipes/inkling-2-mini-split.toml", []
    ).recipe["name"] == "inkling-2-mini-split"


def test_deep_research_says_what_to_stop_when_other_models_hold_the_board(nothing_answers):
    with pytest.raises(TTError) as err:
        deep_research.choose(RECIPES, None, ["someone/else"])
    assert err.value.exit_code == ExitCode.ERROR
    assert "`tt model stop someone/else`" in err.value.next_step
    assert "--list-recipes" in err.value.next_step


def test_deep_research_offers_the_recipe_that_fits_what_is_running(nothing_answers):
    with pytest.raises(TTError) as err:
        deep_research.choose(RECIPES, "cohost-ornith-35b", SEPARATE)
    assert f"`tt model stop {' '.join(SEPARATE)}`" in err.value.next_step
    assert "`tt launch deep-research --recipe ornith-35b`" in err.value.next_step


def test_deep_research_never_serves_over_another_server_on_a_cohost_port(monkeypatch):
    other = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.deep_research.probe",
        lambda url, **_: [other] if ":8000/" in url else None,
    )
    for cohost in ("cohost-ornith-35b", None):  # the default is a cohost bundle too
        with pytest.raises(TTError) as err:
            deep_research.choose(RECIPES, cohost, [])
        assert "Qwen/Qwen3-32B" in err.value.why
    # A bundle of its own: ttdr up moves it to the next free port.
    assert deep_research.choose(RECIPES, "ornith-35b", []).serves_models


def test_deep_research_names_its_recipes_when_one_is_unknown():
    with pytest.raises(TTError) as err:
        deep_research.choose(RECIPES, "nope", [])
    assert err.value.exit_code == ExitCode.USAGE
    assert (
        "cohost-qwen38-27b-dflash, cohost-inkling-2-mini, cohost-ornith-35b, "
        "inkling-2-mini-split, ornith-35b, web-search-tavily"
    ) in err.value.why


def test_deep_research_lists_each_described_recipe_and_what_it_serves():
    undescribed = {**BY_NAME["ornith-35b"], "name": "scratch", "description": ""}
    rows = {r["recipe"]: r for r in deep_research.listed([*RECIPES, undescribed])}
    assert list(rows) == [r["name"] for r in RECIPES]  # not the one without a description
    assert [name for name, row in rows.items() if row["default"]] == ["cohost-qwen38-27b-dflash"]
    assert rows["cohost-qwen38-27b-dflash"]["serves"] == (
        "one bundle on chips 0-3: Qwen3.8-27B, Qwen3-VL-Embedding-8B, Qwen3-VL-Reranker-8B"
    )
    assert rows["ornith-35b"]["serves"] == (
        "Ornith-1.5-35B-A3B (chips 0-1), Qwen3-VL-Embedding-8B (chip 2), "
        "Qwen3-VL-Reranker-8B (chip 3)"
    )
    assert rows["cohost-ornith-35b"]["serves"].startswith("one bundle on chips 0-3: ")


def test_deep_research_can_start_only_on_a_free_board(nothing_answers):
    assert deep_research.can_start(RECIPES, [])
    assert not deep_research.can_start(RECIPES, ["someone/else"])


def test_deep_research_model_bundles_are_only_its_own():
    assert deep_research.model_bundles([COHOST, "someone/else"], "/usr/bin/ttdr", _Ttdr()) == [COHOST]
    assert deep_research.model_bundles([COHOST], None, None) == []


def test_deep_research_home_is_ttdr_home_else_its_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TTDR_HOME", raising=False)
    assert deep_research.home() == tmp_path / ".tt-deep-research"
    monkeypatch.setenv("TTDR_HOME", str(tmp_path / "elsewhere"))
    assert deep_research.home() == tmp_path / "elsewhere"


def test_deep_research_waits_until_every_model_of_its_recipe_answers(monkeypatch):
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.deep_research.probe",
        lambda url, **_: None if ":8004/" in url else [model],
    )
    # A cohosted model's logs are its host bundle's; a separate one's are its own.
    for name, bundle in (("cohost-qwen38-27b-dflash", DEFAULT), ("ornith-35b", SEPARATE[2])):
        with pytest.raises(TTError) as err:
            deep_research.served_llm(BY_NAME[name])
        assert "Qwen3-VL-Reranker-8B" in err.value.what
        assert f"tt model logs {bundle} --follow" in err.value.next_step
    monkeypatch.setattr("tenstorrent.launchers.apps.deep_research.probe", lambda url, **_: [model])
    assert deep_research.served_llm(RECIPES[0]) == model


def test_deep_research_plans_ttdr_up_and_asks_first(ttdr_home, with_docker, monkeypatch):
    for serves in (False, True):
        prep = _deep_research_plan(ttdr_home, _Ttdr(), serves=serves)
        assert prep.steps == [
            ["/usr/bin/ttdr", "up", "--recipe", "recipes/cohost-ornith-35b.toml"]
        ]
        assert prep.env == {"TTDR_HOME": str(ttdr_home), "HF_HOME": "/hf-cache"}
        assert ("serves the recipe's models" in prep.consent) is serves
    assert prep.url == "http://localhost:3000"
    assert prep.rows["home"] == str(ttdr_home)


def test_deep_research_already_running_on_the_same_recipe_does_nothing(
    ttdr_home, with_docker, monkeypatch
):
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("KEY=1\nTTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    running = _Ttdr(_app(ttdr_home, "316389bba082"))
    prep = _deep_research_plan(ttdr_home, running)
    assert prep.steps == [] and prep.consent is None
    assert prep.url == "http://localhost:3000"
    # Started with another recipe: `ttdr up` again, which recreates what changed.
    prep = _deep_research_plan(ttdr_home, running, recipe="recipes/web-search-tavily.toml")
    assert prep.steps[0][-1] == "recipes/web-search-tavily.toml"


def test_deep_research_started_by_an_earlier_ttdr_is_brought_up_again(ttdr_home, with_docker):
    """Its images carry another tag than this ttdr's `ttdr image-tag`: `ttdr up` replaces them."""
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    prep = _deep_research_plan(ttdr_home, _Ttdr(_app(ttdr_home, "0123456789ab")))
    assert prep.steps == [["/usr/bin/ttdr", "up", "--recipe", "recipes/cohost-ornith-35b.toml"]]
    assert "earlier tt-deep-research" in prep.consent and "models keep serving" in prep.consent
    assert prep.rows["app"] == "started by an earlier tt-deep-research"
    # A ttdr that can't say (no `image-tag`): left running.
    quiet = _Ttdr(_app(ttdr_home, "0123456789ab"), tag="")
    assert _deep_research_plan(ttdr_home, quiet).steps == []


def _app(home, tag: str) -> str:
    """`docker ps` rows for an app started from HOME whose images carry TAG."""
    return "".join(
        f"{service}\t{home}\tttdr/{image}:{tag}\n"
        for service, image in (("engine", "engine"), ("ui-deepagents", "ui"), ("qdrant", "qdrant"))
    )


def test_deep_research_url_is_where_ttdr_put_the_ui(ttdr_home, with_docker):
    (ttdr_home / "data").mkdir(parents=True)
    (ttdr_home / "data" / "ports.json").write_text('{"ui": 3002, "api": 8200}')
    assert _deep_research_plan(ttdr_home, _Ttdr()).url == "http://localhost:3002"


def test_deep_research_state_counts_only_app_services(with_docker):
    """Data services (Qdrant, Redis, SearXNG) outlive `ttdr down`, so they alone
    do not make the app running."""
    assert deep_research.container_state(None, _Ttdr("qdrant\t/x\tq\nredis\t/x\tr\n")) == "absent"
    assert deep_research.container_state(None, _Ttdr("engine\t/x\tttdr/engine:1\n")) == "running"
    assert deep_research.container_state(None, _Ttdr("", returncode=1)) == "unknown"


def test_deep_research_state_is_unknown_without_docker(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.launchers.apps.deep_research.shutil.which", lambda name, **_: None
    )
    assert deep_research.container_state(None, None) == "unknown"


# -- deep-research is a beta feature ----------------------------------------------------
def _launch_in_fresh_process(tmp_path, channel: str) -> tuple[list[str], str]:
    """Modules loaded by importing the CLI, and `tt launch list --json`, on `channel`."""
    import subprocess
    import sys

    (tmp_path / "config.toml").write_text(f'[update]\nchannel = "{channel}"\n')
    env = {**os.environ, "TT_CONFIG_DIR": str(tmp_path)}
    modules = subprocess.run(
        [sys.executable, "-c", "import sys, tenstorrent.cli; print(*sys.modules)"],
        capture_output=True, text=True, check=True, env=env,
    ).stdout.split()
    listed = subprocess.run(
        [sys.executable, "-m", "tenstorrent", "launch", "list", "--json"],
        capture_output=True, text=True, env=env,
    ).stdout
    return modules, listed


@pytest.mark.parametrize(("channel", "on"), [("beta", True), ("stable", False)])
def test_deep_research_is_only_on_the_beta_channel(tmp_path, channel, on):
    modules, listed = _launch_in_fresh_process(tmp_path, channel)
    assert ("tenstorrent.launchers.apps.deep_research" in modules) is on
    assert ('"deep-research"' in listed) is on
