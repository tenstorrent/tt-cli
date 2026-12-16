# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.
"""`tt launch plugin`: a TT Studio plugin folder, run without Studio (plugin SDK 1.7)."""

import json

import pytest

from tenstorrent.errors import TTError
from tenstorrent.launchers.apps.plugin import PluginLauncher, parse_caps, plugin_slug
from tenstorrent.launchers.base import LaunchOptions, RunningModel
from tenstorrent.tools.runner import CaptureResult

MANIFEST = {
    "id": "com.example.chat", "name": "Chat", "version": "0.2.0",
    "ui": {"port": 8000, "path": "/"},
    "consumes": [{"capability": "text-generation", "versions": "^1.0.0"}],
    "storage": [{"name": "data", "path": "/data"}, {"name": "models", "path": "/models", "read_only": True}],
    "resources": {"memory_mb": 2048, "cpus": 2},
}


@pytest.fixture(autouse=True)
def container_side_effects(monkeypatch):
    monkeypatch.setattr("tenstorrent.launchers.container.port_is_free", lambda port: True)
    monkeypatch.setattr("tenstorrent.launchers.container.wait_until_ready", lambda url, timeout_s: True)


def plugin_folder(tmp_path, sdk="1.7.0", manifest=MANIFEST):
    folder = tmp_path / "chat"
    (folder / "app").mkdir(parents=True)
    (folder / "manifest.json").write_text(json.dumps(manifest))
    (folder / "Dockerfile").write_text("FROM python:3.12-slim\n")
    (folder / "app" / "tt_plugin_sdk.py").write_text(f'SDK_VERSION = "{sdk}"\n')
    return folder


class Absent:
    def capture(self, argv, **kwargs):
        return CaptureResult(returncode=1, stdout="", stderr="no such container")


def test_plans_a_build_and_a_standalone_run_on_loopback(tmp_path):
    folder = plugin_folder(tmp_path)
    launcher = PluginLauncher.from_folder(str(folder), caps=parse_caps(["image-generation=http://127.0.0.1:8001/v1"]))
    model = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(web_port=3090), executable="/usr/bin/docker", runner=Absent())

    build, run = prep.steps
    assert build == ["/usr/bin/docker", "build", "-t", "tt-plugin/com-example-chat:0.2.0", str(folder)]
    assert prep.consent and "Build com.example.chat" in prep.consent
    assert prep.url == "http://localhost:3090/"
    assert prep.rows["settings"] == "http://localhost:3090/_tt/configure"
    assert "127.0.0.1:3090:8000" in run  # never all interfaces: no login in standalone
    for flag in ("--read-only", "--cap-drop", "--pids-limit"):
        assert flag in run
    assert run[run.index("--memory") + 1] == "2048m" and run[run.index("--cpus") + 1] == "2.0"
    assert "tt-plugin-com-example-chat-data:/data" in run
    assert "tt-plugin-com-example-chat-models:/models:ro" in run
    assert "TT_PLUGIN_HOST=standalone" in run
    assert "TT_CAP_URL_TEXT_GENERATION=http://host.docker.internal:8000/v1" in run
    assert "TT_CAP_URL_VISION=http://host.docker.internal:8000/v1" in run
    assert not any(x.startswith("TT_CAP_URL_DEFAULT=") for x in run)
    assert "TT_CAP_URL_IMAGE_GENERATION=http://host.docker.internal:8001/v1" in run
    assert run[-1] == "tt-plugin/com-example-chat:0.2.0"


def test_an_image_is_pulled_not_built(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)), image="ghcr.io/x/chat:0.2.0")
    model = RunningModel(served_id="m", base_url="http://quietbox:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=Absent())
    assert prep.steps[0] == ["/usr/bin/docker", "pull", "ghcr.io/x/chat:0.2.0"]
    assert "TT_CAP_URL_TEXT_GENERATION=http://quietbox:8000/v1" in prep.steps[1]


def test_build_uses_the_classic_builder(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)))
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=Absent())
    seen = []

    class Runner:
        def stream(self, argv, **kw):
            seen.append((argv[1], (kw.get("env") or {}).get("DOCKER_BUILDKIT")))
            return 0

    from tenstorrent.launchers.base import LaunchEnv

    launcher.apply(model, prep, LaunchEnv("/usr/bin/docker", Runner(), None))
    assert seen == [("build", "0"), ("run", None)]


class Existing:
    """A container already set up for `model` exactly as this launch wants it."""

    def __init__(self, launcher, model, *, running=True, port=3090):
        from tenstorrent.launchers.container import container_base_url

        env = launcher.container_env(model, container_base_url(model.base_url))
        self.doc = {
            "State": {"Running": running},
            "Config": {"Env": [f"{k}={v}" for k, v in env.items()]},
            "HostConfig": {"PortBindings": {"8000/tcp": [{"HostPort": str(port)}]}},
        }

    def capture(self, argv, **kwargs):
        if argv[1] == "inspect" and "{{json .}}" in argv:
            return CaptureResult(returncode=0, stdout=json.dumps(self.doc), stderr="")
        return CaptureResult(returncode=1, stdout="", stderr="")


@pytest.mark.parametrize("running", [True, False])
def test_a_relaunch_rebuilds_the_folder_and_recreates_the_container(tmp_path, running):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)))
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    runner = Existing(launcher, model, running=running)
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=runner)
    verbs = [step[1] for step in prep.steps]
    assert verbs == (["build", "stop", "rm", "run"] if running else ["build", "rm", "run"])
    assert "127.0.0.1:3090:8000" in prep.steps[-1]  # keeps the port an open tab uses
    assert "replacing the existing container" in prep.consent
    assert "to be rebuilt" in prep.rows["container"]


class LocalImage(Absent):
    """No container yet; the image is only on this machine (built by tt on an earlier launch)."""

    def capture(self, argv, **kwargs):
        if argv[1:3] == ["image", "inspect"]:
            return CaptureResult(returncode=0, stdout="sha256:abc\n", stderr="")
        return super().capture(argv, **kwargs)


def test_a_given_local_image_is_run_without_a_pull(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)), image="tt-plugin/chat:0.1.0")
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=LocalImage())
    assert [step[1] for step in prep.steps] == ["run"]  # a pull fails for an image no registry has
    assert "already on this machine" in prep.consent


def test_a_given_remote_image_is_still_pulled(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)), image="ghcr.io/x/chat:0.2.0")
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=Absent())
    assert [step[1] for step in prep.steps] == ["pull", "run"]


def test_a_given_image_is_not_rebuilt_on_relaunch(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)), image="ghcr.io/x/chat:0.2.0")
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=Existing(launcher, model))
    assert prep.steps == [] and prep.consent is None  # already running as wanted: reused


class Exited(Existing):
    def capture(self, argv, **kwargs):
        if argv[1] == "logs":
            return CaptureResult(returncode=0, stdout="starting\nImportError: no module named app\n", stderr="")
        return super().capture(argv, **kwargs)


class Out:
    def __init__(self):
        self.warnings = []
        self.lines = []

    def warn(self, msg):
        self.warnings.append(msg)

    def status(self, msg):
        self.lines.append(msg)


def _handoff(launcher, model, runner, monkeypatch, out):
    from tenstorrent.launchers import base
    from tenstorrent.launchers.apps import plugin

    polls = []
    monkeypatch.setattr(plugin, "wait_until_ready", lambda url, timeout_s: polls.append(timeout_s) or False)
    monkeypatch.setattr(plugin.time, "sleep", lambda s: None)
    prep = base.Preparation(rows={}, url="http://localhost:3090/")
    launcher.handoff(model, prep, base.LaunchEnv("/usr/bin/docker", runner, out))
    return polls


def test_a_container_that_exits_stops_the_wait_and_shows_its_log(tmp_path, monkeypatch):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)))
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    with pytest.raises(TTError) as err:
        _handoff(launcher, model, Exited(launcher, model, running=False), monkeypatch, Out())
    assert err.value.reason == "plugin.exited"
    assert "ImportError: no module named app" in err.value.why  # not five minutes of silence


def test_a_slow_start_polls_in_slices_and_times_out_with_a_warning(tmp_path, monkeypatch):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)))
    launcher.ready_timeout_s = 0.05
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    out = Out()
    polls = _handoff(launcher, model, Existing(launcher, model), monkeypatch, out)
    assert polls and all(p <= launcher.poll_s for p in polls)
    assert "did not answer" in out.warnings[0]


def test_refuses_a_plugin_older_than_sdk_1_7(tmp_path):
    with pytest.raises(TTError) as err:
        PluginLauncher.from_folder(str(plugin_folder(tmp_path, sdk="1.6.2")))
    assert "1.7.0" in (err.value.why or "")


def test_refuses_a_folder_that_is_not_a_plugin(tmp_path):
    with pytest.raises(TTError):
        PluginLauncher.from_folder(str(tmp_path))


@pytest.mark.parametrize("bad", ["image-generation", "x=ftp://h", "Bad=http://h"])
def test_cap_must_be_capability_equals_url(bad):
    with pytest.raises(TTError):
        parse_caps([bad])


def test_stop_and_disconnect_find_the_container_by_id():
    launcher = PluginLauncher.from_id("com.example.chat")
    assert launcher.container == "tt-plugin-com-example-chat"
    assert plugin_slug("Com.Example_Chat") == "com-example-chat"


def test_host_network_binds_loopback_and_keeps_the_loopback_endpoint(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)), host_network=True)
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:20000/v1")
    prep = launcher.plan(model, LaunchOptions(web_port=3190), executable="/usr/bin/docker", runner=Absent())
    run = prep.steps[1]
    assert run[run.index("--network") + 1] == "host"
    assert "HOST=127.0.0.1" in run and "PORT=3190" in run
    assert "-p" not in run and "--add-host" not in run
    assert "TT_CAP_URL_TEXT_GENERATION=http://127.0.0.1:20000/v1" in run
    assert prep.url == "http://localhost:3190/"
