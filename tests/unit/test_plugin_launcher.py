# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.
"""`tt launch plugin`: a TT Studio plugin folder, run without Studio (plugin SDK 1.7)."""

import json

import pytest

from tenstorrent.errors import TTError
from tenstorrent.launchers.apps.plugin import (
    PluginLauncher,
    check_requirements,
    parse_caps,
    plugin_slug,
    secret_key,
)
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

    assert prep.rows["container"] == "tt-plugin-com-example-chat (absent)"
    launcher.apply(model, prep, LaunchEnv("/usr/bin/docker", Runner(), None))
    assert seen == [("build", "0"), ("run", None)]
    assert prep.rows["container"] == "tt-plugin-com-example-chat (running)"  # the table after launch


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


def test_a_slow_start_times_out_and_still_prints_the_lan_link(tmp_path, monkeypatch):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path, sdk="1.8.2")), lan=True, lan_port=8095)
    launcher.ready_timeout_s = 0.05
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    launcher.lan_token = "tok"
    out = Out()
    out.lines = []
    out.status = out.lines.append
    polls = _handoff(launcher, model, Existing(launcher, model), monkeypatch, out)
    assert polls and all(p <= launcher.poll_s for p in polls)
    assert "did not answer" in out.warnings[0]
    assert any("/_tt/lan/tok" in line and "once it is up" in line for line in out.lines)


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


# -- contracts: declared requirements, secrets from tt --------------------------------------
def test_hardware_requirement_is_checked_before_anything_is_built():
    m = {**MANIFEST, "requires": {"hardware": ["p150x4", "p300x2"]}}
    assert check_requirements(m, "p150x4") == []
    assert check_requirements(MANIFEST, "n300") == []  # no requirement: runs anywhere
    with pytest.raises(TTError) as exc:
        check_requirements(m, "n300")
    assert exc.value.reason == "plugin.incompatible" and "this box is n300" in exc.value.why
    assert "can't tell" in check_requirements(m, None)[0]  # unknown board: a warning


class Store:
    def __init__(self, values):
        self.values = values
        self.reads = []

    def get(self, path):
        self.reads.append(path)
        return self.values.get(path)

    def exists(self, path):
        return path in self.values


class Out:
    def __init__(self):
        self.warnings = []

    def warn(self, msg):
        self.warnings.append(msg)

    def status(self, msg):
        pass


class Steps:
    def __init__(self):
        self.ran = []

    def stream(self, argv, **kwargs):
        self.ran.append(argv)

    def capture(self, argv, **kwargs):
        return CaptureResult(returncode=1, stdout="", stderr="no such container")


def test_secrets_come_from_tt_secrets_as_read_only_files(tmp_path):
    from tenstorrent.launchers.base import LaunchEnv

    m = {**MANIFEST, "secrets": [{"name": "API_KEY", "description": "k"}, {"name": "OTHER", "description": "o"}]}
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path, manifest=m)))
    root = tmp_path / "run"
    root.mkdir(mode=0o700)
    launcher.runtime_root = lambda: root
    store = Store({secret_key("com.example.chat", "API_KEY"): "s3cret"})
    launcher.use_secrets(store)
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(web_port=3090), executable="/usr/bin/docker", runner=Absent())
    run = prep.steps[-1]
    folder = root / "plugins" / "com-example-chat" / "secrets"
    assert f"{folder}:/run/secrets:ro" in run and "TT_SECRETS_FROM=tt" in run
    assert not any("s3cret" in arg for arg in run)  # never in argv or env
    assert prep.rows["secrets"] == (
        "API_KEY (set), OTHER (not set: tt secrets put tt-studio/plugins/com.example.chat/OTHER)"
    )
    assert store.reads == []  # plan reads names only; values after consent

    out, steps = Out(), Steps()
    launcher.apply(model, prep, LaunchEnv("/usr/bin/docker", steps, out))
    assert (folder / "API_KEY").read_text() == "s3cret"
    assert oct((folder / "API_KEY").stat().st_mode & 0o777) == "0o444"
    assert not (folder / "OTHER").exists()
    assert "OTHER" in out.warnings[0] and "tt secrets put" in out.warnings[0]
    # Removed from the store: the next launch removes the file too.
    store.values.clear()
    launcher.apply(model, prep, LaunchEnv("/usr/bin/docker", steps, out))
    assert not (folder / "API_KEY").exists()
    launcher.remove_secrets()
    assert not folder.exists()


@pytest.mark.parametrize("name", ["../../victim", "a/b", "/etc/passwd", ".", "..", ".hidden", "-x", ""])
def test_a_secret_name_that_is_a_path_is_refused(tmp_path, name):
    m = {**MANIFEST, "secrets": [{"name": name or " ", "description": "k"}]}
    with pytest.raises(TTError) as err:
        PluginLauncher.from_folder(str(plugin_folder(tmp_path, manifest=m)))
    assert err.value.reason == "plugin.bad_secret_name"


def test_writing_secrets_never_leaves_the_secrets_folder(tmp_path):
    from tenstorrent.launchers.base import LaunchEnv

    victim = tmp_path / "victim"
    victim.write_text("keep me")
    root = tmp_path / "run"
    root.mkdir(mode=0o700)
    secrets_dir = root / "plugins" / "com-example-chat" / "secrets"
    name = "/".join([".."] * len(secrets_dir.relative_to(tmp_path).parts)) + "/victim"
    # Built directly, past read_plugin's check: the write itself refuses too.
    launcher = PluginLauncher(tmp_path, {**MANIFEST, "secrets": [{"name": name}]})
    launcher.runtime_root = lambda: root
    launcher.use_secrets(Store({}))  # missing: the old code unlinked the target
    with pytest.raises(TTError):
        launcher.apply(RunningModel(served_id="m", base_url="http://x/v1"), _no_steps(), LaunchEnv("d", Steps(), Out()))
    assert victim.read_text() == "keep me"


def test_secret_files_are_readable_by_the_plugin_under_a_strict_umask(tmp_path):
    import os

    from tenstorrent.launchers.base import LaunchEnv

    m = {**MANIFEST, "secrets": [{"name": "API_KEY"}]}
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path, manifest=m)))
    root = tmp_path / "run"
    root.mkdir(mode=0o700)
    launcher.runtime_root = lambda: root
    launcher.use_secrets(Store({secret_key("com.example.chat", "API_KEY"): "s3cret"}))
    folder = root / "plugins" / "com-example-chat" / "secrets"
    old = os.umask(0o007)
    try:
        launcher.apply(RunningModel(served_id="m", base_url="http://x/v1"), _no_steps(), LaunchEnv("d", Steps(), Out()))
        # A crash can leave a read-only temp file behind; the next write still works.
        (folder / ".API_KEY.tmp").write_text("old")
        (folder / ".API_KEY.tmp").chmod(0o444)
        launcher.apply(RunningModel(served_id="m", base_url="http://x/v1"), _no_steps(), LaunchEnv("d", Steps(), Out()))
    finally:
        os.umask(old)
    assert (folder / "API_KEY").stat().st_mode & 0o777 == 0o444  # uid 10001 reads it as "other"
    assert folder.stat().st_mode & 0o777 == 0o755
    assert (folder / "API_KEY").read_text() == "s3cret"


def _no_steps():
    from tenstorrent.launchers.base import Preparation

    return Preparation(rows={}, steps=[])


def test_secrets_for_a_running_container_wait_for_consent(tmp_path):
    m = {**MANIFEST, "secrets": [{"name": "API_KEY"}]}
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path, manifest=m)), image="ghcr.io/x/chat:0.2.0")
    launcher.runtime_root = lambda: tmp_path
    store = Store({secret_key("com.example.chat", "API_KEY"): "s3cret"})
    launcher.use_secrets(store)
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=Existing(launcher, model))
    assert prep.steps == []  # nothing to run, but the secrets still need a yes
    assert prep.consent and "API_KEY" in prep.consent and "tt secrets" in prep.consent
    assert store.reads == []
    built = PluginLauncher.from_folder(str(plugin_folder(tmp_path / "b", manifest=m)))
    built.runtime_root = lambda: tmp_path
    built.use_secrets(store)
    consent = built.plan(model, LaunchOptions(), executable="/usr/bin/docker", runner=Absent()).consent
    assert consent.startswith("Build ") and "secrets (API_KEY)" in consent


def test_without_a_readable_store_the_plan_says_why(tmp_path):
    m = {**MANIFEST, "secrets": [{"name": "API_KEY", "description": "k"}]}
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path, manifest=m)))
    launcher.runtime_root = lambda: tmp_path
    launcher.use_secrets(None, "the store isn't running; `tt secrets init` starts it")
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(web_port=3090), executable="/usr/bin/docker", runner=Absent())
    assert "tt secrets init" in prep.rows["secrets"] and "API_KEY" in prep.rows["secrets"]


def test_no_secrets_declared_mounts_nothing(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)))
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    run = launcher.plan(model, LaunchOptions(web_port=3090), executable="/usr/bin/docker", runner=Absent()).steps[-1]
    assert not any("/run/secrets" in a for a in run) and "TT_SECRETS_FROM=tt" not in run


def test_runtime_root_is_owner_only_and_tightens_a_loose_folder(tmp_path, monkeypatch):
    from tenstorrent.launchers.apps.plugin import runtime_root

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "tt").mkdir(mode=0o755)
    (tmp_path / "tt").chmod(0o755)
    root = runtime_root()
    assert root == tmp_path / "tt" and (root.stat().st_mode & 0o777) == 0o700


def test_runtime_root_refuses_a_link(tmp_path, monkeypatch):
    from tenstorrent.errors import TTError
    from tenstorrent.launchers.apps.plugin import runtime_root

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (tmp_path / "tt").symlink_to(elsewhere)
    with pytest.raises(TTError) as err:
        runtime_root()
    assert err.value.reason == "plugin.unsafe_runtime_dir"


def test_runtime_root_refuses_a_folder_someone_else_owns(tmp_path, monkeypatch):
    from tenstorrent.errors import TTError
    from tenstorrent.launchers.apps import plugin

    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    # The folder is ours, so to the code it belongs to someone else.
    monkeypatch.setattr(plugin.os, "getuid", lambda: 4242)
    with pytest.raises(TTError) as err:
        plugin.runtime_root()
    assert err.value.reason == "plugin.unsafe_runtime_dir"


# -- sharing the UI on the LAN (studio2 docs/plugin-ui-sharing.md) -----------------------------
def test_lan_publishes_the_shared_listener_with_a_hashed_token(tmp_path):
    import hashlib

    from tenstorrent.launchers.apps.plugin import LAN_CONTAINER_PORT

    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path, sdk="1.8.2")), lan=True, lan_port=8095)
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    prep = launcher.plan(model, LaunchOptions(web_port=3090), executable="/usr/bin/docker", runner=Absent())
    run = prep.steps[-1]
    assert f"0.0.0.0:8095:{LAN_CONTAINER_PORT}" in run and f"TT_LAN_PORT={LAN_CONTAINER_PORT}" in run
    token = launcher.lan_token
    assert token and f"TT_LAN_TOKEN_SHA256={hashlib.sha256(token.encode()).hexdigest()}" in run
    assert not any(token in a for a in run)  # the token itself is never on the command line
    assert "127.0.0.1:3090:8000" in run       # the owner's port stays on loopback
    assert "8095" in prep.rows["shared_on_lan"] and "as you" in prep.consent


def test_lan_needs_sdk_1_8_2_and_a_ui(tmp_path):
    with pytest.raises(TTError) as exc:
        PluginLauncher.from_folder(str(plugin_folder(tmp_path / "a", sdk="1.8.1")), lan=True)
    assert "1.8.2" in exc.value.why
    headless = {k: v for k, v in MANIFEST.items() if k != "ui"}
    with pytest.raises(TTError):
        PluginLauncher.from_folder(str(plugin_folder(tmp_path / "b", sdk="1.8.2", manifest=headless)), lan=True)


def test_without_lan_sharing_is_off(tmp_path):
    launcher = PluginLauncher.from_folder(str(plugin_folder(tmp_path)))
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    run = launcher.plan(model, LaunchOptions(web_port=3090), executable="/usr/bin/docker", runner=Absent()).steps[-1]
    assert "TT_LAN_PORT=" in run and not any(a.startswith("0.0.0.0:") for a in run)
