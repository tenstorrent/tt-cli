# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt tacit` — forwarding to Tacit's own CLI, the environment it gets, and
`tt tacit status`, which tt answers itself."""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

from tenstorrent.cli import app
from tenstorrent.commands import tacit as tacit_cmd
from tenstorrent.errors import ExitCode
from tenstorrent.config.paths import get_paths
from tenstorrent.tools.manifest import LocalManifestSource

DATA = Path(__file__).parent.parent / "fakes" / "data"


@pytest.fixture(autouse=True)
def handoff(monkeypatch):
    """Capture the exec_tty hand-off instead of replacing the test process.

    autouse, and deliberately so: every forwarded verb ends in os.execvpe, so a
    test that reaches it without this replaces the *pytest* process.
    """
    recorded: dict = {}

    def fake_exec(file, argv, env):
        recorded["argv"] = argv
        recorded["env"] = env
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_exec)
    return recorded


@pytest.fixture
def no_tacit_env(monkeypatch):
    """The developer's own Tacit variables must not decide what tt sets."""
    for name in ("TACIT_HOME", "TACIT_TT_MODEL", "TACIT_FRONTEND", "HF_TOKEN", "PYTHONUNBUFFERED"):
        monkeypatch.delenv(name, raising=False)


def _forwarded(handoff) -> list[str]:
    """What tacit was run with, minus the binary."""
    return handoff["argv"][1:]


# -- forwarding --------------------------------------------------------------------------
def test_unknown_flags_reach_tacit(runner, tacit_bin, handoff):
    result = runner.invoke(app, ["tacit", "skill", "ingest", "clip.mp4", "--title", "x", "--json"])
    assert result.exit_code == 0, result.output
    assert handoff["argv"][0] == os.environ["TT_TOOL_BIN_TACIT"]
    assert _forwarded(handoff) == ["skill", "ingest", "clip.mp4", "--title", "x", "--json"]


def test_help_after_a_verb_is_tacits_own(runner, tacit_bin, handoff):
    """`tt tacit train --help` shows Tacit's flags, which tt does not know."""
    result = runner.invoke(app, ["tacit", "train", "--help"])
    assert result.exit_code == 0, result.output
    assert _forwarded(handoff) == ["train", "--help"]


def test_run_is_tacits_own_verb_not_an_escape_hatch(runner, tacit_bin, handoff):
    result = runner.invoke(app, ["tacit", "run", "clip.mp4", "--preset", "quick"])
    assert result.exit_code == 0, result.output
    assert _forwarded(handoff) == ["run", "clip.mp4", "--preset", "quick"]


def test_exec_forwards_an_unlisted_command(runner, tacit_bin, handoff):
    result = runner.invoke(app, ["tacit", "exec", "speech", "say", "hello", "--voice", "a"])
    assert result.exit_code == 0, result.output
    assert _forwarded(handoff) == ["speech", "say", "hello", "--voice", "a"]


def test_exec_without_a_command_shows_help(runner, tacit_bin, handoff):
    result = runner.invoke(app, ["tacit", "exec"])
    assert result.exit_code == 0
    assert "forwarded verbatim" in result.output
    assert not handoff


@pytest.mark.parametrize(("verb", "front"), [("up", "tt launch tacit"),
                                             ("down", "tt launch stop tacit")])
def test_up_and_down_are_not_forwarded(runner, tacit_bin, handoff, verb, front):
    """Starting the models goes through `tt launch`, which checks the board first."""
    result = runner.invoke(app, ["tacit", verb, "--recipe", "default"])
    assert result.exit_code == ExitCode.USAGE
    assert front in result.output
    assert f"tt tacit exec {verb}" in result.output
    assert not handoff


def test_exec_still_reaches_up(runner, tacit_bin, handoff):
    result = runner.invoke(app, ["tacit", "exec", "up", "--recipe", "default"])
    assert result.exit_code == 0, result.output
    assert _forwarded(handoff) == ["up", "--recipe", "default"]


def test_tacit_is_listed_in_help_with_its_verbs(runner):
    top = runner.invoke(app, ["--help"])
    assert re.search(r"\btacit\b", top.output)
    group = runner.invoke(app, ["tacit", "--help"])
    assert group.exit_code == 0
    for verb, _ in tacit_cmd.FORWARDED:
        assert re.search(rf"\b{verb}\b", group.output), verb
    assert "status" in group.output and "exec" in group.output
    # up and down stay out of the listing: `tt launch tacit` is the front door
    assert not re.search(r"│ (up|down)\s", group.output)


def test_the_forwarded_verbs_are_tacits_contract_and_exclude_the_cut_exchange():
    """The names Tacit's contract tests check exist in `tacit`."""
    assert [verb for verb, _ in tacit_cmd.FORWARDED] == [
        "run", "skill", "task", "dataset", "train", "eval", "export", "deploy", "sim",
        "jobs", "logs", "cancel", "lesson", "audit", "open", "setup",
    ]


# -- the environment ---------------------------------------------------------------------
def test_forwarded_runs_get_tts_home_cache_and_tt_model(
    runner, tacit_bin, model_manager_bin, handoff, no_tacit_env, isolated_dirs, monkeypatch
):
    result = runner.invoke(app, ["tacit", "jobs"])
    assert result.exit_code == 0, result.output
    env = handoff["env"]
    assert env["TACIT_HOME"] == str(Path.home() / ".tacit")
    assert env["TACIT_FRONTEND"] == "tt"
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["HF_HOME"] == str(isolated_dirs / "hf")
    assert env["TACIT_TT_MODEL"] == os.environ["TT_TOOL_BIN_TT_MODEL"]


def test_a_users_own_tacit_home_is_kept(runner, tacit_bin, handoff, no_tacit_env, monkeypatch):
    monkeypatch.setenv("TACIT_HOME", "/srv/tacit")
    monkeypatch.setenv("TACIT_FRONTEND", "tacit")
    result = runner.invoke(app, ["tacit", "jobs"])
    assert result.exit_code == 0, result.output
    assert handoff["env"]["TACIT_HOME"] == "/srv/tacit"
    assert handoff["env"]["TACIT_FRONTEND"] == "tacit"


def test_tt_model_is_never_installed_to_forward_a_command(
    runner, tacit_bin, handoff, no_tacit_env, uv_bin, monkeypatch
):
    """Forwarding a command must not clone and build tt-model just to name it."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL", raising=False)
    result = runner.invoke(app, ["tacit", "skill", "list"])
    assert result.exit_code == 0, result.output
    assert "TACIT_TT_MODEL" not in handoff["env"]
    assert not uv_bin.exists()  # nothing was installed


def test_tacit_is_installed_on_first_use_at_its_pin(runner, handoff, isolated_dirs, monkeypatch):
    spec = LocalManifestSource(get_paths()).load().spec("tacit")
    assert spec.kind == "uv-tool"
    assert spec.lazy
    assert spec.bin_name == "tacit"
    assert spec.package == "tacit[robot]"
    assert re.fullmatch(r"[0-9a-f]{40}", spec.golden_version or "")

    ensured = []

    def ensure(self, name, *, offline=False):
        ensured.append(name)
        return Path("/opt/tacit/bin/tacit")

    monkeypatch.setattr("tenstorrent.tools.registry.ToolRegistry.ensure", ensure)
    result = runner.invoke(app, ["tacit", "setup"])
    assert result.exit_code == 0, result.output
    assert ensured == ["tacit"]
    assert handoff["argv"] == ["/opt/tacit/bin/tacit", "setup"]


# -- status ------------------------------------------------------------------------------
def _chips(monkeypatch, tmp_path, count: int) -> None:
    """Present `count` chips under a redirected /dev/tenstorrent."""
    root = tmp_path / "dev-tenstorrent"
    root.mkdir(parents=True, exist_ok=True)
    for index in range(count):
        (root / str(index)).write_text("")
    monkeypatch.setenv("TT_DEVICE_ROOT", str(root))


def _container_on(chip: int) -> dict:
    """An inspect record for a container holding one chip, in the shape chips.py reads."""
    return {
        "Id": f"{chip:012d}",
        "Name": f"/tt-model-demo-{chip}",
        "State": {"Running": True, "Status": "running"},
        "Config": {"Image": "tt-model/demo:1", "Labels": {}},
        "HostConfig": {"IpcMode": "host", "Devices": [{"PathOnHost": f"/dev/tenstorrent/{chip}"}]},
        "Mounts": [],
    }


@pytest.fixture
def docker_bin(monkeypatch, fake_bin):
    """Point `tt tacit status`'s runtime lookup at tests/fakes/bin/docker and seed it."""
    monkeypatch.setattr(
        "tenstorrent.commands.tacit.shutil.which",
        lambda name: str(fake_bin / "docker") if name == "docker" else None,
    )

    def seed(*records: dict) -> None:
        monkeypatch.setenv("FAKE_DOCKER_CONTAINERS", json.dumps(list(records)))

    seed()
    return seed


def test_status_json_when_not_installed_lists_free_chips_and_installs_nothing(
    runner, docker_bin, uv_bin, tmp_path, monkeypatch, handoff
):
    _chips(monkeypatch, tmp_path, 4)
    result = runner.invoke(app, ["tacit", "status", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["tacit"]["installed"] is False
    assert data["chips"] == {"present": [0, 1, 2, 3], "held": [], "free": [0, 1, 2, 3]}
    assert data["status"] is None
    assert not uv_bin.exists() and not handoff


def test_status_merges_tacit_status_with_held_chips(
    runner, tacit_bin, docker_bin, tmp_path, monkeypatch
):
    _chips(monkeypatch, tmp_path, 4)
    docker_bin(*[_container_on(chip) for chip in range(4)])
    result = runner.invoke(app, ["tacit", "status", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["tacit"]["installed"] is True
    assert data["chips"]["held"] == [0, 1, 2, 3] and data["chips"]["free"] == []
    assert data["status"] == json.loads((DATA / "tacit_status_up.json").read_text())
    calls = [json.loads(line)["argv"] for line in tacit_bin.read_text().splitlines()]
    assert calls == [["status", "--json"]]


def _status(monkeypatch, tmp_path, base: str, group: str | None = None, **changes) -> None:
    """Tacit's status fixture `base` with `changes` made to one group (or the top level)."""
    data = json.loads((DATA / f"tacit_status_{base}.json").read_text())
    target = next(g for g in data["groups"] if g["name"] == group) if group else data
    target.update(changes)
    path = tmp_path / f"status-{base}-{group}.json"
    path.write_text(json.dumps(data))
    monkeypatch.setenv("FAKE_TACIT_STATUS", str(path))


def test_status_table_shows_the_app_and_each_group_on_its_chip(
    runner, tacit_bin, docker_bin, tmp_path, monkeypatch
):
    _chips(monkeypatch, tmp_path, 4)
    monkeypatch.setenv("COLUMNS", "120")
    result = runner.invoke(app, ["tacit", "status"])
    assert result.exit_code == 0, result.output
    assert "running at http://127.0.0.1:8710 (pid 41233)" in result.output
    assert "default · 4 of 4 groups ready" in result.output
    assert re.search(r"chip 3\s.*gr00t\s+ready", result.output)


def test_status_shows_an_optional_group_that_is_not_ready_and_the_degraded_recipe(
    runner, tacit_bin, docker_bin, tmp_path, monkeypatch
):
    _chips(monkeypatch, tmp_path, 4)
    _status(monkeypatch, tmp_path, "up", "gr00t", state="booting", optional=True)
    data = json.loads(Path(os.environ["FAKE_TACIT_STATUS"]).read_text())
    Path(os.environ["FAKE_TACIT_STATUS"]).write_text(json.dumps({**data, "degraded": True}))
    monkeypatch.setenv("COLUMNS", "120")
    result = runner.invoke(app, ["tacit", "status"])
    assert result.exit_code == 0, result.output
    assert "default · 3 of 4 groups ready · degraded" in result.output
    assert re.search(r"chip 3\s.*gr00t\s+booting \(optional\)", result.output)


def test_status_names_what_blocks_a_group(runner, tacit_bin, docker_bin, tmp_path, monkeypatch):
    _chips(monkeypatch, tmp_path, 4)
    _status(monkeypatch, tmp_path, "down", "llm", state="blocked",
            blocked_by="jashansinghTT/s2-pro-blackhole")
    monkeypatch.setenv("COLUMNS", "120")
    result = runner.invoke(app, ["tacit", "status"])
    assert result.exit_code == 0, result.output
    assert "not running (`tt launch tacit` starts it)" in result.output
    assert "blocked (by jashansinghTT/s2-pro-blackhole)" in result.output


def test_status_reports_a_tacit_that_cannot_answer_instead_of_failing(
    runner, tacit_bin, docker_bin, tmp_path, monkeypatch
):
    _chips(monkeypatch, tmp_path, 4)
    monkeypatch.setenv("FAKE_TACIT_EXIT", "1")
    result = runner.invoke(app, ["tacit", "status", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["status"] is None
    assert "forced failure" in data["status_error"]


def test_status_reports_a_tacit_that_hangs_instead_of_failing(
    runner, tacit_bin, docker_bin, tmp_path, monkeypatch
):
    _chips(monkeypatch, tmp_path, 4)
    monkeypatch.setattr(tacit_cmd, "STATUS_TIMEOUT_S", 0.5)
    monkeypatch.setenv("FAKE_TACIT_HANG", "5")
    result = runner.invoke(app, ["tacit", "status", "--json"])
    assert result.exit_code == 0, result.output
    data = json.loads(result.stdout)
    assert data["status"] is None and data["status_error"]
    assert data["chips"]["free"] == [0, 1, 2, 3]


# -- telemetry ---------------------------------------------------------------------------
def test_passthrough_paths_never_reach_telemetry(runner, tacit_bin, handoff, tmp_path, monkeypatch):
    """Telemetry records the command path and tt's own option names, never what is
    forwarded: a video path is the user's business."""
    log = tmp_path / "telemetry.jsonl"
    monkeypatch.delenv("TT_TELEMETRY_DISABLED", raising=False)
    monkeypatch.setenv("TT_TELEMETRY_LOG_FILE", str(log))
    runner.invoke(app, ["tacit", "skill", "ingest", "/home/someone/private/clip.mp4"])
    text = log.read_text()
    assert "private" not in text and "clip.mp4" not in text
    record = json.loads(text.splitlines()[0])
    assert record["properties"]["command"] == "tt tacit skill"
