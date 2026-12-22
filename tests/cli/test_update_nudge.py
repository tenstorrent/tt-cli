# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The update nudge (beta channel): the newest tested set in `tt update`, `tt update
--check`, `tt status`, and the question after a command.

tt-sw-manifest is a patched fetch, the tt release source is a local file, sysfs is a
made-up tree and the installer is the fake install.sh, which records its argv."""

from __future__ import annotations

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from tenstorrent import __version__, features
from tenstorrent.channel import Channel
from tenstorrent.cli import app
from tenstorrent.config.paths import get_paths
from tenstorrent.config.store import ConfigStore
from tenstorrent.errors import ExitCode
from tenstorrent.models.device import SystemSnapshot
from tenstorrent.selfupdate import check as C
from tenstorrent.selfupdate import layout as L
from tenstorrent.selfupdate import status as S
from tenstorrent.tools.manifest import (
    fetch_latest_golden,
    golden_cache_write,
    latest_usable,
)
from tenstorrent.tools.registry import ToolRegistry
from tenstorrent.tools.runner import Runner
from tenstorrent.tools.state import ToolState

# Canned sets, a made-up sysfs and the fake install.sh throughout: nothing here is
# meant for the real tools.
pytestmark = pytest.mark.fakes_only

NEWEST = "v99.0.0"
GOOD = {"kmd": "2.11.0", "firmware": "19.99.0", "smi": "9.9.0", "flash": "4.0.0", "installer": "3.6.0"}


def _json(result):
    return json.loads(result.output[result.output.index("{"):])


def _manifest():
    paths = get_paths()
    return ToolRegistry(paths, ConfigStore(paths)).manifest


def _state() -> C.UpdateState:
    return C.UpdateState(get_paths())


def _sysfs(tmp_path, *firmware: str, kmd: str = "2.11.0") -> None:
    """The driver's version files: one firmware version per chip."""
    for index, version in enumerate(firmware):
        chip = tmp_path / "sys" / "class" / "tenstorrent" / f"tenstorrent!{index}"
        chip.mkdir(parents=True, exist_ok=True)
        (chip / "tt_fw_bundle_ver").write_text(f"{version}\n")
    module = tmp_path / "sys" / "module" / "tenstorrent"
    module.mkdir(parents=True, exist_ok=True)
    (module / "version").write_text(f"{kmd}\n")


def _installed_as(monkeypatch, tmp_path, kind: str) -> None:
    """How tt itself is installed, which decides whether tt has a row of its own. The
    suite runs from a checkout on a laptop and from a pip install in CI."""
    layout = L.InstallLayout(kind, tmp_path, "uv", __version__, "python")
    monkeypatch.setattr(S, "detect_layout", lambda: layout)


@pytest.fixture(autouse=True)
def no_devices(monkeypatch):
    """`tt update` asks tt-smi what firmware the chips run before it flashes; these
    tests have no chips, so nothing needs the reset confirmation."""

    class Backend:
        def snapshot(self):
            return SystemSnapshot(devices=[])

    monkeypatch.setattr("tenstorrent.commands.update.get_device_backend", lambda appctx: Backend())


@pytest.fixture
def newest(monkeypatch, tmp_path, fakes_dir):
    """A machine on the set tt pins, with tt-sw-manifest offering a newer one. Returns
    what the fetch serves, so a test can change it or count the calls."""
    monkeypatch.delenv("TT_GOLDEN_PATH")
    monkeypatch.delenv(C.DISABLE_ENV)
    releases = tmp_path / "pypi.json"
    releases.write_text(json.dumps({"releases": {}}))
    monkeypatch.setenv(C.SOURCE_ENV, str(releases))
    served = {"spawns": [], "calls": 0, "error": None}
    monkeypatch.setattr(C, "spawn_check", lambda paths, **kw: served["spawns"].append(paths) or True)
    manifest = _manifest()
    pinned = json.loads((fakes_dir / "data" / "golden.json").read_text())
    golden_cache_write(get_paths(), manifest.golden_tag, pinned)
    served["pinned"] = manifest.golden_tag
    served["tag"] = NEWEST
    served["golden"] = {
        **pinned,
        "firmware": "19.99.0",
        "smi": "9.9.0",
        "installer": manifest.spec("tt-installer").golden_version,
    }

    def fetch(url, *, timeout=10):
        served["calls"] += 1
        if served["error"]:
            raise served["error"]
        return served["tag"], served["golden"]

    monkeypatch.setattr("tenstorrent.backends.installer.fetch_latest_golden", fetch)
    return served


@pytest.fixture
def behind(newest, tmp_path):
    """The last check found the firmware behind, and nobody has been told yet."""
    golden_cache_write(get_paths(), NEWEST, newest["golden"], file=get_paths().golden_latest_file)
    _sysfs(tmp_path, "19.15.0.0", "19.15.0.0")
    state = _state()
    state.record(latest=None, current=__version__)
    state.update(behind=True)
    return state


@pytest.fixture
def terminal(monkeypatch):
    """A person at a terminal. Returns the answers they will type, in order; None is
    someone who never answers."""
    answers: list[str | None] = []
    monkeypatch.setattr(C, "_interactive", lambda: True)
    monkeypatch.setattr(C, "_can_ask", lambda: True)
    monkeypatch.setattr(C, "_read_answer", lambda timeout=0: answers.pop(0))
    return answers


# -- which set tt may install ------------------------------------------------------------
@pytest.mark.parametrize(
    ("tag", "changes", "usable"),
    [
        (NEWEST, {}, True),
        (NEWEST, {"sfpi": "7.83.0", "hugepages": "1.4.1"}, True),
        ("v4.0.0", {}, False),  # not newer than the pin
        ("v3.0.0", {}, False),
        (NEWEST, {"installer": "3.7.0"}, False),  # validated with an installer tt does not run
        (NEWEST, {"installer": "soon"}, False),
        (NEWEST, {"firmware": ""}, False),
        (NEWEST, {"kmd": "2.11.0; rm -rf /"}, False),  # ends up on a sudo command line
        (NEWEST, {"sfpi": "$(id)"}, False),
        ("latest", {}, False),
    ],
)
def test_latest_usable(tag, changes, usable):
    golden = {**GOOD, **changes}
    assert latest_usable(tag, golden, pinned_tag="v4.0.0", installer_pin="3.6.3") is usable


def test_fetch_latest_golden_reads_the_tag_from_the_redirect():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/releases/latest/download/golden.json":
                self.send_response(302)
                self.send_header("Location", "/releases/download/v9.9.9/golden.json")
                self.end_headers()
                return
            body = json.dumps(GOOD).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}/releases"
    try:
        assert fetch_latest_golden(f"{base}/latest/download/golden.json") == ("v9.9.9", GOOD)
        with pytest.raises(ValueError):  # no redirect, so no tag: not a release asset
            fetch_latest_golden(f"{base}/download/v9.9.9/golden.json")
    finally:
        server.shutdown()


# -- tt update ---------------------------------------------------------------------------
def test_update_installs_the_newest_set(runner, newest, uv_bin, installer_bin):
    result = runner.invoke(app, ["update", "--json"])
    assert result.exit_code == 0, result.output
    payload = _json(result)
    assert payload["tested_set"] == NEWEST
    assert payload["firmware"] == "19.99.0"
    assert {item["name"]: item["target"] for item in payload["items"]}["tt-smi"] == "9.9.0"
    argv = installer_bin.read_text().split()
    # Still the release channel install.sh was cut with, with each newer version named.
    assert "--versions=release" in argv
    for option in ("--fw-version=19.99.0", "--smi-version=9.9.0", "--kmd-version=2.11.0",
                   "--flash-version=4.0.0", "--sfpi-version=7.71.0", "--systools-version=1.4.1"):
        assert option in argv
    assert any('"tt-smi==9.9.0"' in line for line in uv_bin.read_text().splitlines())


def test_update_runs_again_only_for_a_newer_set(runner, newest, uv_bin, installer_bin):
    assert runner.invoke(app, ["update", "--yes"]).exit_code == 0
    assert _state().load()["applied_set"] == NEWEST
    installer_bin.unlink()
    again = runner.invoke(app, ["update", "--yes"])
    assert again.exit_code == 0, again.output
    assert f"Already on tested set {NEWEST}: nothing to update." in again.output
    assert not installer_bin.exists()  # the installer did not run a second time
    assert _json(runner.invoke(app, ["update", "--yes", "--json"]))["result"]["installer_ran"] is False
    newest["tag"] = "v100.0.0"  # tt-sw-manifest publishes a newer set
    assert runner.invoke(app, ["update", "--yes"]).exit_code == 0
    assert installer_bin.exists() and _state().load()["applied_set"] == "v100.0.0"
    installer_bin.unlink()
    assert runner.invoke(app, ["update", "--yes", "--force"]).exit_code == 0
    assert installer_bin.exists()  # --force converges regardless


def test_update_stays_on_the_pinned_set_when_the_newest_needs_a_newer_tt(runner, newest, uv_bin, installer_bin):
    newest["golden"]["installer"] = "99.0.0"
    result = runner.invoke(app, ["update"])
    assert result.exit_code == 0, result.output
    assert f"Tested set {NEWEST} needs a newer tt" in result.output
    assert "-version=" not in installer_bin.read_text().replace("--python-version=", "")
    assert _manifest().golden_loaded_tag == newest["pinned"]


def test_a_set_this_tt_cannot_install_does_not_replace_one_it_can(runner, newest, uv_bin, installer_bin):
    assert runner.invoke(app, ["update", "--yes"]).exit_code == 0  # on v99 now
    newest["tag"], newest["golden"] = "v100.0.0", {**newest["golden"], "installer": "99.0.0", "smi": "9.9.9"}
    result = runner.invoke(app, ["update", "--check"])
    assert f"needs a newer tt, so this tt stays on {NEWEST}" in result.output
    assert _manifest().golden_loaded_tag == NEWEST  # not back on the pinned set
    assert f"Already on tested set {NEWEST}" in runner.invoke(app, ["update", "--yes"]).output


@pytest.mark.parametrize("pin", ["env", "stable"])
def test_the_pinned_set_stays_when_asked(runner, behind, monkeypatch, request, pin):
    """TT_NO_UPDATE_CHECK=1 (what Studio's units set) and the stable channel both keep
    `tt update` on the set tt shipped with, even when a newer one is already cached."""
    if pin == "env":
        monkeypatch.setenv(C.DISABLE_ENV, "1")
    else:
        request.getfixturevalue("stable_channel")
    payload = _json(runner.invoke(app, ["update", "--dry-run", "--json"]))
    assert payload["firmware"] == "19.15.0"
    assert behind and _manifest().golden_latest_url  # the newer set was there to take
    assert ("components" in payload) is (pin == "env")
    assert payload.get("tested_set") in (None, _manifest().golden_tag)


def test_a_failed_lookup_is_a_warning(runner, newest):
    newest["error"] = OSError("no route to host")
    result = runner.invoke(app, ["update", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "Could not look for a newer tested set" in result.output
    assert "Update plan" in result.output


def test_dry_run_json_keeps_every_field_and_adds_two(runner, monkeypatch):
    """Studio reads this document: nothing it has today may move."""
    after = _json(runner.invoke(app, ["update", "--dry-run", "--json"]))
    monkeypatch.setattr(features, "startup_channel", lambda: Channel.STABLE)
    before = _json(runner.invoke(app, ["update", "--dry-run", "--json"]))
    assert {key: after[key] for key in before} == before
    assert set(after) - set(before) == {"tested_set", "components"}


def test_update_asks_once_on_a_terminal(runner, uv_bin, installer_bin, monkeypatch):
    monkeypatch.setattr("tenstorrent.commands.update._stdin_is_interactive", lambda: True)
    declined = runner.invoke(app, ["update"], input="n\n")
    assert declined.exit_code == 0
    assert declined.output.count("Continue with tt update?") == 1
    assert not installer_bin.exists()  # nothing ran
    assert "Continue with tt update?" not in runner.invoke(app, ["update", "--yes"]).output
    assert installer_bin.exists()


def test_update_check_is_refused_on_the_stable_channel(runner, stable_channel):
    result = runner.invoke(app, ["update", "--check"])
    assert result.exit_code == ExitCode.USAGE
    assert "tt self update --channel beta" in result.output


# -- tt update --check and tt status -------------------------------------------------------
def test_update_check_looks_now_and_changes_nothing(runner, newest, tmp_path):
    _sysfs(tmp_path, "19.99.0.0", "19.15.0.0")
    ConfigStore(get_paths()).set(C.CONFIG_KEY, False)  # --check looks whatever this says
    result = runner.invoke(app, ["update", "--check", "--json"])
    assert result.exit_code == 0, result.output
    payload = _json(result)
    assert payload["behind"] is True and payload["tested_set"] == NEWEST
    assert payload["checked_at"] and payload["reminders"] == "off"
    rows = {row["component"]: row for row in payload["components"]}
    # The oldest chip decides; the driver matches the tested one.
    assert rows["firmware"] == {"component": "firmware", "installed": "19.15.0", "available": "19.99.0", "behind": True}
    assert rows["kmd"]["behind"] is False
    assert _state().load()["behind"] is True
    human = runner.invoke(app, ["update", "--check"]).output
    assert "1 component is behind. Run `tt update` to install." in human
    assert newest["calls"] == 2


@pytest.mark.parametrize("how", ["offline", "env", "unreachable"])
def test_update_check_fails_when_it_cannot_look(runner, newest, monkeypatch, how):
    argv = ["update", "--check"]
    if how == "offline":
        argv.insert(0, "--offline")
    elif how == "env":
        monkeypatch.setenv(C.DISABLE_ENV, "1")
    else:
        newest["error"] = OSError("no route to host")
    result = runner.invoke(app, argv)
    assert result.exit_code == ExitCode.OFFLINE
    assert "Could not check for updates." in result.output


def test_status_reads_what_is_recorded(runner, behind, newest, tmp_path, monkeypatch):
    _installed_as(monkeypatch, tmp_path, L.KIND_EDITABLE)
    tools = ToolState(get_paths())
    tools.record("tt-smi", version="6.6.0", path=tmp_path)  # installed by tt, older than 9.9.0
    result = runner.invoke(app, ["status", "--json"])
    assert result.exit_code == 0, result.output
    payload = _json(result)
    assert set(payload) == {"behind", "tested_set", "checked_at", "reminders", "components"}
    assert payload["reminders"] == "daily"
    assert {row["component"]: row["behind"] for row in payload["components"]} == {
        "firmware": True,
        "kmd": False,
        "tt-smi": True,
    }  # no row for tt-flash, which tt never installed, nor for tt in a checkout
    human = runner.invoke(app, ["status"]).output
    assert "Software status" in human and f"Tested set {NEWEST}" in human
    assert "2 components are behind." in human
    assert newest["calls"] == 0 and newest["spawns"] == []


def test_tt_has_a_row_where_tt_self_update_applies(runner, behind, terminal, monkeypatch, tmp_path):
    _installed_as(monkeypatch, tmp_path, L.KIND_UV_TOOL)
    behind.record(latest="99.0.0", current=__version__)
    rows = {row["component"]: row for row in _json(runner.invoke(app, ["status", "--json"]))["components"]}
    assert rows["tt"] == {"component": "tt", "installed": __version__, "available": "99.0.0", "behind": True}
    terminal += ["", ""]
    nudge = runner.invoke(app, ["config", "path"]).output
    assert f"Update available: tt {__version__} → 99.0.0, firmware 19.15.0 → 19.99.0" in nudge


def test_status_before_any_check(runner):
    human = runner.invoke(app, ["status"]).output
    assert "tt has not looked for updates yet." in human


# -- the nudge after a command -------------------------------------------------------------
def test_nudge_asks_and_remembers_how_often(runner, behind, terminal):
    terminal += ["n", "week"]
    result = runner.invoke(app, ["config", "path"])
    assert result.exit_code == 0
    assert "Update available: firmware 19.15.0 → 19.99.0" in result.output
    assert "Update now? [y/N]: " in result.output
    assert "How often should tt remind you? [daily/weekly/never] (daily): " in result.output
    assert "OK, weekly." in result.output
    assert ConfigStore(get_paths()).get(C.INTERVAL_KEY) == "weekly"
    # Told once: not on the next command, and not a day later either.
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output
    behind.update(notified_at=time.time() - C.INTERVALS_S["daily"])
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output
    # A week later it is back, and "how often" is not asked twice.
    behind.update(notified_at=time.time() - C.INTERVALS_S["weekly"])
    terminal += [""]
    again = runner.invoke(app, ["config", "path"]).output
    assert "Update now? [y/N]: " in again and "How often" not in again


def test_n_twice_does_not_mean_never(runner, behind, terminal):
    terminal += ["n", "n"]
    assert "OK," not in runner.invoke(app, ["config", "path"]).output
    assert ConfigStore(get_paths()).get(C.CONFIG_KEY) is True


def test_never_turns_the_reminders_off(runner, behind, terminal):
    terminal += ["", "never"]
    assert "OK, no more reminders." in runner.invoke(app, ["config", "path"]).output
    assert ConfigStore(get_paths()).get(C.CONFIG_KEY) is False
    behind.update(notified_at=0)
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output


def test_yes_hands_over_to_tt_update(runner, behind, terminal, monkeypatch):
    handed = []

    def exec_tty(self, argv, *, env=None):
        handed.append(list(argv))
        raise SystemExit(0)  # the real one replaces the process

    monkeypatch.setattr(Runner, "exec_tty", exec_tty)
    terminal += ["y"]
    result = runner.invoke(app, ["config", "path"])
    assert handed == [[sys.executable, "-m", "tenstorrent", "update"]]
    assert "How often" not in result.output


def test_no_answer_is_a_no(runner, behind, terminal):
    terminal += [None]
    result = runner.invoke(app, ["config", "path"])
    assert result.exit_code == 0
    assert "No answer, so not now." in result.output
    assert "How often" not in result.output
    assert "interval_asked" not in behind.load()


def test_an_answer_that_is_not_a_choice_is_asked_again_next_time(runner, behind, terminal):
    terminal += ["n", "fortnightly"]
    assert "OK," not in runner.invoke(app, ["config", "path"]).output
    assert "interval_asked" not in behind.load()


def test_without_a_terminal_to_answer_it_is_only_a_line(runner, behind, monkeypatch):
    monkeypatch.setattr(C, "_interactive", lambda: True)  # stderr is a terminal, stdin is not
    result = runner.invoke(app, ["config", "path"])
    assert "Update available: firmware 19.15.0 → 19.99.0" in result.output
    assert "Run `tt update` to install, or `tt status` for details." in result.output
    assert "Update now?" not in result.output


@pytest.mark.parametrize(
    "argv",
    [
        ["--json", "config", "path"],
        ["--quiet", "config", "path"],
        ["--offline", "config", "path"],
        ["config", "get", "no.such.key"],  # a command that failed
        ["status"],
    ],
)
def test_no_nudge_where_it_does_not_belong(runner, behind, terminal, argv):
    assert "Update available" not in runner.invoke(app, argv).output
    assert "notified_at" not in behind.load()


def test_no_nudge_when_nobody_is_watching_or_checks_are_off(runner, behind, terminal, monkeypatch):
    monkeypatch.setattr(C, "_interactive", lambda: False)
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output
    monkeypatch.setattr(C, "_interactive", lambda: True)
    ConfigStore(get_paths()).set(C.CONFIG_KEY, False)
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output


def test_nothing_is_said_once_the_machine_has_caught_up(runner, behind, terminal, tmp_path):
    _sysfs(tmp_path, "19.99.0.0", "19.99.0.0")  # updated since the check
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output
    assert behind.load()["behind"] is False


def test_the_stable_channel_has_no_nudge(runner, behind, terminal, stable_channel):
    assert "Update available" not in runner.invoke(app, ["config", "path"]).output


# -- the background check --------------------------------------------------------------------
def test_the_background_check_records_what_is_behind(runner, newest, tmp_path):
    _sysfs(tmp_path, "19.15.0.0")
    assert runner.invoke(app, ["self", "check-update"]).exit_code == 0
    assert newest["calls"] == 1
    assert _state().load()["behind"] is True
    assert _manifest().golden_loaded_tag == NEWEST


def test_a_stale_check_is_refreshed_in_the_background_once_per_interval(runner, newest):
    state = _state()
    week = C.INTERVALS_S["weekly"]
    state.record(latest=None, current=__version__, now=time.time() - week + 60)
    ConfigStore(get_paths()).set(C.INTERVAL_KEY, "weekly")
    runner.invoke(app, ["config", "path"])
    assert newest["spawns"] == []  # six days old is fresh for a weekly check
    state.record(latest=None, current=__version__, now=time.time() - week)
    runner.invoke(app, ["config", "path"])
    assert len(newest["spawns"]) == 1


def test_the_interval_accepts_only_daily_or_weekly(runner):
    assert runner.invoke(app, ["config", "set", "update.interval", "weekly"]).exit_code == 0
    assert C.check_interval(ConfigStore(get_paths())) == 7 * 24 * 60 * 60
    assert runner.invoke(app, ["config", "set", "update.interval", "monthly"]).exit_code == ExitCode.CONFIG
