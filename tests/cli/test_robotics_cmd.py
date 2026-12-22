# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt robotics` — a pass-through to TT-Robotics' own `tt-robotics` command: the
first-use install, the arguments and exit code, and the environment it gets."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tenstorrent.cli import app
from tenstorrent.commands import robotics as robotics_cmd
from tenstorrent.config.paths import get_paths
from tenstorrent.errors import ExitCode
from tenstorrent.tools.manifest import LocalManifestSource

FAKE_BIN = Path(__file__).parent.parent / "fakes" / "bin"

# Asserts on the fakes' recorded argv and environment.
pytestmark = pytest.mark.fakes_only


@pytest.fixture(autouse=True)
def handoff(monkeypatch):
    """Capture the exec_tty hand-off instead of replacing the test process.

    autouse, and deliberately so: every `tt robotics` ends in os.execvpe, so a test
    that reaches it without this replaces the *pytest* process.
    """
    recorded: dict = {}

    def fake_exec(file, argv, env):
        recorded["argv"] = argv
        recorded["env"] = env
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_exec)
    return recorded


@pytest.fixture(autouse=True)
def beta_channel(isolated_dirs):
    """`tt robotics` is a beta feature. This process mounts it (conftest puts the suite
    on the beta channel); the `tt` processes these tests start read the channel from
    the isolated config, so it says beta there too."""
    from tenstorrent.config.paths import get_paths
    from tenstorrent.config.store import ConfigStore

    ConfigStore(get_paths()).set("update.channel", "beta")


@pytest.fixture(autouse=True)
def no_robotics_env(monkeypatch):
    """The developer's own TT-Robotics variables and token must not decide what tt sets."""
    for name in ("TT_ROBOTICS_TT_MODEL", "TT_ROBOTICS_TT", "TT_ROBOTICS_FRONTEND", "HF_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def robotics_bin(monkeypatch, model_manager_bin) -> Path:
    """The fake tt-robotics, and the fake tt-model tt hands it."""
    fake = FAKE_BIN / "tt-robotics"
    monkeypatch.setenv("TT_TOOL_BIN_TT_ROBOTICS", str(fake))
    return fake


def _spec():
    return LocalManifestSource(get_paths()).load().spec("tt-robotics")


def _uv_calls(log: Path) -> list[list[str]]:
    return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []


# -- forwarding -------------------------------------------------------------------------
@pytest.mark.parametrize(
    "args",
    [
        ["serve", "changh95/GR00T-N1.6-3B-p150", "--yes", "--json"],
        ["--help"],
        ["check", "--help"],
        ["--version"],
        ["demo", "run", "--", "-v", "--json"],
        [],
    ],
    ids=["verb-and-flags", "help", "verb-help", "version", "double-dash", "bare"],
)
def test_every_argument_reaches_tt_robotics_unchanged(runner, robotics_bin, handoff, args):
    """tt parses nothing after `robotics`: --help is TT-Robotics' help, and `--` survives."""
    result = runner.invoke(app, ["robotics", *args])
    assert result.exit_code == 0, result.output
    assert handoff["argv"] == [str(robotics_bin), *args]
    assert "first use" not in result.output  # an override names the binary: nothing to install


def test_tt_help_lists_robotics_under_workloads(runner):
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    workloads = re.search(r"─ Workloads ─(.*?)╰", result.output, re.DOTALL)
    assert workloads and re.search(r"\brobotics\b", workloads.group(1)), result.output


def test_the_exit_code_and_stdout_are_tt_robotics_own(tmp_path, robotics_bin, uv_bin):
    """Through the real entry point: exec replaces tt, so nothing of tt's reaches
    stdout and tt-robotics' exit code is the command's."""
    env = {
        **os.environ,
        "FAKE_TT_ROBOTICS_EXIT": "7",
        "FAKE_TT_ROBOTICS_LOG": str(tmp_path / "tt-robotics.jsonl"),
    }
    proc = subprocess.run(
        [sys.executable, "-m", "tenstorrent", "robotics", "--version"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 7, proc.stderr
    assert proc.stdout == "tt-robotics 2.0.0b2\n"
    (call,) = [json.loads(line) for line in (tmp_path / "tt-robotics.jsonl").read_text().splitlines()]
    assert call["argv"] == ["--version"]
    assert call["env"]["TT_ROBOTICS_FRONTEND"] == "tt"
    assert not _uv_calls(uv_bin)  # both tools were already there: nothing installed


# -- completion -------------------------------------------------------------------------
FAKE_TT_ROBOTICS_CLI = """
import typer

app = typer.Typer(add_completion=False)
dataset = typer.Typer(help="Robot datasets.")
app.add_typer(dataset, name="dataset")


@app.command("serve", help="Serve a model on this box's chips.")
def serve(model: str = typer.Argument(None), stack: str = typer.Option(None, "--stack"),
          dry_run: bool = typer.Option(False, "--dry-run")):
    pass


@app.command("status", help="Every model this box serves.")
def status(json_out: bool = typer.Option(False, "--json")):
    pass


@dataset.command("validate", help="Check a dataset against a policy's spec.")
def validate(path: str):
    pass
"""


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ([""], ["serve", "status", "dataset"]),  # commands, then groups, as Typer lists them
        (["se"], ["serve"]),
        (["serve", "--"], ["--stack", "--dry-run", "--help"]),
        (["dataset", ""], ["validate"]),
        (["status", "--j"], ["--json"]),
    ],
)
def test_the_completion_script_reads_tt_robotics_command_tree(tmp_path, words, expected):
    """What tt runs with TT-Robotics' Python, here against a stand-in tt_robotics.cli
    on the same Typer: one `type<TAB>value<TAB>help` line per candidate."""
    package = tmp_path / "tt_robotics" / "cli"
    package.mkdir(parents=True)
    (package.parent / "__init__.py").write_text("")
    (package / "__init__.py").write_text(FAKE_TT_ROBOTICS_CLI)
    proc = subprocess.run(
        [sys.executable, "-c", robotics_cmd.COMPLETE, *words],
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(tmp_path)},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    rows = [line.split("\t") for line in proc.stdout.splitlines()]
    assert [value for _, value, _ in rows] == expected
    if words == ["se"]:
        assert rows == [["plain", "serve", "Serve a model on this box's chips."]]


@pytest.fixture
def robotics_venv(tmp_path, monkeypatch):
    """A TT-Robotics install whose Python is a stand-in: it answers the completion
    script with one row naming the words it was given."""
    bin_dir = tmp_path / "venv" / "bin"
    bin_dir.mkdir(parents=True)
    entry = bin_dir / "tt-robotics"
    entry.write_text("#!/bin/sh\n")
    entry.chmod(0o755)
    python = bin_dir / "python"
    python.write_text(
        "#!/bin/sh\n"
        '[ "$1 $2" = "-I -c" ] || exit 2\n'
        "shift 3\n"
        'printf "plain\\tserve\\tServe a model\\nfile\\tgot:%s\\t\\n" "$*"\n'
    )
    python.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_TT_ROBOTICS", str(entry))
    return python


def test_tab_after_tt_robotics_completes_tt_robotics_own_words(runner, robotics_venv):
    """Nate #16: pressing Tab after `tt robotics` offered nothing."""
    items = robotics_cmd.complete(["dataset", "validate"], "/da")
    assert [(i.type, i.value, i.help) for i in items] == [
        ("plain", "serve", "Serve a model"),
        ("file", "got:dataset validate /da", None),
    ]


def test_tab_completion_goes_through_tts_own_completion(tmp_path, robotics_venv):
    tt = robotics_cmd._tt_binary()
    proc = subprocess.run(
        [tt],
        capture_output=True,
        text=True,
        env={**os.environ, "_TT_COMPLETE": "complete_bash", "COMP_WORDS": "tt --json robotics serve x", "COMP_CWORD": "4"},
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["serve", "got:serve x"]


def test_tab_completion_never_installs_tt_robotics(runner, uv_bin, monkeypatch):
    monkeypatch.delenv("TT_TOOL_BIN_TT_ROBOTICS", raising=False)
    assert robotics_cmd.complete([], "se") == []
    assert not _uv_calls(uv_bin)


# -- tt's global flags ------------------------------------------------------------------
@pytest.mark.parametrize(
    ("args", "forwarded"),
    [
        (["status"], ["status", "--json"]),
        ([], ["--json"]),  # the first screen, as JSON
        (["list", "--json"], ["list", "--json"]),  # once, not twice
        (["demo", "run", "--", "-v"], ["demo", "run", "--json", "--", "-v"]),
        (["dataset", "validate", "/data/run1"], ["dataset", "validate", "/data/run1", "--json"]),
    ],
    ids=["verb", "first-screen", "already-there", "before-double-dash", "group-verb"],
)
def test_tts_json_reaches_tt_robotics(runner, robotics_bin, handoff, args, forwarded):
    """#177: `tt --json robotics status` printed the human table."""
    result = runner.invoke(app, ["--json", "robotics", *args])
    assert result.exit_code == 0, result.output
    assert handoff["argv"] == [str(robotics_bin), *forwarded]


def test_tts_offline_reaches_tt_robotics_and_the_tt_it_runs(runner, robotics_bin, handoff):
    """`tt --offline robotics list` listed from the network: TT-Robotics' own calls to
    tt and to the Hugging Face Hub now run offline too."""
    result = runner.invoke(app, ["--offline", "robotics", "list"])
    assert result.exit_code == 0, result.output
    assert handoff["argv"] == [str(robotics_bin), "list"]  # no verb but serve takes --offline
    assert handoff["env"]["TT_OFFLINE"] == "1"
    assert handoff["env"]["HF_HUB_OFFLINE"] == "1"


def test_tts_no_color_reaches_tt_robotics(runner, robotics_bin, handoff, monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    result = runner.invoke(app, ["--no-color", "robotics", "status"])
    assert result.exit_code == 0, result.output
    assert handoff["env"]["NO_COLOR"] == "1"


@pytest.mark.parametrize("flag", ["--verbose", "-v", "--no-pager"])
def test_flags_about_tts_own_output_change_nothing_tt_robotics_gets(
    runner, robotics_bin, handoff, flag, monkeypatch
):
    for name in ("TT_OFFLINE", "HF_HUB_OFFLINE", "NO_COLOR"):
        monkeypatch.delenv(name, raising=False)
    result = runner.invoke(app, [flag, "robotics", "status"])
    assert result.exit_code == 0, result.output
    assert handoff["argv"] == [str(robotics_bin), "status"]
    assert not {"TT_OFFLINE", "HF_HUB_OFFLINE", "NO_COLOR"} & set(handoff["env"])


@pytest.mark.parametrize("flag", ["--quiet", "-q"])
def test_tts_quiet_is_refused_with_where_to_go(runner, robotics_bin, handoff, uv_bin, flag):
    """TT-Robotics has no quiet mode: -q used to be dropped and the table printed."""
    result = runner.invoke(app, [flag, "robotics", "status"])
    assert result.exit_code == ExitCode.USAGE, result.output
    assert "TT-Robotics has no quiet mode" in result.output
    assert "tt robotics status" in result.output
    assert "--json" in result.output
    assert not handoff
    assert not _uv_calls(uv_bin)  # refused before anything was installed


@pytest.mark.parametrize(("value", "offline"), [("1", True), ("true", True), ("0", False)])
def test_tt_offline_in_the_environment_is_tts_offline_flag(
    runner, handoff, uv_bin, model_manager_bin, monkeypatch, value, offline
):
    """TT_OFFLINE is how `tt --offline robotics …` reaches the tt commands
    TT-Robotics runs, so every tt has to read it as --offline."""
    monkeypatch.setenv("TT_OFFLINE", value)
    result = runner.invoke(app, ["robotics", "list"])
    assert result.exit_code == 0, result.output
    (install,) = _uv_calls(uv_bin)
    assert ("--offline" in install) is offline


def test_global_flags_through_the_real_entry_point(tmp_path, robotics_bin, uv_bin):
    log = tmp_path / "tt-robotics.jsonl"
    env = {**os.environ, "FAKE_TT_ROBOTICS_LOG": str(log)}
    env.pop("TT_OFFLINE", None)
    proc = subprocess.run(
        [sys.executable, "-m", "tenstorrent", "--json", "--offline", "robotics", "status"],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    (call,) = [json.loads(line) for line in log.read_text().splitlines()]
    assert call["argv"] == ["status", "--json"]
    assert call["env"]["TT_OFFLINE"] == "1"


# -- the install ------------------------------------------------------------------------
def test_tt_robotics_is_a_lazy_uv_tool_pinned_to_a_release_commit():
    spec = _spec()
    assert spec.kind == "uv-tool"
    assert spec.lazy  # `tt update` does not fetch it for people who never run it
    assert spec.package == "tt-robotics[robot]"
    assert spec.bin_name == "tt-robotics"
    assert spec.python == "3.12"
    assert re.fullmatch(r"[0-9a-f]{40}", spec.golden_version)


def test_first_use_installs_tt_robotics_at_its_pin_then_runs_it(
    runner, handoff, uv_bin, model_manager_bin
):
    spec = _spec()
    result = runner.invoke(app, ["robotics", "list", "--json"])
    assert result.exit_code == 0, result.output
    (install,) = _uv_calls(uv_bin)
    assert install[:3] == ["tool", "install", f"tt-robotics[robot] @ git+{spec.repo}@{spec.golden_version}"]
    assert install[install.index("--python") + 1] == "3.12"
    installed = get_paths().tool_bin_dir / "tt-robotics"
    assert handoff["argv"] == [str(installed), "list", "--json"]
    # The wait is announced, not a silent pause before the first help.
    assert "Installing TT-Robotics for its first use" in result.output

    # The second use finds it at the pin and installs nothing, silently.
    handoff.clear()
    result = runner.invoke(app, ["robotics", "status"])
    assert result.exit_code == 0, result.output
    assert len(_uv_calls(uv_bin)) == 1
    assert handoff["argv"] == [str(installed), "status"]
    assert "first use" not in result.output


def test_offline_without_tt_robotics_is_tts_short_offline_error(
    runner, handoff, uv_bin, model_manager_bin, monkeypatch
):
    """#177: `tt --offline robotics --version` before the first install showed uv's
    raw box ("Remote Git fetches are not allowed…"), its log line twice, exit 5."""
    monkeypatch.setenv("FAKE_UV_FAIL", "offline")
    result = runner.invoke(app, ["--offline", "robotics", "--version"])
    assert result.exit_code == ExitCode.OFFLINE, result.output
    assert "TT-Robotics is not installed yet, and installing it needs the network once" in result.output
    assert "Run tt robotics --version once without --offline" in result.output
    assert "Remote Git fetches" not in result.output  # uv's words stay in the log
    assert result.output.count("Full output") == 1
    assert not handoff


def test_offline_runs_an_installed_tt_robotics_at_another_pin(
    runner, handoff, uv_bin, model_manager_bin, stale_uv_tool
):
    """Offline after a pin change, the installed TT-Robotics takes the call rather
    than an install that cannot reach the network (and a "not installed" error)."""
    stale_uv_tool("tt-robotics")
    result = runner.invoke(app, ["--offline", "robotics", "status"])
    assert result.exit_code == 0, result.output
    assert handoff["argv"] == [str(get_paths().tool_bin_dir / "tt-robotics"), "status"]
    assert "Offline: running the installed TT-Robotics" in result.output
    assert "first use" not in result.output
    assert not _uv_calls(uv_bin)


def test_offline_asks_uv_to_install_offline(runner, handoff, uv_bin, model_manager_bin):
    result = runner.invoke(app, ["--offline", "robotics", "list"])
    assert result.exit_code == 0, result.output
    (install,) = _uv_calls(uv_bin)
    assert "--offline" in install


def test_offline_with_tt_model_at_another_pin_says_the_installed_one_is_unchanged(
    runner, handoff, robotics_bin, uv_bin, stale_uv_tool, monkeypatch
):
    """#177 review: offline after tt-model's pin moved, `tt robotics serve` said
    "tt-model is not installed here", though the installed one was there, untouched."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL")  # tt's own tt-model, recorded at 0000000
    stale_uv_tool("tt-model")
    monkeypatch.setenv("FAKE_UV_FAIL", "offline")
    result = runner.invoke(app, ["--offline", "robotics", "serve", "pi0"])
    assert result.exit_code == ExitCode.OFFLINE, result.output
    pin = LocalManifestSource(get_paths()).load().spec("tt-model").golden_version[:7]
    text = " ".join(result.output.replace("│", " ").split())  # the card's text, unwrapped
    assert (
        f"tt-model {pin} is not in the local cache, and --offline forbids downloading it; "
        "the installed 0000000 is unchanged."
    ) in text
    assert "Run the command once without --offline to update it." in text
    assert "not installed" not in text
    assert not handoff


@pytest.mark.parametrize(
    "args", [["demo", "recipes"], ["demo", "status", "--json"], ["demo", "vision"]]
)
def test_offline_with_tt_model_at_another_pin_runs_a_demo_verb_that_only_reads(
    runner, handoff, robotics_bin, uv_bin, stale_uv_tool, monkeypatch, args
):
    """e2e on QB2: after tt-model's pin moved, `tt --offline robotics demo recipes`
    ended in tt-model's [OFFLINE] card (exit 8) while `tt --offline robotics list`
    worked. Listing the recipes never runs tt-model, so it must not need the new pin."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL")  # tt's own tt-model, recorded at 0000000
    stale_uv_tool("tt-model")
    monkeypatch.setenv("FAKE_UV_FAIL", "offline")
    result = runner.invoke(app, ["--offline", "robotics", *args])
    assert result.exit_code == 0, result.output
    assert handoff["argv"][1:] == args
    assert "TT_ROBOTICS_TT_MODEL" not in handoff["env"]
    assert not _uv_calls(uv_bin)  # tt-model was neither updated nor tried


def _wait_for(condition, what: str, timeout: float = 30) -> None:
    import time

    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            raise AssertionError(f"timed out waiting for {what}")
        time.sleep(0.05)


@pytest.mark.parametrize("second_pin", ["same", "other"])
def test_a_call_that_waited_for_another_install_runs_it_instead_of_installing_again(
    tmp_path, uv_bin, model_manager_bin, second_pin
):
    """qa F14: two `tt robotics` at once while TT-Robotics installs, also from two tt
    builds with different pins (one replacing the other). The one that waited runs
    what the other installed; a second `uv tool install --force` would delete the venv
    the first one is about to run, and uv failed on it ('Directory not empty')."""
    from importlib import resources

    gate = tmp_path / "uv-may-finish"
    env = {**os.environ, "FAKE_UV_GATE": str(gate)}
    second_env = dict(env)
    if second_pin == "other":
        supplement = tmp_path / "supplement.toml"
        bundled = (resources.files("tenstorrent.tools") / "supplement.toml").read_text()
        supplement.write_text(bundled.replace(_spec().golden_version, "0" * 40))
        second_env["TT_MANIFEST_PATH"] = str(supplement)
    argv = [sys.executable, "-m", "tenstorrent", "robotics", "--version"]
    out = {name: tmp_path / f"{name}.out" for name in ("first", "second")}

    with open(out["first"], "w") as first_out:
        first = subprocess.Popen(argv, env=env, stdout=first_out, stderr=subprocess.STDOUT)
    _wait_for(lambda: _uv_calls(uv_bin), "the first tt to start installing")
    with open(out["second"], "w") as second_out:
        second = subprocess.Popen(
            argv, env=second_env, stdout=second_out, stderr=subprocess.STDOUT
        )
    _wait_for(
        lambda: "Waiting for another tt command" in out["second"].read_text(),
        "the second tt to wait for the first install",
    )
    gate.touch()

    assert first.wait(timeout=60) == 0, out["first"].read_text()
    assert second.wait(timeout=60) == 0, out["second"].read_text()
    assert len(_uv_calls(uv_bin)) == 1, _uv_calls(uv_bin)  # installed once, not forced twice
    assert "fake tt-robotics" in out["second"].read_text()  # it ran what the first installed


def test_a_pin_change_does_not_reinstall_tt_robotics_under_a_running_one(
    runner, handoff, uv_bin, model_manager_bin, stale_uv_tool, running_from_venv
):
    """Nate #14: with the web app or a training run going, a `tt` with a new
    TT-Robotics pin ran `uv tool install --force` over the venv they run from. The
    call now runs the installed TT-Robotics and says why; the pin installs on the
    first call after the running one stops."""
    venv = stale_uv_tool("tt-robotics")  # installed at an older pin
    installed = get_paths().tool_bin_dir / "tt-robotics"
    app_process = running_from_venv(venv)  # e.g. `tt robotics ui`

    result = runner.invoke(app, ["robotics", "status"])
    assert result.exit_code == 0, result.output
    assert not _uv_calls(uv_bin)
    assert handoff["argv"] == [str(installed), "status"]
    assert f"tt-robotics is in use (pid {app_process.pid}" in result.output
    assert "the update waits until it stops" in result.output
    assert "first use" not in result.output  # nothing is being installed

    app_process.kill()
    app_process.wait()
    handoff.clear()
    result = runner.invoke(app, ["robotics", "status"])
    assert result.exit_code == 0, result.output
    (install,) = _uv_calls(uv_bin)
    assert install[2].endswith(f"@{_spec().golden_version}")
    assert handoff["argv"] == [str(installed), "status"]


def test_a_failed_install_ends_in_a_failure_card_and_runs_nothing(
    runner, handoff, uv_bin, model_manager_bin, monkeypatch
):
    monkeypatch.setenv("FAKE_UV_FAIL", "1")
    result = runner.invoke(app, ["robotics", "list"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "tt-robotics" in result.output
    assert not handoff


@pytest.mark.fakes_only
def test_an_update_that_fails_runs_the_installed_tt_robotics(
    runner, handoff, uv_bin, model_manager_bin, stale_uv_tool, monkeypatch
):
    """e2e-new-2: with TT-Robotics installed and tt's pin moved to a commit that does
    not build, `tt robotics status` deleted the working install and ended in uv's
    build traceback, under "Installing TT-Robotics for its first use". The installed
    one stays and takes the call, with one warning that says why and where the log is;
    the next call tries the pin again."""
    stale_uv_tool("tt-robotics")
    monkeypatch.setenv("FAKE_UV_FAIL", "build")
    installed = get_paths().tool_bin_dir / "tt-robotics"
    pin = _spec().golden_version[:7]
    for attempt in (1, 2):
        handoff.clear()
        result = runner.invoke(app, ["robotics", "status"])
        assert result.exit_code == 0, result.output
        assert len(_uv_calls(uv_bin)) == attempt
        assert handoff["argv"] == [str(installed), "status"]
        text = " ".join(result.output.split())
        assert f"Updating TT-Robotics 0000000 to {pin}, this tt's pin" in text
        assert (
            f"warning: tt-robotics {pin} did not install; the installed 0000000 is "
            f"unchanged. Running 0000000 for this call; the next one tries {pin} again. "
            "Full output: "
        ) in text
        assert "first use" not in text
        assert "Traceback" not in text  # uv's words stay in the log
        assert installed.read_text() == "#!/bin/sh\necho fake tt-robotics\n"


def test_a_first_install_whose_build_fails_ends_in_a_failure_card(
    runner, handoff, uv_bin, model_manager_bin, monkeypatch
):
    """Nothing installed to fall back on: the failure is the card, offline too, and
    it is not called a download --offline forbade."""
    monkeypatch.setenv("FAKE_UV_FAIL", "build")
    for flags in ([], ["--offline"]):
        result = runner.invoke(app, [*flags, "robotics", "status"])
        assert result.exit_code == ExitCode.TOOL_FAILED, result.output
        assert "uv (installing tt-robotics) exited with status 1." in result.output
        assert "Installing TT-Robotics for its first use" in result.output
        assert "--offline forbids" not in result.output
        assert "needs the network" not in result.output
        assert not handoff


# -- the environment --------------------------------------------------------------------
def test_tt_robotics_gets_tts_own_pieces(runner, robotics_bin, handoff, tmp_path):
    hf_home = Path(os.environ["HF_HOME"])  # isolated per test
    hf_home.mkdir(parents=True, exist_ok=True)
    (hf_home / "token").write_text("hf_from_the_login_store\n")
    result = runner.invoke(app, ["robotics", "serve", "--stack", "reference"])
    assert result.exit_code == 0, result.output
    env = handoff["env"]
    assert env["TT_ROBOTICS_TT_MODEL"] == os.environ["TT_TOOL_BIN_TT_MODEL"]
    assert env["TT_ROBOTICS_TT"] == robotics_cmd._tt_binary()
    assert Path(env["TT_ROBOTICS_TT"]).name == "tt"
    assert env["TT_ROBOTICS_FRONTEND"] == "tt"
    assert env["HF_HOME"] == str(hf_home)
    assert env["HF_TOKEN"] == "hf_from_the_login_store"


@pytest.mark.parametrize(
    "args",
    [["--help"], ["--version"], ["serve", "--help"], [], ["list"], ["status", "--json"], ["check"]],
    ids=lambda args: " ".join(args) or "first-screen",
)
def test_the_token_from_the_login_store_goes_only_to_calls_that_start_models(
    runner, robotics_bin, handoff, args
):
    """#177 / Nate #16: the token was put in the child's environment on every call,
    `--help` included. Only a call that may start models (whose containers tt-model
    starts with the token from its own environment) is given it."""
    hf_home = Path(os.environ["HF_HOME"])
    hf_home.mkdir(parents=True, exist_ok=True)
    (hf_home / "token").write_text("hf_from_the_login_store\n")
    result = runner.invoke(app, ["robotics", *args])
    assert result.exit_code == 0, result.output
    assert "HF_TOKEN" not in handoff["env"]
    assert handoff["env"]["HF_HOME"] == str(hf_home)  # where huggingface_hub finds this one

    handoff.clear()
    result = runner.invoke(app, ["robotics", "demo", "up"])
    assert result.exit_code == 0, result.output
    assert handoff["env"]["HF_TOKEN"] == "hf_from_the_login_store"


def test_the_token_tt_model_login_keeps_in_tt_secrets_goes_to_calls_that_start_models(
    runner, robotics_bin, handoff, monkeypatch
):
    """#174 keeps the token in tt secrets, which huggingface_hub does not read: a stack
    call is given it, and a read-only call still is not."""
    monkeypatch.setattr(
        "tenstorrent.modelhub.hub.stored_hf_token", lambda config: "hf_from_tt_secrets"
    )
    result = runner.invoke(app, ["robotics", "serve", "--stack", "reference"])
    assert result.exit_code == 0, result.output
    assert handoff["env"]["HF_TOKEN"] == "hf_from_tt_secrets"

    handoff.clear()
    result = runner.invoke(app, ["robotics", "list"])
    assert result.exit_code == 0, result.output
    assert "HF_TOKEN" not in handoff["env"]


def test_hf_home_is_the_cache_tt_serve_uses(runner, robotics_bin, handoff, tmp_path, monkeypatch):
    """A stack TT-Robotics serves and a model `tt serve` serves share one copy of the
    weights: tt's configured cache wins over an exported HF_HOME, as for tt-model."""
    monkeypatch.setenv("HF_HOME", str(tmp_path / "exported"))
    configured = tmp_path / "configured-cache"
    result = runner.invoke(app, ["config", "set", "paths.hf_model_cache_directory", str(configured)])
    assert result.exit_code == 0, result.output
    result = runner.invoke(app, ["robotics", "list"])
    assert result.exit_code == 0, result.output
    assert handoff["env"]["HF_HOME"] == str(configured)


def test_tts_pinned_tt_model_is_installed_rather_than_the_one_on_path(
    runner, robotics_bin, handoff, uv_bin, monkeypatch
):
    """The v2 lesson: given only what was on PATH, the reference app found a
    tt-model that could not serve its stack."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL")
    result = runner.invoke(app, ["robotics", "serve", "--stack", "stacks/reference.yaml"])
    assert result.exit_code == 0, result.output
    (install,) = _uv_calls(uv_bin)
    assert install[2].startswith("tt-model @ git+")
    assert handoff["env"]["TT_ROBOTICS_TT_MODEL"] == str(get_paths().tool_bin_dir / "tt-model")


@pytest.mark.parametrize(
    "args",
    [
        ["--help"],
        ["-h"],
        ["--version"],
        ["-V"],
        [],
        ["serve", "--help"],
        ["demo", "up", "-h"],
        ["list"],
        ["status", "--json"],
        ["spec", "xvla-base-p150"],
        ["check"],
        ["bench", "-n", "20"],
        ["logs", "xvla-base-p150"],
        ["dataset", "validate", "/data/run1"],
        ["sim"],
        ["home"],
        ["--json"],
        ["demo"],
        ["demo", "recipes"],
        ["demo", "status", "--recipe", "default", "--json"],
        ["demo", "open"],
        ["demo", "jobs", "--limit", "5"],
        ["demo", "skill"],
        ["demo", "skill", "list"],
        ["demo", "skill", "show", "sk_1"],
        ["demo", "lesson", "show", "sk_1", "--lang", "es"],
        ["demo", "audit", "show", "sk_1"],
        ["demo", "dataset", "inspect", "ds_1"],
        ["demo", "vision"],  # each group alone is its help
        ["demo", "task"],
        ["demo", "sim"],
        ["recipes"],  # demo recipes' old top-level name
        ["vision"],  # the old top-level name of demo's group, alone
        ["task"],
    ],
    ids=lambda args: " ".join(args) or "first-screen",
)
def test_help_and_verbs_that_only_read_never_need_tt_model(
    runner, robotics_bin, handoff, uv_bin, monkeypatch, args
):
    """Nate #13: `tt robotics --help` failed when tt-model could not be installed
    (offline, no Python 3.10), though TT-Robotics itself was there. Only a verb that
    starts or stops models needs tt-model; the rest never install it or fail on it."""
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL")
    monkeypatch.setenv("FAKE_UV_FAIL", "1")  # installing tt-model would fail
    result = runner.invoke(app, ["robotics", *args])
    assert result.exit_code == 0, result.output
    assert handoff["argv"][1:] == args
    assert not _uv_calls(uv_bin)  # tt-model was neither installed nor tried
    assert "TT_ROBOTICS_TT_MODEL" not in handoff["env"]


@pytest.mark.parametrize(
    "args",
    [
        ["serve", "changh95/xvla-base-p150"],
        ["serve", "--stack", "reference"],
        ["stop", "--stack", "reference"],
        ["demo", "up"],
        ["demo", "up", "--recipe", "status"],
        ["demo", "down"],
        ["demo", "serve"],
        ["demo", "vision", "build"],
        ["demo", "skill", "process", "sk_1"],
        ["demo", "a-verb-added-later"],
        ["demo", "--", "up"],  # click runs it as `demo up`
        ["demo", "skill", "--", "process", "sk_1"],
        ["--", "serve"],
        ["up"],  # demo up's old top-level name
        ["ui"],
        ["train", "g1-walk", "--chips", "2", "--take-chips"],
        ["finetune", "--dataset", "/data/run1"],
        ["a-verb-added-later"],
    ],
    ids=lambda args: " ".join(args),
)
def test_verbs_that_may_start_or_stop_models_get_tts_tt_model(
    runner, robotics_bin, handoff, args
):
    result = runner.invoke(app, ["robotics", *args])
    assert result.exit_code == 0, result.output
    assert handoff["env"]["TT_ROBOTICS_TT_MODEL"] == os.environ["TT_TOOL_BIN_TT_MODEL"]


def test_a_verb_that_needs_tt_model_fails_when_it_cannot_be_installed(
    runner, robotics_bin, handoff, uv_bin, monkeypatch
):
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL")
    monkeypatch.setenv("FAKE_UV_FAIL", "1")
    result = runner.invoke(app, ["robotics", "demo", "up"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    assert "tt-model" in result.output
    assert not handoff  # nothing ran without the tt-model it needs


@pytest.mark.parametrize(
    ("args", "starts"),
    [
        ([], False),
        (["--json"], False),
        (["--version", "serve"], False),  # the version is printed; serve never runs
        (["serve", "--version"], True),  # not a serve option: TT-Robotics says so
        (["serve", "x", "--", "--help"], True),  # after --, --help is serve's argument
        (["demo", "run", "--", "-h"], True),
        (["demo", "run", "-h", "--", "x"], False),
        (["list", "--json"], False),
        (["--json", "status"], False),
        (["stop", "xvla-base-p150"], True),
        (["demo"], False),  # its help
        (["demo", "status", "--recipe", "up"], False),
        (["demo", "up", "--recipe", "status"], True),
        (["demo", "lesson"], False),  # the group's help
        (["demo", "vision"], False),
        (["demo", "task"], False),
        (["demo", "sim"], False),
        (["vision"], False),  # the old top-level name of demo's group
        (["task"], False),
        (["demo", "vision", "build"], True),
        (["demo", "sim", "serve"], True),
        (["demo", "--", "up"], True),  # click runs `demo up`
        (["demo", "--", "recipes"], True),  # past the `--`: not read, so assumed
        (["demo", "skill", "--", "process", "sk_1"], True),
        (["--", "serve"], True),
        (["demo", "--"], False),  # nothing after it: `demo` alone
        (["demo", "skill", "show", "--", "sk_1"], False),
        (["dataset", "--", "validate", "/data/run1"], False),
        (["demo", "lesson", "list", "--json"], False),
        (["demo", "skill", "ingest", "video.mp4"], True),
        (["jobs"], False),  # demo jobs' old top-level name
        (["demo", "recipes", "--", "-h"], False),
    ],
)
def test_which_calls_start_models(args, starts):
    assert robotics_cmd._starts_models(args) is starts


def test_values_the_user_exported_win_and_install_nothing(
    runner, robotics_bin, handoff, uv_bin, monkeypatch
):
    monkeypatch.delenv("TT_TOOL_BIN_TT_MODEL")
    monkeypatch.setenv("TT_ROBOTICS_TT_MODEL", "/opt/tt-model/bin/tt-model")
    monkeypatch.setenv("TT_ROBOTICS_FRONTEND", "tt-robotics")
    monkeypatch.setenv("HF_TOKEN", "hf_exported")
    result = runner.invoke(app, ["robotics", "list"])
    assert result.exit_code == 0, result.output
    env = handoff["env"]
    assert env["TT_ROBOTICS_TT_MODEL"] == "/opt/tt-model/bin/tt-model"
    assert env["TT_ROBOTICS_FRONTEND"] == "tt-robotics"
    assert env["HF_TOKEN"] == "hf_exported"
    assert not _uv_calls(uv_bin)  # no tt-model install for a value the user chose
