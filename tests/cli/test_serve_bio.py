# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt serve <bio model>`: tt-bio's controller as a served model.

The controller here is the fake tt-bio in its FAKE_TT_BIO_SERVE mode: a real
process in a session of its own, listening on a real port, so what is tested is
what happens on a box — that it outlives the command that started it, that
`tt model ps` finds it, that `tt model stop` takes it and its group down, and
that a record left behind by a dead one is not believed.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import time
from pathlib import Path

import pytest

from tenstorrent.backends.bio import catalogue as bio
from tenstorrent.backends.bio import serving
from tenstorrent.cli import app
from tenstorrent.config.paths import Paths
from tenstorrent.errors import ExitCode


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(autouse=True)
def wide_terminal(monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")


@pytest.fixture
def paths(isolated_dirs) -> Paths:
    return Paths(
        config_dir=Path(os.environ["TT_CONFIG_DIR"]),
        data_dir=Path(os.environ["TT_DATA_DIR"]),
        cache_dir=Path(os.environ["TT_CACHE_DIR"]),
    )


@pytest.fixture
def box(bio_bin, bio_docker, bio_chips, bio_handoff, monkeypatch, paths):
    """A four-chip box with nothing running, and a tt-bio whose `controller`
    listens. Whatever a test starts is stopped when it ends, passed or not."""
    bio_chips(4)
    monkeypatch.setenv("FAKE_TT_BIO_SERVE", "1")
    port = _free_port()
    yield port
    for left in serving.all_running(paths):
        serving.stop(paths, left, timeout_s=5)


def _one(paths):
    """The only controller running, or None. Most tests here start one."""
    found = serving.all_running(paths)
    assert len(found) <= 1, found
    return found[0] if found else None


def _said(result) -> str:
    """The output as one line, without the error card's borders: a sentence that
    wrapped inside the card reads the same as one that did not."""
    return " ".join(result.output.replace("│", " ").split())


def _serve(runner, port, *args):
    return runner.invoke(app, ["serve", "boltz2", "--port", str(port), *args])


# -- starting it ------------------------------------------------------------------------
def test_serve_starts_the_controller_on_one_free_chip(runner, box, paths, bio_bin):
    """One chip unless asked for more, as a catalogue model gets on a multi-chip
    box. tt-bio's own default is every chip on the machine."""
    result = _serve(runner, box)
    assert result.exit_code == 0, result.output
    controller = _one(paths)
    assert controller is not None and controller.model == "boltz2"
    assert controller.chips == [0]
    assert serving.healthy(controller.url)
    # What tt-bio was handed: tt's port, the chip named in the controller's own
    # spelling (tt-bio reads a bare count as the first N chips, held or not), and
    # the grant that keeps it there.
    call = [json.loads(line) for line in bio_bin.read_text().splitlines()][-1]
    assert call["argv"][:3] == ["controller", "--port", str(box)]
    assert call["argv"][-2:] == ["--device_ids", "0"]
    assert call["lease_cards"] == "0"


def test_the_one_chip_is_a_free_one(runner, box, paths, bio_docker, bio_container_on):
    bio_docker(bio_container_on(0))
    result = _serve(runner, box)
    assert result.exit_code == 0, result.output
    assert _one(paths).chips == [1]


def test_serve_says_how_to_send_it_work(runner, box):
    said = _said(_serve(runner, box))
    url = f"http://127.0.0.1:{box}"
    assert f"boltz2 is served by tt-bio's controller at {url} on chip 0." in said
    assert f"tt bio predict <input.yaml> --model boltz2 --controller {url}" in said
    assert "tt model stop boltz2" in said


def test_it_outlives_the_command_that_started_it(runner, box, paths):
    """The whole point of serving: the command returns and the server stays."""
    _serve(runner, box)
    controller = _one(paths)
    # A session of its own, so a Ctrl-C at the terminal that ran `tt serve` is not
    # delivered to it.
    assert os.getsid(controller.pid) == controller.pid != os.getsid(0)


def test_the_chips_can_be_chosen(runner, box, paths):
    result = _serve(runner, box, "--", "--device_ids", "1,2")
    assert result.exit_code == 0, result.output
    assert _one(paths).chips == [1, 2]


@pytest.mark.parametrize(
    "device, chips",
    [("p150", [0]), ("p100", [0]), ("p300", [0, 1]), ("p300x2", [0, 1, 2, 3]), ("P150", [0])],
)
def test_device_sizes_the_server_as_it_does_for_any_model(runner, box, paths, device, chips):
    """`--device` is a board configuration everywhere in `tt serve`. For a tt-bio
    model it is how many chips, and tt picks which."""
    result = _serve(runner, box, "--device", device)
    assert result.exit_code == 0, result.output
    assert _one(paths).chips == chips


def test_device_takes_free_chips_not_the_first_ones(
    runner, box, paths, bio_docker, bio_container_on
):
    bio_docker(bio_container_on(0))
    result = _serve(runner, box, "--device", "p300")
    assert result.exit_code == 0, result.output
    assert _one(paths).chips == [1, 2]


def test_device_is_refused_when_too_few_chips_are_free(
    runner, box, paths, bio_docker, bio_container_on
):
    """A run takes what is free and says so. A server someone asked to be four
    chips is not quietly made of three."""
    bio_docker(bio_container_on(2))
    result = _serve(runner, box, "--device", "p300x2")
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _said(result)
    assert "--device p300x2 needs 4 chips, and 3 are free" in said
    assert "tt serve boltz2 -- --device_ids 0,1,3" in said
    assert _one(paths) is None


@pytest.mark.parametrize(
    "args, said",
    [
        (["--device", "p150x8"], "--device p150x8 is 8 chips, and this machine has 4"),
        (["--device", "e150"], "boltz2 does not run on e150"),
        (["--device", "p250"], "boltz2 does not run on p250"),
        (
            ["--device", "p150", "--", "--device_ids", "2"],
            "--device and --device_ids both say which chips",
        ),
        (
            ["--device", "p150", "--", "--num_devices", "2"],
            "--device and --num_devices both say which chips",
        ),
    ],
)
def test_a_device_that_cannot_be_honoured_is_refused(runner, box, paths, args, said):
    result = _serve(runner, box, *args)
    assert result.exit_code == ExitCode.USAGE
    assert said in _said(result)
    assert _one(paths) is None


def test_dry_run_says_how_many_chips_a_device_is(runner, box):
    said = _said(_serve(runner, box, "--device", "p300", "--dry-run"))
    assert "2 free chips, tt's choice (--device p300)" in said


def test_dry_run_says_the_default_is_one_chip_and_how_to_get_more(runner, box):
    said = _said(_serve(runner, box, "--dry-run"))
    assert "one free chip, tt's choice (--device p300x2 for more" in said


def test_a_held_chip_is_refused_before_anything_starts(
    runner, box, paths, bio_docker, bio_container_on
):
    bio_docker(bio_container_on(2))
    result = _serve(runner, box, "--", "--device_ids", "2,3")
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "Chip 2 is in use by a running container" in _said(result)
    assert _one(paths) is None


def test_json_carries_the_endpoint_and_the_command(runner, box):
    result = runner.invoke(app, ["serve", "esmc-600m", "--port", str(box), "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["backend"] == "tt-bio"
    assert payload["url"] == f"http://127.0.0.1:{box}"
    assert payload["chips"] == [0]
    assert payload["already_running"] is False
    assert payload["submit"].startswith("tt bio embed <input.fasta> --model esmc-600m --controller")


# -- a controller for each model served ---------------------------------------------------
def _two(runner, box, paths, monkeypatch):
    """boltz2 on chip 0 and esmc-600m on chip 2, each on a port of its own."""
    monkeypatch.setattr(serving, "DEFAULT_PORT", box)
    assert runner.invoke(app, ["serve", "boltz2"]).exit_code == 0
    result = runner.invoke(app, ["serve", "esmc-600m", "--", "--device_ids", "2"])
    assert result.exit_code == 0, result.output
    first, second = serving.all_running(paths)
    return first, second, result


def test_a_second_model_gets_a_controller_of_its_own(runner, box, paths, monkeypatch):
    """As a second catalogue model is a second container: its own chips, its own
    port, and nothing said about the first."""
    first, second, result = _two(runner, box, paths, monkeypatch)
    assert (first.model, first.chips, first.port) == ("boltz2", [0], box)
    assert (second.model, second.chips) == ("esmc-600m", [2])
    assert second.pid != first.pid and second.port != first.port
    assert serving.healthy(first.url) and serving.healthy(second.url)
    said = _said(result)
    assert f"esmc-600m is served by tt-bio's controller at {second.url} on chip 2." in said
    assert f"tt bio embed <input.fasta> --model esmc-600m --controller {second.url}" in said
    assert "boltz2" not in said


def test_the_second_takes_the_next_free_port(runner, box, paths, monkeypatch):
    """Nobody should have to know tt-bio's default port to serve two models."""
    first, second, _ = _two(runner, box, paths, monkeypatch)
    assert second.port > first.port
    assert serving.free_port(paths) not in (first.port, second.port)


def test_ps_lists_each_of_them(runner, box, paths, monkeypatch, fake_docker):
    first, second, _ = _two(runner, box, paths, monkeypatch)
    result = runner.invoke(app, ["model", "ps", "--json"])
    assert result.exit_code == 0, result.output
    rows = {(r["name"], r["port"]) for r in json.loads(result.stdout)["served"]}
    assert {("boltz2", first.port), ("esmc-600m", second.port)} <= rows


def test_ps_shows_the_chips_each_holds(runner, box, paths, monkeypatch, fake_docker):
    """The devices column is one column for every kind of served model: a
    container's chips, a bundle process's, and a controller's."""
    first, second, _ = _two(runner, box, paths, monkeypatch)
    rows = {r["name"]: r for r in json.loads(
        runner.invoke(app, ["model", "ps", "--json"]).stdout
    )["served"]}
    assert rows["boltz2"]["devices"] == [0] and rows["esmc-600m"]["devices"] == [2]
    assert rows["boltz2"]["pid"] == first.pid and rows["boltz2"]["container"] is None


def test_stopping_one_leaves_the_other(runner, box, paths, monkeypatch, fake_docker):
    """The reason to give each its own: `tt model stop esmc-600m` used to take
    boltz2 down with it."""
    first, second, _ = _two(runner, box, paths, monkeypatch)
    result = runner.invoke(app, ["model", "stop", "esmc-600m"])
    assert result.exit_code == 0, result.output
    assert f"Stopped esmc-600m: tt-bio's controller on port {second.port}; chip 2 is free." in (
        _said(result)
    )
    assert [c.model for c in serving.all_running(paths)] == ["boltz2"]
    assert serving.healthy(first.url) and not serving.port_in_use(second.port)


def test_each_has_its_own_log(runner, box, paths, monkeypatch):
    first, second, _ = _two(runner, box, paths, monkeypatch)
    for controller in (first, second):
        result = runner.invoke(app, ["model", "logs", controller.model])
        assert result.exit_code == 0, result.output
        assert f"Controller listening on {controller.url}" in result.output
        assert result.output.count("Controller listening on") == 1


def test_status_shows_each_of_them(runner, box, paths, monkeypatch):
    first, second, _ = _two(runner, box, paths, monkeypatch)
    said = _said(runner.invoke(app, ["bio", "status"]))
    assert f"{first.url}, chips 0 (`tt serve boltz2`)" in said
    assert f"{second.url}, chips 2 (`tt serve esmc-600m`)" in said


def test_a_second_model_with_no_chip_left_is_pointed_at_the_first(
    runner, box, paths, monkeypatch
):
    """Every chip is the first one's. The second serve cannot start, and the
    useful thing to say is that the one running will take its work."""
    _serve(runner, box, "--device", "p300x2")
    first = _one(paths)
    monkeypatch.setattr("tenstorrent.commands.bio.chips.free", lambda *a, **kw: [])
    monkeypatch.setattr(
        "tenstorrent.commands.bio.chips.leased", lambda held, *a, **kw: set(held)
    )
    result = runner.invoke(app, ["serve", "esmc-600m"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    said = _said(result)
    assert "in use by tt-bio's controller, which `tt serve boltz2` started" in said
    assert "`tt model stop boltz2` stops it and frees them" in said
    assert f"`--controller {first.url}`" in said
    assert [c.model for c in serving.all_running(paths)] == ["boltz2"]


def test_several_controllers_holding_every_chip_are_each_named(
    runner, box, paths, monkeypatch
):
    first, second, _ = _two(runner, box, paths, monkeypatch)
    monkeypatch.setattr("tenstorrent.commands.bio.chips.free", lambda *a, **kw: [1, 3])
    monkeypatch.setattr(
        "tenstorrent.commands.bio.chips.leased", lambda held, *a, **kw: set(held)
    )
    result = runner.invoke(app, ["bio", "predict", "prot.yaml", "--device_ids", "0,2"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    said = _said(result)
    assert "by tt-bio's controllers, which `tt serve boltz2` and `tt serve esmc-600m` started" in said
    assert (
        f"`--controller <url>` with one of {first.url} (boltz2) and {second.url} (esmc-600m)"
        in said
    )
    assert "`tt model stop <name>` stops one and frees its chips" in said


def test_chips_held_by_a_container_and_a_controller_say_both(
    runner, box, paths, monkeypatch, bio_docker, bio_container_on
):
    """A served LLM on one chip and a controller on another. What is said about
    the container stands; the controller is not "a run that frees its chips when
    it ends", so that is added."""
    _serve(runner, box)
    first = _one(paths)
    bio_docker(bio_container_on(1))
    monkeypatch.setattr("tenstorrent.commands.bio.chips.free", lambda *a, **kw: [])
    monkeypatch.setattr(
        "tenstorrent.commands.bio.chips.leased", lambda held, *a, **kw: {0} & set(held)
    )
    result = runner.invoke(app, ["serve", "esmc-600m", "--", "--device_ids", "0,1"])
    assert result.exit_code == ExitCode.TOOL_FAILED, result.output
    said = _said(result)
    assert "by a running container" in said
    assert "Chip 0 is held by tt-bio's controller (`tt serve boltz2`)" in said
    assert "which does not end by itself" in said
    assert f"`--controller {first.url}`" in said


def test_a_port_another_model_has_is_refused(runner, box, paths):
    _serve(runner, box)
    result = runner.invoke(app, ["serve", "esmc-600m", "--port", str(box)])
    assert result.exit_code != 0
    said = _said(result)
    assert f"Port {box} is already in use." in said
    assert "drop --port and tt takes the next free one" in said
    assert [c.model for c in serving.all_running(paths)] == ["boltz2"]


def test_a_second_serve_cannot_resize_the_first_and_says_so(runner, box, paths):
    _serve(runner, box, "--device", "p150")
    result = runner.invoke(app, ["serve", "boltz2", "--device", "p300x2"])
    assert result.exit_code == 0, result.output
    assert _one(paths).chips == [0]
    assert "keeps the chips and port it has" in _said(result)
    assert "keeps the chips and port it has" not in _said(runner.invoke(app, ["serve", "boltz2"]))


def test_a_second_serve_of_the_same_model_says_so_plainly(runner, box):
    _serve(runner, box)
    said = _said(runner.invoke(app, ["serve", "boltz2"]))
    assert f"boltz2 is already served by tt-bio's controller at http://127.0.0.1:{box}" in said


def test_dry_run_starts_nothing(runner, box, paths):
    result = _serve(runner, box, "--dry-run")
    assert result.exit_code == 0, result.output
    assert "tt-bio controller (a host process, no container)" in _said(result)
    assert _one(paths) is None


# -- what it will not do ----------------------------------------------------------------
@pytest.mark.parametrize(
    "name, why, command",
    [
        ("nesso1", "has no `--controller` option", "tt bio affinity <ligands/>"),
        (
            "boltzgen",
            "fails in tt-bio 0.49.0",
            "tt bio design <binder.yaml> --model boltzgen",
        ),
    ],
)
def test_a_model_the_controller_does_not_run_is_still_refused(
    runner, box, paths, name, why, command
):
    """Starting a controller for one of these would be a server that cannot do the
    one thing it was asked for. The refusal says which of two reasons, and the
    command that does run the model."""
    assert not bio.served(bio.BY_NAME[name])
    result = runner.invoke(app, ["serve", name])
    assert result.exit_code == ExitCode.UNSUPPORTED
    said = _said(result)
    assert f"{name} is not a served model" in said
    assert why in said and command in said
    assert _one(paths) is None


def test_every_other_model_is_served(box):
    assert {m.name for m in bio.MODELS if not bio.served(m)} == {"nesso1", "boltzgen"}


def test_a_design_run_is_not_pointed_at_the_controller(runner, box, paths, monkeypatch):
    """`design` has a `--controller` option and fails through it, so the way out
    offered is stopping the controller, not adding the option."""
    _serve(runner, box, "--device", "p300x2")
    monkeypatch.setattr("tenstorrent.commands.bio.chips.free", lambda *a, **kw: [])
    monkeypatch.setattr(
        "tenstorrent.commands.bio.chips.leased", lambda held, *a, **kw: set(held)
    )
    said = _said(runner.invoke(app, ["bio", "design", "binder.yaml"]))
    assert "`tt model stop boltz2` stops it and frees them" in said
    assert "--controller" not in said


@pytest.mark.parametrize("flag", ["--studio", "--inference-server", "--model-manager"])
def test_a_path_flag_is_refused_by_name(runner, box, flag):
    result = runner.invoke(app, ["serve", "boltz2", flag])
    assert result.exit_code == ExitCode.UNSUPPORTED
    assert f"Drop {flag}" in _said(result)


@pytest.mark.parametrize(
    "args, said",
    [
        (["--workflow", "evals"], "--workflow evals is not available for a tt-bio model"),
        (["--", "--port", "9"], "--port is not passed through"),
        (["--", "--no-local-workers"], "--no-local-workers is not passed through"),
        (["--detach"], "--detach only applies to a tt-model bundle; boltz2 is a tt-bio model"),
    ],
)
def test_options_that_do_not_apply_are_refused(runner, box, paths, args, said):
    result = runner.invoke(app, ["serve", "boltz2", *args])
    assert result.exit_code != 0
    assert said in _said(result)
    assert _one(paths) is None


def test_a_port_something_else_has_is_refused(runner, box, paths):
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", box))
        taken.listen()
        result = _serve(runner, box)
    assert result.exit_code == ExitCode.ERROR
    assert f"Port {box} is already in use" in _said(result)
    assert _one(paths) is None


# -- when it does not come up -----------------------------------------------------------
def test_a_controller_that_dies_is_reported_with_its_last_words(
    runner, box, paths, monkeypatch
):
    monkeypatch.setenv("FAKE_TT_BIO_SERVE", "dies")
    result = _serve(runner, box)
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _said(result)
    assert "stopped before it was ready" in said
    assert "could not open device 0" in said
    assert _one(paths) is None


def test_a_controller_missing_a_worker_is_stopped_not_left_half_up(
    runner, box, paths, monkeypatch
):
    """Three of four chips open is not the server that was asked for."""
    monkeypatch.setenv("FAKE_TT_BIO_SERVE", "3")
    monkeypatch.setattr(serving, "READY_TIMEOUT_S", 1.5)
    result = _serve(runner, box, "--device", "p300x2")
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "3 of 4 workers had opened their chip" in _said(result)
    assert _one(paths) is None
    assert not serving.port_in_use(box)


# -- `tt model ps`, `stop`, `logs` ------------------------------------------------------
def test_ps_lists_it_with_no_container(runner, box, fake_docker):
    _serve(runner, box)
    result = runner.invoke(app, ["model", "ps", "--json"])
    assert result.exit_code == 0, result.output
    (row,) = json.loads(result.stdout)["served"]
    assert row["name"] == "boltz2" and row["backend"] == "tt-bio"
    assert row["container"] is None and row["port"] == box
    assert row["health"] == "healthy"
    # No /v1: there is no OpenAI API behind it.
    assert row["base_url"] == f"http://127.0.0.1:{box}"


def test_ps_names_offers_it_to_stop(runner, box, fake_docker):
    _serve(runner, box)
    result = runner.invoke(app, ["model", "ps", "--names"])
    assert result.output.split() == ["boltz2"]


def test_ps_is_unchanged_with_nothing_served(runner, box, fake_docker):
    result = runner.invoke(app, ["model", "ps", "--json"])
    assert json.loads(result.stdout)["served"] == []


def test_stop_takes_it_down_and_frees_the_port(runner, box, paths, fake_docker):
    _serve(runner, box)
    pid = _one(paths).pid
    result = runner.invoke(app, ["model", "stop", "boltz2"])
    assert result.exit_code == 0, result.output
    assert f"Stopped boltz2: tt-bio's controller on port {box}; chip 0 is free." in _said(result)
    assert _one(paths) is None
    assert not serving.port_in_use(box)
    with pytest.raises(ProcessLookupError):
        os.killpg(pid, 0)


def test_another_models_name_does_not_stop_it(runner, box, paths, fake_docker):
    """Each served model is its own controller, so a name stops only its own."""
    _serve(runner, box)
    result = runner.invoke(app, ["model", "stop", "esmc-600m"])
    assert result.exit_code == 0, result.output
    assert "Nothing running for esmc-600m. Still served by tt-bio: boltz2." in _said(result)
    assert _one(paths) is not None


def test_stop_with_nothing_running_is_not_an_error(runner, box, fake_docker):
    result = runner.invoke(app, ["model", "stop", "boltz2"])
    assert result.exit_code == 0
    assert "Nothing running for boltz2." in result.output


def test_logs_prints_what_the_controller_wrote(runner, box):
    _serve(runner, box)
    result = runner.invoke(app, ["model", "logs", "boltz2"])
    assert result.exit_code == 0, result.output
    assert f"Controller listening on http://127.0.0.1:{box}" in result.output


def test_logs_refuses_what_a_file_cannot_answer(runner, box):
    result = runner.invoke(app, ["model", "logs", "boltz2", "--since", "10m"])
    assert result.exit_code == ExitCode.USAGE
    assert "--since does not apply to a tt-bio model" in _said(result)


# -- a record that outlived its process -------------------------------------------------
def test_a_controller_that_was_killed_is_not_believed(runner, box, paths, fake_docker):
    _serve(runner, box)
    controller = _one(paths)
    os.killpg(controller.pid, signal.SIGKILL)
    deadline = time.monotonic() + 5
    while serving._group_alive(controller.pid) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert _one(paths) is None
    assert not list(serving.state_dir(paths).glob('*.json'))
    result = runner.invoke(app, ["model", "ps", "--json"])
    assert json.loads(result.stdout)["served"] == []


def test_a_reused_pid_is_not_mistaken_for_the_controller(paths):
    """The record names a pid that is alive — this test's own — but that started at
    another moment than the controller did."""
    stale = serving.Controller(
        pid=os.getpid(), port=1, model="boltz2", chips=[0],
        started_at="2026-01-01T00:00:00Z", log="x", started_tick=1,
    )
    serving._write_state(paths, stale)
    assert _one(paths) is None


# -- the rest of `tt bio`, while it is up -----------------------------------------------
def test_a_run_that_wants_its_chips_is_pointed_at_it(runner, box, paths, monkeypatch):
    """The controller holds tt-bio's lease like any run, but it does not end, and it
    will take the work. "Another tt-bio run frees its chips when it ends" is the
    wrong thing to say about it."""
    _serve(runner, box, "--device", "p300x2")
    controller = _one(paths)
    # What the chip check reads once the controller's workers hold their leases.
    monkeypatch.setattr("tenstorrent.commands.bio.chips.free", lambda *a, **kw: [])
    monkeypatch.setattr(
        "tenstorrent.commands.bio.chips.leased", lambda held, *a, **kw: set(held)
    )
    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])
    assert result.exit_code == ExitCode.TOOL_FAILED
    said = _said(result)
    assert "in use by tt-bio's controller, which `tt serve boltz2` started" in said
    assert f"adding `--controller {controller.url}`" in said
    assert "`tt model stop boltz2` stops it and frees them" in said


def test_status_shows_it_only_when_there_is_one(runner, box):
    assert "controller" not in runner.invoke(app, ["bio", "status"]).output
    _serve(runner, box)
    said = _said(runner.invoke(app, ["bio", "status"]))
    assert f"http://127.0.0.1:{box}, chips 0 (`tt serve boltz2`)" in said


# -- commands a catalogue-model user is used to -----------------------------------------
# Each of these is something that works on a served LLM. On a tt-bio model it either
# works or says what the model is, why this does not apply, and what to do instead.
def _refused(result, *parts: str) -> str:
    assert result.exit_code != 0, result.output
    said = _said(result)
    for part in parts:
        assert part in said, f"{part!r} not in:\n{said}"
    return said


def test_a_bundle_flag_is_explained_for_what_this_model_is(runner, box, paths):
    said = _refused(
        runner.invoke(app, ["serve", "boltz2", "--profile", "p150", "--refresh"]),
        "--profile and --refresh only apply to a tt-model bundle; boltz2 is a tt-bio model",
        "Drop them: `tt serve boltz2`",
        "`--device` sizes the server",
    )
    # Not the catalogue wording, which names two backends that have nothing to do
    # with this model.
    assert "catalog model" not in said and "TT-Studio" not in said
    assert _one(paths) is None


def test_detach_is_told_it_is_already_what_happens(runner, box):
    _refused(
        runner.invoke(app, ["serve", "boltz2", "--detach"]),
        "that is already what happens",
    )


def _calls(bio_bin) -> list[list[str]]:
    if not bio_bin.exists():
        return []
    return [json.loads(line)["argv"] for line in bio_bin.read_text().splitlines()]


def test_an_llm_option_is_reported_in_tt_bios_words(runner, box, paths, bio_bin, monkeypatch):
    """The controller turns it down when it is started, and tt says so on the
    terminal: what was refused, why it was passed on, and what to do. Without
    this it is a usage error in a log file."""
    monkeypatch.setenv("FAKE_TT_BIO_UNKNOWN", "--max-model-len")
    result = _serve(runner, box, "--max-model-len", "4096")
    assert result.exit_code == ExitCode.USAGE, result.output
    said = _said(result)
    for phrase in (
        "tt-bio's controller did not accept its options: No such option '--max-model-len'.",
        "is passed to tt-bio's controller",
        "before it opened a chip",
        "Drop or correct the option",
        "`tt bio controller --help`",
    ):
        assert phrase in said, phrase
    assert _one(paths) is None


def test_tt_bio_is_never_asked_about_options_first(runner, box, paths, bio_bin):
    """tt keeps no list of the controller's options and does not ask for one: an
    option tt has never heard of costs nothing extra and is passed on. A list
    would be wrong the day tt-bio adds one; a question is two seconds a serve."""
    result = _serve(runner, box, "--", "--new-in-a-later-tt-bio", "7")
    assert result.exit_code == 0, result.output
    (started,) = _calls(bio_bin)
    assert started[:3] == ["controller", "--port", str(box)]
    assert "--new-in-a-later-tt-bio" in started


def test_a_dry_run_asks_tt_bio_and_gives_the_same_error(runner, box, paths, bio_bin, monkeypatch):
    """A dry run starts nothing that could refuse an option, so it is the one
    place tt asks. The card is the one a real serve gives."""
    monkeypatch.setenv("FAKE_TT_BIO_UNKNOWN", "--max-model-len")
    result = _serve(runner, box, "--dry-run", "--max-model-len", "4096")
    assert result.exit_code == ExitCode.USAGE, result.output
    said = _said(result)
    for phrase in (
        "tt-bio's controller did not accept its options: No such option '--max-model-len'.",
        "Nothing was started",
        "Drop or correct the option",
        "`tt bio controller --help`",
    ):
        assert phrase in said, phrase
    assert _calls(bio_bin) == [["controller", "--help", "--max-model-len", "4096"]]
    assert _one(paths) is None


def test_a_dry_run_says_the_options_were_accepted(runner, box, bio_bin):
    result = _serve(runner, box, "--dry-run", "--", "--lease-s", "30")
    assert result.exit_code == 0, result.output
    assert "accepted by the installed tt-bio" in _said(result)
    assert _calls(bio_bin) == [["controller", "--help", "--lease-s", "30"]]


def test_a_dry_run_with_nothing_passed_through_asks_nothing(runner, box, bio_bin):
    result = _serve(runner, box, "--dry-run", "--device", "p300")
    assert result.exit_code == 0, result.output
    assert _calls(bio_bin) == []
    assert "controller options" not in _said(result)


def test_a_dry_run_without_tt_bio_says_it_did_not_check(runner, box, bio_bin, monkeypatch):
    """It installs nothing, so it cannot ask; it must not read as a pass."""
    from tenstorrent.errors import TTError
    from tenstorrent.tools.registry import ToolRegistry

    def absent(self, name):
        raise TTError("tt-bio is not installed.")

    monkeypatch.setattr(ToolRegistry, "resolve", absent)
    result = _serve(runner, box, "--dry-run", "--", "--bogus")
    assert result.exit_code == 0, result.output
    assert "not checked: tt-bio is not installed yet" in _said(result)
    assert _calls(bio_bin) == []


def test_only_a_usage_error_is_an_answer_about_the_options(tmp_path):
    def tt_bio(body: str):
        script = tmp_path / "tt-bio"
        script.write_text("#!/bin/sh\n" + body)
        script.chmod(0o755)
        return script

    usage = "echo \"Error: Option '--lease-s' requires an argument.\" >&2; exit 2\n"
    assert serving.dry_run_refusal(tt_bio(usage), ["--lease-s"]) == (
        "Option '--lease-s' requires an argument."
    )
    assert serving.dry_run_refusal(tt_bio("exit 0\n"), ["--debug"]) is None
    # A tt-bio that crashes has said nothing about the options.
    assert serving.dry_run_refusal(tt_bio("echo 'Error: boom' >&2; exit 1\n"), ["x"]) is None
    assert serving.dry_run_refusal(tmp_path / "missing", ["x"]) is None


def test_another_failure_with_the_same_status_keeps_its_own_message(tmp_path):
    """Status 2 alone is not a usage error; the `Error:` line is what says so."""
    log = tmp_path / "controller.log"
    log.write_text("Traceback (most recent call last):\nRuntimeError: no device\n")
    assert serving._usage_error(log) is None
    log.write_text("Usage: tt-bio controller [OPTIONS]\n\nError: Option '--lease-s' requires an argument.\n")
    assert serving._usage_error(log) == "Option '--lease-s' requires an argument."
    assert serving._usage_error(tmp_path / "missing") is None


def test_a_workflow_says_what_to_run_instead(runner, box):
    _refused(
        runner.invoke(app, ["serve", "boltz2", "--workflow", "benchmarks"]),
        "--workflow benchmarks is not available for a tt-bio model",
        "they drive an OpenAI-compatible server",
        "tt bio predict <input.yaml> --model boltz2",
    )


def test_force_is_harmless_and_says_it_did_nothing(runner, box, paths):
    result = _serve(runner, box, "--force")
    assert result.exit_code == 0, result.output
    assert "--force has nothing to override for a tt-bio model" in _said(result)
    assert _one(paths) is not None


def test_stop_with_a_profile_is_refused_and_stops_nothing(runner, box, paths, fake_docker):
    _serve(runner, box)
    _refused(
        runner.invoke(app, ["model", "stop", "boltz2", "--profile", "p150"]),
        "--profile does not apply to boltz2, a tt-bio model",
        "Drop --profile: `tt model stop boltz2`",
    )
    assert _one(paths) is not None


def test_profiles_says_what_sizes_a_bio_server(runner, box):
    said = _refused(
        runner.invoke(app, ["model", "profiles", "boltz2"]),
        "`tt model profiles` applies to tt-model bundles; boltz2 is a tt-bio model",
        "`tt serve boltz2 --device <board>` sizes the server",
    )
    assert "tt-inference-server" not in said


def test_rm_has_nothing_to_remove_and_says_whose_the_weights_are(runner, box):
    result = runner.invoke(app, ["model", "rm", "boltz2"])
    assert result.exit_code == 0, result.output
    said = _said(result)
    assert "Nothing to remove for boltz2: a tt-bio model has no container" in said
    assert "`tt bio weights --prune boltz2`" in said


def test_rm_will_not_delete_weights_other_models_share(runner, box, monkeypatch):
    def boom(*a, **kw):  # pragma: no cover - must not be reached
        raise AssertionError("tt deleted a tt-bio model's Hugging Face repo")

    monkeypatch.setattr("tenstorrent.modelhub.hub.delete_cached_weights", boom)
    _refused(
        runner.invoke(app, ["model", "rm", "esmc-600m", "--include-weights", "--yes"]),
        "does not remove esmc-600m's weights",
        "several models share files there",
        "`tt bio weights --prune esmc-600m`",
    )


def test_logs_of_a_stopped_controller_say_it_is_stopped(runner, box, fake_docker):
    _serve(runner, box)
    runner.invoke(app, ["model", "stop", "boltz2"])
    result = runner.invoke(app, ["model", "logs", "boltz2"])
    assert result.exit_code == 0, result.output
    assert "boltz2 is not being served; this is what its last run wrote" in _said(result)
    assert "Controller listening on" in result.output


@pytest.mark.parametrize(
    "argv, wanted",
    [
        (["model", "check"], "`tt model check`"),
        (["launch", "opencode"], "every `tt launch` client"),
    ],
)
def test_a_client_of_an_openai_server_is_told_what_is_running_instead(
    runner, box, fake_docker, argv, wanted
):
    """With only the controller up, "no server answered, serve one" is wrong twice:
    something is being served, and serving it again changes nothing."""
    _serve(runner, box)
    url = f"http://127.0.0.1:{box}"
    _refused(
        runner.invoke(app, argv),
        f"What is being served here is boltz2 (at {url}), by tt-bio's controller.",
        f"no OpenAI-compatible API, which is what {wanted} talks to",
        f"tt bio predict <input.yaml> --model boltz2 --controller {url}",
        "serve a catalog model beside it",
    )


def test_a_client_is_told_the_usual_thing_when_nothing_is_served(runner, box, fake_docker):
    result = runner.invoke(app, ["launch", "opencode"])
    assert result.exit_code != 0
    assert "tt-bio's controller" not in _said(result)
