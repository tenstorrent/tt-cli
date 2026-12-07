# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio` when it cannot find out who holds the chips.

A container runtime that refuses to answer is not one that is absent: with Docker
installed and the user outside the `docker` group, tt cannot see which chips a
served model holds, so the protection `tt bio` adds is off. The user is told so,
with the fix, in `tt bio status` and before a run.
"""

from __future__ import annotations

import json

import pytest

from tenstorrent.cli import app
from tenstorrent.commands.bio import GRANT_ENV

pytestmark = pytest.mark.fakes_only

DOCKER_GROUP = (
    "Add yourself to the `docker` group (`sudo usermod -aG docker $USER`), then log out "
    "and in again."
)
UNGUARDED = (
    "tt cannot see which chips a served model holds, so `tt bio` does not keep a run off them."
    " A run that lands on a held chip can sit at 0% for ten minutes before tt-bio gives up on"
    " the chip."
)


def flat(text: str) -> str:
    """Output with line breaks and table borders taken out."""
    return " ".join(text.replace("│", " ").split())


def test_status_says_docker_refused_and_how_to_be_let_in(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch
):
    """Docker is installed and said no. "No container runtime" would send the user to
    install something they already have."""
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")

    result = runner.invoke(app, ["bio", "status"])

    assert result.exit_code == 0
    said = flat(result.output)
    assert "unknown: docker refused the query (permission denied)" in said
    assert f"{UNGUARDED} {DOCKER_GROUP}" in said
    assert "no container runtime" not in said


def test_status_json_carries_why_the_chips_could_not_be_checked(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch, fake_bin
):
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")

    chips = json.loads(runner.invoke(app, ["bio", "status", "--json"]).output)["chips"]

    assert chips["free"] is None and chips["held"] is None
    assert chips["check"] == {
        "runtime": str(fake_bin / "docker"),
        "problem": "denied",
        "said": "permission denied while trying to connect to the docker API at "
        "unix:///var/run/docker.sock",
        "summary": "unknown: docker refused the query (permission denied)",
        "next_step": f"{UNGUARDED} {DOCKER_GROUP}",
    }


def test_status_with_the_chips_checked_has_no_problem_to_report(
    runner, bio_bin, bio_docker, bio_chips, fake_bin
):
    bio_chips(4)

    chips = json.loads(runner.invoke(app, ["bio", "status", "--json"]).output)["chips"]

    assert chips["free"] == [0, 1, 2, 3]
    assert chips["check"] == {
        "runtime": str(fake_bin / "docker"),
        "problem": None,
        "said": None,
        "summary": None,
        "next_step": None,
    }


def test_status_says_when_the_daemon_is_not_running(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch
):
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "down")

    said = flat(runner.invoke(app, ["bio", "status"]).output)

    assert "unknown: the docker service is not answering" in said
    assert "`sudo systemctl start docker` starts it" in said
    assert "`systemctl --user start docker` for a rootless install" in said
    assert "docker` group" not in said  # not a permission problem: a different fix


def test_a_runtime_that_is_not_docker_gets_its_own_fix(
    runner, bio_bin, bio_chips, monkeypatch, fake_bin
):
    """Podman has no daemon of its own; `sudo systemctl start podman` is not the fix."""
    bio_chips(4)
    monkeypatch.setattr(
        "tenstorrent.commands.bio.shutil.which",
        lambda name: str(fake_bin / "podman") if name == "podman" else None,
    )
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "down")

    said = flat(runner.invoke(app, ["bio", "status"]).output)

    assert "unknown: the podman service is not answering" in said
    assert "`systemctl --user start podman.socket` starts the socket it talks to" in said
    assert "sudo systemctl start podman" not in said


def test_status_repeats_what_the_runtime_said_when_tt_cannot_place_it(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch
):
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "Error response from daemon: client version too new")

    said = flat(runner.invoke(app, ["bio", "status"]).output)

    assert "unknown: the docker query failed" in said
    assert "It said: Error response from daemon: client version too new" in said


def test_what_is_repeated_is_the_step_that_failed_not_a_container_id(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch
):
    """`docker ps` works and `docker inspect` does not (a container that exited
    between the two). Its output is a list of ids, and "It said: 3f2a9c1b7d55" would
    be nonsense."""
    bio_chips(4)
    bio_docker({"Id": "3f2a9c1b7d55aa", "State": {"Running": True}})
    monkeypatch.setenv("FAKE_DOCKER_INSPECT", "Error: No such object: 3f2a9c1b7d55")

    said = flat(runner.invoke(app, ["bio", "status"]).output)

    assert "unknown: the docker query failed" in said
    assert "It said: Error: No such object: 3f2a9c1b7d55" in said


def test_status_without_a_container_runtime_is_still_its_own_case(
    runner, bio_bin, bio_no_runtime, bio_chips
):
    """Nothing to fix here: with no runtime there is no served model to collide with."""
    bio_chips(4)

    result = runner.invoke(app, ["bio", "status"])
    chips = json.loads(runner.invoke(app, ["bio", "status", "--json"]).output)["chips"]

    said = flat(result.output)
    assert "unknown (no container runtime to ask)" in said
    assert "tt cannot see" not in said
    assert chips["check"]["problem"] == "no_runtime"
    assert chips["check"]["next_step"] is None


def test_another_runtime_is_named_as_itself(
    runner, bio_bin, bio_chips, monkeypatch, tmp_path, fake_bin
):
    podman = tmp_path / "podman"
    podman.symlink_to(fake_bin / "docker")
    monkeypatch.setattr(
        "tenstorrent.commands.bio.shutil.which",
        lambda name: str(podman) if name == "podman" else None,
    )
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")
    bio_chips(4)

    said = flat(runner.invoke(app, ["bio", "status"]).output)

    assert "unknown: podman refused the query (permission denied)" in said
    assert "`podman ps` has to work for this user." in said
    assert "docker" not in said


def test_a_machine_with_no_chips_has_nothing_to_warn_about(
    runner, bio_bin, bio_docker, bio_chips, monkeypatch
):
    bio_chips(0)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")

    said = flat(runner.invoke(app, ["bio", "status"]).output)

    assert "tt cannot see" not in said


def test_a_run_is_warned_that_held_chips_cannot_be_seen_and_then_goes_ahead(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, monkeypatch
):
    """The moment it matters: this fold may land on a chip a model is using."""
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == 0
    assert f"warning: {UNGUARDED} {DOCKER_GROUP}" in flat(result.output)
    # Nothing tt could not check is handed out: no grant, no chips named.
    assert GRANT_ENV not in bio_handoff["env"]
    assert bio_handoff["argv"][1:] == ["predict", "prot.yaml"]


def test_a_run_is_warned_when_the_daemon_is_down_too(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, monkeypatch
):
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "down")

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == 0
    assert "warning: tt cannot see which chips a served model holds" in flat(result.output)
    assert GRANT_ENV not in bio_handoff["env"]


def test_a_run_without_a_container_runtime_is_not_warned(
    runner, bio_bin, bio_handoff, bio_no_runtime, bio_chips
):
    bio_chips(4)

    result = runner.invoke(app, ["bio", "predict", "prot.yaml"])

    assert result.exit_code == 0
    assert "warning" not in result.output


def test_a_command_that_opens_no_card_is_not_warned(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, monkeypatch
):
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")

    result = runner.invoke(app, ["bio", "weights"])

    assert result.exit_code == 0
    assert "warning" not in result.output


def test_the_notebook_is_warned_as_a_run_is(
    runner, bio_bin, bio_handoff, bio_docker, bio_chips, monkeypatch, tmp_path
):
    bio_chips(4)
    monkeypatch.setenv("FAKE_DOCKER_DAEMON", "denied")

    result = runner.invoke(app, ["bio", "notebook", "--dir", str(tmp_path / "nb"), "--no-browser"])

    assert "warning: tt cannot see which chips a served model holds" in flat(result.output)
