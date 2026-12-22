# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

import pytest

from tenstorrent.backends.serving import chips
from tenstorrent.backends.serving.inference_server import choose_device
from tenstorrent.models.model import DeviceSupport, ModelInfo

IDS = [0, 1, 2, 3]


def _container(*, ipc="host", devices=(), mounts=(), privileged=False, labels=None):
    return {
        "Config": {"Labels": labels or {}},
        "HostConfig": {
            "IpcMode": ipc,
            "Privileged": privileged,
            "Devices": [{"PathOnHost": d} for d in devices],
        },
        "Mounts": [{"Source": m} for m in mounts],
    }


@pytest.mark.parametrize(
    "info, held",
    [
        (_container(devices=["/dev/tenstorrent"]), {0, 1, 2, 3}),
        (_container(devices=["/dev/tenstorrent/2"]), {2}),
        (_container(mounts=["/dev/", "/tmp"]), {0, 1, 2, 3}),
        (_container(privileged=True), {0, 1, 2, 3}),
        (_container(ipc="private", devices=["/dev/tenstorrent"]), set()),
        (_container(ipc="private", labels={"org.tenstorrent.tt-model.devices": "1,3"}), {1, 3}),
        (_container(mounts=["/dev/tenstorrent-foo", ""]), set()),
    ],
)
def test_a_container_claims_what_it_was_granted(info, held):
    assert chips.held_by(info, IDS) == held


def _model(model_type, *devices, mesh=None):
    return ModelInfo(
        name="m", hf_repo="org/m", model_type=model_type,
        devices={
            d: DeviceSupport(engines=["vLLM"], status="COMPLETE", mesh_graph_desc=mesh)
            for d in devices
        },
    )


@pytest.mark.parametrize(
    "model, board, chosen",
    [
        (_model("audio", "p150", "p300x2", mesh="p150.textproto"), "p300x2", "p150"),
        (_model("llm", "p150", "p300x2"), "p300x2", "p300x2"),
        (_model("llm", "p150", "p150x4"), "p150x4", "p150"),
        (_model("image", "p300x2"), "p300x2", "p300x2"),
        (_model("llm", "n300", "t3k"), "t3k", "t3k"),
        (_model("cnn", "n300", "t3k"), "t3k", "n300"),
        (_model("audio", "n150", "n300", "t3k"), "t3k", "n150"),
        (_model("llm", "p150"), "p150", "p150"),
    ],
)
def test_the_device_follows_tt_studio(model, board, chosen):
    assert choose_device(model, board) == chosen


# -- why the container side could not be read ---------------------------------------------
class _Said:
    """A runner whose `ps` fails with these words."""

    def __init__(self, stderr="", stdout="", raises=None):
        self._answer = (stderr, stdout, raises)
        self.asked = []

    def capture(self, argv, **_options):
        self.asked.append(list(argv))
        stderr, stdout, raises = self._answer
        if raises is not None:
            raise raises

        class Result:
            returncode = 1

        Result.stderr, Result.stdout = stderr, stdout
        return Result()


SOCKET = "unix:///var/run/docker.sock"


@pytest.mark.parametrize(
    "said, problem",
    [
        # Docker 29.5, as printed on a QuietBox 2 for a socket this user may not open
        # and for one nothing listens on.
        (f"permission denied while trying to connect to the docker API at {SOCKET}", "denied"),
        (
            f"failed to connect to the docker API at {SOCKET}; check if the path is correct "
            "and if the daemon is running: dial unix /var/run/docker.sock: connect: no such "
            "file or directory",
            "unreachable",
        ),
        # The same two from older Docker releases.
        (
            "permission denied while trying to connect to the Docker daemon socket at "
            f"{SOCKET}: Get \"http://%2Fvar%2Frun%2Fdocker.sock/v1.47/containers/json\": dial "
            "unix /var/run/docker.sock: connect: permission denied",
            "denied",
        ),
        (f"Cannot connect to the Docker daemon at {SOCKET}. Is the docker daemon running?",
         "unreachable"),
        ("Error response from daemon: client version 1.99 is too new", "failed"),
        ("", "failed"),
    ],
)
def test_why_the_runtime_would_not_answer(said, problem):
    runner = _Said(stderr=f"some warning first\n{said}\n" if said else "")

    assert chips.unreadable_because(runner, "docker") == (problem, said)
    assert runner.asked == [["docker", "ps", "-q"]]


def test_a_refusal_wins_over_the_daemon_hint_in_the_same_line():
    """Docker's permission error also says "connect": it is still a refusal."""
    said = f"permission denied while trying to connect to the docker API at {SOCKET}"

    assert chips.unreadable_because(_Said(stderr=said), "docker")[0] == "denied"


def test_a_runtime_that_prints_its_error_on_stdout_is_read_too():
    assert chips.unreadable_because(_Said(stdout="Cannot connect to Podman\n"), "podman") == (
        "unreachable",
        "Cannot connect to Podman",
    )


def test_a_runtime_that_cannot_even_be_started_is_a_failure_with_its_reason():
    runner = _Said(raises=OSError("Exec format error"))

    assert chips.unreadable_because(runner, "docker") == ("failed", "Exec format error")


def test_galaxy_t3k_gets_the_first_tray_with_every_chip_free(monkeypatch):
    from types import SimpleNamespace

    from tenstorrent.backends.serving.inference_server import InferenceServerBackend

    monkeypatch.setattr(chips, "all_ids", lambda: list(range(32)))
    monkeypatch.setattr(chips, "claimed", lambda runner, runtime, ids: {3})
    output = SimpleNamespace(ui=SimpleNamespace(note=lambda _: None))
    backend = InferenceServerBackend(None, None, None, output)
    monkeypatch.setattr(backend, "container_runtime", lambda: "docker")
    placed = backend._place(_model("chat", "galaxy_t3k"), None, "galaxy_t3k")
    assert placed == list(range(8, 16))


def test_claimed_and_free_exclude_chips_held_by_a_bare_metal_thin_bundle(thin_bundle, fake_bin):
    from tenstorrent.tools.runner import Runner

    thin_bundle.serve()
    runtime = str(fake_bin / "docker")
    runner = Runner()
    assert chips.claimed(runner, runtime, IDS) == {0, 1}
    assert chips.free(runner, runtime, IDS) == [2, 3]
