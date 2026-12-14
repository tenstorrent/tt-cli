# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""v6 thin bundle servers running on the host, found from tt-model's PID file."""

import json
import os

from tenstorrent.backends.serving import bare_metal, model_manager


def test_running_servers_finds_the_server_serve_recorded(thin_bundle):
    proc = thin_bundle.serve(port=20007)
    [server] = bare_metal.running_servers()
    assert (server.repo_id, server.pid, server.port) == (thin_bundle.repo_id, proc.pid, 20007)
    assert server.devices == [0, 1]


def test_running_servers_ignores_a_stale_or_reused_pid(thin_bundle):
    (thin_bundle.install / bare_metal.SERVE_PID_FILE).write_text(str(os.getpid()))  # not the install's
    assert bare_metal.running_servers() == []
    (thin_bundle.install / bare_metal.SERVE_PID_FILE).write_text("999999999")
    assert bare_metal.running_servers() == []


def test_running_servers_leaves_out_a_v5_bundle(thin_bundle):
    thin_bundle.serve()
    (thin_bundle.install / "tt_kernel_manifest.json").write_text(json.dumps({"schema_version": "5"}))
    assert bare_metal.running_servers() == []


def test_running_ports_include_a_thin_server_without_docker(thin_bundle, monkeypatch):
    """What `tt launch` looks for a server on."""
    monkeypatch.setattr(model_manager.shutil, "which", lambda name: None)
    thin_bundle.serve(port=20008)
    backend = model_manager.ModelManagerBackend(None, None, None, None)
    assert backend.running_ports() == [20008]


def test_last_port_is_last_wins_in_either_spelling():
    assert bare_metal.last_port(["--port", "1", "--x", "--port=2"]) == 2
    assert bare_metal.last_port(["--port"]) is None


def test_running_servers_report_the_chips_a_server_has_open(thin_bundle, monkeypatch):
    monkeypatch.setattr(bare_metal.chips, "held_by_process", lambda pid: {3, 2})
    thin_bundle.serve()
    [server] = bare_metal.running_servers()
    assert server.devices == [2, 3]  # what it holds wins over the TT_VISIBLE_DEVICES grant
    assert bare_metal.held_chips() == {2, 3}


def test_held_by_process_reads_the_fd_table(tmp_path, monkeypatch):
    with open(tmp_path / "f", "w") as handle:
        fd_path = f"/proc/{os.getpid()}/fd/{handle.fileno()}"
        real = os.readlink
        monkeypatch.setattr(
            bare_metal.chips.os, "readlink",
            lambda path: "/dev/tenstorrent/2" if path == fd_path else real(path),
        )
        assert bare_metal.chips.held_by_process(os.getpid()) == {2}
    assert bare_metal.chips.held_by_process(999999999) == set()


def test_server_for_finds_a_server_by_bundle_or_by_the_model_id_it_serves(thin_bundle):
    proc = thin_bundle.serve()
    assert bare_metal.server_for("acme/thin").pid == proc.pid
    assert bare_metal.server_for("acme/thin-weights").pid == proc.pid  # what /v1/models reports
    assert bare_metal.server_for("acme/other") is None
