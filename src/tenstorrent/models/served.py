# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The typed row behind `tt model ps` and its --json.

One ServedModel per model server on this machine, whichever backend started it.
TT-Studio and `tt report issue` read this shape, so field order IS the --json
contract and the `backend` / `health` vocabularies are closed."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ServedModel:
    """One model server on this machine.

    health:
      healthy  — GET http://127.0.0.1:<port>/v1/models answered with a model list;
                 for a tt-model co-host group, its status endpoint reports every
                 member ready; for a tt-model server labelled as not speaking
                 the OpenAI API, GET /health answered 200
      starting — the container is running but has not passed that check yet
                 (refused, timeout, a foreign server, a member still loading);
                 loading is the usual cause, `docker logs -f <container>` the
                 next step
      stopped  — the container is not running (only listed with --all)
      unknown  — not probed (--no-probe), or running with no published port
    """

    name: str  # catalog name when known, else the best identity we have
    backend: str  # inference-server | model-manager | studio | tt-bio | unknown
    container: str | None  # None for a server found only by probing, and for tt-bio
    container_id: str | None  # 12 chars
    image: str | None
    port: int | None  # published host port; None if the container publishes none
    # http://127.0.0.1:<port>/v1 when the port is known. tt-bio's controller has no
    # OpenAI API, so its URL has no /v1: it is what `tt bio ... --controller` takes.
    base_url: str | None
    status: str  # docker State.Status verbatim: running | exited | created | …
    health: str  # healthy | starting | stopped | unknown
    started_at: str | None  # ISO 8601 UTC, whole seconds; None if never started
    uptime_s: int | None  # running rows only
    profile: str | None  # tt-model profile; None for other backends
    served_id: str | None  # the id GET /v1/models reports, once healthy
    devices: list[int] | None = None  # /dev/tenstorrent ids a running container holds
    pid: int | None = None  # a bare-metal bundle server's process; None for containers
    pipeline_tag: str | None = None  # a tt-model bundle's declared task, from its manifest
