# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""What "ready" means for a model container, by the kind of server it runs.

Most servers tt starts are vLLM and are ready once GET /v1/models lists a model.
tt-model labels every container with the stack it runs (`tt.model.kind`) and
whether that stack speaks the OpenAI API (`tt.model.openai_compatible`), and two
kinds never pass the /v1/models test, so `tt model ps` showed them "starting"
forever and a watched `tt serve` waited out its whole timeout:

* `cohost`: several models in one container, one port each, then a status port
  (the highest one the container publishes) whose GET / reports every member,
  `{"members": {"<name>": {"kind": "vllm", "port": 21010, "ready": true}, ...}, ...}`.
  The group is ready when every member is. Its members mix OpenAI (`vllm`) and
  plain HTTP (`app`) servers, so the group's openai_compatible label says nothing
  about readiness, nor about which of its ports an OpenAI client can use.
* any other kind labelled `openai_compatible=false` (a diffusion pipeline, a robot
  policy server): GET /health answering 200 is ready.

Containers without these labels (tt-inference-server, TT-Studio, an older
tt-model) keep the /v1/models test.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

KIND_LABEL = "tt.model.kind"
OPENAI_LABEL = "tt.model.openai_compatible"

OPENAI = "openai"
COHOST = "cohost"
HEALTH = "health"

#: The co-host member kind that serves the OpenAI API (tt-model's
#: CohostLauncher.serves_openai); every other kind is a plain HTTP app.
CHAT_MEMBER = "vllm"


@dataclass(frozen=True)
class ReadyCheck:
    """How to tell this container's server is ready: `how` is one of OPENAI
    (`url` is the /v1 base), COHOST (`url` is the status endpoint) or HEALTH
    (`url` is the /health URL); `port` is the host port `url` is on."""

    how: str
    url: str
    port: int


@dataclass(frozen=True)
class CohostMember:
    """One member as a co-host status endpoint reports it; `port` is the host
    port it listens on (tt-model publishes each member on the same number)."""

    ready: bool
    port: int | None
    kind: str | None = None

    @property
    def chat(self) -> bool:
        """Whether an OpenAI client can talk to this member."""
        return self.kind == CHAT_MEMBER and self.port is not None


def how(labels: Mapping[str, str] | None) -> str:
    """OPENAI, COHOST or HEALTH: the test a container's labels call for."""
    labels = labels or {}
    if labels.get(KIND_LABEL) == COHOST:
        return COHOST
    if str(labels.get(OPENAI_LABEL, "")).lower() == "false":
        return HEALTH
    return OPENAI


def ready_check(labels: Mapping[str, str] | None, ports: Iterable[int]) -> ReadyCheck | None:
    """The check for a container from its labels and the host ports it publishes;
    None when it publishes none, so there is nothing to ask."""
    published = sorted(set(ports))
    if not published:
        return None
    kind = how(labels)
    if kind == COHOST:
        status = published[-1]
        return ReadyCheck(COHOST, f"http://127.0.0.1:{status}/", status)
    if kind == HEALTH:
        return ReadyCheck(HEALTH, f"http://127.0.0.1:{published[0]}/health", published[0])
    return ReadyCheck(OPENAI, f"http://127.0.0.1:{published[0]}/v1", published[0])


def cohost_members(status_url: str, *, timeout_s: float) -> dict[str, CohostMember] | None:
    """Each member of a co-host group, from its status endpoint, or None when
    nothing answers there the way a co-host status endpoint does."""
    try:
        with urllib.request.urlopen(status_url, timeout=timeout_s) as reply:
            body = json.loads(reply.read(1 << 20) or b"null")
    except (OSError, ValueError):
        return None
    members = body.get("members") if isinstance(body, dict) else None
    if not isinstance(members, dict) or not members:
        return None
    return {
        str(name): CohostMember(
            ready=isinstance(info, dict) and info.get("ready") is True,
            port=info.get("port") if isinstance(info, dict) and isinstance(info.get("port"), int)
            else None,
            kind=str(info["kind"]) if isinstance(info, dict) and info.get("kind") else None,
        )
        for name, info in members.items()
    }


def answers(check: ReadyCheck, *, timeout_s: float) -> bool:
    """Whether a COHOST or HEALTH check passes right now. OPENAI checks go
    through discovery.probe, which also says which model is served."""
    if check.how == COHOST:
        members = cohost_members(check.url, timeout_s=timeout_s)
        return bool(members) and all(m.ready for m in members.values())
    if check.how == HEALTH:
        try:
            with urllib.request.urlopen(check.url, timeout=timeout_s) as reply:
                return reply.status == 200
        except (OSError, ValueError):
            return False
    raise ValueError(f"answers() does not handle {check.how!r} checks")
