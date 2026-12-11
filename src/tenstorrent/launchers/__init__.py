# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Adapters that point an OpenAI-compatible client at a served model.

Three shapes, all described by launchers/base.py: a client already installed on
the machine, which tt configures and hands the terminal to (opencode, pi,
aider, qwencode, etc.), and one tt runs as a container, which needs consent (openwebui,
anythingllm — see launchers/container.py). deep-research is a third: an app tt
installs and starts, and a beta feature (see features.py), so it is only imported and
listed on the beta channel. One module per client in apps/; this registry is the
only place that has to change to add one.
"""

from __future__ import annotations

from .apps.aider import Aider
from .apps.anythingllm import AnythingLLM
from .apps.hermes import Hermes
from .apps.opencode import OpenCode
from .apps.openwebui import OpenWebUI
from .apps.pi import Pi
from .apps.qwencode import QwenCode
from ..features import enabled
from .base import Launcher

LAUNCHERS: dict[str, Launcher] = {
    launcher.id: launcher
    for launcher in (
        OpenCode(),
        Pi(),
        Aider(),
        QwenCode(),
        Hermes(),
        OpenWebUI(),
        AnythingLLM(),
    )
}

if enabled("deep-research"):
    from .apps.deep_research import DeepResearch

    LAUNCHERS["deep-research"] = DeepResearch()

__all__ = ["LAUNCHERS", "Launcher"]
