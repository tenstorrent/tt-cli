# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Adapters that point an OpenAI-compatible client at a served model.

Three shapes, all described by launchers/base.py: a client already installed on
the machine, which tt configures and hands the terminal to (opencode, pi,
aider, qwencode, etc.), and one tt runs as a container, which needs consent (openwebui,
anythingllm — see launchers/container.py). deep-research and tacit are a third: apps
tt installs that serve their own models, by recipe (launchers/recipe_app.py). One module per client in apps/;
this registry is the only place that has to change to add one.
"""

from __future__ import annotations

from .apps.aider import Aider
from .apps.anythingllm import AnythingLLM
from .apps.deep_research import DeepResearch
from .apps.hermes import Hermes
from .apps.opencode import OpenCode
from .apps.openwebui import OpenWebUI
from .apps.pi import Pi
from .apps.qwencode import QwenCode
from .apps.tacit import Tacit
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
        DeepResearch(),
        Tacit(),
    )
}

__all__ = ["LAUNCHERS", "Launcher"]
