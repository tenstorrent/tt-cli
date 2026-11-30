# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Tacit adapter: an app tt installs that serves its own models, by recipe.

Tacit (teach a robot by showing it) runs nine models in four groups, one group per
Blackhole chip, and a web app. tt installs it at its pin on first launch and
`tacit up --recipe <path>` does the rest: it builds what is built locally, serves
the groups that are not running, waits for every member, and starts the app.
`tacit down` stops the app and the groups that `up` started, and nothing else.

What tt adds over `tacit up` is the same as for deep-research: the install, the
recipe choice, and a board check before consent. Two things differ:

* Tacit's groups are recognised by container name (`tt-model-<manifest
  name>-<profile>`), not by the image's repo label: a cohost image built FROM
  another package's image inherits that package's label.
* Whether Tacit is already up is Tacit's own answer (`tacit status --json`): it
  reads each group's state and the app's health, which a model list cannot show.
"""

from __future__ import annotations

import json
import os
import socket
from pathlib import Path

from ...errors import ExitCode, TTError
from ..base import LaunchEnv, LaunchOptions, Preparation, RunningModel
from ..recipe_app import RecipeApp

DEFAULT_HOME = "~/.tacit"
APP_PORT = 8710  # `tacit up` moves the app to the next free port unless --port pins it
#: `tacit status --json` probes with timeouts of 2 s or less (its contract); this only
#: guards against a hang.
STATUS_TIMEOUT_S = 30


class Tacit(RecipeApp):
    id = "tacit"
    display_name = "Tacit"
    binaries = ("tacit",)
    # Installed and pinned by tt, through the tool registry, on first launch.
    managed_tool = "tacit"
    install_hint = "`tt launch tacit` installs it."
    model_requirement = "its own recipe (9 models, 4 chips)"
    summary = (
        "Install and start Tacit: its models on four Blackhole chips, and its web app.\n\n"
        "tt installs the pinned Tacit on first use and runs `tacit up`, which serves what "
        "is missing and starts the app. Models already serving for its recipe are reused. "
        "It never serves over models it did not start: it says what to stop instead."
    )

    def target(self) -> str:
        return "Tacit app"

    def home(self) -> Path:
        """Where Tacit keeps its state, data and logs."""
        return Path(os.environ.get("TACIT_HOME") or DEFAULT_HOME).expanduser()

    def _env(self, home: Path | str) -> dict[str, str]:
        return {**os.environ, "TACIT_HOME": str(home), "TACIT_FRONTEND": "tt"}

    # -- the board -----------------------------------------------------------------------
    def running_bundles(self, containers: list[dict], recipes: list[dict]) -> list[str]:
        """A container named as one of a recipe's groups serves that group's bundle,
        whatever its repo label says; any other tt-model container serves its label's."""
        groups = {g["container"]: g["bundle"] for r in recipes for g in r.get("groups", [])}
        return sorted(
            {groups.get(c["name"]) or c["repo"] for c in containers} - {None, ""}
        )

    def _ready(self, recipe: dict, bundles: list[str]) -> bool:
        """Every group's container is running. A model answering on a recipe port is
        not enough: it may be someone else's, on ports Tacit cannot move."""
        return set(recipe["bundles"]) <= set(bundles)

    def _conflicts(self, recipe: dict, bundles: list[str]) -> tuple[list[str], str | None]:
        """Other tt-model bundles running (they hold chips), or anything listening on a
        port of a group that is not running: Tacit's ports are fixed, unlike an app
        that moves a model to the next free one."""
        others = [b for b in bundles if b not in recipe["bundles"]]
        for group in recipe.get("groups", []):
            # An optional group's port is `tacit up`'s to handle: it never waits for one.
            if group["bundle"] in bundles or group.get("optional"):
                continue
            taken = next((p for p in group.get("ports", []) if _listening(p)), None)
            if taken is not None:
                return others, f"port {taken} answers, and Tacit's {group['name']} group serves there"
        return others, None

    def _blocked(self, recipe, recipes, bundles, others, port) -> TTError:
        if others:
            return super()._blocked(recipe, recipes, bundles, others, port)
        return TTError(
            f"Tacit can't start its {recipe['name']} recipe: one of its ports is taken.",
            why=f"{port[0].upper()}{port[1:]}; its ports are fixed.",
            next_step="Stop that server, then re-run (`tt model ps` lists the model "
            f"servers tt knows). {self.list_hint()}",
            exit_code=ExitCode.ERROR,
            reason="launch.recipe.port_taken",
            details={"tool": self.id, "recipe": recipe["name"]},
        )

    def served_llm(self, recipe: dict) -> RunningModel:
        """The recipe's LLM, unprobed: a group still booting is waited on by
        `tacit up`, not a reason to refuse."""
        llm = next(m for m in recipe["models"] if "llm" in m["roles"])
        return RunningModel(served_id=llm["model"], base_url=llm["url"])

    def status(self, executable: str | None, runner) -> dict | None:
        """`tacit status --json`, or None when Tacit is not installed or cannot answer."""
        if executable is None:
            return None
        result = runner.capture(
            [executable, "status", "--json"],
            env=self._env(self.home()),
            tool=self.id,
            check=False,
            timeout=STATUS_TIMEOUT_S,
        )
        if result.returncode != 0:
            return None
        try:
            data = json.loads(result.stdout)
        except ValueError:
            return None
        return data if isinstance(data, dict) else None

    # -- the Launcher protocol -----------------------------------------------------------
    def plan(
        self,
        model: RunningModel,
        options: LaunchOptions,
        *,
        executable: str | None,
        runner,
    ) -> Preparation:
        assert options.home is not None and options.recipe is not None
        home, recipe = options.home, options.recipe
        rows = {"home": str(home), "recipe": recipe}
        state = self.status(executable, runner) or {}
        app = state.get("app") or {}
        port = options.web_port if options.web_port_pinned else APP_PORT
        url = app.get("url") or f"http://127.0.0.1:{port}"
        # Tacit's `ready` counts the required groups and the app; an optional group
        # (GR00T) that is not ready leaves it `degraded`, which is said, not restarted.
        if (
            state.get("ready")
            and app.get("healthy")
            # the status names the recipe it runs; a recipe file is named after it
            and state.get("recipe") == Path(recipe).stem
        ):
            waiting = [
                f"{g['name']} {g.get('state', 'not ready')}"
                for g in state.get("groups") or []
                if g.get("optional") and g.get("state") != "ready"
            ]
            app_row = "already running" + (f" (optional: {', '.join(waiting)})" if waiting else "")
            return Preparation(rows={**rows, "app": app_row}, url=url)
        exe = executable or self.binaries[0]
        up = [exe, "up", "--recipe", recipe]
        if options.web_port_pinned:
            up += ["--port", str(options.web_port)]
        shown = " ".join(["tacit", *up[1:]])
        consent = f"Run `{shown}`: it starts the app"
        if options.serves_models:
            consent = (
                f"Run `{shown}`: it serves the recipe's groups that are not running and "
                "starts the app (the first time it builds the vision group and downloads "
                "tens of GB, 30-60 minutes; later starts take minutes)"
            )
        env = {"TACIT_HOME": str(home), "TACIT_FRONTEND": "tt", "PYTHONUNBUFFERED": "1"}
        if options.hf_home:  # the cache `tt serve` uses, so the weights are shared
            env["HF_HOME"] = str(options.hf_home)
        if options.tt_model:  # the tt-model tt uses, never the one on PATH
            env["TACIT_TT_MODEL"] = str(options.tt_model)
        return Preparation(rows=rows, steps=[up], consent=consent, url=url, env=env)

    def apply(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        for step in prep.steps:
            # Streamed: `tacit up` reports each group's progress itself, on stderr.
            env.runner.stream(step, env={**os.environ, **prep.env}, tool=self.id)

    def handoff(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        # `tacit up` exits non-zero unless every member and the app answer, and says
        # where the app is itself; only an app already running needs telling.
        if not prep.steps:
            note = prep.rows.get("app", "").removeprefix("already running")
            env.output.status(f"Tacit is already running at {prep.url}{note}.")

    def container_state(self, executable: str | None, runner) -> str:
        """running / absent / unknown: running while the app runs or a group `tacit up`
        started is up, which is what `tacit down` would stop."""
        state = self.status(executable, runner)
        if state is None:
            return "unknown" if executable else "absent"
        ours = any(g.get("started_by_tacit") for g in state.get("groups") or [])
        return "running" if (state.get("app") or {}).get("running") or ours else "absent"

    def stop(self, env: LaunchEnv, keep_models: bool = False) -> None:
        """`tacit down`: the app and the groups `tacit up` started, or only the app."""
        argv = [env.executable, "down", *(["--keep-models"] if keep_models else [])]
        env.runner.stream(argv, env=self._env(self.home()), tool=self.id)

    def disconnect_plan(self, executable: str | None, runner) -> str | None:
        """Nothing persists outside Tacit's own home folder."""
        return None

    def disconnect(self, env: LaunchEnv) -> None:
        pass


def _listening(port: int) -> bool:
    """Whether something accepts connections on 127.0.0.1:port."""
    with socket.socket() as probe:
        probe.settimeout(0.5)
        return probe.connect_ex(("127.0.0.1", int(port))) == 0
