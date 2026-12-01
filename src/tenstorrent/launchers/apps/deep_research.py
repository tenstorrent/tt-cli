# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt-deep-research adapter: its own Compose stack, started by the `ttdr` tt installs.

Neither a binary tt configures nor a container tt runs: tt installs tt-deep-research
at its pin on first launch, and `ttdr up` starts the app from its home folder
($TTDR_HOME, default ~/.tt-deep-research), which ttdr fills and keeps the data in.
Its recipes say which models it needs; `ttdr recipes --json` lists them with the
tt-model bundles each serves and on which chips. tt starts the recipe whose bundles
are running, else the one asked for (the default unless --recipe names another),
which `ttdr up` then serves itself. It never lets `ttdr up` serve a model on chips or
ports something else holds: it says what to stop, or which recipe fits what runs.
"""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from ..base import LaunchEnv, LaunchOptions, Preparation, RunningModel
from ..recipe_app import Choice, RecipeApp

DEFAULT_HOME = "~/.tt-deep-research"
UI_PORT = 3000  # ttdr moves it to the next free port when another program holds it
_COMPOSE = "com.docker.compose"
_PROJECT = "ttdr"
# The app's own services: its data services (Qdrant, SearXNG, Redis) alone don't mean it's up.
_APP_SERVICES = frozenset({"engine", "aiq", "ui", "deepagents", "ui-deepagents", "ocr"})

__all__ = ["Choice", "DeepResearch"]


class DeepResearch(RecipeApp):
    id = "deep-research"
    binaries = ("ttdr",)
    # Installed and pinned by tt, through the tool registry, on first launch.
    managed_tool = "tt-deep-research"
    install_hint = "`tt launch deep-research` installs it."

    def target(self) -> str:
        return "tt-deep-research app"

    def home(self) -> Path:
        """Where ttdr keeps the app's files and data."""
        return Path(os.environ.get("TTDR_HOME") or DEFAULT_HOME).expanduser()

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
        url = f"http://localhost:{self._ui_port(home)}"
        # Up already: this home's engine and a UI run (not a checkout's leftovers), its models
        # serve, and it was started with this recipe.
        ours = {s for s, d in (self._running(runner) or {}).items() if Path(d) == home}
        up = "engine" in ours and bool(ours & {"ui", "ui-deepagents"}) and not options.serves_models
        same = up and self._started_with(home) == Path(recipe)
        if same and (not options.aiq or "aiq" in ours):
            return Preparation(rows={**rows, "app": "already running"}, url=url)
        exe = executable or self.binaries[0]
        env = {"TTDR_HOME": str(home)}
        if options.hf_home:  # the model cache `tt serve` mounts at /hf; ttdr stages templates there
            env["HF_HOME"] = str(options.hf_home)
        up = [exe, "up", "--recipe", recipe, *(["--aiq"] if options.aiq else [])]
        shown = " ".join(["ttdr", *up[1:]])
        consent = f"Run `{shown}`, starting its app containers"
        if options.serves_models:
            consent = (
                f"Run `{shown}`: it serves the recipe's models "
                "(10-15 minutes from cold) and starts its app containers"
            )
        return Preparation(
            rows=rows,
            steps=[up],
            consent=consent,
            url=url,
            env=env,
        )

    def apply(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        for step in prep.steps:
            # Streamed: a first run builds images and waits on every endpoint.
            env.runner.stream(step, env={**os.environ, **prep.env}, tool=self.id)

    def handoff(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        # `ttdr up` exits non-zero unless every endpoint answered, and says where the UI is
        # itself; only an app already running needs telling.
        if not prep.steps:
            env.output.status(f"deep-research is already running at {prep.url}")

    def container_state(self, executable: str | None, runner) -> str:
        """running / absent / unknown: running while any container `ttdr down`
        would stop is up. Nothing to ask without docker."""
        services = self._running(runner)
        if services is None:
            return "unknown"
        return "running" if services else "absent"

    def stop(self, env: LaunchEnv, keep_models: bool = False) -> None:
        """`ttdr down`: the app and its models, or with keep_models only the app."""
        # From the folder the running app was started in, whatever $TTDR_HOME says now.
        home = next(iter((self._running(env.runner) or {}).values()), None) or self.home()
        argv = [env.executable, "down", *(["--keep-models"] if keep_models else [])]
        env.runner.stream(argv, env=self._env(home), tool=self.id)

    def disconnect_plan(self, executable: str | None, runner) -> str | None:
        """Nothing persists outside the app's own home folder, so there is never
        anything to undo."""
        return None

    def disconnect(self, env: LaunchEnv) -> None:
        pass

    def _env(self, home: Path | str) -> dict[str, str]:
        return {**os.environ, "TTDR_HOME": str(home)}

    def _running(self, runner) -> dict[str, str] | None:
        """{app service: the folder Compose started it from}, or None without docker."""
        docker = shutil.which("docker")
        if docker is None:
            return None
        result = runner.capture(
            [
                docker, "ps",
                "--filter", f"label={_COMPOSE}.project={_PROJECT}",
                "--format",
                f'{{{{.Label "{_COMPOSE}.service"}}}}\t'
                f'{{{{.Label "{_COMPOSE}.project.working_dir"}}}}',
            ],
            check=False,
            tool="docker",
        )
        if result.returncode != 0:
            return None
        rows = (line.split("\t") for line in result.stdout.splitlines())
        return {
            row[0]: row[1] for row in rows if len(row) == 2 and row[0] in _APP_SERVICES
        }

    def _ui_port(self, home: Path) -> int:
        """Where the UI listens: the port `ttdr up` recorded in data/ports.json."""
        try:
            return int(json.loads((home / "data" / "ports.json").read_text())["ui"])
        except (OSError, ValueError, KeyError, TypeError):
            return UI_PORT

    def _started_with(self, home: Path) -> Path | None:
        """The recipe the app was last started with: `ttdr up` records it in .env."""
        env = home / ".env"
        if not env.is_file():
            return None
        for line in env.read_text().splitlines():
            key, _, value = line.partition("=")
            if key.strip() == "TTDR_RECIPE":
                return Path(value.strip())
        return None
