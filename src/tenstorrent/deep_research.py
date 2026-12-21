# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt-deep-research: the app `tt deep-research` installs, starts and stops.

tt installs tt-deep-research at its pin on first use, and `ttdr up` starts the app from
its home folder ($TTDR_HOME, default ~/.tt-deep-research), which ttdr fills and keeps the
data in. `ttdr recipes --json` lists its recipes with the tt-model bundles each serves and
on which chips. tt starts the recipe whose bundles are running, else the one asked for
(the default unless --recipe names another), which `ttdr up` then serves itself. It never
lets `ttdr up` serve a model on chips or ports something else holds: it says what to stop,
or which recipe fits what runs. An app already up is left alone, unless an earlier ttdr
started it: its images then carry another tag than `ttdr image-tag` prints, and `ttdr up`
replaces them.
"""

from __future__ import annotations

import json
import os
import shutil
from dataclasses import dataclass, field
from pathlib import Path

from .backends.serving.model_manager import ModelManagerBackend
from .errors import ExitCode, TTError
from .launchers.base import RunningModel
from .launchers.discovery import probe

TOOL = "tt-deep-research"  # its entry in tools/supplement.toml
DEFAULT_HOME = "~/.tt-deep-research"
UI_PORT = 3000  # ttdr moves it to the next free port when another program holds it
LIST_HINT = "`tt deep-research recipes` shows every recipe."
_COMPOSE = "com.docker.compose"
_PROJECT = "ttdr"
# The app's own services: its data services (Qdrant, SearXNG, Redis) alone don't mean it's up.
_APP_SERVICES = frozenset({"engine", "aiq", "ui", "deepagents", "ui-deepagents", "ocr"})


@dataclass(frozen=True)
class _Container:
    home: str  # the folder Compose started it from
    image: str  # e.g. ttdr/engine:316389bba082


@dataclass(frozen=True)
class Choice:
    recipe: dict  # one entry of `ttdr recipes --json`
    serves_models: bool  # `ttdr up` serves its models: the board is free for them


@dataclass(frozen=True)
class Plan:
    rows: dict[str, str]
    url: str
    steps: list[list[str]] = field(default_factory=list)  # empty: already running
    consent: str | None = None
    env: dict[str, str] = field(default_factory=dict)


def installed(registry) -> str | None:
    """The installed `ttdr`, or None. Never installs."""
    try:
        return str(registry.resolve(TOOL))
    except TTError:
        return None


def running_bundles(appctx) -> list[str]:
    """tt-model bundles being served now."""
    try:
        return ModelManagerBackend(
            appctx.registry, appctx.runner, appctx.config, appctx.output
        ).running_repos()
    except TTError:
        return []


def serving_llm(appctx) -> str | None:
    """The LLM of the recipe whose bundles are serving: of its several models, the one a
    chat client wants (the others embed and rerank)."""
    bundles = running_bundles(appctx)
    executable = installed(appctx.registry) if bundles else None
    if executable is None:
        return None
    app = DeepResearch()
    running = app.running_recipes(app.recipes(executable, appctx.runner), bundles)
    return next((m["model"] for r in running for m in r["models"] if "llm" in m["roles"]), None)


class DeepResearch:
    id = "deep-research"

    def home(self) -> Path:
        """Where ttdr keeps the app's files and data."""
        return Path(os.environ.get("TTDR_HOME") or DEFAULT_HOME).expanduser()

    def recipes(self, executable: str, runner) -> list[dict]:
        """Every recipe the installed ttdr ships (`ttdr recipes --json`)."""
        result = runner.capture(
            [executable, "recipes", "--json"], env=self._env(self.home()), tool=self.id
        )
        try:
            return json.loads(result.stdout)
        except ValueError as exc:
            raise TTError(
                "`ttdr recipes --json` did not print JSON.",
                why=str(exc),
                next_step="Re-run with --verbose and report this with `tt report issue`.",
                exit_code=ExitCode.TOOL_FAILED,
            ) from exc

    def choose(self, recipes: list[dict], wanted: str | None, bundles: list[str]) -> Choice:
        """--recipe, else the recipe whose bundles are running, else the default; served
        by `ttdr up` only when nothing else holds its chips or ports."""
        if wanted:
            recipe = self._named(recipes, wanted)
        else:
            running = self.running_recipes(recipes, bundles)
            if len(running) > 1:
                names = ", ".join(r["name"] for r in running)
                raise TTError(
                    "Several deep-research recipes fit the models tt-model is serving.",
                    why=f"They all use what is running: {names}.",
                    next_step="Pick one: `tt deep-research start --recipe <name>`.",
                    exit_code=ExitCode.USAGE,
                    details={"tool": self.id, "recipes": [r["name"] for r in running]},
                )
            if running:
                return Choice(running[0], serves_models=False)
            recipe = self._default(recipes)
        if self._ready(recipe, bundles):
            return Choice(recipe, serves_models=False)
        others, port = self._conflicts(recipe, bundles)
        if others or port:
            raise self._blocked(recipe, recipes, bundles, others, port)
        return Choice(recipe, serves_models=True)

    def listed(self, recipes: list[dict]) -> list[dict]:
        """Each described recipe and what it serves."""
        return [
            {
                "recipe": recipe["name"],
                "default": recipe["default"],
                "serves": serves(recipe),
                "disk": _disk(recipe),
                "about": recipe["description"],
            }
            for recipe in recipes
            if recipe["description"]
        ]

    def can_start(self, recipes: list[dict], bundles: list[str]) -> bool:
        """Some recipe `ttdr up` could serve now: nothing else holds its chips or ports."""
        return any(not any(self._conflicts(recipe, bundles)) for recipe in recipes)

    def model_bundles(self, bundles: list[str], executable: str | None, runner) -> list[str]:
        """Which of the running bundles are ones its recipes use."""
        if executable is None or not bundles:
            return []
        known = {b for recipe in self.recipes(executable, runner) for b in recipe["bundles"]}
        return [bundle for bundle in bundles if bundle in known]

    def served_llm(self, recipe: dict) -> RunningModel:
        """The LLM, once every model of the recipe answers."""
        wanted = llm_of(recipe)["model"]
        llm = None
        for model in filter(_openai, recipe["models"]):
            found = probe(model["url"])
            if not found:
                raise TTError(
                    f"{model['model']} is not answering at {model['url']} yet.",
                    why="Its bundle is running but still loading; starting now would have "
                    "`ttdr up` serve it a second time.",
                    next_step=f"Watch `tt model logs {_bundle_of(model, recipe)} --follow`, "
                    "then re-run.",
                    exit_code=ExitCode.ERROR,
                    details={"tool": self.id, "model": model["model"], "url": model["url"]},
                )
            if model["model"] == wanted:
                llm = found[0]
        if llm is None:
            raise _malformed(f"The {recipe['name']} recipe's LLM is not an OpenAI endpoint.")
        return llm

    def plan(
        self,
        recipe: str,
        *,
        serves_models: bool,
        disk_gb: int | None = None,
        aiq: bool,
        hf_home: Path | None,
        executable: str | None,
        runner,
    ) -> Plan:
        """`ttdr up` for `recipe` (a path relative to the home), or nothing to run when
        the app is already up on it."""
        home = self.home()
        rows = {"home": str(home), "recipe": recipe}
        url = self.url()
        # Up already: this home's engine and a UI run (not a checkout's leftovers), its models
        # serve, and it was started with this recipe, by this ttdr.
        ours = {s: c for s, c in (self._running(runner) or {}).items() if Path(c.home) == home}
        app_up = "engine" in ours and bool(ours.keys() & {"ui", "ui-deepagents"})
        same = app_up and not serves_models and self._started_with(home) == Path(recipe)
        stale = same and self._stale(ours["engine"], executable, home, runner)
        if same and not stale and (not aiq or "aiq" in ours):
            return Plan(rows={**rows, "app": "already running"}, url=url)
        env = {"TTDR_HOME": str(home)}
        if hf_home:  # the model cache `tt serve` mounts at /hf; ttdr stages templates there
            env["HF_HOME"] = str(hf_home)
        up = [executable or "ttdr", "up", "--recipe", recipe, *(["--aiq"] if aiq else [])]
        shown = " ".join(["ttdr", *up[1:]])
        consent = f"Run `{shown}`, starting its app containers"
        if stale:
            rows["app"] = "started by an earlier tt-deep-research"
            consent = (
                f"Run `{shown}`: the running app was started by an earlier tt-deep-research, "
                "so it builds this one's app images and restarts the app containers "
                "(the models keep serving)"
            )
        if serves_models:
            fills = f", filling up to {disk_gb} GB of disk" if disk_gb else ""
            consent = (
                f"Run `{shown}`: it serves the recipe's models (about 20 minutes "
                f"from cold, plus the first download{fills}) and starts its app containers"
            )
        return Plan(rows=rows, url=url, steps=[up], consent=consent, env=env)

    def start(self, plan: Plan, runner) -> None:
        for step in plan.steps:
            # Streamed: a first run builds images and waits on every endpoint.
            runner.stream(step, env={**os.environ, **plan.env}, tool=self.id)

    def is_running(self, runner) -> bool | None:
        """Any container `ttdr down` would stop is up; None when docker can't be asked."""
        running = self._running(runner)
        return None if running is None else bool(running)

    def stop(self, executable: str, runner, keep_models: bool = False) -> None:
        """`ttdr down`: the app and its models, or with keep_models only the app."""
        # From the folder the running app was started in, whatever $TTDR_HOME says now.
        running = next(iter((self._running(runner) or {}).values()), None)
        home = running.home if running else self.home()
        argv = [executable, "down", *(["--keep-models"] if keep_models else [])]
        runner.stream(argv, env=self._env(home), tool=self.id)

    def url(self) -> str:
        """Where the UI listens: the port `ttdr up` recorded in data/ports.json."""
        try:
            port = int(json.loads((self.home() / "data" / "ports.json").read_text())["ui"])
        except (OSError, ValueError, KeyError, TypeError):
            port = UI_PORT
        return f"http://localhost:{port}"

    def _env(self, home: Path | str) -> dict[str, str]:
        return {**os.environ, "TTDR_HOME": str(home)}

    def _default(self, recipes: list[dict]) -> dict:
        default = next((recipe for recipe in recipes if recipe["default"]), None)
        if default is None:
            raise _malformed("None of its recipes is the default.")
        return default

    def _named(self, recipes: list[dict], wanted: str) -> dict:
        if wanted == "default":
            return self._default(recipes)
        for recipe in recipes:
            if wanted in (recipe["name"], recipe["path"]):
                return recipe
        listed = ", ".join(r["name"] for r in recipes if r["description"])
        raise TTError(
            f"deep-research has no recipe {wanted!r}.",
            why=f"Its recipes: {listed}.",
            next_step=LIST_HINT,
            exit_code=ExitCode.USAGE,
            details={"recipe": wanted},
        )

    def running_recipes(self, recipes: list[dict], bundles: list[str]) -> list[dict]:
        """Listed recipes whose bundles tt-model is serving now. Where several share them,
        the one the app last started with, else the default, settles it."""
        fits = [
            r for r in recipes
            if r["description"] and r["bundles"] and set(r["bundles"]) <= set(bundles)
        ]
        last = self._started_with(self.home())
        for preferred in (lambda r: Path(r["path"]) == last, lambda r: r["default"]):
            settled = [r for r in fits if preferred(r)]
            if settled:
                return settled[:1]
        return fits

    def _ready(self, recipe: dict, bundles: list[str]) -> bool:
        """Its bundles are running, or its models already answer (served some other way)."""
        if set(recipe["bundles"]) <= set(bundles):
            return True
        return all(self._serving(m) == m["model"] for m in recipe["models"] if _openai(m))

    def _serving(self, model: dict) -> str | None:
        """The model a recipe model's URL answers with, if any."""
        found = probe(model["url"]) if _openai(model) else None
        return found[0].served_id if found else None

    def _conflicts(self, recipe: dict, bundles: list[str]) -> tuple[list[str], str | None]:
        """What keeps `ttdr up` from serving the recipe: other running bundles (they hold
        chips), or another model on the port of a cohost bundle (ttdr moves a bundle of
        its own to the next free port, but not a cohost's models)."""
        others = [b for b in bundles if b not in recipe["bundles"]]
        hosts = {m["cohosted_with"] for m in recipe["models"]}
        for model in recipe["models"]:
            movable = model["bundle"] and model["name"] not in hosts
            if movable or model["cohosted_with"] or model["bundle"] in bundles:
                continue
            serving = self._serving(model)
            if serving and serving != model["model"]:
                return others, f"{model['url']} already serves {serving}"
        return others, None

    def _blocked(
        self,
        recipe: dict,
        recipes: list[dict],
        bundles: list[str],
        others: list[str],
        port: str | None,
    ) -> TTError:
        name = recipe["name"]
        if others:
            why = f"tt-model is serving {', '.join(others)}, on chips the {name} recipe needs."
            steps = [f"Free the board with `tt model stop {' '.join(others)}`, then re-run."]
        else:
            why = f"{port}, not a tt-model bundle."
            steps = ["Stop that server, then re-run."]
        fits = self.running_recipes(recipes, bundles)
        if fits:
            steps.append(
                f"Or use what is running: `tt deep-research start --recipe {fits[0]['name']}`."
            )
        return TTError(
            f"deep-research can't start its {name} recipe: something else holds the board.",
            why=why,
            next_step=" ".join([*steps, LIST_HINT]),
            exit_code=ExitCode.ERROR,
            details={"tool": self.id, "recipe": name, "serving": bundles},
        )

    def _stale(self, engine: _Container, executable: str | None, home: Path, runner) -> bool:
        """The running app's images are not the ones this ttdr builds (`ttdr image-tag`):
        an earlier ttdr started it. Unknown (a ttdr without the command) counts as current."""
        if executable is None:
            return False
        result = runner.capture(
            [executable, "image-tag"], env=self._env(home), check=False, tool=self.id
        )
        tag = result.stdout.strip() if result.returncode == 0 else ""
        return bool(tag) and engine.image.rpartition(":")[2] != tag

    def _running(self, runner) -> dict[str, _Container] | None:
        """{app service: where Compose started it from and its image}; None when docker is
        installed but doesn't answer."""
        docker = shutil.which("docker")
        if docker is None:  # the app runs in docker: without it, nothing runs
            return {}
        result = runner.capture(
            [
                docker, "ps",
                "--filter", f"label={_COMPOSE}.project={_PROJECT}",
                "--format",
                f'{{{{.Label "{_COMPOSE}.service"}}}}\t'
                f'{{{{.Label "{_COMPOSE}.project.working_dir"}}}}\t{{{{.Image}}}}',
            ],
            check=False,
            tool="docker",
        )
        if result.returncode != 0:
            return None
        rows = (line.split("\t") for line in result.stdout.splitlines())
        return {
            row[0]: _Container(row[1], row[2])
            for row in rows
            if len(row) == 3 and row[0] in _APP_SERVICES
        }

    def _started_with(self, home: Path) -> Path | None:
        """The recipe the app was last started with: `ttdr up` records it in .env."""
        try:
            lines = (home / ".env").read_text().splitlines()
        except (OSError, UnicodeDecodeError):  # missing or unreadable, like ttdr's own reader
            return None
        for line in lines:
            key, _, value = line.partition("=")
            if key.strip() == "TTDR_RECIPE":
                return Path(value.strip())
        return None


def llm_of(recipe: dict) -> dict:
    """The recipe's LLM: of its models, the one a chat client wants."""
    llm = next((m for m in recipe["models"] if "llm" in m["roles"]), None)
    if llm is None:
        raise _malformed(f"The {recipe['name']} recipe has no LLM.")
    return llm


def _malformed(why: str) -> TTError:
    return TTError(
        "`ttdr recipes --json` listed a recipe tt can't start.",
        why=why,
        next_step="Report this with `tt report issue`.",
        exit_code=ExitCode.TOOL_FAILED,
    )


def _openai(model: dict) -> bool:
    """An OpenAI-compatible endpoint, which tt can ask what it serves."""
    return model["url"].rstrip("/").endswith("/v1")


def serves(recipe: dict) -> str:
    """What a recipe serves, and on which chips: "one bundle on chips 0-3: A, B, C" or
    "A (chips 0-1), B (chip 2), C (chip 3)"."""
    models = recipe["models"]
    host = next((m for m in models if m["name"] in {x["cohosted_with"] for x in models}), None)
    names = [m["model"].split("/")[-1] for m in models]
    if host:
        return f"one bundle on {_chips(host['chips'])}: " + ", ".join(names)
    return ", ".join(
        f"{name} ({_chips(m['chips'])})" if m["chips"] else name for name, m in zip(names, models)
    )


def _disk(recipe: dict) -> str:
    """The disk a first start fills, when the recipe states it (older ttdr: never)."""
    gb = recipe.get("disk_gb")
    return f"{gb} GB" if gb else ""


def _chips(chips: str) -> str:
    return f"chips {chips}" if "-" in chips or "," in chips else f"chip {chips}"


def _bundle_of(model: dict, recipe: dict) -> str:
    """The bundle serving a model: a cohosted model's is its host's."""
    host = model["cohosted_with"]
    return next((m["bundle"] for m in recipe["models"] if m["name"] == host), model["bundle"])
