# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Apps tt installs that serve their own models, chosen by recipe.

Such an app is a tool tt installs at its pin (`managed_tool`) and that lists its
recipes with `<app> recipes --json`: each recipe names the tt-model bundles it
serves, on which chips, and the models they answer as. tt picks the recipe whose
bundles are running, else the one asked for (the default unless `--recipe` names
another), and the app's own `up` serves it. tt never lets it serve a model on chips
or ports something else holds: it says what to stop, or which recipe fits what runs.

`RecipeApp` is that shared part, written against the recipe JSON alone. A subclass
supplies where the app keeps its files (`home`), the environment its commands run
in (`_env`), the recipe it last started with (`_started_with`), and how it starts,
reports and stops (the `Launcher` methods).
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

from ..errors import ExitCode, TTError
from .base import RunningModel
from .discovery import probe


@dataclass(frozen=True)
class Choice:
    recipe: dict  # one entry of `<app> recipes --json`
    serves_models: bool  # the app's `up` serves its models: the board is free for them


class RecipeApp:
    id: str
    binaries: tuple[str, ...]
    managed_tool: str
    # Its recipe, not tt's catalog, says what the models can do.
    requires_tool_calling = False
    model_requirement = "a bundle its recipes name"
    hands_over_terminal = False
    uses_recipes = True
    # The app's `up` prints its own progress and where the app is, so tt adds no summary table.
    reports_itself = True
    # The app's name in a sentence, when it is not its id ("Tacit", not "tacit").
    display_name: str | None = None

    @property
    def title(self) -> str:
        return self.display_name or self.id

    # -- what a subclass supplies ------------------------------------------------------
    def home(self) -> Path:
        raise NotImplementedError

    def _env(self, home: Path | str) -> dict[str, str]:
        """The environment the app's commands run in, os.environ included."""
        return dict(os.environ)

    def _started_with(self, home: Path) -> Path | None:
        """The recipe the app last started with, if it records one."""
        return None

    def running_bundles(self, containers: list[dict], recipes: list[dict]) -> list[str]:
        """The bundles tt-model's running containers serve, as this app's recipes name
        them: by default each container's repo label."""
        return sorted({c["repo"] for c in containers if c["repo"]})

    # -- recipes -----------------------------------------------------------------------
    def list_hint(self) -> str:
        return f"`tt launch {self.id} --list-recipes` shows every recipe."

    def recipes(self, executable: str, runner) -> list[dict]:
        """Every recipe the installed app ships (`<app> recipes --json`)."""
        result = runner.capture(
            [executable, "recipes", "--json"], env=self._env(self.home()), tool=self.id
        )
        try:
            return json.loads(result.stdout)
        except ValueError as exc:
            raise TTError(
                f"`{self.binaries[0]} recipes --json` did not print JSON.",
                why=str(exc),
                next_step="Re-run with --verbose and report this with `tt report issue`.",
                exit_code=ExitCode.TOOL_FAILED,
            ) from exc

    def choose(self, recipes: list[dict], wanted: str | None, bundles: list[str]) -> Choice:
        """--recipe, else the recipe whose bundles are running, else the default; served
        by the app's `up` only when nothing else holds its chips or ports."""
        if wanted:
            recipe = self._named(recipes, wanted)
        else:
            running = self.running_recipes(recipes, bundles)
            if len(running) > 1:
                names = ", ".join(r["name"] for r in running)
                raise TTError(
                    f"Several {self.title} recipes fit the models tt-model is serving.",
                    why=f"They all use what is running: {names}.",
                    next_step=f"Pick one: `tt launch {self.id} --recipe <name>`.",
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
        """`--list-recipes`: each described recipe and what it serves."""
        return [
            {
                "recipe": recipe["name"],
                "default": recipe["default"],
                "serves": _serves(recipe),
                "about": recipe["description"],
            }
            for recipe in recipes
            if recipe["description"]
        ]

    def can_start(self, recipes: list[dict], bundles: list[str]) -> bool:
        """Some recipe the app's `up` could serve now: nothing else holds its chips or ports."""
        return any(not any(self._conflicts(recipe, bundles)) for recipe in recipes)

    def model_bundles(self, bundles: list[str], executable: str | None, runner) -> list[str]:
        """Which of the running bundles are ones its recipes use."""
        if executable is None:
            return []
        known = {b for recipe in self.recipes(executable, runner) for b in recipe["bundles"]}
        return [bundle for bundle in bundles if bundle in known]

    def served_llm(self, recipe: dict) -> RunningModel:
        """The LLM, once every model of the recipe answers."""
        llm = None
        for model in filter(_openai, recipe["models"]):
            found = probe(model["url"])
            if not found:
                raise TTError(
                    f"{model['model']} is not answering at {model['url']} yet.",
                    why="Its bundle is running but still loading; starting now would have "
                    f"`{self.binaries[0]} up` serve it a second time.",
                    next_step=f"Watch `tt model logs {model['bundle']} --follow`, then re-run.",
                    exit_code=ExitCode.ERROR,
                    details={"tool": self.id, "model": model["model"], "url": model["url"]},
                )
            if "llm" in model["roles"]:
                llm = found[0]
        assert llm is not None
        return llm

    def serving_llm(self, executable: str, bundles: list[str], runner) -> str | None:
        """The LLM of the recipe whose bundles are serving: of its several models, the one a
        chat client wants (the others embed, rerank, see or speak)."""
        running = self.running_recipes(self.recipes(executable, runner), bundles)
        return next((m["model"] for r in running for m in r["models"] if "llm" in m["roles"]), None)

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

    # -- the board ---------------------------------------------------------------------
    def _default(self, recipes: list[dict]) -> dict:
        return next(recipe for recipe in recipes if recipe["default"])

    def _named(self, recipes: list[dict], wanted: str) -> dict:
        if wanted == "default":
            return self._default(recipes)
        for recipe in recipes:
            if wanted in (recipe["name"], recipe["path"]):
                return recipe
        listed = ", ".join(r["name"] for r in recipes if r["description"])
        raise TTError(
            f"{self.title} has no recipe {wanted!r}.",
            why=f"Its recipes: {listed}.",
            next_step=self.list_hint(),
            exit_code=ExitCode.USAGE,
            details={"recipe": wanted},
        )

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
        """What keeps the app's `up` from serving the recipe: other running bundles (they
        hold chips), or another model on the port of a cohost bundle (the app moves a
        bundle of its own to the next free port, but not a cohost's models)."""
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
                f"Or use what is running: `tt launch {self.id} --recipe {fits[0]['name']}`."
            )
        return TTError(
            f"{self.title} can't start its {name} recipe: something else holds the board.",
            why=why,
            next_step=" ".join([*steps, self.list_hint()]),
            exit_code=ExitCode.ERROR,
            details={"tool": self.id, "recipe": name, "serving": bundles},
        )


def _openai(model: dict) -> bool:
    """An OpenAI-compatible endpoint, which tt can ask what it serves."""
    return model["url"].rstrip("/").endswith("/v1")


def _serves(recipe: dict) -> str:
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


def _chips(chips: str) -> str:
    return f"chips {chips}" if "-" in chips or "," in chips else f"chip {chips}"
