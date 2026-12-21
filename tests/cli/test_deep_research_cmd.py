# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt deep-research`, against a fake `ttdr` and docker."""

import json
import os
from pathlib import Path

import pytest

from tenstorrent.cli import app
from tenstorrent.errors import ExitCode


@pytest.fixture(autouse=True)
def approve_prompts(monkeypatch):
    """Answer yes at the confirmation. Tests for the prompt itself patch these back."""
    monkeypatch.setattr("tenstorrent.commands.deep_research._stdin_isatty", lambda: True)
    monkeypatch.setattr("tenstorrent.commands.deep_research._stdout_isatty", lambda: True)
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda _: True)


COHOST = "raahemnabeel/cohost-ornith-35b-qwen3vl"
DEFAULT = "raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl"  # the default recipe's one bundle


@pytest.fixture
def deep_research(monkeypatch, tmp_path, fake_docker, model_manager_bin):
    """A fake `ttdr` that lists the recipes in fakes/data/ttdr_recipes.json and records
    anything else it ran with its TTDR_HOME, the endpoints answering (`serve.answering`),
    `serve.installs` (what tt asked the registry to install), `serve.installed()` (as if
    installed before), `serve.add_recipe(name)` (another recipe on the cohost-ornith-35b
    bundle) and
    `serve(*bundles, app_running=False, tag=...)` to set what docker reports (the app's
    images carry `tag`; `ttdr image-tag` prints FAKE_TTDR_IMAGE_TAG)."""
    from tenstorrent.launchers.base import RunningModel

    home = tmp_path / ".tt-deep-research"
    log = tmp_path / "ttdr.jsonl"
    exe = tmp_path / "ttdr"
    exe.write_text(
        "#!/usr/bin/env python3\n"
        "import json, os, sys\n"
        "if sys.argv[1:] == ['recipes', '--json']:\n"
        "    sys.exit(print(open(os.environ['FAKE_TTDR_RECIPES']).read()))\n"
        "if sys.argv[1:] == ['image-tag']:\n"
        "    sys.exit(print(os.environ['FAKE_TTDR_IMAGE_TAG']))\n"
        "open(os.environ['FAKE_TTDR_LOG'], 'a').write(\n"
        "    json.dumps({'argv': sys.argv[1:], 'home': os.environ.get('TTDR_HOME')}) + '\\n')\n"
    )
    exe.chmod(0o755)
    monkeypatch.setenv("TTDR_HOME", str(home))
    monkeypatch.setenv("FAKE_TTDR_LOG", str(log))
    monkeypatch.setenv("FAKE_TTDR_IMAGE_TAG", "316389bba082")  # what `ttdr image-tag` prints
    recipes_json = Path(__file__).parents[1] / "fakes" / "data" / "ttdr_recipes.json"
    monkeypatch.setenv("FAKE_TTDR_RECIPES", str(recipes_json))
    installs: list[str] = []

    def ensure(self, name, *, offline=False):
        installs.append(name)
        serve.offline = offline
        return exe

    # Not installed until tt installs it, which the registry records.
    monkeypatch.delenv("TT_TOOL_BIN_TT_DEEP_RESEARCH", raising=False)
    monkeypatch.setattr("tenstorrent.tools.registry.ToolRegistry.ensure", ensure)
    # Each port answers with the model the default recipe expects there.
    recipes = json.loads(recipes_json.read_text())
    served = {m["url"]: RunningModel(served_id=m["model"], base_url=m["url"])
              for m in recipes[0]["models"]}
    monkeypatch.setattr("tenstorrent.deep_research.probe", lambda url, **_: (
        [served[url]] if serve.answering and url in served else None
    ))

    def tt_model_calls() -> list[list[str]]:
        if not model_manager_bin.exists():
            return []
        return [json.loads(line)["argv"] for line in model_manager_bin.read_text().splitlines()]

    def serve(*bundles: str, app_running: bool = False, tag: str = "316389bba082"):
        containers = [
            {"Id": f"{i:012d}", "Labels": {
                "org.tenstorrent.tt-model": bundle.split("/")[1],
                "org.tenstorrent.tt-model.repo": bundle,
            }}
            for i, bundle in enumerate(bundles)
        ]
        if app_running:
            installed()  # since it is running
            containers += [
                {"Id": f"c0ffee00000{i}", "Config": {"Image": f"ttdr/{image}:{tag}"}, "Labels": {
                    "com.docker.compose.project": "ttdr",
                    "com.docker.compose.service": service,
                    "com.docker.compose.project.working_dir": str(home),
                }}
                for i, (service, image) in enumerate((("engine", "engine"), ("ui-deepagents", "ui")))
            ]
        fake_docker[0](containers)

    def installed() -> None:
        monkeypatch.setenv("TT_TOOL_BIN_TT_DEEP_RESEARCH", str(exe))

    def started_with(recipe_path: str) -> None:
        """What `ttdr up` last recorded in the home's .env."""
        home.mkdir(exist_ok=True)
        (home / ".env").write_text(f"TTDR_RECIPE={recipe_path}\n")

    def calls() -> list[dict]:
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def add_recipe(name: str) -> None:
        listed = json.loads(recipes_json.read_text())
        base = next(r for r in listed if r["name"] == "cohost-ornith-35b")
        listed.append({**base, "name": name, "path": f"recipes/{name}.toml", "default": False})
        extended = tmp_path / "ttdr_recipes.json"
        extended.write_text(json.dumps(listed))
        monkeypatch.setenv("FAKE_TTDR_RECIPES", str(extended))

    serve.home, serve.calls, serve.tt_model_calls = home, calls, tt_model_calls
    serve.add_recipe = add_recipe
    serve.installs, serve.installed, serve.started_with = installs, installed, started_with
    serve.answering = True
    return serve


@pytest.mark.fakes_only
def test_deep_research_installs_ttdr_and_runs_up_with_the_recipe_for_the_served_bundle(
    runner, deep_research
):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert deep_research.installs == ["tt-deep-research"]
    assert deep_research.calls() == [{
        "argv": ["up", "--recipe", "recipes/cohost-ornith-35b.toml"],
        "home": str(deep_research.home),
    }]
    assert "would start" not in result.output  # ttdr up reported; tt adds no table


@pytest.mark.fakes_only
def test_deep_research_default_is_one_cohost_bundle_ttdr_serves(runner, deep_research):
    """Nothing running: the default recipe starts; `ttdr up` serves its cohost bundle (with
    `tt serve`), tt only installs the app."""
    deep_research()
    deep_research.answering = False
    result = runner.invoke(app, ["deep-research", "start", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.tt_model_calls() == []  # ttdr serves it, not tt
    assert deep_research.installs == ["tt-deep-research"]
    assert deep_research.calls() == [{
        "argv": ["up", "--recipe", "recipe.toml"],
        "home": str(deep_research.home),
    }]
    assert "would start" not in result.output  # ttdr up reported; tt adds no table


@pytest.mark.fakes_only
def test_deep_research_asks_once_and_warns_a_cold_start_is_slow(
    runner, deep_research, monkeypatch
):
    deep_research()
    deep_research.answering = False
    asked: list[str] = []
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda q: asked.append(q) or True)
    result = runner.invoke(app, ["deep-research", "start", "--recipe", "default"])
    assert result.exit_code == 0, result.output
    assert len(asked) == 1
    assert "ttdr up --recipe recipe.toml" in asked[0] and "about 20 minutes" in asked[0]
    assert "195 GB" in asked[0]


@pytest.mark.fakes_only
def test_deep_research_declining_starts_nothing_when_none_is_running(
    runner, deep_research, monkeypatch
):
    deep_research()
    deep_research.answering = False
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda _: False)
    result = runner.invoke(app, ["deep-research", "start", "--recipe", "default"])
    assert result.exit_code == 0, result.output
    assert deep_research.tt_model_calls() == [] and deep_research.calls() == []


def _answer(monkeypatch, text: str) -> list[dict]:
    """Answer the recipe picker with `text`; returns how it was asked."""
    asked: list[dict] = []

    def prompt(question, **kwargs):
        asked.append({"question": question, "default": kwargs["default"]})
        return kwargs["value_proc"](text or kwargs["default"])

    monkeypatch.setattr("tenstorrent.commands.deep_research.prompt", prompt)
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda _: pytest.fail("asked twice"))
    return asked


@pytest.mark.fakes_only
def test_deep_research_offers_its_recipes_on_a_free_board(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    asked = _answer(monkeypatch, "6")  # in ttdr's order: 6 is ornith-35b
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert asked == [{"question": "Start which recipe", "default": "1"}]  # 1 is default
    assert deep_research.calls()[0]["argv"] == ["up", "--recipe", "recipes/ornith-35b.toml"]
    # Picking is the yes, so the picker says what starting one costs.
    assert "about 20 minutes" in result.output.replace("\n", " ")


@pytest.mark.fakes_only
def test_deep_research_asks_which_when_several_recipes_fit_what_is_running(
    runner, deep_research, monkeypatch
):
    deep_research(COHOST)
    deep_research.add_recipe("cohost-ornith-35b-variant")
    asked = _answer(monkeypatch, "1")
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert len(asked) == 1
    assert deep_research.calls()[0]["argv"] == ["up", "--recipe", "recipes/cohost-ornith-35b.toml"]
    assert "about 20 minutes" not in result.output.replace("\n", " ")  # its models are serving


@pytest.mark.fakes_only
def test_deep_research_without_a_terminal_refuses_without_yes(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    monkeypatch.setattr("tenstorrent.commands.deep_research._stdin_isatty", lambda: False)
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == ExitCode.USAGE
    assert "Refusing to make changes without confirmation" in result.output.replace("\n", " ")
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_yes_names_the_recipes_that_fit_instead_of_picking(runner, deep_research):
    deep_research(COHOST)
    deep_research.add_recipe("cohost-ornith-35b-variant")
    result = runner.invoke(app, ["deep-research", "start", "--yes"])
    assert result.exit_code == ExitCode.USAGE
    assert "cohost-ornith-35b-variant" in result.output.replace("\n", "")
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_recipes_starts_the_one_picked(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    _answer(monkeypatch, "1")
    result = runner.invoke(app, ["deep-research", "recipes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == ["up", "--recipe", "recipe.toml"]


@pytest.mark.fakes_only
def test_deep_research_recipes_starts_nothing_on_enter(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False
    _answer(monkeypatch, "")
    result = runner.invoke(app, ["deep-research", "recipes"])
    assert result.exit_code == 0, result.output
    assert "deep-research recipes" in result.output  # the table it picked from
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_recipes_redirected_prints_the_table_and_asks_nothing(
    runner, deep_research, monkeypatch
):
    deep_research()
    deep_research.answering = False
    monkeypatch.setattr("tenstorrent.commands.deep_research._stdout_isatty", lambda: False)
    monkeypatch.setattr(
        "tenstorrent.commands.deep_research.prompt", lambda *a, **k: pytest.fail("prompted")
    )
    result = runner.invoke(app, ["deep-research", "recipes"])
    assert result.exit_code == 0, result.output
    assert "cohost-ornith-35b" in result.stdout
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_says_what_to_stop_when_other_models_hold_the_board(runner, deep_research):
    deep_research("someone/else")
    deep_research.answering = False
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == ExitCode.ERROR
    output = result.output.replace("\n", " ")
    assert "tt model stop someone/else" in output and "deep-research recipes" in output
    assert deep_research.tt_model_calls() == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_starts_a_named_recipe_on_a_free_board(runner, deep_research):
    deep_research()
    deep_research.answering = False
    result = runner.invoke(app, ["deep-research", "start", "--recipe", "cohost-ornith-35b", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == [
        "up", "--recipe", "recipes/cohost-ornith-35b.toml"
    ]


@pytest.mark.fakes_only
def test_deep_research_lists_its_recipes(runner, deep_research):
    deep_research(COHOST)
    deep_research.answering = False
    result = runner.invoke(app, ["deep-research", "recipes", "--json"])
    assert result.exit_code == 0, result.output
    rows = json.loads(result.stdout)
    assert [r["recipe"] for r in rows] == [
        "cohost-qwen38-27b-dflash", "cohost-inkling-2-mini", "cohost-ornith-35b",
        "cohost-qwen4-35b-regen", "inkling-2-mini-split", "ornith-35b", "web-search-tavily",
    ]
    assert set(rows[0]) == {"recipe", "default", "serves", "disk", "about"}
    assert rows[0]["disk"] == "195 GB"
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_does_not_serve_over_another_model(runner, deep_research, monkeypatch):
    from tenstorrent.launchers.base import RunningModel

    deep_research()  # nothing of its own running, but another model answers on 8000
    other = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://localhost:8000/v1")
    monkeypatch.setattr("tenstorrent.deep_research.probe", lambda url, **_: (
        [other] if ":8000/" in url else None
    ))
    # A cohost bundle's ports are fixed; ttdr moves only a bundle of its own.
    result = runner.invoke(app, ["deep-research", "start", "--recipe", "cohost-ornith-35b"])
    assert result.exit_code == ExitCode.ERROR
    assert "Qwen/Qwen3-32B" in result.output.replace("\n", " ")
    assert deep_research.tt_model_calls() == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_dry_run_shows_the_default_recipe(runner, deep_research):
    deep_research()
    deep_research.installed()
    deep_research.answering = False
    result = runner.invoke(app, ["deep-research", "start", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["recipe"] == "recipe.toml"
    assert payload["steps"][0][1:] == ["up", "--recipe", "recipe.toml"]
    assert payload["serves"].startswith("one bundle on chips 0-3: Qwen3.8-27B")
    assert payload["disk"] == "up to 195 GB on a first start"
    assert deep_research.installs == [] and deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_dry_run_before_it_is_installed_installs_nothing(runner, deep_research):
    deep_research()
    result = runner.invoke(app, ["deep-research", "start", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {"tool": "deep-research", "installed": False}
    assert deep_research.installs == []


@pytest.mark.fakes_only
def test_deep_research_recipe_override_skips_matching(runner, deep_research):
    deep_research()  # nothing matched by bundle, but the endpoints answer
    result = runner.invoke(app, ["deep-research", "start", "--recipe", "web-search-tavily"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"][-1] == "recipes/web-search-tavily.toml"


@pytest.mark.fakes_only
def test_deep_research_dry_run_starts_nothing(runner, deep_research, monkeypatch):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    deep_research.installed()
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda _: pytest.fail("asked"))
    result = runner.invoke(app, ["deep-research", "start", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []
    payload = json.loads(result.stdout)
    assert payload["steps"][0][1:] == ["up", "--recipe", "recipes/cohost-ornith-35b.toml"]
    assert payload["applied"] is False
    assert payload["url"] == "http://localhost:3000"


@pytest.mark.fakes_only
def test_deep_research_declining_starts_nothing(runner, deep_research, monkeypatch):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda _: False)
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_deep_research_already_running_is_not_restarted(runner, deep_research):
    deep_research(COHOST, app_running=True)
    deep_research.home.mkdir()
    (deep_research.home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []
    assert "http://localhost:3000" in result.output


@pytest.mark.fakes_only
def test_deep_research_named_recipe_already_running_is_not_restarted(runner, deep_research):
    deep_research(COHOST, app_running=True)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["deep-research", "start", "--recipe", "cohost-ornith-35b"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []
    assert "already running" in result.output


@pytest.mark.fakes_only
def test_deep_research_start_json_reports_the_port_ttdr_up_chose(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.answering = False

    def up(self, plan, runner):  # port 3000 was taken, so `ttdr up` recorded 3002
        (deep_research.home / "data").mkdir(parents=True)
        (deep_research.home / "data" / "ports.json").write_text('{"ui": 3002}')

    monkeypatch.setattr("tenstorrent.deep_research.DeepResearch.start", up)
    result = runner.invoke(app, ["deep-research", "start", "--yes", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["url"] == "http://localhost:3002"


@pytest.mark.fakes_only
def test_deep_research_ctrl_c_while_serving_says_how_to_stop_the_models(
    runner, deep_research, monkeypatch
):
    deep_research()
    deep_research.answering = False

    def interrupted(self, plan, runner):
        raise KeyboardInterrupt

    monkeypatch.setattr("tenstorrent.deep_research.DeepResearch.start", interrupted)
    result = runner.invoke(app, ["deep-research", "start", "--yes"])
    assert result.exit_code == ExitCode.INTERRUPTED
    assert "`tt deep-research stop` stops them" in result.output.replace("\n", " ")


@pytest.mark.fakes_only
def test_deep_research_installs_offline_when_asked(runner, deep_research):
    deep_research()
    deep_research.answering = False
    result = runner.invoke(app, ["--offline", "deep-research", "start", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.offline is True


@pytest.mark.fakes_only
def test_deep_research_an_app_an_earlier_ttdr_started_is_brought_up_again(
    runner, deep_research, monkeypatch
):
    """A new pin builds new app images: tt sees the running ones carry another tag and runs
    `ttdr up` instead of saying the app is already running."""
    deep_research(COHOST, app_running=True, tag="0123456789ab")
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    asked: list[str] = []
    monkeypatch.setattr("tenstorrent.commands.deep_research.confirm", lambda q: asked.append(q) or True)
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == [{
        "argv": ["up", "--recipe", "recipes/cohost-ornith-35b.toml"],
        "home": str(deep_research.home),
    }]
    assert "already running" not in result.output
    assert len(asked) == 1 and "earlier tt-deep-research" in asked[0]
    assert "about 20 minutes" not in asked[0]  # the models keep serving


@pytest.mark.fakes_only
def test_deep_research_without_image_tag_leaves_the_running_app(
    runner, deep_research, monkeypatch
):
    """A ttdr without `image-tag` can't say which images it builds: the app stays up."""
    deep_research(COHOST, app_running=True, tag="0123456789ab")
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    monkeypatch.delenv("FAKE_TTDR_IMAGE_TAG")  # the fake then exits non-zero
    result = runner.invoke(app, ["deep-research", "start"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == []
    assert "already running" in result.output


@pytest.mark.fakes_only
def test_deep_research_aiq_runs_up_with_it(runner, deep_research):
    deep_research(COHOST)
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["deep-research", "start", "--aiq", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == [
        "up", "--recipe", "recipes/cohost-ornith-35b.toml", "--aiq"
    ]


@pytest.mark.fakes_only
def test_deep_research_aiq_adds_it_to_an_app_running_without(runner, deep_research):
    deep_research(COHOST, app_running=True)  # ui-deepagents only
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    result = runner.invoke(app, ["deep-research", "start", "--aiq", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"][-1] == "--aiq"


@pytest.mark.fakes_only
def test_deep_research_starts_over_a_checkouts_leftover_ui(
    runner, deep_research, fake_docker
):
    """A UI left running from a git checkout, with no engine, is not the app running."""
    deep_research(COHOST)
    deep_research.installed()
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    fake_docker[0]([
        {"Id": "000000000000", "Labels": {
            "org.tenstorrent.tt-model": COHOST.split("/")[1],
            "org.tenstorrent.tt-model.repo": COHOST,
        }},
        {"Id": "c0ffee000000", "Labels": {
            "com.docker.compose.project": "ttdr",
            "com.docker.compose.service": "ui-deepagents",
            "com.docker.compose.project.working_dir": "/home/someone/tt-deep-research",
        }},
    ])
    result = runner.invoke(app, ["deep-research", "start", "--yes"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"][0] == "up"
    assert "already running" not in result.output


@pytest.mark.fakes_only
def test_stop_deep_research_runs_ttdr_down_where_it_was_started(runner, deep_research, monkeypatch):
    deep_research(COHOST, app_running=True)
    monkeypatch.setenv("TTDR_HOME", "/somewhere/else")
    result = runner.invoke(app, ["deep-research", "stop"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls() == [{"argv": ["down"], "home": str(deep_research.home)}]


@pytest.mark.fakes_only
def test_stop_deep_research_keep_models_tells_ttdr(runner, deep_research):
    deep_research(COHOST, app_running=True)
    result = runner.invoke(app, ["deep-research", "stop", "--keep-models"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == ["down", "--keep-models"]
    assert deep_research.tt_model_calls() == []  # ttdr stops its models, not tt


@pytest.mark.fakes_only
def test_stop_deep_research_stops_models_that_outlived_the_app(runner, deep_research):
    deep_research(COHOST)
    deep_research.installed()
    result = runner.invoke(app, ["deep-research", "stop"])
    assert result.exit_code == 0, result.output
    assert deep_research.calls()[0]["argv"] == ["down"]


@pytest.mark.fakes_only
def test_stop_deep_research_when_it_is_not_running_installs_nothing(runner, deep_research):
    deep_research(COHOST)
    result = runner.invoke(app, ["deep-research", "stop"])
    assert result.exit_code == 0, result.output
    assert "not running" in result.output
    assert deep_research.installs == [] and deep_research.calls() == []



@pytest.mark.fakes_only
def test_a_client_defaults_to_deep_researchs_llm_among_its_models(
    runner, deep_research, monkeypatch, tmp_path
):
    """The recipe also serves an embedder and a reranker; a chat client wants its LLM."""
    from tenstorrent.launchers.base import RunningModel

    deep_research(DEFAULT)
    deep_research.installed()
    hermes = tmp_path / "hermes"
    hermes.write_text("#!/bin/sh\nexit 0\n")
    hermes.chmod(0o755)
    monkeypatch.setenv("TT_TOOL_BIN_HERMES", str(hermes))
    served = [
        RunningModel(served_id=m, base_url=f"http://127.0.0.1:{port}/v1")
        for m, port in [("Qwen/Qwen3-VL-Embedding-8B", 8005), ("Qwen/Qwen3.8-27B", 8000),
                        ("Qwen/Qwen3-VL-Reranker-8B", 8004)]
    ]
    monkeypatch.setattr("tenstorrent.commands.launch._discover_local", lambda appctx: served)
    monkeypatch.setattr("tenstorrent.commands.launch._stdin_isatty", lambda: True)
    monkeypatch.setattr("tenstorrent.commands.launch.confirm", lambda _: True)
    passed: dict = {}

    def fake_execvpe(file, argv, env):
        passed["argv"] = list(argv)
        raise SystemExit(0)

    monkeypatch.setattr("tenstorrent.tools.runner.os.execvpe", fake_execvpe)
    result = runner.invoke(app, ["launch", "hermes"])
    assert result.exit_code == 0, result.output
    assert passed["argv"][-1] == "Qwen/Qwen3.8-27B"
    assert "choose with --model" not in result.output


def test_group_help_lists_its_commands(runner):
    result = runner.invoke(app, ["deep-research", "--help"])
    assert result.exit_code == 0
    for command in ("start", "stop", "recipes", "status"):
        assert command in result.output


@pytest.mark.fakes_only
def test_deep_research_dry_run_shows_what_it_would_start(runner, deep_research):
    deep_research()
    deep_research.installed()
    deep_research.answering = False
    result = runner.invoke(app, ["deep-research", "start", "--dry-run"])
    assert result.exit_code == 0, result.output
    assert "would start" in result.output
    assert "ttdr up serves the models" in result.output
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_status_before_it_is_installed(runner, deep_research):
    deep_research()
    result = runner.invoke(app, ["deep-research", "status", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "tool": "deep-research", "installed": False, "running": False, "url": None, "recipe": None,
        "bundles": [],
    }
    assert deep_research.installs == []


@pytest.mark.fakes_only
def test_status_names_the_running_app_and_its_recipe(runner, deep_research):
    deep_research(COHOST, app_running=True)
    result = runner.invoke(app, ["deep-research", "status", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["running"] is True and payload["url"] == "http://localhost:3000"
    assert payload["recipe"] == "cohost-ornith-35b"


@pytest.mark.fakes_only
def test_status_shows_what_a_failed_start_left_serving(runner, deep_research):
    """A start that failed partway leaves some of a recipe's bundles: no recipe is serving,
    but status names them rather than looking stopped."""
    left = ["raahemnabeel/qwen3-vl-embedding-8b", "raahemnabeel/qwen3-vl-reranker-8b"]
    deep_research(*left)
    deep_research.installed()
    result = runner.invoke(app, ["deep-research", "status", "--json"])
    assert result.exit_code == 0, result.output
    payload = json.loads(result.stdout)
    assert payload["recipe"] is None and payload["bundles"] == left
    human = runner.invoke(app, ["deep-research", "status"])
    assert "part of a recipe" in human.output and "no recipe serving" not in human.output


@pytest.mark.fakes_only
def test_status_and_stop_say_when_docker_does_not_answer(runner, deep_research, monkeypatch):
    deep_research()
    deep_research.installed()
    monkeypatch.setattr(
        "tenstorrent.deep_research.DeepResearch._running", lambda self, runner: None
    )
    status = runner.invoke(app, ["deep-research", "status", "--json"])
    assert status.exit_code == 0, status.output
    assert json.loads(status.stdout)["running"] is None
    assert "Docker did not answer" in runner.invoke(app, ["deep-research", "status"]).output
    stopped = runner.invoke(app, ["deep-research", "stop"])
    assert stopped.exit_code == ExitCode.TOOL_FAILED
    assert "Docker did not answer" in stopped.output.replace("\n", " ")
    assert deep_research.calls() == []


@pytest.mark.fakes_only
def test_status_with_a_garbled_env_still_reports(runner, deep_research):
    deep_research(COHOST, app_running=True)
    deep_research.add_recipe("cohost-ornith-35b-variant")  # two fit, so status reads .env
    deep_research.home.mkdir()
    (deep_research.home / ".env").write_bytes(b"TTDR_RECIPE=\xff\xfe\n")
    result = runner.invoke(app, ["deep-research", "status", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["running"] is True


@pytest.mark.fakes_only
@pytest.mark.skipif(os.geteuid() == 0, reason="root reads any file")
def test_status_with_an_unreadable_env_still_reports(runner, deep_research):
    deep_research(COHOST, app_running=True)
    deep_research.add_recipe("cohost-ornith-35b-variant")  # two fit, so status reads .env
    deep_research.started_with("recipes/cohost-ornith-35b.toml")
    (deep_research.home / ".env").chmod(0)
    result = runner.invoke(app, ["deep-research", "status", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["running"] is True


@pytest.mark.fakes_only
def test_a_failing_ttdr_does_not_stop_another_clients_launch(
    runner, deep_research, monkeypatch, tmp_path
):
    """A broken recipe makes `ttdr recipes` fail; `tt launch` falls back to its usual pick."""
    from tenstorrent.launchers.base import RunningModel

    deep_research(DEFAULT)
    deep_research.installed()
    monkeypatch.setenv("FAKE_TTDR_RECIPES", str(tmp_path / "missing.json"))  # the fake exits 1
    served = [
        RunningModel(served_id=m, base_url=f"http://127.0.0.1:{port}/v1")
        for m, port in [("Qwen/Qwen3-VL-Embedding-8B", 8005), ("Qwen/Qwen3.8-27B", 8000)]
    ]
    monkeypatch.setattr("tenstorrent.commands.launch._discover_local", lambda appctx: served)
    result = runner.invoke(app, ["launch", "openwebui", "--dry-run", "--json"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["model"] == "Qwen/Qwen3-VL-Embedding-8B"
