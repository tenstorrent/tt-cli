# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt-deep-research: recipe choice, `ttdr up` plans and app state, with a fake runner."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from tenstorrent.deep_research import DeepResearch
from tenstorrent.errors import ExitCode, TTError
from tenstorrent.launchers.base import RunningModel
from tenstorrent.tools.runner import CaptureResult

RECIPES = json.loads(
    (Path(__file__).parents[1] / "fakes" / "data" / "ttdr_recipes.json").read_text()
)
BY_NAME = {r["name"]: r for r in RECIPES}
DEFAULT = "raahemnabeel/cohost-qwen38-27b-dflash-qwen3vl"  # the default recipe's one bundle
SEPARATE = BY_NAME["ornith-35b"]["bundles"]  # LLM, embedder and reranker on their own chips
COHOST = "raahemnabeel/cohost-ornith-35b-qwen3vl"
# A second recipe on COHOST that is not the default: what makes tt ask which.
AMBIGUOUS = [*RECIPES, {
    **BY_NAME["cohost-ornith-35b"],
    "name": "cohost-ornith-35b-variant",
    "path": "recipes/cohost-ornith-35b-variant.toml",
}]
deep_research = DeepResearch()


@pytest.fixture(autouse=True)
def ttdr_home(tmp_path, monkeypatch):
    home = tmp_path / ".tt-deep-research"
    monkeypatch.setenv("TTDR_HOME", str(home))
    return home


@pytest.fixture
def nothing_answers(monkeypatch):
    monkeypatch.setattr("tenstorrent.deep_research.probe", lambda url, **_: None)


class _Ttdr:
    """`ttdr recipes --json`, `ttdr image-tag` (TAG) and `docker ps` for the ttdr Compose
    project (one service<TAB>working_dir<TAB>image per line)."""

    def __init__(self, lines: str = "", returncode: int = 0, tag: str = "316389bba082"):
        self.lines, self.returncode, self.tag, self.calls = lines, returncode, tag, []

    def capture(self, argv, **kwargs):
        self.calls.append(list(argv))
        if argv[1:] == ["recipes", "--json"]:
            return CaptureResult(returncode=0, stdout=json.dumps(RECIPES), stderr="")
        if argv[1:] == ["image-tag"]:
            return CaptureResult(returncode=0, stdout=self.tag + "\n", stderr="")
        return CaptureResult(returncode=self.returncode, stdout=self.lines, stderr="")


@pytest.fixture
def with_docker(monkeypatch):
    monkeypatch.setattr(
        "tenstorrent.deep_research.shutil.which",
        lambda name, **_: "/usr/bin/docker" if name == "docker" else None,
    )


def _deep_research_plan(runner, recipe="recipes/cohost-ornith-35b.toml", serves=False):
    return deep_research.plan(
        recipe,
        serves_models=serves,
        aiq=False,
        hf_home=Path("/hf-cache"),
        executable="/usr/bin/ttdr",
        runner=runner,
    )


def test_deep_research_reads_its_recipes_from_ttdr(ttdr_home):
    runner = _Ttdr()
    assert deep_research.recipes("/usr/bin/ttdr", runner) == RECIPES
    assert runner.calls == [["/usr/bin/ttdr", "recipes", "--json"]]


@pytest.mark.parametrize(
    ("bundles", "recipe"),
    [
        (SEPARATE, "ornith-35b"),
        ([COHOST, "other/bundle"], "cohost-ornith-35b"),
        ([DEFAULT], "cohost-qwen38-27b-dflash"),
    ],
)
def test_deep_research_uses_the_recipe_whose_bundles_are_running(ttdr_home, bundles, recipe):
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    choice = deep_research.choose(RECIPES, None, bundles)
    assert (choice.recipe["name"], choice.serves_models) == (recipe, False)


def test_deep_research_asks_which_when_several_recipes_fit_what_is_running(ttdr_home):
    """Two listed recipes use the cohost bundle: the one the app last started with settles
    it; without that, tt asks rather than guess."""
    with pytest.raises(TTError) as err:
        deep_research.choose(AMBIGUOUS, None, [COHOST])
    assert err.value.exit_code == ExitCode.USAGE
    assert "cohost-ornith-35b, cohost-ornith-35b-variant" in err.value.why
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b-variant.toml\n")
    assert deep_research.choose(AMBIGUOUS, None, [COHOST]).recipe["name"] == (
        "cohost-ornith-35b-variant"
    )


def test_deep_research_settles_a_shared_bundle_on_the_last_recipe_else_the_default(ttdr_home):
    """web-search-tavily serves the default's bundle: the default, unless the app was last
    started with it."""
    assert deep_research.choose(RECIPES, None, [DEFAULT]).recipe["name"] == (
        "cohost-qwen38-27b-dflash"
    )
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/web-search-tavily.toml\n")
    choice = deep_research.choose(RECIPES, None, [DEFAULT])
    assert (choice.recipe["name"], choice.serves_models) == ("web-search-tavily", False)


def test_deep_research_serves_the_default_or_the_named_recipe_on_a_free_board(nothing_answers):
    choice = deep_research.choose(RECIPES, None, [])
    assert (choice.recipe["name"], choice.serves_models) == ("cohost-qwen38-27b-dflash", True)
    assert deep_research.choose(RECIPES, "default", []).recipe["name"] == (
        "cohost-qwen38-27b-dflash"
    )
    choice = deep_research.choose(RECIPES, "ornith-35b", [])
    assert (choice.recipe["name"], choice.serves_models) == ("ornith-35b", True)
    assert deep_research.choose(
        RECIPES, "recipes/inkling-2-mini-split.toml", []
    ).recipe["name"] == "inkling-2-mini-split"


def test_deep_research_says_what_to_stop_when_other_models_hold_the_board(nothing_answers):
    with pytest.raises(TTError) as err:
        deep_research.choose(RECIPES, None, ["someone/else"])
    assert err.value.exit_code == ExitCode.ERROR
    assert "`tt model stop someone/else`" in err.value.next_step
    assert "`tt deep-research recipes`" in err.value.next_step


def test_deep_research_offers_the_recipe_that_fits_what_is_running(nothing_answers):
    with pytest.raises(TTError) as err:
        deep_research.choose(RECIPES, "cohost-ornith-35b", SEPARATE)
    assert f"`tt model stop {' '.join(SEPARATE)}`" in err.value.next_step
    assert "`tt deep-research start --recipe ornith-35b`" in err.value.next_step


def test_deep_research_never_serves_over_another_server_on_a_cohost_port(monkeypatch):
    other = RunningModel(served_id="Qwen/Qwen3-32B", base_url="http://127.0.0.1:8000/v1")
    monkeypatch.setattr(
        "tenstorrent.deep_research.probe",
        lambda url, **_: [other] if ":8000/" in url else None,
    )
    for cohost in ("cohost-ornith-35b", None):  # the default is a cohost bundle too
        with pytest.raises(TTError) as err:
            deep_research.choose(RECIPES, cohost, [])
        assert "Qwen/Qwen3-32B" in err.value.why
    # A bundle of its own: ttdr up moves it to the next free port.
    assert deep_research.choose(RECIPES, "ornith-35b", []).serves_models


def test_deep_research_names_its_recipes_when_one_is_unknown():
    with pytest.raises(TTError) as err:
        deep_research.choose(RECIPES, "nope", [])
    assert err.value.exit_code == ExitCode.USAGE
    assert (
        "cohost-qwen38-27b-dflash, cohost-inkling-2-mini, cohost-ornith-35b, "
        "cohost-qwen4-35b-regen, inkling-2-mini-split, ornith-35b, web-search-tavily"
    ) in err.value.why


def test_deep_research_lists_each_described_recipe_and_what_it_serves():
    undescribed = {**BY_NAME["ornith-35b"], "name": "scratch", "description": ""}
    rows = {r["recipe"]: r for r in deep_research.listed([*RECIPES, undescribed])}
    assert list(rows) == [r["name"] for r in RECIPES]  # not the one without a description
    assert [name for name, row in rows.items() if row["default"]] == ["cohost-qwen38-27b-dflash"]
    assert rows["cohost-qwen38-27b-dflash"]["serves"] == (
        "one bundle on chips 0-3: Qwen3.8-27B, Qwen3-VL-Embedding-8B, Qwen3-VL-Reranker-8B"
    )
    assert rows["ornith-35b"]["serves"] == (
        "Ornith-1.5-35B-A3B (chips 0-1), Qwen3-VL-Embedding-8B (chip 2), "
        "Qwen3-VL-Reranker-8B (chip 3)"
    )
    assert rows["cohost-ornith-35b"]["serves"].startswith("one bundle on chips 0-3: ")


def test_deep_research_lists_the_disk_a_first_start_fills_when_the_recipe_states_it():
    rows = {r["recipe"]: r for r in deep_research.listed(RECIPES)}
    assert rows["cohost-qwen38-27b-dflash"]["disk"] == "195 GB"
    assert rows["ornith-35b"]["disk"] == ""
    older = {k: v for k, v in BY_NAME["ornith-35b"].items() if k != "disk_gb"}  # an older ttdr
    assert deep_research.listed([older])[0]["disk"] == ""


def test_deep_research_can_start_only_on_a_free_board(nothing_answers):
    assert deep_research.can_start(RECIPES, [])
    assert not deep_research.can_start(RECIPES, ["someone/else"])


def test_deep_research_model_bundles_are_only_its_own():
    assert deep_research.model_bundles([COHOST, "someone/else"], "/usr/bin/ttdr", _Ttdr()) == [COHOST]
    assert deep_research.model_bundles([COHOST], None, None) == []
    assert deep_research.model_bundles([], "/usr/bin/ttdr", None) == []  # ttdr not asked


@pytest.mark.parametrize(
    "recipes",
    [
        [{**RECIPES[0], "default": False}],
        [{**RECIPES[0], "models": [m for m in RECIPES[0]["models"] if "llm" not in m["roles"]]}],
    ],
    ids=["no default", "no LLM"],
)
def test_deep_research_says_ttdr_listed_a_recipe_it_cannot_start(recipes, nothing_answers):
    with pytest.raises(TTError) as err:
        deep_research.served_llm(deep_research.choose(recipes, None, []).recipe)
    assert err.value.exit_code == ExitCode.TOOL_FAILED
    assert "listed a recipe tt can't start" in err.value.what


def test_deep_research_home_is_ttdr_home_else_its_default(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.delenv("TTDR_HOME", raising=False)
    assert deep_research.home() == tmp_path / ".tt-deep-research"
    monkeypatch.setenv("TTDR_HOME", str(tmp_path / "elsewhere"))
    assert deep_research.home() == tmp_path / "elsewhere"


def test_deep_research_waits_until_every_model_of_its_recipe_answers(monkeypatch):
    model = RunningModel(served_id="m", base_url="http://127.0.0.1:8000/v1")
    monkeypatch.setattr(
        "tenstorrent.deep_research.probe",
        lambda url, **_: None if ":8004/" in url else [model],
    )
    # A cohosted model's logs are its host bundle's; a separate one's are its own.
    for name, bundle in (("cohost-qwen38-27b-dflash", DEFAULT), ("ornith-35b", SEPARATE[2])):
        with pytest.raises(TTError) as err:
            deep_research.served_llm(BY_NAME[name])
        assert "Qwen3-VL-Reranker-8B" in err.value.what
        assert f"tt model logs {bundle} --follow" in err.value.next_step
    monkeypatch.setattr("tenstorrent.deep_research.probe", lambda url, **_: [model])
    assert deep_research.served_llm(RECIPES[0]) == model


def test_deep_research_plans_ttdr_up_and_asks_first(ttdr_home, with_docker, monkeypatch):
    for serves in (False, True):
        prep = _deep_research_plan(_Ttdr(), serves=serves)
        assert prep.steps == [
            ["/usr/bin/ttdr", "up", "--recipe", "recipes/cohost-ornith-35b.toml"]
        ]
        assert prep.env == {"TTDR_HOME": str(ttdr_home), "HF_HOME": "/hf-cache"}
        assert ("serves the recipe's models" in prep.consent) is serves
    with_disk = deep_research.plan(
        "recipe.toml", serves_models=True, disk_gb=195, aiq=False, hf_home=None,
        executable="/usr/bin/ttdr", runner=_Ttdr(),
    )
    assert "filling up to 195 GB of disk" in with_disk.consent
    assert "GB" not in prep.consent  # a recipe that doesn't state its disk
    assert prep.url == "http://localhost:3000"
    assert prep.rows["home"] == str(ttdr_home)


def test_deep_research_already_running_on_the_same_recipe_does_nothing(
    ttdr_home, with_docker, monkeypatch
):
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("KEY=1\nTTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    running = _Ttdr(_app(ttdr_home, "316389bba082"))
    prep = _deep_research_plan(running)
    assert prep.steps == [] and prep.consent is None
    assert prep.url == "http://localhost:3000"
    # Started with another recipe: `ttdr up` again, which recreates what changed.
    prep = _deep_research_plan(running, recipe="recipes/web-search-tavily.toml")
    assert prep.steps[0][-1] == "recipes/web-search-tavily.toml"


def test_deep_research_started_by_an_earlier_ttdr_is_brought_up_again(ttdr_home, with_docker):
    """Its images carry another tag than this ttdr's `ttdr image-tag`: `ttdr up` replaces them."""
    ttdr_home.mkdir()
    (ttdr_home / ".env").write_text("TTDR_RECIPE=recipes/cohost-ornith-35b.toml\n")
    prep = _deep_research_plan(_Ttdr(_app(ttdr_home, "0123456789ab")))
    assert prep.steps == [["/usr/bin/ttdr", "up", "--recipe", "recipes/cohost-ornith-35b.toml"]]
    assert "earlier tt-deep-research" in prep.consent and "models keep serving" in prep.consent
    assert prep.rows["app"] == "started by an earlier tt-deep-research"
    # A ttdr that can't say (no `image-tag`): left running.
    quiet = _Ttdr(_app(ttdr_home, "0123456789ab"), tag="")
    assert _deep_research_plan(quiet).steps == []


def _app(home, tag: str) -> str:
    """`docker ps` rows for an app started from HOME whose images carry TAG."""
    return "".join(
        f"{service}\t{home}\tttdr/{image}:{tag}\n"
        for service, image in (("engine", "engine"), ("ui-deepagents", "ui"), ("qdrant", "qdrant"))
    )


def test_deep_research_url_is_where_ttdr_put_the_ui(ttdr_home, with_docker):
    (ttdr_home / "data").mkdir(parents=True)
    (ttdr_home / "data" / "ports.json").write_text('{"ui": 3002, "api": 8200}')
    assert _deep_research_plan(_Ttdr()).url == "http://localhost:3002"


def test_deep_research_counts_only_app_services_as_running(with_docker):
    """Data services (Qdrant, Redis, SearXNG) outlive `ttdr down`, so they alone
    do not make the app running."""
    assert not deep_research.is_running(_Ttdr("qdrant\t/x\tq\nredis\t/x\tr\n"))
    assert deep_research.is_running(_Ttdr("engine\t/x\tttdr/engine:1\n"))
    assert deep_research.is_running(_Ttdr("", returncode=1)) is None  # docker didn't answer


def test_deep_research_is_not_running_without_docker(monkeypatch):
    monkeypatch.setattr("tenstorrent.deep_research.shutil.which", lambda name, **_: None)
    assert deep_research.is_running(None) is False


def test_stable_startup_never_imports_it(tmp_path):
    """`tt launch` checks the flag before importing it, as `mount()` does for the command."""
    (tmp_path / "config.toml").write_text('[update]\nchannel = "stable"\n')
    modules = subprocess.run(
        [sys.executable, "-c", "import sys, tenstorrent.cli; print(*sys.modules)"],
        capture_output=True, text=True, check=True,
        env={**os.environ, "TT_CONFIG_DIR": str(tmp_path)},
    ).stdout.split()
    assert "tenstorrent.deep_research" not in modules
