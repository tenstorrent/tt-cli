# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt bio example` — the inputs tt writes, and that they are the ones that were run."""

from __future__ import annotations

import json
import os

import pytest
import yaml

from tenstorrent.cli import app
from tenstorrent.commands import bio_example
from tenstorrent.errors import ExitCode

AMINO_ACIDS = set("ACDEFGHIKLMNPQRSTVWY")


def said(result) -> str:
    """The words of a rendered message, with the box rich drew around them taken
    off: a long path inside one wraps, and the border lands mid-sentence."""
    stripped = "".join(" " if ch in "│╭╮╰╯─" else ch for ch in result.output)
    return " ".join(stripped.split())


def somewhere(tmp_path):
    """An empty directory to stand in, so that what tt wrote is all that is there:
    the fixtures keep a `home` of their own under tmp_path."""
    cwd = tmp_path / "cwd"
    cwd.mkdir()
    return cwd


def written(tmp_path, *names: str):
    """The examples `names` asks for, written to a directory of their own."""
    where = tmp_path / "ex"
    bio_example.write(where, bio_example.chosen(list(names)), force=False)
    return where


# -- what is in the files --------------------------------------------------------------
def test_the_sequences_are_the_ones_that_were_run_on_the_chips():
    """These exact sequences were folded, designed against and scored on a QuietBox 2
    before they were written down. A sequence changed here is an example nobody has
    run: change it and run it, or the next person's first command is the one that
    fails."""
    assert bio_example.UBIQUITIN == (
        "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"
    )
    assert len(bio_example.UBIQUITIN) == 76, "ubiquitin is 76 residues (UniProt P0CG48)"
    assert len(bio_example.TRYPSIN) == 223, "the mature chain of UniProt P00760"
    assert [smiles for _, smiles, _ in bio_example.LIGANDS] == [
        "NC(=N)c1ccccc1",
        "NC(=N)c1ccc(N)cc1",
        "NC(=N)c1ccc(C)cc1",
    ]


def test_the_sequences_are_residues_and_nothing_else():
    """A stray space or newline from an edit reaches the model as a residue."""
    for sequence in (bio_example.UBIQUITIN, bio_example.TRYPSIN):
        assert set(sequence) <= AMINO_ACIDS, "one-letter residues, no whitespace"


def test_the_fold_asks_for_no_alignment_so_it_calls_nobody(tmp_path):
    """Without `msa: empty`, boltz2 looks for an alignment, finds no local database
    and sends the sequence to the public ColabFold server. The first command a new
    user runs should not reach the network at all, which is why the starter notebook
    does the same thing (`bio_notebook.py`)."""
    target = yaml.safe_load((written(tmp_path, "target") / "target.yaml").read_text())
    assert target["sequences"][0]["protein"]["msa"] == "empty"


def test_the_design_target_is_a_file_so_boltzgen_can_see_its_shape(tmp_path):
    """The one trap in these three files. BoltzGen conditions a design on the
    target's structure, and only an entity read from a structure file has one: a
    target given as a sequence is parsed into structure group 0, the distance mask
    between its tokens stays empty, and `a_ij * token_distance_mask` multiplies the
    conditioning away (tt-bio 0.49.0, boltzgen/data/featurizer.py and
    model/modules/trunk.py). Such a file runs, and designs against nothing."""
    binder = yaml.safe_load((written(tmp_path, "binder") / "binder.yaml").read_text())
    designed, target = binder["entities"]
    assert designed["protein"]["sequence"] == "60..90", "a length, so it is designed"
    assert "file" in target, "a sequence here would silently design against nothing"
    assert target["file"]["path"] == bio_example.FOLD_OUTPUT
    assert target["file"]["include"] == [{"chain": {"id": "A"}}]


def test_the_design_file_carries_no_version_key(tmp_path):
    """BoltzGen rejects any top-level key outside its own list, and `version` is not
    in it — unlike every other file here, which requires `version: 1`. Getting this
    backwards breaks the example with a parse error."""
    binder = yaml.safe_load((written(tmp_path, "binder") / "binder.yaml").read_text())
    assert "version" not in binder


def test_everything_nesso1_and_boltz2_read_carries_version_1(tmp_path):
    """The other half of the same trap: these two parsers require it."""
    where = written(tmp_path, "target", "ligands")
    for path in [where / "target.yaml", *sorted((where / "ligands").iterdir())]:
        assert yaml.safe_load(path.read_text())["version"] == 1, path.name


def test_every_example_file_is_the_yaml_it_claims_to_be(tmp_path):
    where = written(tmp_path)

    target = yaml.safe_load((where / "target.yaml").read_text())
    assert target["sequences"][0]["protein"]["sequence"] == bio_example.UBIQUITIN

    for name, smiles, _note in bio_example.LIGANDS:
        ligand = yaml.safe_load((where / "ligands" / f"{name}.yaml").read_text())
        chains = {part: body for row in ligand["sequences"] for part, body in row.items()}
        assert chains["protein"]["sequence"] == bio_example.TRYPSIN
        assert chains["ligand"]["smiles"] == smiles
        # Nesso-1 scores the pair named here; without it there is nothing to report.
        assert ligand["properties"][0]["affinity"]["binder"] == "B"
        # Nesso-1 reads no alignment and warns about keys it is ignoring. A first
        # run should print nothing a new user has to ask about.
        assert "msa" not in chains["protein"]


# -- the files and the commands agree ---------------------------------------------------
def test_every_command_names_a_file_that_is_written(tmp_path):
    """The point of the command: what it prints can be typed as it stands. A file
    renamed without its command is the failure this catches."""
    for example in bio_example.EXAMPLES:
        where = written(tmp_path / example.name, example.name)
        words = example.command.split()
        assert words[:2] == ["tt", "bio"], example.command
        assert len(words) >= 4, f"{example.command} names no input file"
        assert (where / words[3]).exists(), f"{example.command} names {words[3]}"


def test_the_design_reads_what_the_fold_writes(tmp_path):
    """`binder.yaml` points at a path, and the only thing that puts a file there is
    the other example. Nothing checks that at run time, so it is checked here."""
    assert bio_example.FOLD_OUTPUT.startswith("boltz2_results_target/")
    binder = next(e for e in bio_example.EXAMPLES if e.name == "binder")
    assert binder.after == "target"
    assert bio_example.FOLD_OUTPUT in binder.files["binder.yaml"]


def test_the_readme_describes_only_what_was_written(tmp_path):
    """`tt bio example ligands` leaves no page promising a target.yaml that is not
    there."""
    where = written(tmp_path, "ligands")
    readme = (where / "README.md").read_text()
    assert "ligands/" in readme
    assert "target.yaml" not in readme and "binder.yaml" not in readme
    # And only the weights that example needs.
    assert "`tt bio preflight nesso1 --download`" in readme
    assert "boltz2" not in readme


def test_the_readme_says_which_has_to_be_run_first(tmp_path):
    readme = (written(tmp_path) / "README.md").read_text()
    assert "Run them in the order above" in readme
    # And does not, when the example it depends on was not written.
    alone = written(tmp_path / "b", "binder") / "README.md"
    assert "Run them in the order above" not in alone.read_text()


def test_the_readme_keeps_a_command_on_one_line(tmp_path):
    """It is wrapped as it is built, and a command broken across two lines is one
    nobody can copy."""
    readme = (written(tmp_path) / "README.md").read_text()
    assert "`tt bio preflight boltz2 boltzgen nesso1 --download`" in readme
    prose = [
        line
        for line in readme.splitlines()
        if not line.startswith("|") and not line.startswith("#")
    ]
    assert prose, "there is prose to check"
    assert max(len(line) for line in prose) <= 80, "prose is wrapped at 80"


# -- writing ----------------------------------------------------------------------------
def test_it_writes_every_example_and_a_readme(tmp_path):
    where = tmp_path / "ex"
    result = bio_example.write(where, bio_example.chosen(None), force=False)
    assert result.kept == []
    assert set(result.wrote) == {
        "target.yaml",
        "binder.yaml",
        "ligands/benzamidine.yaml",
        "ligands/4-aminobenzamidine.yaml",
        "ligands/4-methylbenzamidine.yaml",
        "README.md",
    }


def test_an_edited_example_is_never_overwritten(tmp_path):
    """The second thing anyone does with an example is edit it."""
    where = written(tmp_path)
    (where / "target.yaml").write_text("# my own sequence\n")

    result = bio_example.write(where, bio_example.chosen(None), force=False)

    assert result.wrote == ["README.md"], "only tt's own page is rewritten"
    assert "target.yaml" in result.kept
    assert (where / "target.yaml").read_text() == "# my own sequence\n"


def test_force_is_how_you_ask_for_the_original_back(tmp_path):
    where = written(tmp_path)
    (where / "target.yaml").write_text("# my own sequence\n")

    result = bio_example.write(where, bio_example.chosen(None), force=True)

    assert result.kept == []
    assert "target.yaml" in result.wrote
    assert bio_example.UBIQUITIN in (where / "target.yaml").read_text()


def test_tts_own_readme_is_rewritten_so_it_cannot_go_stale(tmp_path):
    """Written for one example, then for all three: the page has to describe what is
    there now, or it sends the reader to files that do not exist."""
    where = written(tmp_path, "ligands")
    assert "target.yaml" not in (where / "README.md").read_text()

    bio_example.write(where, bio_example.chosen(None), force=False)

    readme = (where / "README.md").read_text()
    assert "target.yaml" in readme and "binder.yaml" in readme


def test_a_readme_that_is_not_tts_is_left_alone_even_with_force(tmp_path):
    """`--dir .` in a project directory. These files are the guest there, and a
    README someone wrote is not tt's to replace whatever flags it is given."""
    where = tmp_path / "project"
    where.mkdir()
    (where / "README.md").write_text("# My project\n\nNothing to do with tt.\n")

    result = bio_example.write(where, bio_example.chosen(None), force=True)

    assert "README.md" in result.kept
    assert result.not_mine == ["README.md"]
    assert (where / "README.md").read_text().startswith("# My project")
    assert (where / "target.yaml").exists(), "the examples themselves still land"


def test_a_write_that_stops_part_way_says_what_did_land(tmp_path):
    """No staging, so a failure in the middle leaves files behind. Reporting the
    directory as untouched would make the next run call them "kept"."""
    where = tmp_path / "ex"
    where.mkdir()
    (where / "ligands").write_text("in the way\n")  # a file where a directory goes

    result = bio_example.write(where, bio_example.chosen(None), force=False)

    assert result.stopped is not None and result.stopped.startswith("ligands/")
    assert result.why
    assert "target.yaml" in result.wrote, "what landed before it stopped"


def test_naming_one_writes_only_that_one(tmp_path):
    where = written(tmp_path, "target")
    assert (where / "target.yaml").exists()
    assert not (where / "binder.yaml").exists()
    assert not (where / "ligands").exists()


def test_the_order_is_the_order_they_are_written_in_not_the_order_typed():
    """So that the same files land in the same places however the line was typed."""
    assert [e.name for e in bio_example.chosen(["ligands", "target"])] == ["target", "ligands"]
    assert [e.name for e in bio_example.chosen(["target", "target"])] == ["target"]


def test_the_readme_is_built_for_any_number_of_examples():
    """It counts and names them, so adding a fourth must not need this rewritten."""
    for count in range(1, len(bio_example.EXAMPLES) + 1):
        page = bio_example.readme(list(bio_example.EXAMPLES[:count]))
        assert page.startswith(bio_example.README_MARK)
        assert page.count("| `") >= count


# -- the command -------------------------------------------------------------------------
def test_it_runs_before_anything_is_installed(runner, isolated_dirs, monkeypatch, tmp_path):
    """The first command a new user types. No tt-bio, no chips, no network: this is
    why it is in the `Start here` panel beside the notebook."""
    monkeypatch.chdir(somewhere(tmp_path))

    result = runner.invoke(app, ["--offline", "bio", "example"])

    assert result.exit_code == 0
    assert (tmp_path / "cwd" / "tt-bio-example" / "target.yaml").exists()
    assert "cd tt-bio-example" in result.output
    assert "tt bio predict target.yaml" in result.output


def test_the_default_place_is_a_directory_of_its_own(runner, isolated_dirs, monkeypatch, tmp_path):
    """Six files scattered through whatever directory someone happened to be in is
    not a favour."""
    cwd = somewhere(tmp_path)
    monkeypatch.chdir(cwd)

    runner.invoke(app, ["bio", "example"])

    assert sorted(p.name for p in cwd.iterdir()) == ["tt-bio-example"]


def test_writing_into_here_does_not_tell_you_to_cd_here(
    runner, isolated_dirs, monkeypatch, tmp_path
):
    monkeypatch.chdir(somewhere(tmp_path))

    result = runner.invoke(app, ["bio", "example", "--dir", "."])

    assert result.exit_code == 0
    assert "cd ." not in result.output


def test_a_second_run_says_what_it_left_alone(runner, isolated_dirs, tmp_path):
    runner.invoke(app, ["bio", "example", "--dir", str(tmp_path / "ex")])
    result = runner.invoke(app, ["bio", "example", "--dir", str(tmp_path / "ex")])

    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "as you had them" in text and "--force" in text


def test_list_writes_nothing(runner, isolated_dirs, monkeypatch, tmp_path):
    cwd = somewhere(tmp_path)
    monkeypatch.chdir(cwd)

    result = runner.invoke(app, ["bio", "example", "--list"])

    assert result.exit_code == 0
    assert list(cwd.iterdir()) == []
    assert "tt bio affinity ligands/" in result.output


def test_list_says_when_it_ignored_your_flags(runner, isolated_dirs, monkeypatch, tmp_path):
    """`--list --dir somewhere` writes nothing, and silently doing nothing with a
    flag someone typed is how a person concludes the command is broken."""
    monkeypatch.chdir(somewhere(tmp_path))

    result = runner.invoke(app, ["bio", "example", "--list", "--dir", "elsewhere", "--force"])

    assert result.exit_code == 0
    text = said(result)
    assert "--dir and --force were ignored" in text
    assert not (tmp_path / "cwd" / "elsewhere").exists()


def test_json_says_where_the_files_went(runner, isolated_dirs, tmp_path):
    result = runner.invoke(app, ["bio", "example", "--json", "--dir", str(tmp_path / "ex")])

    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["directory"] == str(tmp_path / "ex")
    assert "target.yaml" in payload["written"]
    assert payload["kept"] == [] and payload["not_mine"] == []
    assert [e["name"] for e in payload["examples"]] == ["target", "binder", "ligands"]
    assert payload["examples"][0]["command"] == "tt bio predict target.yaml"


def test_an_unknown_name_names_the_ones_there_are(runner, isolated_dirs, tmp_path):
    result = runner.invoke(app, ["bio", "example", "ubiquitin", "--dir", str(tmp_path / "ex")])

    assert result.exit_code == ExitCode.USAGE
    text = said(result)
    assert "no example called 'ubiquitin'" in text
    assert "target, binder, ligands" in text
    assert not (tmp_path / "ex").exists(), "nothing is written when the line is wrong"


def test_a_file_where_the_directory_should_be_is_a_usage_error(runner, isolated_dirs, tmp_path):
    blocked = tmp_path / "ex"
    blocked.write_text("not a directory\n")

    result = runner.invoke(app, ["bio", "example", "--dir", str(blocked)])

    assert result.exit_code == ExitCode.USAGE
    assert "is a file, not a directory" in said(result)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can write anywhere")
def test_somewhere_unwritable_says_what_landed(runner, isolated_dirs, tmp_path):
    wall = tmp_path / "wall"
    wall.mkdir(mode=0o500)

    result = runner.invoke(app, ["bio", "example", "--dir", str(wall / "ex")])

    assert result.exit_code == ExitCode.ERROR
    text = said(result)
    assert "Could not write" in text
    assert "Nothing was written" in text, "nothing landed, so say so"


def test_the_group_help_sends_a_terminal_user_to_it(runner, isolated_dirs):
    """DEVSTACK-666: a fold has to be reachable from `tt bio` help alone."""
    result = runner.invoke(app, ["bio", "--help"])

    assert result.exit_code == 0
    text = said(result)
    assert "tt bio example" in text
    # Registered in the first panel, beside the notebook, rather than anywhere
    # that merely mentions it.
    panel = text.split("Start here")[1]
    assert "example" in panel.split("Run a model")[0]
