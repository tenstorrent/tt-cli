# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The notebook `tt bio start` seeds a fresh working directory with.

Built in Python rather than shipped as a .ipynb so the chips the run was actually
granted can be written into it, and so it is testable as data instead of a blob.

It shells out rather than importing a fold function: tt-bio's Python surface is
`esmc`, `saprot`, `rfd4` and friends, and there is no public `predict` entry point
to depend on. Shelling out is also the honest demo — it is the command the reader
will use again tomorrow, and the notebook shows it rather than hiding it.

What it shells out to is `tt bio ...`, not `tt-bio ...`. Someone who got here
through tt has a `tt`; the `tt-bio` under it is tt's to install, pin and point at
the right compiler, and it is on this notebook's PATH only because tt put it there
(`launchers/notebook.py`). Every line of the closing section is therefore a line
that runs in a terminal on a clean install, which is what DEVSTACK-668 asks for,
and the chip grant and the failure messages come with it.
"""

from __future__ import annotations

import json

STARTER_NAME = "start-here.ipynb"

# A 20-residue Trp-cage with `msa: empty`: the smallest thing that is still a real
# fold. No MSA server is contacted, so the first cell a new user runs cannot fail
# on network egress.
TRPCAGE_YAML = """version: 1
sequences:
  - protein:
      id: A
      sequence: NLYIQWLKDGGPSSGRPPPS
      msa: empty
"""


def _md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def _code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


def starter_cells(chips: list[int] | None) -> list[dict]:
    """The cells of the seeded notebook, in order."""
    # What this says has to stay true for as long as the tab is open, which rules
    # out "reserved for it". The fold cell goes through `tt bio predict`, and tt
    # works the chips out again at that moment: if a served model takes one while
    # you are reading, the fold runs on what is left and says so on its first
    # line. Naming the chips that were free at launch is still worth doing -- it
    # is how you tell a box with four from a box with one -- but as a reading
    # taken then, not a promise held since.
    if chips:
        granted = (
            f"**Chip(s) {', '.join(map(str, chips))}** were free when this notebook "
            "opened — the ones no served model was holding. Each `tt bio` cell below "
            "checks again when you run it and prints the chips it got, so you can see "
            "if that changed."
        )
    else:
        granted = (
            "No chip grant was recorded when this notebook opened. The `tt bio` cells "
            "below work the chips out for themselves and print what they got; if "
            "something else on this box is serving a model, stop it first or pass "
            "`--devices` below."
        )

    return [
        _md(
            "# Fold a protein on Tenstorrent\n"
            "\n"
            f"{granted}\n"
            "\n"
            "Run the cells in order. The first fold compiles kernels, so it takes a few\n"
            "minutes; later folds in this session are much faster.\n"
        ),
        _md(
            "## 1. What am I running on?\n"
            "\n"
            "Two commands you could type in a terminal: `tt bio run --version` for the\n"
            "tt-bio tt installed and pinned, and `tt bio status` for where it is, which\n"
            "compiler it will use, and which chips are free this second. Both are on this\n"
            "notebook's PATH because tt put them there.\n"
        ),
        _code(
            "import os, subprocess\n"
            "\n"
            'opened_with = os.environ.get("TT_BIO_LEASE_CARDS") or "(none recorded)"\n'
            'print("chips free when this notebook opened:", opened_with)\n'
            "\n"
            "def tt(*args):\n"
            '    """Run a `tt` command and show what it printed, as a terminal would."""\n'
            "    done = subprocess.run(\n"
            '        ["tt", *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,\n'
            "        text=True,\n"
            "    )\n"
            '    print(done.stdout, end="")\n'
            "    if done.returncode:\n"
            '        print(f"[tt exited {done.returncode}]")\n'
            "\n"
            'tt("bio", "run", "--version")\n'
            'tt("bio", "status")\n'
        ),
        _md(
            "## 2. The thing to fold\n"
            "\n"
            "Trp-cage: 20 residues, one of the smallest proteins that folds on its own.\n"
            "**Change the sequence and re-run from here** — that is the point of a notebook.\n"
        ),
        _code(
            "from pathlib import Path\n"
            "\n"
            'target = Path("target.yaml")\n'
            f"target.write_text('''{TRPCAGE_YAML}''')\n"
            "print(target.read_text())\n"
        ),
        _md(
            "## 3. Fold it\n"
            "\n"
            "The same line works in a terminal: `tt bio predict target.yaml --model boltz2`.\n"
            "tt picks the chips, hands the run to tt-bio and relays its output here.\n"
            "\n"
            "tt-bio opens by mentioning an online MSA server. It prints that before it\n"
            "looks at the input: `msa: empty` above says there is no alignment to search\n"
            "for, and the next line reports the MSA ready in 0.0 s. Nothing is fetched\n"
            "for this fold.\n"
        ),
        _code(
            "import subprocess\n"
            "\n"
            "proc = subprocess.Popen(\n"
            '    ["tt", "bio", "predict", "target.yaml", "--model", "boltz2",\n'
            '     "--out_dir", "out", "--override"],\n'
            "    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,\n"
            ")\n"
            "for line in proc.stdout:\n"
            "    print(line, end='')\n"
            "rc = proc.wait()\n"
            'print("\\nexit", rc)\n'
        ),
        _md("## 4. How confident is it?\n"),
        _code(
            "import json\n"
            "from pathlib import Path\n"
            "\n"
            'results = sorted(Path("out").glob("*/results.json"))\n'
            "if not results:\n"
            '    print("No results.json yet — did the cell above finish?")\n'
            "else:\n"
            "    data = json.loads(results[0].read_text())\n"
            "    print(json.dumps(data, indent=2)[:1200])\n"
        ),
        _md(
            "## 5. Look at it\n"
            "\n"
            "Colour runs blue (confident) to red (not). Drag to rotate.\n"
        ),
        _code(
            "import py3Dmol\n"
            "from pathlib import Path\n"
            "\n"
            'cifs = sorted(Path("out").glob("*/structures/*.cif"))\n'
            "if not cifs:\n"
            '    print("No structure written yet.")\n'
            "else:\n"
            "    view = py3Dmol.view(width=700, height=500)\n"
            '    view.addModel(cifs[0].read_text(), "cif")\n'
            "    # b-factor carries pLDDT, so this colours by per-residue confidence.\n"
            '    view.setStyle({"cartoon": {"colorscheme": {"prop": "b", "gradient": "roygb",\n'
            '                                               "min": 0, "max": 1}}})\n'
            "    view.zoomTo()\n"
            # `view.show()`, not `display(view.show())`: show() publishes the
            # widget itself and returns None, and displaying that None printed a
            # bare "None" under the structure.
            "    view.show()\n"
        ),
        _md(
            "## Where to go next\n"
            "\n"
            "Every command here runs as written in a terminal on this machine.\n"
            "\n"
            "**One chip or all of them.** Point `tt bio predict` or `tt bio affinity` at a\n"
            "*directory* and everything in it is run at once, one job per chip nothing\n"
            "else is holding — the thing this box is best at. Three molecules against\n"
            "trypsin, scored in parallel, with the input files written for you:\n"
            "\n"
            "```\n"
            "tt bio example ligands && tt bio affinity tt-bio-example/ligands/\n"
            "```\n"
            "\n"
            "With the weights already on disk that is about ten seconds on a four-chip\n"
            "QuietBox, three cards at once. The first time, it fetches a few gigabytes of\n"
            "Nesso-1 first; `tt bio preflight nesso1 --download` gets that out of the way\n"
            "beforehand, and `tt bio weights` says what is already here.\n"
            "\n"
            "`tt bio example` with no name writes the rest too — a protein to fold and a\n"
            "binder to design — and a README saying what each one is for.\n"
            "\n"
            "- `tt bio predict --help` — every option (samples, recycles, `--fast`, PAE\n"
            "  output). It is tt-bio's own help, asked of the tt-bio you have.\n"
            "- Other models: `--model esmfold2` needs no MSA, `--model protenix-v1` is\n"
            "  AlphaFold3-family. `tt bio preflight <model>` says whether one is ready here.\n"
            "- Binding affinity: add a ligand and `properties: affinity`, or\n"
            "  `tt bio affinity` for a score without folding.\n"
            "- Design a binder against a target: `tt bio design --model boltzgen`.\n"
            "- `tt bio status` shows which chips are free right now; `tt bio --help` lists\n"
            "  the rest.\n"
        ),
    ]


def starter_notebook(chips: list[int] | None) -> dict:
    """A complete .ipynb document, ready to json.dump."""
    # nbformat 4.5 and up require a cell id, and warn today that the absence will
    # become a hard error. Assigned here, positionally and deterministically, so two
    # runs produce the same file and a diff of it stays readable.
    cells = starter_cells(chips)
    for index, cell in enumerate(cells):
        cell["id"] = f"tt-bio-{index:02d}"
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_starter(path, chips: list[int] | None) -> bool:
    """Write the starter notebook unless something is already there.

    Returns whether it wrote. Never overwrites: the file is the user's the moment
    they open it, and clobbering an edited notebook on every launch would be the
    one unforgivable thing this command could do.
    """
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(starter_notebook(chips), indent=1) + "\n")
    return True
