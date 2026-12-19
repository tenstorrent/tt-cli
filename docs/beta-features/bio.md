# Quick start: `tt bio`

> **Beta:** `tt bio` is on the beta channel only. Join it with
> `tt self update --channel beta`; `tt self update --channel stable` goes back.

## What it is

`tt bio` runs biomolecular models on the Tenstorrent cards in your machine: protein
folding, binder design, small-molecule docking, binding affinity and protein embeddings.
It is built on [tt-bio](https://github.com/moritztng/tt-bio) and includes Boltz-2,
ESMFold2-Fast, BoltzGen, DiffDock-L, Nesso-1, ESMC and SaProt.

Why use it:

- **One command to a folded protein.** `tt bio start` takes a fresh QuietBox 2 to a
  folded structure in a notebook. `tt` installs what it needs on first use (about 7 GB,
  no sudo), so there is no environment to build.
- **Uses every free chip.** Give it a directory of targets and it spreads them across
  all the chips that are free.
- **Shares the box safely.** A bio run only gets chips that nothing else holds, and
  `tt serve` will not place a model on a chip that is folding.

## A typical journey

1. **Discover.** See the commands and the models. Nothing is installed yet.

   ```bash
   tt bio --help
   tt model list --bio
   ```

2. **First fold.** Open a starter notebook that folds a small protein and draws the 3D
   result. Edit the sequence and re-run.

   ```bash
   tt bio start
   ```

3. **Work in the terminal.** Write ready-made example inputs, then fold one.

   ```bash
   tt bio example
   cd tt-bio-example
   tt bio predict target.yaml
   ```

4. **Scale up.** Point `predict` at a directory to fold every target in it across the
   free chips.

   ```bash
   tt bio predict targets/ --model esmfold2-fast
   ```

5. **Keep a model loaded.** Serve a model so it stays loaded between calls, and manage
   it like any other served model.

   ```bash
   tt serve boltz2
   tt model ps
   tt model stop boltz2
   ```

## Commands

`tt bio <command> --help` lists a command's options.

| Command | What it does |
| --- | --- |
| **Start here** | |
| `tt bio start` | Open a starter notebook that folds a protein on free chips |
| `tt bio example` | Write example inputs, ready to fold |
| **Run a model** | |
| `tt bio predict` | Fold a structure, or a directory of them across every free chip |
| `tt bio design` | Design binders against a target |
| `tt bio affinity` | Protein-ligand binding affinity without folding (Nesso-1) |
| `tt bio dock` | Dock a small molecule into a receptor and rank the poses (DiffDock-L) |
| `tt bio embed` | Protein language-model embeddings (ESMC) |
| `tt bio saprot` | Structure-aware embeddings and variant-effect scoring (SaProt) |
| **This machine** | |
| `tt bio status` | Which chips a run would get, and whether tt-bio is installed |
| `tt bio preflight` | Check that this machine can run a model right now |
| `tt bio weights` | List, download or prune model weights |
| `tt bio msa` | Download the offline MSA database |
| `tt bio install-deps` | Set up the compiler tt-bio needs (no sudo, nothing system-wide) |
| **More** | |
| `tt bio score` | Interface scores of a fold you already have |
| `tt bio controller` | Run a persistent controller so models stay loaded between calls |
| `tt bio run` | Run any tt-bio command that `tt bio` does not have by name |
| **Other `tt` commands that cover bio models** | |
| `tt model list --bio` | The bio models this machine can run; `tt model info NAME` shows how to run each |
| `tt serve MODEL` | Keep a bio model loaded; manage it with `tt model ps`, `logs` and `stop` |
| `tt launch jupyter` | Open JupyterLab on this machine; `tt bio start` builds on it |

More detail: [the tt-bio models in `tt model`](../bio-models.md).
