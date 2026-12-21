# Quick start: `tt deep-research`

> **Beta:** `tt deep-research` is on the beta channel only. Join it with
> `tt self update --channel beta`; `tt self update --channel stable` goes back.

## What it is

`tt deep-research` runs a research agent on your own machine. It searches the web and
your documents and writes a report with citations you can click through to the source.
It is built on [tt-deep-research](https://github.com/rnabeelTT/tt-deep-research), and
the models it uses run on your Tenstorrent chips.

Why use it:

- **One command, nothing to clone.** `tt deep-research start` installs the app, serves
  its models, starts it and tells you where to open it.
- **Research that stays on your hardware.** The language model, embedder and reranker
  all run locally.
- **Reports you can check.** Every citation in a report links to its source.
- **Clean shutdown.** `tt deep-research stop` frees the chips and keeps your chats,
  documents and settings.

## Before you start

- A QuietBox with four free Blackhole chips, and up to 195 GB of free disk for the
  default recipe's first start.
- git and Docker with Compose. `tt` installs everything else.

## A typical journey

1. **See the recipes.** A recipe is a set of models and what it is good at.

   ```bash
   tt deep-research recipes
   ```

2. **Start it.** Pick a recipe (Enter takes the recommended one). The first start
   downloads the models and takes about 20 minutes; later starts take about 5.
   `--dry-run` shows what would start and changes nothing.

   ```bash
   tt deep-research start --dry-run
   tt deep-research start
   ```

3. **Ask a question.** Open the address `start` prints (<http://localhost:3000> by
   default) and ask a research question. From another machine, use the `ssh -L` command
   it prints.

4. **Check on it.**

   ```bash
   tt deep-research status
   ```

5. **Optional: use the same research tools from Hermes.** `start` prints two one-time
   `hermes config set` commands. Run them, then:

   ```bash
   tt launch hermes
   ```

6. **Stop it.**

   ```bash
   tt deep-research stop
   ```

## Commands

| Command | What it does |
| --- | --- |
| `tt deep-research start` | Install the app if needed, pick a recipe, serve its models and start the app |
| `tt deep-research recipes` | Show every recipe and what it serves; on a terminal, pick one to start |
| `tt deep-research status` | Whether the app is running, where, and which recipe is serving |
| `tt deep-research stop` | Stop the app and its models, keeping your data |

| Option | What it does |
| --- | --- |
| `start --recipe NAME` | Start a recipe by name and skip the picker |
| `start --aiq` | Also run the AI-Q research UI beside the default one |
| `start --yes`, `-y` | Skip the confirmation prompt |
| `start --dry-run` | Show what would be done and change nothing |
| `stop --keep-models` | Stop the app and leave its models serving |

## Good to know

- The default recipe uses all four chips. If other models hold them, `start` says what
  to stop (`tt model stop ...`) instead of serving over them.
- The UI and the model servers have no login and listen on every network interface. On
  a shared network, block their ports with a firewall and use the `ssh -L` command.
- More detail: [Deep research with `tt deep-research`](../deep-research.md).
