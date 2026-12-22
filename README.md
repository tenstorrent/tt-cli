# tt — the Tenstorrent CLI

One command for everything Tenstorrent.

`tt` is the single entry point to the Tenstorrent software stack. It either implements a
function natively or delegates to an existing tool (tt-smi, tt-installer, etc.) behind a stable interface.

> [!IMPORTANT]
> We welcome your feedback to help us improve tt-cli. If you have an issue or a comment, please don't hesitate to let us know through the GitHub [issues page](https://github.com/tenstorrent/tt-cli/issues/new).

## Prerequisites

To install and run `tt` you need:

- **Linux.** Ubuntu 22.04 or 24.04 LTS is the supported platform. Debian 13 and Fedora 42/43 also work; other distros are untested. macOS and Windows are not supported.
- **Python 3.10 or newer**, with the `venv` module (`python3-venv` on Debian/Ubuntu).
- **An isolated install tool**: [uv](https://docs.astral.sh/uv/) (recommended), pipx, or a dedicated venv. `tt` ships its own copy of `uv` for managing the tools it delegates to, so you do not need `uv` on your PATH beyond installing `tt` itself.
- **git** and **sudo**, for `tt update`: it clones pinned upstream repos and runs tt-installer, which installs the kernel driver, firmware tooling, and HugePages configuration as root.
- **Network access** to PyPI, GitHub, and the Hugging Face Hub on first run.

`tt device …` and `tt serve …` additionally need a Tenstorrent card with the driver and tt-smi installed (`tt update` does this), and serving needs Docker or Podman runnable without sudo plus a Hugging Face token. The full per-command list, including hardware, disk space, and `tt launch` client requirements, is in [docs/prerequisites.md](/docs/prerequisites.md).

## Quick start

Install with [uv](https://docs.astral.sh/uv/) (recommended):

```console
uv tool install tenstorrent
tt --help
```

(`uv tool update-shell` will make sure the `tt` binary is available on your PATH)

If you don't have uv, install it first:

```console
curl -LsSf https://astral.sh/uv/install.sh | sh
```

You can also install the CLI with any pip-compatible tool, such as pipx. We *highly recommend* placing tt-cli in an isolated venv so it can safely update itself. For other installation methods, see [DEVELOPERS.md](/docs/DEVELOPERS.md#other-ways-to-install-tt-cli).

## Telemetry

Telemetry is **opt-in**: nothing is collected or sent unless you say so. `tt` asks once, on first interactive run, and doesn't bother you about it on later runs.

If you opt in, `tt` records one event per command: the command name, exit code, duration, coarse OS facts, and argument values only when they match a known list (e.g. catalog model names). We never send free-form arguments, paths, error messages, or anything that identifies you or your machine. Exactly what is collected, every switch that controls it, and how delivery works: [TELEMETRY.md](/TELEMETRY.md).

If you change your mind about telemetry, use `tt config set telemetry.enabled true` or `false`. If you previously enabled telemetry, setting it to `false` opts you out and deletes anything not yet uploaded.

## Example commands

This is not an exhaustive list. For the full list of commands and options in each group, add `--help`, e.g. `tt model --help`.

| Device info | Functionality |
|---|---|
| `tt device status` | Detected devices: board, temperature, power, clock (`--json` for JSON output) |
| `tt device info [N…]` | Device metadata: PCI IDs, board id, firmware versions |
| `tt device reset [N…]` | Reset devices |
| `tt smi` | Hand this terminal to the interactive tt-smi TUI (`tt device top` also works) |

| Model serving | Functionality |
|---|---|
| `tt model list` | Models that run on this machine's detected hardware, from three sources: the released catalog (models Tenstorrent ships and tests via tt-inference-server), community bundles, and, on the beta channel, the biomolecular models `tt bio` runs — which are not served, see [The tt-bio models in `tt model`](/docs/bio-models.md) (`--all` for every device; `--cached`, `--type`, `--hw` filters) |
| `tt model list --catalog` / `--community` | Narrow to one source: `--catalog` for the released catalog (and, on the beta channel, the tt-bio models); `--community` for bundles anyone has published with tt-model-manager on the Hugging Face Hub, not tested or maintained by Tenstorrent (served with `tt serve <namespace>/<name>`); `--community --cached` for the ones installed here |
| `tt model search [QUERY]` | Search the Hub for published tt-model bundles (`--catalog` for community-catalog listings only; `--arch`, `--limit`) |
| `tt model info NAME` | Model metadata: engines, per-device support/status, requirements, cache state; for a tt-model bundle id, its manifest and compatibility verdict (or catalog row) |
| `tt model pull NAME` | Download a catalog model's weights, a tt-model bundle, or any HuggingFace repo's weights (`--bundle` / `--weights-only` override detection; `--offline`; bundles: `--force`, `--no-weights`); for a tt-bio model it runs `tt bio weights --download`, which puts them where tt-bio reads them |
| `tt model profiles NAME` | A pulled bundle's serve profiles and its default |
| `tt serve [NAME] [-- ARGS…]` | Serve a model via tt-inference-server, TT-Studio, or tt-model-manager for a community bundle id (`--inference-server`, `--studio` or `--model-manager` forces a path; with no NAME, pick from what that backend serves; bundles: `--profile`, `--detach`, `--print`, `--refresh`, `--no-update-check`, `--no-weights`) — see [Serving backends](#serving-backends) |
| `tt model check [PROMPT]` | Send the served model a request suited to its task (chat, tool call, image, embedding); unknown options go into the request body (`--max-tokens 40`), `--print` shows the curl instead |
| `tt model stop NAME...` | Stop running model servers; when studio deployed one, studio stops the model and then its own containers and services (`--profile` to stop only one profile of a bundle; `tt model stop $(tt model ps --names)` stops everything) |
| `tt model rm NAME` | Remove a model's local artifacts, keeping its weights unless `--include-weights` (`--dry-run`, `--yes`) |
| `tt model login` | Log in to the Hugging Face Hub for gated or private bundles and weights (`--token`, or piped/prompted). With `tt secrets` set up, the token is kept there, encrypted, instead of Hugging Face's plain token file |
| `tt model logout` | Remove the Hugging Face token `tt model login` kept in `tt secrets` |
| `tt model publish` / `unpublish` | List or delist your pushed bundle in the community catalog; `tt model package` / `package-thin` / `push` forward to tt-model's authoring commands unchanged |
| `tt model ps` | Model servers running on this machine: name, backend, port, health, uptime (`--all` includes stopped containers; `--no-probe` skips the HTTP health check; `--names`/`-n` prints only the names) |
| `tt model logs NAME` | Output of a served model: the newest tt-inference-server log file for a catalog model, or `tt-model logs` for a bundle (`--follow`; `--tail N`; `--since` needs a running container; `--profile` for bundles) |

| Other | Functionality |
|---|---|
| `tt update [VERSION]` | Converge system software + tools onto the latest tested "golden" set (`--dry-run` to preview; `--yes` to skip the confirmation; `--force` to allow downgrades to golden; a tt-installer VERSION runs that release instead and implies `--force`) |
| `tt status` | Beta channel (`tt self update --channel beta`): what is behind the newest tested set (`tt`, firmware, driver, tools), from the last update check; `tt update --check` looks now. See [Update nudge](/docs/DEVELOPERS.md) |
| `tt config` | Open the config file in your editor; `list`/`get`/`set`/`path` for scripting, `sync`/`reset` to maintain the file |
| `tt report issue` | Open a prefilled GitHub issue on tt-cli (environment details auto-collected; `--no-browser` to just print the URL) |
| `tt report bundle` | Collect a redacted support bundle (environment, tt-smi snapshot, config, tt and inference-server logs, container logs) and open a pre-filled email to support@tenstorrent.com with it attached (`--title` for the subject, `--no-open` to only write the files, `--mailto` for webmail, `--output` to choose the path) |
| `tt self update` | Upgrade `tt` itself where it owns its environment (`--check` to only look, `--channel beta\|stable` to switch release channels) — see [Keeping tt up to date](/docs/DEVELOPERS.md) |
| `tt agent [GOAL]` | Set up Claude Code with the Tenstorrent skills for today's task (deploy a model, bring up a model, or develop) and launch it (`--dry-run` to preview; `--no-launch` to only install the plugins) |
| `tt launch <client>` | Attach a chat UI or coding agent to the served model (`tt launch list` shows them) — see [Client launchers](/docs/client-launchers.md) |
| `tt deep-research` | Beta channel: install and start tt-deep-research, an agent that serves its own models and writes cited reports (`start`, `stop`, `recipes`, `status`) — see [Deep research](/docs/deep-research.md) |
| `tt secrets` | Experimental: keep API keys and service credentials in a local OpenBao that tt runs, initialises and unseals (`init`, `status`, `put`/`get`/`rm`/`ls`; `identity create NAME --prefix P` issues a token limited to one prefix) — see [Secrets](/docs/secrets.md) |
| `tt robotics <command>` | **Beta channel only** (`tt self update --channel beta` to join). Serve robot policies, check and benchmark them, train, simulate, and run the reference app with [TT-Robotics](https://github.com/jashansinghTT/tacit/blob/v2.1.0b3/docs/robotics/GUIDE.md), installed on first use (about 3 GB on disk; `tt self remove-tool tt-robotics` frees it); every argument goes to its `tt-robotics` command (`tt robotics --help` lists them). To change a command or add a robot policy, see its [contribution guide](https://github.com/jashansinghTT/tacit/blob/v2.1.0b3/CONTRIBUTING.md) |

For a comprehensive view on packaging, publishing and pulling down community models [read more here](/docs/community-models.md)

## Watching a model come up

A first serve can take ten minutes: the image is pulled, the weights are fetched, the
device is opened, the KV cache is sized and the model is warmed up. `tt serve` shows
those as a live checklist instead of the server's thousands of log lines, and returns
only once the endpoint actually answers — so `tt launch` straight afterwards works.
There is no flag for it; it is what serving looks like.

`tt serve` prints `tt model logs <model> --follow` before it starts, so that can be run in another terminal to watch the raw boot.

`TT_SERVE_READY_TIMEOUT=<seconds>` raises the one-hour bound on that wait. Ctrl-C stops
watching, not the server — the container keeps booting, and `tt model stop <model>`
ends it.

Both backends draw the same checklist. The long half of a serve — engine, device,
weights, KV cache, warmup — is the container's own boot, so tt reads
`docker logs` and classifies it itself rather than trusting either tool to
narrate it; only the preparation differs, and a bundle simply has one extra step.
[docs/serve-progress-contract.md](/docs/serve-progress-contract.md) has the
details, including what tt-model-manager emits.

Serving a catalog model needs a Hugging Face token: tt-inference-server fetches weights
and tokenizers from the Hub and asks for one interactively when `HF_TOKEN` is unset.
Run `hf auth login` once (or export `HF_TOKEN`) and `tt serve` stays non-interactive;
without one it says so up front rather than stopping at a prompt you cannot see.

## Interactive clients with `tt launch`

> [!TIP]
> **Want a chat UI, a coding agent or a notebook on your model?** See **[Client launchers](/docs/client-launchers.md)** for every app `tt launch` can attach: web UIs tt pulls and runs for you (Open WebUI, AnythingLLM), coding agents you install yourself (OpenCode, pi, Aider, Qwen Code, Hermes Agent), and JupyterLab, which tt installs and which needs no served model at all. It also lists what to install first for each, and explains where TT Studio fits.

`tt serve` gives you an OpenAI-compatible endpoint; `tt launch` points a client at it. tt discovers what is running by asking the server itself (`GET /v1/models`) and configures the client's endpoint for you. `tt model ps` lists what is being served and on which port, using the same probe.

```bash
tt launch list                         # what can I connect, and is it usable now?
tt serve Qwen3-32B --port 8000         # in another terminal
tt launch openwebui --web-port 3080    # pull and run its container, after you confirm
tt launch stop openwebui               # stop it, keeping its data
tt launch hermes                       # Hermes Agent's terminal UI on the served model
tt launch hermes --web                 # its web dashboard and chat, on the same model
tt launch stop hermes                  # stop that dashboard (any running Hermes dashboard)
tt launch jupyter                      # a notebook here — the one client needing no model
```

## Serving backends

`tt serve NAME` picks the serving path from the model:

- **inference-server** — every model `tt model list` shows with source `tt-inference-server`, driven through tt-inference-server's `run.py`. Preferred whenever it knows the model.
- **studio** — [TT-Studio](https://github.com/tenstorrent/tt-studio), with its own web UI. `tt serve NAME --studio` picks it. tt installs studio's pinned PyPI release (`tt-studio`) on first use and runs `tt-studio run NAME`, which brings the stack up, deploys the model and reports the endpoint; `tt model stop NAME` runs its `--stop-model` for anything studio deployed, then `--stop` to take studio's containers and services down with it; a deploy that fails is followed by the same `--stop`, so a broken deploy leaves nothing of studio's running. Single-chip models (a `P150` entry) are listed for the multi-card Blackhole boards too, the way studio runs them — one chip of a P300. Studio allocates chips and ports itself, so `--device` and `--port` are ignored there with a warning. Its files live in `~/.tt-studio` (set `TT_STUDIO_HOME` to move them); it will not stage into a directory that is a git clone, so a developer checkout belongs elsewhere.
- **model-manager** — tt-model bundles (`namespace/name`) neither catalog knows, and packages built on this machine, by the path of their `tt_kernel_manifest.json` (`tt model stop` and `tt model logs` take the same path). A local package is the author's own build, so tt does not check it against the community catalog.
- **tt-bio** (beta channel) — the biomolecular models (`tt model list --bio`). No container: `tt serve boltz2` starts tt-bio's controller on this host, and the model's own command sends it work (`tt bio predict … --controller URL`). No path flag selects it; the model's name does. It serves on one free chip; `--device` sizes it as it does any model (`p300x2` is four chips), and `-- --device_ids 0,1` names the chips.

`tt model info` shows the paths a model is served by (`inference-server, studio` for a model both offer). `--inference-server`, `--studio` or `--model-manager` forces a path and refuses one the model does not offer. With no model, `tt serve --studio` (or `--inference-server`, `--model-manager`) lists what that path serves on this machine and asks for a number; the picker needs a terminal and is off under `--json`/`--quiet`.

Every path inherits a Hugging Face token: `HF_TOKEN` from the shell if set, else the token `tt model login` kept in `tt secrets` (`huggingface/token`), else the token `hf auth login` stored (`HF_TOKEN_PATH`, then `<HF_HOME>/token`). `tt serve --dry-run` names the source without printing the token.

## Coding agents with `tt agent`

`tt agent` gets Claude Code ready for Tenstorrent work. It checks that Claude Code is installed (and offers the documented installer if not), asks what you are looking to do today, installs the matching plugins from the [tenstorrent/skills](https://github.com/tenstorrent/skills) marketplace, and hands the terminal to `claude`.

| Goal | Plugins loaded |
|---|---|
| `deploy` — Deploy a model on your Tenstorrent hardware | `tt-serve-model` |
| `bringup` — Bring up a new model | `tt-model-bringup` and the `tt-autodebug` it requires |
| `develop` — Actively develop | `tt-skills`, `tt-review-skills`, `tt-autodebug` |

```bash
tt agent                       # pick interactively, then launch claude
tt agent deploy --dry-run      # show what would be installed and run
tt agent develop -- --resume   # anything after -- goes to claude
```

While developing plugins, point it at a local checkout: `tt config set agent.marketplace_source ~/src/skills` (or `TT_AGENT_MARKETPLACE=~/src/skills` for one run).

## Biomolecular models with `tt bio`

> **Beta:** `tt bio`, and the tt-bio models in `tt model list` and `tt serve`, are on the
> beta channel only. Join it with `tt self update --channel beta`; `tt self update --channel
> stable` goes back.

`tt bio` runs [tt-bio](https://github.com/moritztng/tt-bio) — structure prediction (Boltz-2,
ESMFold2, OpenFold3, Protenix, RoseTTAFold3), binder design (BoltzGen, RFdiffusion3,
RFD4-Proteina, PXDesign), small-molecule docking (DiffDock-L), binding affinity (Nesso-1) and
protein embeddings (ESMC, SaProt) — on the chips of this machine. tt-bio installs on first
use at the version `tt` pins, so there is no environment to build.

```bash
tt bio status                                   # what is installed, and which chips are free
tt bio example                                  # inputs to run the commands below on
tt bio preflight boltz2                         # can this machine run it right now?
tt bio predict target.yaml --model boltz2       # fold, on chips nothing else is using
tt bio predict targets/ --model esmfold2-fast   # a directory: every target, across the free chips
tt bio design binder.yaml --num_designs 10      # design binders against a target
tt bio embed proteins.fasta --model esmc-600m   # protein embeddings
tt bio affinity ligands/                        # binding affinity for a folder of ligands
tt bio dock receptor.pdb --ligand CCO           # dock a small molecule and rank the poses
tt bio run evaluate --help                      # any other tt-bio command, forwarded as-is
tt bio install-deps                             # the compiler its kernels need (no sudo)
```

Those commands all name a file, and a machine that has just installed tt-bio has none:
tt-bio's own examples live in its git repository, which installing through `tt bio` never
clones. `tt bio example` writes them — a fold, a binder design against what that fold
produced, and three ligands to screen — into `./tt-bio-example`, with a README and the
command for each:

```bash
tt bio example
cd tt-bio-example
tt bio predict target.yaml
```

They are tt's own files, not copies: small enough to finish while you watch, and each one
run on a QuietBox 2 before it was written down. An example you have edited is never
overwritten by a later `tt bio example`.

If you have not used tt-bio before, start with the notebook rather than the flags:

```bash
tt bio start
```

That installs tt-bio if it is missing, reserves the chips nothing else is holding, seeds
`~/tt-bio-notebooks/start-here.ipynb` and opens JupyterLab on it. The notebook folds a
20-residue Trp-cage, prints the confidence scores and draws the structure coloured by
per-residue pLDDT — edit the sequence and re-run. JupyterLab and py3Dmol are installed into
tt-bio's own environment, so a cell can import `tt_bio` and render a fold from one
interpreter. An existing `start-here.ipynb` is never overwritten.

**They are in `tt model list` too.** Somebody who runs `tt model list` to find out what this
machine can do should not have to already know that `tt bio` exists, so the biomolecular
models are rows there beside the served ones, marked `tt-bio` in the source column:

```console
$ tt model list --type protein-structure
┃ name          ┃ source ┃ engine ┃ serving profiles ┃ weights  ┃
│ boltz2        │ tt-bio │ tt-bio │ p100, p150       │ ✓ 5.7 GB │
│ esmfold2-fast │ tt-bio │ tt-bio │ p100, p150       │ ✓ 1.1 GB │
```

`tt model list --bio` lists only them. Their kinds are `protein-structure`, `protein-design`,
`binding-affinity` and `protein-embedding`, so `--type embedding` still means a text-embedding
model to serve and never a protein language model.

`tt serve boltz2` serves one: it starts tt-bio's controller, a process on this host rather
than a container, which keeps models loaded on the chips and takes work from
`tt bio predict … --controller http://127.0.0.1:8765`. Each tt-bio model served gets a
controller of its own, on its own chip and port; `tt model ps` lists it and `tt model stop
boltz2` stops it and no other. It is not an
OpenAI-compatible endpoint, so `tt launch` cannot use it, and it covers the structure and
embedding models: Nesso-1 and BoltzGen still run only as commands, and `tt serve` says why. `tt model
info boltz2` says what it does, which boards, whether its weights are here, and the command
that runs it. `tt model pull boltz2` fetches those weights by running `tt bio weights --download`,
which puts them where tt-bio looks and brings what else the model needs — a plain Hugging Face
download would do neither. What a row promises, how "the weights are here" is decided, and
where the bring-up code should live are in [docs/bio-models.md](/docs/bio-models.md).

Options `tt` does not read are passed straight through, so every tt-bio flag works here the day
upstream ships it. `tt bio <command> --help` is answered the same way: it asks the installed
tt-bio for that command's options, so they are a real tt-bio's and never a copy that went
stale, and prints what `tt` adds (which chips the run gets) underneath. Before tt-bio is
installed it says so, rather than installing several gigabytes to answer a question, and when
the installed tt-bio is older than the one the next run will install (a `tt` upgrade moved the
pin) the help says whose options it is showing. `tt bio run --help` lists the tt-bio commands
that `tt bio` does not have under their own name.

**Why go through `tt` at all:** tt-bio opens a card directly and guards it with its own lease,
while a model served by `tt serve` holds its chips through a container. Neither mechanism can
see the other, so an unguarded fold can open a chip out from under a running server. `tt bio`
checks which chips are actually free and hands the run only those: as `TT_BIO_LEASE_CARDS`, the
grant tt-bio enforces at its own device open, and, for a command that spreads work over several
cards, as a chip list in the option that command has (`--devices`, or `--device_ids` for a
controller and its workers). A command that runs on one card is not widened: `embed` and
`saprot` get the grant alone and tt-bio picks one free card inside it, and `design` with the
`pxdesign` or `rfd4` model is given the first free chip, unless the run is several designs,
which tt-bio spreads over the cards itself. Training is told its chips (`--chips`) only when
one is held; on an idle machine the pick is tt-bio's. Ask for a busy chip explicitly and `tt`
says which one it is and what kind of thing has it, before anything starts:

```console
$ tt bio predict prot.yaml --devices 1,2
Chip 2 is in use by a running container.
→ `tt model ps` shows what is running, and `tt model stop <model>` frees its chips. Or re-run
  on free chips: `--devices 0,1`.
```

A chip another tt-bio run has open is reported as that, since `tt model stop` does not free it.

It works the other way too: `tt serve` reads tt-bio's lease files and will not place a model on a
chip a tt-bio run is folding on. A lease only counts while its holder is alive, so a crashed run
leaves nothing behind that blocks a chip.

A chip that could not be checked is never handed out. A machine with no container runtime has
no served model to collide with, so there `tt` grants nothing and tt-bio behaves exactly as it
does standalone. A runtime that is there but does not answer is different: when `docker ps` is
refused (a user outside the `docker` group) or the daemon is down, `tt` cannot see which chips
a served model holds, and it says so before the run and in `tt bio status`, with the fix. That
matters because of what a collision looks like with tt-bio 0.49.0. The run does not fail: it
sits at 0% while the open waits for the chip, and tt-bio gives up after ten minutes. The served
model is not disturbed.

**When a run fails.** `tt` stays on as tt-bio's parent while it runs. The display on screen is
still tt-bio's own, what a command writes to stdout for a file or another program is tt-bio's
byte for byte, and Ctrl-C stops the run as it always did (exit status 130). Two things change.
A command tt-bio suggests is respelled so that it can be typed: `tt-bio preflight boltz2
--download` reads `tt bio preflight boltz2 --download`, and a command `tt bio` does not have by
name reads `tt bio run <command>`. And a crash, which tt-bio reports as a Python traceback
(often two), is replaced by what went wrong and what to do next.

`tt` knows the failures that have a known cause and a known fix: kernels that did not build
(the wrong compiler), a chip that did not open or never answered, a chip another run took
first, and weights that would not download. Anything else that ends in a traceback is reported
with the error that ended it: the one a worker raised, not the one the run wrapped it in.
Nothing is thrown away: all of tt-bio's output is in the log the
error names, and `tt -v bio ...` leaves the traceback on screen as it happens. A failure tt-bio
explained itself (a mistyped option, a target it could not fold) keeps tt-bio's own words and
tt-bio's own exit status. When `tt` does the explaining the status is 5, and tt-bio's is in the
details of the `--json` error. `TT_BIO_EXEC=1` hands the terminal to tt-bio outright, as
`tt bio` did before it stayed on: nothing is relayed, respelled or explained.

A download is the failure a first run is most likely to meet: the weights are gigabytes, and
Hugging Face does time out. The error names the command that fetches them without starting a
run:

```console
$ tt bio predict prot.yaml --model boltz2
  Downloading .boltz2_conf.ckpt.part from moritztng/boltz-2 ...
    hf: ValueError: Force download failed due to the above error.
The boltz2-conf weights could not be downloaded.
Not one byte arrived, so this is the network on this machine, not a corrupt file.
→ `tt bio preflight boltz2 --download` fetches them without starting a run. Files that already
  arrived are kept; one that was cut off starts again. `tt bio preflight boltz2` shows which
  hosts this machine can reach, and the log says where to put a file copied by hand.
Full output: ~/.local/share/tenstorrent/logs/20261203-052058-tt-bio.log
```

Every file that arrived whole is kept, so the retry fetches only what is missing. A file from
Hugging Face that was cut off part-way starts again from its first byte with tt-bio 0.49.0,
whichever command fetches it. A download Hugging Face refused (a gated model, a login that has
expired) is reported as that, with the login command.

**The compiler.** tt-bio compiles the code that runs on a chip when it opens one, and that code
builds only with the exact SFPI release its `ttnn` was made with, which is not the one
`tt update` installs system-wide. So `tt` keeps its own copy for tt-bio: before the first run
that opens a chip it downloads the release that tt-bio's `ttnn` wheel names, checks it against
the hash in the wheel, and unpacks it under `~/.local/share/tenstorrent/compilers/` (about
80 MB to download, 490 MB on disk, a few seconds). No sudo, and the system SFPI package is
never touched, so `tt update` and `tt bio` cannot undo each other. `tt bio status` shows which
compiler a fold would use, and `tt bio install-deps` sets it up ahead of time or repairs it
(it counts the files and bytes of tt's copy and fetches it again if any are gone; `--force`
fetches it again regardless). `tt bio preflight <model> --download` and
`tt bio weights --download` fetch it along with the weights, and `tt update` does the same for
the tt-bio it installed. `tt bio run install-deps` is `tt bio install-deps`: tt-bio's own
`install-deps` downgrades the system package with sudo, and `tt` does not run it. On a machine
with no route to GitHub, download the archive the error names on another machine and run
`TT_BIO_SFPI_ARCHIVE=<file> tt bio install-deps`.

Three limits on what `tt` does unasked. A compiler that already works never stops a run or
holds one up: if the system package happens to be the right release and `tt` cannot make its
own copy (offline, say), the run uses the system one and says so, and `tt` leaves it a few
hours before trying again. Only a run that opens a chip is ever stopped over the compiler: a
download, a check or a command typed with nothing after it goes to tt-bio as it is. And `tt`
changes only the tt-bio it installed: with a tt-bio of your own (`TT_TOOL_BIN_TT_BIO`, or a
`tools.override`) a run is checked and, if its compiler is wrong, stopped with the reason, and
`tt bio install-deps` is what links `tt`'s copy into it. `TT_BIO_SFPI_CHECK=off` turns the
check off, for trying another compiler on purpose.

## Configuration

Configuration is TOML at `~/.config/tenstorrent/config.toml` (XDG-compliant). `tt config` opens it with
explanatory comments; edits preserve comments. Prefer `tt config set <key> <value>` over hand-editing: it puts the key in the correct
table.

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](/CONTRIBUTING.md) for details on:

- Reporting bugs via GitHub Issues
- Submitting pull requests
- Code standards and SPDX header requirements
- Our weekly PR review cadence

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](/LICENSE) file for the overall license, except where specified.

For clarification on how the Apache 2.0 license applies to this project, including hardware and patent considerations, see [LICENSE_understanding.txt](/LICENSE_understanding.txt).
