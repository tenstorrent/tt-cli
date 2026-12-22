# Client launchers: connecting apps to your model with `tt launch`

`tt serve` gives you an OpenAI-compatible endpoint. `tt launch <client>` points an app at it — a chat UI in your browser or a coding agent in your terminal — so you can start using the model straight away.

You don't have to tell the app where the model is. tt finds the model servers it started on this machine, asks each one what it serves (`GET /v1/models`), and configures the client for you.

```bash
tt serve Qwen3-32B          # 1. serve a model (returns once it answers)
tt launch list              # 2. see which clients are available here
tt launch openwebui         # 3. connect one
```

`tt launch` never serves a model: every client connects to one that is already running. An app that serves its own models has a command of its own instead, such as [`tt deep-research`](deep-research.md) (beta channel).

There are three kinds of client. For the first two the difference is **who installs it**; the third, a notebook, is the one that does not need a model at all.

## Web UIs: tt pulls and runs them for you

For these, tt pulls the image and starts the container itself, after asking you once. The only thing you need to install is a container runtime.

| Client | Command | Prerequisites (install first) | Model must support | What tt runs |
|---|---|---|---|---|
| [Open WebUI](https://github.com/open-webui/open-webui) | `tt launch openwebui` | [Docker](https://docs.docker.com/engine/install/) or [Podman](https://podman.io/docs/installation). Nothing else: tt pulls `ghcr.io/open-webui/open-webui:main` | any chat model | container `tt-open-webui` at <http://localhost:3000> (or the next free port); chats are kept in the volume `tt-open-webui-data` |
| [AnythingLLM](https://github.com/Mintplex-Labs/anything-llm) | `tt launch anythingllm` | [Docker](https://docs.docker.com/engine/install/) or [Podman](https://podman.io/docs/installation). Nothing else: tt pulls `mintplexlabs/anythingllm:latest` | any chat model | container `tt-anythingllm` at <http://localhost:3000> (or the next free port); data is kept in the volume `tt-anythingllm-storage` |

To switch a web UI to another model, launch it again once the new model is served (add `--model NAME` if several are). tt recreates the container for that model on the same port and keeps your chats, whether it was running or stopped with `tt launch stop`.

## TT Studio plugins: run one on its own

A [TT Studio](https://github.com/tenstorrent/studio2) plugin is a folder with a `manifest.json` and a `Dockerfile`. From plugin SDK 1.7, the same plugin also runs without Studio:

```bash
tt launch plugin path/to/plugin
```

tt builds the folder's image with Docker's classic builder, as Studio does, and runs it with the settings Studio uses for every plugin. It builds on every launch and replaces an existing container, so edits to the folder take effect; the builder's cache keeps an unchanged build quick, and the volumes are kept:
- a read-only root
- no capabilities
- a named volume for each `storage` entry
- the manifest's memory and CPU

The plugin runs in standalone mode, and its text and vision calls go to the model tt found. An image or speech capability shows as not set up until you give it a server with `--cap`. It's published on `127.0.0.1` only, because a standalone plugin has no login of its own. tt prints the app's URL and the plugin's settings page, `/_tt/configure`, where you set its options.

- `--cap CAPABILITY=URL` (repeatable) gives one capability its own server, e.g. `--cap image-generation=http://127.0.0.1:8001/v1`. The discovered model serves the rest.
- `--image TAG` runs an image that's already built, instead of building the folder.
- `--host-network` is for a host whose firewall drops traffic from containers to the model's port, as ufw does by default. The plugin shares the host's network, binds `127.0.0.1` only, and reaches the model over loopback. The plugin's own internal ports are then the host's, so two plugins that use the same port can't run side by side.
- `tt launch stop plugin:<id>` stops it. `tt launch disconnect plugin:<id>` removes the container and keeps its volumes.
- A plugin on an older SDK is refused, with the version it needs.
- **Hardware.** A manifest's `requires.hardware` lists the boards the plugin runs on, in tt's names (`p150x4`, `n300`). tt checks it against this box before it builds anything, and refuses the plugin when the box isn't listed. When tt can't tell the board, it warns and goes on. The names must match exactly what tt reports for a box, which the refusal names: a QuietBox 2, for example, is `p300x2`, so a manifest that lists only `p150x4` refuses it.
- **Secrets come from `tt secrets`.** For each secret the manifest declares, tt reads `tt-studio/plugins/<id>/<NAME>` from its store. That's the path TT Studio uses, so one value serves both. tt writes the secret as a read-only file into a private folder in your runtime directory and mounts it at `/run/secrets`. Values never appear on a command line or in the environment. The plan lists which secrets are set. For a missing one it prints the command to store it: `tt secrets put tt-studio/plugins/<id>/<NAME>`, then launch again. The plugin's settings page shows the same command, and keeps no copy. `tt launch disconnect` removes the folder.
- **Sharing on the local network: `--lan`.** The plugin's UI is also served to the LAN, on port 8091 (or the next free one; `--lan-port` picks it), to anyone who opens the link tt prints once the plugin is ready. Visitors use the app as you but can't reach its settings page, `/_tt` or anything outside the UI, and each launch makes a new link and turns the old one off. It's plain HTTP, so share only on a network you trust. Your own address stays on `127.0.0.1`. `tt launch stop plugin:<id>` stops sharing. Needs plugin SDK 1.8.2; the rules every host follows are in studio2's `docs/plugin-ui-sharing.md`.

## Terminal coding agents: you install them, tt configures them

tt never installs these. Install the agent yourself, then `tt launch` writes the smallest config needed to reach your model and hands the terminal over to the agent.

| Client | Command | Prerequisites (install first) | Model must support | What tt writes |
|---|---|---|---|---|
| OpenCode | `tt launch opencode` | OpenCode: [install guide](https://opencode.ai/docs/) | tool calling | a `tenstorrent` provider in `~/.config/opencode/opencode.json` |
| pi | `tt launch pi` | pi: [install guide](https://github.com/earendil-works/pi) | tool calling | a `tenstorrent` provider in `~/.pi/agent/models.json` |
| Aider | `tt launch aider` | Aider: [install guide](https://aider.chat/docs/install.html) | tool calling | nothing on disk (environment variables, this run only) |
| Qwen Code | `tt launch qwencode` | Node.js 22+, then `npm install -g @qwen-code/qwen-code`: [install guide](https://github.com/QwenLM/qwen-code) | tool calling | a model entry under `modelProviders.openai` in `~/.qwen/settings.json`, carrying the served context window and output budget (only when the server publishes its context length); the endpoint goes on the command line |
| Hermes Agent | `tt launch hermes` (terminal UI) or `tt launch hermes --web` (browser dashboard) | Hermes Agent: `curl -fsSL https://hermes-agent.nousresearch.com/install.sh \| bash`, see the [install guide](https://hermes-agent.nousresearch.com/docs/) | tool calling | a `tenstorrent` provider in the active Hermes profile's `config.yaml`, written with `hermes config set`; also installs the Tenstorrent skin (and, with `--web`, dashboard theme) and makes it active unless you picked another |

- Coding agents need a model that can do **tool calling**. If tt knows the model you're serving can't, it stops and suggests one that can (`--force` connects anyway). For a model outside tt's catalog it can't check, so it warns and carries on.
- tt shows the change and asks before writing to a client's config file. `tt launch disconnect <client>` removes what tt wrote.
- The one exception is Hermes's Tenstorrent look: it is cosmetic, so tt switches it without asking and prints a line saying so. Change it in Hermes's theme settings; `tt launch disconnect hermes` leaves it alone.

## Notebooks: tt installs JupyterLab and runs it here

`tt launch jupyter` opens JupyterLab on this machine. It is the one client that needs **no served model**: a notebook is worth having on its own, and when a model *is* being served the notebook is told where to find it (`TT_MODEL_URL`, `TT_MODEL_ID` and `OPENAI_BASE_URL` in its environment).

It is also the one client tt installs for you — a pinned JupyterLab, about 190 MB on disk, fetched on first use — because tt writes notebooks of its own and "first install JupyterLab yourself" is a poor way to begin. It runs on the host rather than in a container, so a cell can reach this machine's Tenstorrent cards.

```bash
tt launch jupyter                        # ~/tt-notebooks, port 8888
tt launch jupyter --dir ~/work --port 8900
tt launch stop jupyter                   # ask the server to shut down
```

tt's tool directory is put on the notebook's PATH, so a cell can call `tt`, `tt-bio` and the rest by name. tt prints the URL with its token already in it, and when there is no display here it prints the `ssh -L` line that makes `localhost` mean this machine from your own:

```
Notebook: http://localhost:8888/lab?token=…

There is no display here, so open it from your own machine:
  ssh -N -L 8888:localhost:8888 you@your-box
```

`tt launch list` and `tt launch stop jupyter` work on any notebook server running here, including one you started by hand, because tt asks Jupyter's own `jupyter server list` and `jupyter server stop`. With more than one running, tt names them rather than guessing which you meant.

If the port is already taken, tt moves up to the next free one and says so, and the URL and `ssh -L` line it prints are for the port it actually used. A port you name with `--port` is yours: tt reports it as busy rather than quietly using another.

**It reserves no chips.** Most notebooks never open a card, and one that sat on all four while a tab was left open would starve `tt serve` and every fold on the machine. A cell here takes its chances like any other program — `tt bio status` says which chips are free.

For a notebook that **folds** — one that has to `import tt_bio` and open a chip — use `tt bio start` (beta channel: `tt self update --channel beta`), which is this plus tt-bio's own interpreter, its starter notebook and a lease on the chips nothing else is holding.

## What about TT Studio?

[TT Studio](https://github.com/tenstorrent/tt-studio) is **not** a `tt launch` client. It's a serving backend with its own web UI: it deploys the model *and* gives you the interface. Start it with:

```bash
tt serve <model> --studio
```

It needs Docker (Podman is not supported). See [Serving backends](../README.md#serving-backends) for how it compares to the other serving paths.

## Commands and options

```bash
tt launch list                       # every client, and whether it's usable now
tt launch <client>                   # connect it to the model you're serving
tt launch <client> --dry-run         # show what would be done, change nothing
tt launch jupyter                    # open a notebook here; no served model needed
tt launch stop openwebui             # stop a web UI (or the Hermes dashboard); its data is kept
tt launch disconnect opencode        # undo the config tt wrote for a client
```

| Option | What it does |
|---|---|
| `--model NAME` | Which model to connect to, when more than one is being served |
| `--dir PATH` | Where the notebooks are (`tt launch jupyter`; default `~/tt-notebooks`) |
| `--no-browser` | Never open a browser, even with a display (`tt launch jupyter`) |
| `--port N` | Port the model is served on, if tt can't find it. On `tt launch jupyter`, which takes no model port, it is the notebook's own port (default 8888, or the next free port above it; a port you name is used as named or reported as busy) |
| `--url URL` | Full OpenAI-compatible base URL ending in `/v1`, for a server on another machine |
| `--web` | Open the client's web UI instead of its terminal UI (Hermes Agent) |
| `--web-port N` | Host port for a web UI (default 3000, or the next free port above it) |
| `--no-exec` | Set the client up but don't start it |
| `--yes`, `-y` | Skip the confirmation prompt |
| `--force` | Connect even if the model can't do tool calling |

> [!TIP]
> Web UIs start on port 3000. If it's taken, tt picks the next free port and prints the URL. TT Studio's web UI also wants port 3000 but doesn't move when it's taken, so if you use Studio, start it before any `tt launch` web UI.

For the full system requirements behind each client (how tt finds the binary, disk space, container permissions), see [Prerequisites](prerequisites.md#tt-launch-clients).
