# Deep research with `tt deep-research`

> **Beta:** `tt deep-research` is on the beta channel only (`tt self update --channel beta`).

[tt-deep-research](https://github.com/rnabeelTT/tt-deep-research) is a deep-research app (an agent that searches the web and your documents and writes a cited report). `tt deep-research start` installs it at tt's pinned version on first use and runs `ttdr up --recipe <recipe>`, after asking you once. The app keeps its files and data in `~/.tt-deep-research` (`$TTDR_HOME`). Starting it again while it runs does nothing, unless a newer tt installed a newer tt-deep-research: then `ttdr up` builds the new app images and restarts the app containers, and the models keep serving.

Unlike the clients of [`tt launch`](client-launchers.md), which connect to a model that is already served, tt-deep-research serves its own models, so it has a command of its own.

```bash
tt deep-research start                        # pick a recipe, serve its models, start the app
tt deep-research start --recipe ornith-35b    # pick the recipe yourself
tt deep-research recipes                      # its recipes, what each serves and the disk it fills; on a terminal, pick one to start
tt deep-research status                       # whether the app runs, where, and which recipe (or part of one) is serving
tt deep-research stop                         # `ttdr down`: the app and its models stop, data kept
tt deep-research stop --keep-models           # stop the app, leave its models serving
```

| Prerequisites (install first) | Models | What tt runs |
|---|---|---|
| git; Docker with Compose. Nothing else: tt installs the app | the models of its recipe (`tt deep-research recipes`). With the board free, `ttdr up` serves them itself | its app containers (Compose project `ttdr`) with the UI at <http://localhost:3000> (the next free port if another program holds it) |

The UI and the model servers have no login and listen on every network interface, so anyone who can reach the machine can use them. On a shared network, block their ports with a firewall and reach the UI through the `ssh -L` command `ttdr up` prints.

Its recipes say which models it serves and on which chips: `tt deep-research recipes` lists them, with what each is for and, where the recipe states it, the disk its first start fills with weights and converted caches. tt uses the recipe whose tt-model bundles are running; with nothing running it asks which recipe to start, or starts the one `--recipe <name>` names (`default` with `--yes`; without a terminal it needs `--yes`), and `ttdr up` serves its models (tt asks first). Enter takes the default: Qwen3.8-27B, the embedder and the reranker as one cohost bundle on all four chips. Its first start downloads the bundle, fills up to 195 GB of disk and takes about 20 minutes to load; later starts are quicker. If Ctrl-C stops `tt deep-research start` while it serves, the models keep booting: `tt deep-research stop` stops them. `ttdr up` serves every bundle with `tt serve`. It never serves over models it didn't start: if other bundles hold the chips, or another model answers on a cohost recipe's port (`ttdr up` moves a bundle of its own to the next free port), it says what to stop (`tt model stop ...`) and which recipe fits what is running instead.

| `start` option | What it does |
|---|---|
| `--recipe NAME` | The recipe to start (default: the one whose models are running, else `default`) |
| `--aiq` | Also run AI-Q's own harness beside Deep Agents (`ttdr up --aiq`), its UI on <http://localhost:3001> (or the next free port) |
| `--yes`, `-y` | Skip the confirmation prompt |
| `--dry-run` | Show what would be done, and change nothing |

## Hermes on deep-research's tools

The research engine is an MCP server, and the app ships Hermes skills for it, so Hermes can research with the same tools. Once `tt deep-research start` is up, two commands give them to Hermes (`ttdr up` prints them and the launch command, with the engine's actual port):

```bash
hermes config set mcp_servers.ttdr.url http://localhost:9901/mcp
hermes config set skills.external_dirs '["~/.tt-deep-research/.hermes/skills"]'
tt launch hermes        # picks the recipe's LLM from the models it serves
```

`qb2-deep-research` is the skill for cited research with those tools. Hermes reads it from the app's folder, so it updates with the app.
