This page covers advanced usage of tt-cli: alternative installation methods, golden versions and self-updating, the model catalog, environment variables, exit codes, and running the test suite.

# Other ways to install tt-cli

All of these need Python 3.10 or newer.

## Global: Using pipx

```console
pipx install tenstorrent
tt --help
```

We highly recommend placing tt-cli in an isolated venv: `uv tool`, `pipx`, or a regular venv with nothing else installed in it. An isolated venv is what allows tt-cli to self-update; see [Keeping tt up to date](#keeping-tt-up-to-date).

## Local: with venv and pip

Create and/or activate a python venv in your current directory:

```console
python3 -m venv .venv && source .venv/bin/activate
```

Then install and use the package:

```console
pip install tenstorrent
tt --help
```

Note that unless the venv is active, `tt` will not be available on your PATH.

## Directly from main using git

Latest from main may be broken! Only use this if you know what you are doing.

```console
git clone https://github.com/tenstorrent/tt-cli.git && cd tt-cli && python3 -m venv .venv && source .venv/bin/activate && python3 -m pip install -e . && tt --help
```

# Self-updating and golden versions

## Golden versions (system software)

`tt update` converges your system onto a *tested set* of versions published by
[tt-sw-manifest](https://github.com/tenstorrent/tt-sw-manifest) as a CI-validated `golden.json`:
one pinned version per component (firmware, kernel driver, tt-smi, tt-flash, ...). `tt update`
fetches that file at the pinned release tag, verifies its checksum, and caches it locally.
The system stack itself is applied via tt-installer, which downloads the matching
distro-specific installer schema (.ttis) for the same release. Note that tt-installer requires sudo.

Tools delegated to by tt-cli (tt-smi, tt-flash, tt-model) are pinned into isolated
per-tool venvs under `~/.local/share/tenstorrent/` so they can never conflict with each
other or with your Python environment. Each uv tool is installed from a uv cache of its
own there (`uv-cache/<tool>`), not from uv's shared one: uv hardlinks a venv's files from
its cache, so the venv alone holds almost none of the tool's space. With `--offline`, tool
pins converge from local caches and the system stack is skipped (tt-installer inherently
needs the network).
A new pin never replaces a tool's venv while a process runs from it (the TT-Robotics
web app, a training run): `tt update` reports that tool as not updated, and `tt robotics`
keeps running the installed TT-Robotics until it stops. Nor does a new pin that fails to
install (a build that fails, a network that drops, Ctrl-C): the installed version is set
aside while uv installs and put back if the install does not finish, so `tt update`
reports the tool as not updated, `tt robotics` runs the installed TT-Robotics with a
warning, and tt's record keeps naming the version that is there. `tt self remove-tool NAME`
removes a uv tool tt installed, its venv and its uv cache, unless it is running, and
says how much space that frees (about 3 GB for TT-Robotics). tt installs it again,
downloading it, when a command needs it. A tool an older tt installed from uv's shared
cache frees only what that cache does not also hold; tt says how much stays there.

## Keeping tt up to date

Tool pins (tt-model-manager, tt-inference-server, the installer) ship inside the `tenstorrent`
package, so an old `tt` means old pins. Once a day `tt` looks up the newest release in a
detached background process (one request to PyPI carrying nothing but `tt`'s version)
and, on your next interactive run, prints a short notice asking you to update.

`tt self update` updates for you, but only where `tt` provably owns its environment.

| How you installed `tt` | What `tt self update` does |
|---|---|
| `uv tool install tenstorrent` | `uv tool install --force tenstorrent==<new>` into the same tool venv |
| `pipx install tenstorrent` | `pipx upgrade tenstorrent` (`pipx install --force tenstorrent==<version>` for a beta or a switch back to stable) |
| a venv with nothing else in it | `pip install tenstorrent==<new>` or `uv pip install …`, whichever made the venv |
| a venv shared with other packages | Refuses (exit 7) and prints the exact command, so *you* decide; this can break dependencies for other packages in the venv. |
| `pip install -e .` checkout | Nothing, ever: `git pull` |

`tt update` runs the same check first and, on a terminal, offers to upgrade `tt` before
touching the system stack (the new `tt` then runs the update). Scripts are never
surprised: without a TTY it only prints the notice, `--yes` or not.

Turn the check off with `tt config set update.check false`, per run with
`TT_NO_UPDATE_CHECK=1`; `--offline` and CI skip it as well. `TT_UPDATE_CHECK_URL` points it
at a mirror (a URL or a local file with PyPI's project JSON shape).
`tt config set update.interval weekly` makes the check, and the notice, weekly.

### Release channels

`tt` follows the **stable** channel by default. The **beta** channel also installs
pre-releases (`1.5.0b1`) and shows features that are still in beta.

```console
tt self update --channel beta     # switch, install the newest beta, save update.channel
tt self update --channel stable   # switch back to the newest stable release
```

On the beta channel, `tt self update` and the daily notice consider pre-releases; on
stable they ignore them. The channel is the `update.channel` setting, which a
checkout run with `uv run tt` reads too.

Experimental features are declared in `src/tenstorrent/features.py`, each with a state
of `off`, `beta` (beta channel only) or `stable`. Existing commands are not in the
registry; they are registered in `cli._register_commands()` as always.

Registering a beta feature takes one entry in `FEATURES`, plus one check wherever else
the feature shows:

- **A new command:** give the entry a `loader` (`"module:attribute"` for the command
  function or Typer app). It is mounted at `command` on the channels its state allows,
  and its module is never imported elsewhere.
- **An entry in another registry:** have the registry add it only when
  `features.enabled("<name>")`, and leave `loader` out if that is all the feature is.

`tt bio` is both: the command is mounted from its entry, and its models are rows of the
model catalogue, which `modelhub/toolmodels.py` adds only when `enabled("bio")`. That is
what keeps them out of `tt model list`, `tt serve` and the other `tt model` commands on
stable, and the same check trims what those commands' `--help` says about them.

The fake test suite runs on the beta channel, so beta features are tested; the tests in
`test_features.py` and `test_toolmodels.py` start fresh processes to check that stable
hides them.

`stable` is a developer convenience: set it locally to run a feature from a checkout
with `uv run tt` while you work on it, or flip it in a release to graduate the feature
with a one-line change. A graduated feature should not stay in the registry: move its
registration into `cli._register_commands()` and delete the entry, so the registry
only ever holds work in progress.

### Update nudge (beta channel)

On the stable channel `tt update` installs the golden set the `tt` release pins, and
the daily check only looks for a newer `tt`. On the beta channel
(`tt self update --channel beta`) the `update-nudge` feature goes further:

- The daily check also downloads tt-sw-manifest's newest `golden.json` (one GET to
  GitHub that says nothing about the machine) and compares it with what is installed:
  `tt`, the firmware on each chip, the kernel driver, and the tools `tt` installed.
- When something is behind, the next command in a terminal ends with one line
  (`Update available: firmware 19.15.0 → 19.17.1, ...`) and `Update now? [y/N]`. `y`
  runs `tt update`, which shows its plan and asks again before it changes anything.
  The first `n` is followed once by `How often should tt remind you?`
  (`daily`, `weekly`, `never`). No answer in 30 seconds is a no. Without a terminal
  on both ends there is no question, and under `--json`, `--quiet`, `--offline` or
  CI there is no line either.
- `tt update` looks for the newest set itself and installs it: the tools at its
  versions, and the system stack through the same pinned `install.sh`, with one
  version option per component (`--fw-version`, `--kmd-version`, ...). A set is used
  only if it is newer than the pinned one, was validated with an installer no newer
  than the pinned one, and holds plain version numbers; otherwise `tt` stays on the
  pinned set and says a newer `tt` is needed. On a terminal `tt update` always asks
  `Continue with tt update?` once; `--yes` skips it.
  A second `tt update` on the same set does nothing: once a set has been applied
  and nothing has fallen behind, the installer runs again only for a newer set or
  with `--force` (or under `TT_NO_UPDATE_CHECK=1`, which keeps the old behaviour).
- `tt update --check` looks now and reports without changing anything. `tt status`
  prints the same table from what the last check recorded, with no network. Both
  take `--json` (`behind`, `tested_set`, `checked_at`, `reminders`, `components`).
  `tt update --json` gains `tested_set` and `components`; nothing else moves.

| Setting | Effect |
|---|---|
| `update.interval` | `daily` (default) or `weekly`: how often `tt` looks, and how often it reminds |
| `update.check false` | No background check and no reminder. `tt update` still installs the newest set |
| `TT_NO_UPDATE_CHECK=1` | The above, and `tt update` stays on the pinned set. Set this where another program drives `tt update` and expects the release's own pins |
| `TT_GOLDEN_PATH` | As before: that file is the golden set, and nothing is fetched |

The newest set is trusted over HTTPS from GitHub; only the pinned one is checked
against a sha256 that ships in the release.

# Model catalog

`tt model list` is backed by a generated support list, built from
tt-inference-server's
[release_model_spec.json](https://github.com/tenstorrent/tt-inference-server/blob/main/release_model_spec.json)
at the pinned server version plus tt's own record of what is known not to work
on which board. In the future, the authoritative model catalog will be migrated
to an upstream repository.

By default the list shows only models that run on this machine's detected device
configuration (via tt-smi) — a model marked as failing on that board is hidden,
and `tt model info` says why. `--all` shows every model on every device, and
`--hw <device>` filters to a specific configuration without touching the hardware.
Model names are the spec's short ids (`Llama-3.1-8B-Instruct`); the HuggingFace repo id
works as an alias everywhere a name is accepted. Every engine is servable —
`vLLM`, `media` and `forge`.

## Community bundles

`tt model list` shows two sources side by side: the released catalog
(tt-inference-server) and community bundles — models anyone has packaged with
[tt-model-manager](https://github.com/tenstorrent/tt-model-manager) and
published as HuggingFace repos. `tt model list --community` narrows to the
bundles and `--catalog` to the released catalog. Tenstorrent does not test or
maintain community bundles; reach for them when the catalog lacks the model you
want. They are served by engines included in the repos themselves
(`vllm-plugin`, `tt-dit-server`, etc).
`tt model pull
<namespace>/<name>` installs one, and `tt serve <namespace>/<name>` serves it,
passing through anything `tt serve` does not recognize (`tt serve repo/model --
--max-model-len 4096`).

Every `tt-model` consumer command has a `tt model` counterpart, so one CLI covers
the loop; the mapping is one-to-one and tt shells out to the pinned `tt-model`:

| `tt` | `tt-model` | Notes |
|---|---|---|
| `tt model search [Q] --catalog --arch --limit` | `search` | tt renders `tt-model search --json`; `--json` is tt's own contract, with `installed` added |
| `tt model list --community` | `search --catalog` (+ `list`) | queried directly on the Hub, without installing tt-model |
| `tt model list --community --cached` | `list` | installed bundles, from tt-model's own index |
| `tt model info NS/NAME` | `info` | |
| `tt model pull NS/NAME [--force] [--no-weights]` | `pull [--force] [--with-weights]` | tt asks for the weights by default; tt-model does not |
| `tt model profiles NS/NAME` | `profiles` | `--json` reads the pulled manifest instead |
| `tt serve NS/NAME [--port] [--profile] [--detach] [--print] [--refresh] [--no-update-check] [--no-weights] [-- …]` | `serve` | `--offline` becomes `--local-only`; everything after the id is tt-model's passthrough |
| `tt model check [PROMPT] [--port/--url] [--model] [--task] [--tools/--no-tools] [-o] [--print] [--key value…]` | `check` | the port defaults to the one server tt is running, found like `tt launch` does |
| `tt model ps` / `tt model logs NS/NAME [-f] [--profile]` | `logs` | |
| `tt model stop NS/NAME [--profile]` | `stop` | |
| `tt model rm NS/NAME [--keep-cache] [--include-weights]` | `rm` | tt adds `--dry-run` (prints the delegation) and a confirmation |
| `tt model login [--token]` | `login` | only without a `tt secrets` store; with one, tt checks the token with the Hub and keeps it at `huggingface/token` itself. Interactive without a token (the terminal is handed over) |
| `tt model publish` / `unpublish` | `publish` / `unpublish` | publish asks first, since it makes a private repo public |
| `tt model package` / `package-thin` / `push` | same | pure passthrough, `--help` included: the flags are tt-model's |

Verbs that inspect or tear down (`profiles`, `curl`, `stop`, `rm`) never install
tt-model; the ones that need the Hub anyway (`search`, `pull`, `serve`, `login`,
`publish`) install the pinned version first if `tt update` has not.

`tt model pull` also accepts an ordinary HuggingFace repo id, fetching its weights
into the same cache — useful to pre-warm before serving — with a warning that
weights alone do not make a model servable.

# Environment variables

| Variable | Effect |
|---|---|
| `TT_CONFIG_DIR` / `TT_DATA_DIR` / `TT_CACHE_DIR` | Relocate config / data (tool venvs, state) / cache |
| `TT_TOOL_BIN_<TOOL>` | Use a specific binary for a managed tool (e.g. `TT_TOOL_BIN_TT_SMI=/opt/bin/tt-smi`) |
| `TT_GOLDEN_PATH` | Use a local golden.json instead of the fetched/cached one (air-gapped installs) |
| `TT_MANIFEST_PATH` | Override the bundled CLI-tool supplement manifest |
| `TT_MODEL_SUPPORT_PATH` | Override the bundled generated model support list |
| `TT_UV_BIN` | Use a specific `uv` binary |
| `TT_BIO_SFPI_ARCHIVE` | A downloaded SFPI release archive for `tt bio` to use instead of fetching it (air-gapped machines). It is checked against the hash in tt-bio's `ttnn` wheel like a download |
| `TT_BIO_SFPI_DISTRO` | Which build of the SFPI release `tt bio` fetches, `debian` or `fedora`, whatever the host's package manager is (without it `apt-get` means debian and `dnf` fedora, and a host with neither is told to set this). Read when a copy is fetched; one already unpacked is kept |
| `TT_BIO_SFPI_CHECK` | `off` leaves tt-bio's compiler to you: `tt bio` checks, fetches and links nothing, and stops no run over it. For trying another compiler on purpose |
| `TT_BIO_EXEC` | Set to anything: `tt bio` replaces itself with tt-bio instead of staying on as its parent, so tt-bio's output reaches the terminal untouched. Nothing is respelled, no traceback is replaced by an explanation, and no log is saved. For ruling the relay out when a display misbehaves |
| `TT_SFPI_ROOT` | Where `tt bio` takes the system SFPI compiler to be (default `/opt/tenstorrent/sfpi`). It decides what `tt bio status` reports and whether a run `tt` cannot give its own copy goes ahead on the system one or is stopped. ttnn itself always looks in the default place, so this is for the test suite, which points it at a temp dir |
| `TT_TOOL_BIN_<CLIENT>` | Also how `tt launch` finds a client (`TT_TOOL_BIN_OPENCODE`, `TT_TOOL_BIN_AIDER`, …), or `tt config set tools.override.<client> <path>` |
| `TT_SERVE_READY_TIMEOUT` | How long `tt serve` waits for a catalog model's server to answer, in seconds (default 3600). A cold boot compiles kernels and can take most of an hour |
| `SERVICE_PORT` | Default host port for `tt serve` on the tt-inference-server path when `--port` is not given (tt's own default is 20000) |
| `TT_TOOL_BIN_CLAUDE` / `TT_AGENT_MARKETPLACE` | How `tt agent` finds Claude Code, and where it registers the plugin marketplace from (GitHub `owner/repo`, git URL, or a local checkout path; default `tenstorrent/skills`, also `tt config set agent.marketplace_source …`) |
| `TT_OFFLINE` | `1` is `--offline` for every tt command; `tt --offline robotics …` sets it (and `HF_HUB_OFFLINE`) for TT-Robotics, so the tt commands it runs stay offline too |
| `TT_NO_UPDATE_CHECK` | Skip the daily "newer tt available?" lookup for this run (`tt config set update.check false` to turn it off for good). On the beta channel it also keeps `tt update` on the pinned golden set |
| `TT_UPDATE_CHECK_URL` | Where that lookup reads PyPI-shaped project JSON from (URL or local file; default `https://pypi.org/pypi/tenstorrent/json`) |
| `HF_TOKEN` | Hugging Face token handed to tt-inference-server, which requires one for every containerized serve. Falls back to the token `hf auth login` stores; `tt serve` refuses up front when neither exists |
| `HF_HOME` | Weights cache root when `paths.hf_model_cache_directory` is unset; exported to tt-model and passed to tt-inference-server so every tool shares one cache |
| `XDG_CACHE_HOME` | Where tt-model keeps its installed-bundle index (`$XDG_CACHE_HOME/tt-model`), which `tt model list --community` reads |
| `HF_TOKEN` / `HF_TOKEN_PATH` | Hugging Face token handed to every serving backend and to `tt model pull`; with neither set, the token `tt model login` kept in `tt secrets` (`huggingface/token`) is used, then `<HF_HOME>/token` from `hf auth login` |
| `VISUAL` / `EDITOR` | Editor opened by bare `tt config` |

Telemetry has its own set of variables (`TT_TELEMETRY_*`, `DO_NOT_TRACK`) — see
[TELEMETRY.md](../TELEMETRY.md).

To see exactly what telemetry sends while developing, run `uv run scripts/posthog_sink.py`
(a local stand-in for PostHog's `/batch/` endpoint that prints every event it receives)
and paste the environment block it prints into the shell running `tt`. Keep
`TT_TELEMETRY_FLUSH_MODE=sync` set there: on the shipping default nothing is uploaded
until the local spool crosses its hand-off threshold, which reads as "telemetry is
broken". `tt self send-telemetry` forces that upload if you want to watch the async path
instead, and `TT_TELEMETRY_LOG_FILE=<path>` writes the same events locally with no sink.

# Exit codes

Exit codes are a documented contract:

| Code | Name | Meaning |
|---|---|---|
| 0 | OK | Success |
| 1 | ERROR | Generic/unexpected failure |
| 2 | USAGE | Bad arguments |
| 3 | NO_DEVICES | No Tenstorrent devices detected |
| 4 | TOOL_MISSING | A required tool is not installed (run `tt update`) |
| 5 | TOOL_FAILED | A wrapped tool ran and failed |
| 6 | NEEDS_SUDO | Privileged operation; sudo unavailable non-interactively |
| 7 | UNSUPPORTED | Stub / not implemented yet |
| 8 | OFFLINE | Network needed but offline |
| 9 | CONFIG | Invalid configuration |
| 130 | INTERRUPTED | Stopped with Ctrl-C (shell convention: 128 + SIGINT) |

# Terminal output

How `tt` renders phases, steps, progress, and failures — and the rules for adding
output — is documented in [cli-output.md](cli-output.md). Read it before changing
anything the user sees. To see the whole output language at once:

```bash
python3 scripts/ui_demo.py          # add --fail for the failure paths, -v to unfold detail
```

# Testing the local repo

From a checkout of the repo:

```console
$ uv run pytest                       # default: everything against the fakes, no hardware
$ uv run pytest --hardware            # against the real stack on a TT machine (read-only)
$ uv run pytest --hardware --run-destructive   # also run tests that reset devices
```

By default the suite runs entirely against the stand-in tools in `tests/fakes/`, wired
in through the `TT_TOOL_BIN_*` seams — no hardware, config, or network. `--hardware`
points the tool-driving tests at the real binaries installed on the machine (resolved
via `PATH`, then the tt-installer venv) and runs the real read-only smoke tests in
`tests/hardware/`; tests that assert fake-tool internals are skipped. Add
`--run-destructive` to also test device resets.
