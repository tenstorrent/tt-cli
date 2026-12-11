---
name: register-beta-feature
description: >-
  Register a tt-cli feature behind a feature flag so it ships on the beta channel
  only (or is hidden everywhere, or graduates to stable). Covers both shapes: a new
  command mounted from `features.py`, and an entry in a registry tt already owns
  (a `tt launch` client, for example) that checks `features.enabled()`. Includes the
  tests, a check on both channels, and graduating or pulling back a feature. Use
  whenever someone asks to "make this a beta feature", "put X behind a flag", "ship
  X on the beta channel", "graduate X to stable", or "pull X from the beta".
---

# Register a beta feature

A beta feature merges to `main` like any other change, but only users on the beta
channel (`update.channel = "beta"`) see it. The flag lives in
`src/tenstorrent/features.py`; its states are:

| State    | Stable channel | Beta channel |
| -------- | -------------- | ------------ |
| `off`    | Hidden         | Hidden       |
| `beta`   | Hidden         | Visible      |
| `stable` | Visible        | Visible      |

Hidden means not registered and never imported. Existing commands are not in the
registry; only work in progress is.

## Guardrails

- **One entry per feature** in `FEATURES`. Its `name` and `command` must be unique.
- **Nothing outside the flag imports the feature's module.** A top-level import in
  `cli.py`, a command module or a registry would load it on stable too.
- **Don't change existing commands' behaviour** for stable users. If the feature
  extends an existing command (a new option, say), gate that code on
  `features.enabled("<name>")` as well.
- **No AI attribution** in code, commits or PR text.

## 1. Decide which shape it is

Read the feature's code and find how it reaches the user:

- **A: a command of its own** (`tt research`, `tt model research`): a function or a
  `typer.Typer` app that nothing else registers yet. `mount()` adds it.
- **B: an entry in another registry**: something a module already loops over, such
  as `LAUNCHERS` in `launchers/__init__.py`, which generates `tt launch <client>` and
  feeds `launch list`, `launch stop` and completion. Hiding only the command would
  leave it in the rest, so the registry itself must skip it.

If unsure, grep for where the feature's class or function is referenced. More than
one command or listing using it means B.

## 2. Add the registry entry

Fill in the fields from the feature, not with placeholders:

```python
Feature(
    name="research",                 # unique; used by enabled() for shape B
    command="model research",        # where it shows up under `tt`
    owner="<github-handle>",         # who answers for it
    state=FlagState.BETA,
    target="1.5.0",                  # release it is meant to graduate in
    loader="tenstorrent.commands.research:research",  # shape A only
    panel=None,                      # optional rich help panel
),
```

- **Shape A:** set `loader` to `"module:attribute"`, a command function or a Typer
  app. Remove any existing `app.command(...)` / `add_typer(...)` for it in
  `cli._register_commands()` or its parent group, and any top-level import of its
  module. The parent group (`""`, `config`, `device`, `launch`, `model`, `report`,
  `self`) must be in the `groups` mapping `cli._register_commands()` passes to
  `_mount_features`; add the group there if it's missing.
- **Shape B:** leave `loader` out. In the owning registry, remove the eager import and
  add the entry only when the flag is on, importing inside the check:

  ```python
  from ..features import enabled

  if enabled("deep-research"):
      from .apps.deep_research import DeepResearch

      LAUNCHERS["deep-research"] = DeepResearch()
  ```

  Then find every direct lookup of the entry (`REGISTRY["name"]`) outside that
  registry and make it handle the entry being absent (`.get()` and an early return),
  since on stable it is.

## 3. Tests

The fake suite runs on the beta channel (`tests/conftest.py` pins
`features.startup_channel`), so the feature's own tests keep working unchanged. Two
things are checked automatically, with nothing to add:

- `test_features.py` checks every entry: unique names and commands, loaders that
  resolve, and, in fresh processes, that stable neither imports a loader's module nor
  lists the command, while beta lists it.

For **shape B**, add one fresh-process test next to the registry's tests, as
`test_deep_research_is_only_on_the_beta_channel` in `tests/unit/test_launchers.py`
does: with `TT_CONFIG_DIR` set to a temp dir whose `config.toml` sets `update.channel`
to `stable` and then to `beta`, assert the feature's module is in
`sys.modules` after `import tenstorrent.cli` only on beta, and that the registry's
listing (`tt launch list --json`, say) includes it only on beta.

Run:

```bash
COLUMNS=250 uv run pytest -q tests/unit/test_features.py <the feature's test files>
COLUMNS=250 uv run pytest -q   # full fake suite; compare failures against main
```

On macOS, about 12 tests (bare-metal `/proc`, ports) fail on `main` too. Only new
failures count.

## 4. Check it on both channels

Use a throwaway config so the developer's own channel is untouched:

```bash
export TT_CONFIG_DIR=$(mktemp -d)
uv run tt config set update.channel stable
uv run tt <parent> --help          # the feature is not listed
uv run tt <command> --help         # "No such command" (A) or the registry's "unknown" error (B)
uv run tt config set update.channel beta
uv run tt <parent> --help          # listed
uv run tt <command> --help         # works
```

## 5. Docs

- Where the feature is documented (README, `docs/`), say it is on the beta channel
  and how to join: `tt self update --channel beta`.
- Nothing to add to `docs/DEVELOPERS.md`, which already explains the registry.

## Changing a feature's state later

All of these are a PR to `main`:

- **Graduate:** set `state=FlagState.STABLE`. In the same or a following PR, move
  the feature in with its peers (into `cli._register_commands()` for shape A, into
  the registry's normal list for shape B), delete its `FEATURES` entry and any
  `enabled()` check, and drop the beta notes from the docs. The registry only holds
  work in progress.
- **Pull back:** set `state=FlagState.OFF`. It disappears from the next beta.
- **Remove:** delete the code, the entry and any `enabled()` check.

Setting a state to `stable` **locally** (not committed) is also how a developer can
run a feature from a checkout with `uv run tt` regardless of their channel.

## Checklist

```
- [ ] Shape decided (A: own command, B: entry in another registry)
- [ ] FEATURES entry with real name, command, owner, state, target (+ loader for A)
- [ ] No import of the feature's module outside the flag
- [ ] B: registry adds it only when enabled(); direct lookups handle its absence
- [ ] B: fresh-process test that stable neither imports nor lists it
- [ ] Feature tests + test_features.py pass; full suite has no new failures
- [ ] Checked on stable and beta with a throwaway TT_CONFIG_DIR
- [ ] User docs mark it as beta-only
```
