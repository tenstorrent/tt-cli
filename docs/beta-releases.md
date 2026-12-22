# Beta releases

tt-cli has two release channels, **stable** and **beta**, built from the same
source. Unfinished work merges to `main` behind a **feature flag**, and the
channel decides whether it is visible. A beta is released like any other
version, from an `rc-v<version>` branch tagged at its head (see
[release-branches.md](release-branches.md)), but its branch is never merged
back: `main` always stays on the stable line.

```mermaid
gitGraph
  commit id: "v1.4.0"
  commit id: "research (beta)"
  branch rc-v1.5.0b1
  commit id: "bump 1.5.0b1" tag: "v1.5.0b1"
  checkout main
  commit id: "fix"
  branch rc-v1.5.0
  commit id: "flag → stable, bump 1.5.0" tag: "v1.5.0"
  checkout main
  merge rc-v1.5.0
```

Scope: the channel covers tt-cli only. Drivers, firmware and serving
components come from a CI-tested golden set on both channels. One beta feature
changes which set: with the update nudge, `tt update` installs tt-sw-manifest's
newest golden set, not the one the release pins (see "Update nudge" in
[DEVELOPERS.md](DEVELOPERS.md)).

## Feature flags

Every experimental feature has one entry in `src/tenstorrent/features.py`
with its name, command, owner, state and target release. The team sets the
state through a PR to `main`.

| State    | Stable channel | Beta channel |
| -------- | -------------- | ------------ |
| `off`    | Hidden         | Hidden       |
| `beta`   | Hidden         | Visible      |
| `stable` | Visible        | Visible      |

Hidden means not registered as a command and not imported. To try a feature
from a checkout while developing it, set its state to `stable` locally and
run `uv run tt`.

## Cutting a beta

1. **Land features on `main`** behind their flag through normal PRs, and set
   the flag to `beta` when it is ready for testers.
2. **Pick the version.** Betas are pre-releases of the next minor: `1.5.0b1`,
   `1.5.0b2`, … while stable is `1.4.x`. Check what's taken with
   `git tag -l 'v1.5.0b*'`.
3. **Cut `rc-v1.5.0b1` from `main` and bump `__version__` to `1.5.0b1`** as
   the branch's first commit, so `uv run tt` on the branch already behaves
   like the beta.
4. **Test and tag** the head `v1.5.0b1`, as in
   [release-branches.md](release-branches.md).
5. **Delete the branch.** Fixes found while testing land on `main` first
   through a normal PR, then go onto the branch. Nothing is merged back.

`release.yml` creates a GitHub pre-release and publishes to PyPI. A PyPI
upload cannot be undone.

## Graduating, pulling back, removing

All three are a flag change in a PR to `main`:

- **Graduate:** `beta` → `stable`. Ships with the next stable release. Then
  move its registration into `cli._register_commands()` and delete the
  entry: `stable` is a convenience for graduating in one line and for trying
  a feature from a checkout, not a place for finished features to stay.
- **Pull back:** `beta` → `off`. Gone from the next beta. Yank betas on PyPI
  only if they must no longer be installable.
- **Remove:** delete the code and the registry entry.

## For testers

```console
tt self update --channel beta     # install the newest beta; saves update.channel = beta
tt self update --channel stable   # back to the newest stable release
```

On the beta channel, `tt self update` and the daily update notice include
betas; on stable they ignore them.

Quick starts for the features currently in beta are in
[beta-features/](beta-features/).

## What the workflows enforce

- **Versions.** `release.yml` accepts only `X.Y.Z` and `X.Y.ZbN`, and every
  release it accepts goes to PyPI. `publish-compat-overrides` runs for stable
  releases only.
- **Tag origin.** A tag is released only if its commit is on the matching
  `rc-v<version>` branch or on `main`, and the tag matches `__version__`.
