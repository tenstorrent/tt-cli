# Beta releases

tt-cli has two release channels, **stable** and **beta**, built from the same
source. Unfinished work merges to `main` behind a **feature flag**, and the
flag's state decides who can reach it. A beta is released like any other
version: from an `rc-v<version>` branch, tagged at its head, merged back into
`main` (see [release-branches.md](release-branches.md)). `main` itself always
stays on the stable line: its `__version__` names the latest stable release.

```mermaid
gitGraph
  commit id: "v1.4.0"
  commit id: "deepresearch (off)"
  commit id: "flag → beta"
  branch rc-v1.5.0b1
  commit id: "hot fix"
  commit id: "bump 1.5.0b1" tag: "v1.5.0b1"
  commit id: "reset 1.4.0"
  checkout main
  merge rc-v1.5.0b1
  commit id: "fixes"
  branch rc-v1.5.0
  commit id: "flag → stable, bump 1.5.0" tag: "v1.5.0"
  checkout main
  merge rc-v1.5.0
```

Scope: the channel covers tt-cli only. Drivers, firmware and serving
components stay on the CI-tested golden set on both channels.

## Feature flags

Every experimental feature has one flag, declared in one registry with its
name, owner, state, and target graduation release. The team sets the state
through a PR to `main`; customers never do.

```mermaid
stateDiagram-v2
  direction LR
  [*] --> off: code merges to main
  off --> beta: ship to beta testers
  beta --> stable: graduate
  beta --> off: pull back
  off --> [*]: remove
```

| State    | Stable channel | Beta channel         |
| -------- | -------------- | -------------------- |
| `off`    | Hidden         | Hidden               |
| `beta`   | Hidden¹        | Visible, with banner |
| `stable` | Visible        | Visible              |

Hidden means absent from `--help`, tab completion and docs, and not imported
at startup. ¹ Invoking a beta feature by name on stable prints
`available on the CLI beta channel: tt self update --channel beta`.

Beta customers get every `beta`-state feature; there is no per-feature opt-in
in v1. Stable CI asserts that no `off` or `beta` feature appears in `--help`
or is imported at startup.

## Cutting a beta

1. **Land features on `main`** behind their flag, through normal reviewed PRs.
   Set a flag to `beta` when it is ready for testers.
2. **Pick the version.** Betas are PEP 440 pre-releases of the *next* minor:
   `1.5.0b1`, `1.5.0b2`, … while stable is `1.4.x`. The `bN` counter goes up by
   one per beta; check what's taken with `git tag -l 'v1.5.0b*'`.
3. **Release it** through the usual
   [release-branch steps](release-branches.md): cut `rc-v1.5.0b2` from `main`,
   test, bump `__version__` to `1.5.0b2`, tag the head `v1.5.0b2`.
4. **Merge back only if there were hot fixes.** Set `__version__` on the
   branch back to `main`'s stable value, then merge into `main`; fixes reach
   `main`, the beta version never does. With no hot fixes there is nothing
   to merge: just delete the branch. The tag keeps its commit either way.

`release.yml` creates a GitHub pre-release named
`v1.5.0b2 (CLI beta channel)` and publishes to PyPI. A PyPI upload cannot be
undone.

Stable and patch releases are unaffected: their `rc` branch starts from
`main`'s stable version, and flags left at `beta` stay hidden.

## Graduating, pulling back, removing

All three are a flag change in a PR to `main`, no branch surgery:

- **Graduate:** `beta` → `stable`. Ships with the next stable release; stable
  users get it on their next `tt self update`.
- **Pull back:** `beta` → `off`. Gone from the next beta. Yank betas on PyPI
  only if they must no longer be installable.
- **Remove:** delete the code and the registry entry.

## Release notes

Each release lists flag changes from the registry diff since the previous
stable, grouped as **Now in beta / Still in beta / Graduated to stable /
Removed**, alongside the usual PR changelog.

## For testers

```console
tt self update --channel beta     # once; persists as channel: beta in tt config
tt self update --channel stable   # switch back
```

On the beta channel, `tt self update` installs the newest pre-release; on
stable it ignores pre-releases. `uv tool install tenstorrent --prerelease=allow`
installs a beta and sets `channel: beta` on first run. Every beta-feature run
prints a one-line banner with the version and a `tt report issue --feature`
link; `tt features` lists what's in beta.

## What the workflows enforce

- **Tag origin.** `release.yml` releases a tag only if its commit is on the
  matching `rc-v<version>` branch or on `main`, and the tag matches
  `__version__`.
- **PyPI.** Stable releases and betas are published. `rc`, alpha and dev
  versions get a GitHub pre-release only. `publish-compat-overrides` runs for
  stable releases only.
- **Release notes** diff against the latest stable tag the commit contains,
  never another pre-release.
- **No beta versions on `main`.** The `no beta version on main` check in
  `tests.yml` fails any PR into `main` whose `__version__` is an alpha or beta,
  which catches a beta `rc` branch merged back without its version reset. It
  is a required status check under Settings → Rules.

> **Status:** spec in
> [TT CLI Beta Spec](https://docs.google.com/document/d/18Tgc6Lq5JCAJO4e5YWiRIgvwBLKMLNz5pNkNUDEFDcw/edit?tab=t.43eoobt1duoq).
> The release-branch flow and CI rules above are live. The flag registry, `--channel`,
> `tt features`, banners and registry-diff release notes are not built yet;
> until they land, beta testers install a pinned version
> (`uv tool install tenstorrent==1.5.0b2`).
