# Release branches

Every tt-cli release, stable or beta, ships from a short-lived `rc-v<version>`
branch cut from `main`. Stabilization happens there, the release is tagged at
the branch's head, and the branch is then merged back into `main`. `main`
stays open for feature work throughout.

```mermaid
gitGraph
  commit id: "v1.1.0"
  commit id: "feature A"
  branch rc-v1.2.0
  commit id: "hot fix"
  commit id: "bump 1.2.0" tag: "v1.2.0"
  checkout main
  commit id: "feature B"
  merge rc-v1.2.0
```

| Release | Branch        | Tag        |
| ------- | ------------- | ---------- |
| Stable  | `rc-v1.2.0`   | `v1.2.0`   |
| Patch   | `rc-v1.2.1`   | `v1.2.1`   |
| Beta    | `rc-v1.3.0b1` | `v1.3.0b1` |

Unfinished features are already on `main` behind feature flags, so a stable
release keeps anything in `off` or `beta` hidden (see
[beta-releases.md](beta-releases.md)).

## 1. Cut the branch

```console
git checkout -b rc-v1.2.0 main
git push origin rc-v1.2.0
```

## 2. Stress-test it without publishing anything

Trigger `release.yml` manually (Actions tab → "release" → "Run workflow",
selecting `rc-v1.2.0`). It builds the sdist/wheel, checks the metadata,
smoke-tests the installed wheel, and runs the full test suite (fake-tool
matrix + real hardware), but publishes nothing without a `refs/tags/v*` ref.
Testers can install the wheel from that run's `dist` workflow artifact.

## 3. Hot fixes go directly on the branch

Fix bugs found in testing with a PR targeting `rc-v1.2.0`. There is no
cherry-pick: the fixes reach `main` when the branch merges back (step 6).
Re-test and repeat as needed.

## 4. Bump the version and flags

On the branch, set `__version__` in `src/tenstorrent/__init__.py` to the
release (`1.2.0`, or `1.3.0b1` for a beta) and flip any flags graduating in
this release to `stable`. Merge that through a PR into the branch.

## 5. Tag the head and write the notes

```console
git checkout rc-v1.2.0 && git pull
git tag v1.2.0
git push origin v1.2.0
```

This triggers `release.yml`: build → full test suite → GitHub Release → PyPI.
The workflow accepts a tag only on its own `rc-v<version>` branch (or `main`)
and only if it matches `__version__`.

Then replace the auto-generated release body with formatted notes (🚀 New
Features / 🐛 Bug Fixes / 🔧 Technical Improvements), drafted with the
`draft-release-notes` skill from `rc-v1.2.0` against the previous tag.

## 6. Merge back and delete the branch

Open a PR from `rc-v1.2.0` into `main` to bring the hot fixes, flag changes
and version bump over, then delete the branch. The published tag stays.

`main` stays on the stable line, so a beta (`rc-v1.3.0b1`) is different:

- **Hot fixes on the branch:** set `__version__` back to `main`'s stable
  value, then merge. The `no beta version on main` check blocks the merge
  until you do.
- **No hot fixes:** nothing to merge back; just delete the branch. The tag
  keeps its commit.
