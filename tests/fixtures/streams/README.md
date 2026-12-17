# Captured tool output

Real output from real tools, kept verbatim as parser fixtures. The wording a
parser has to survive is the wording the tool actually prints — a mocked stream
only teaches it the wording we imagined.

| File | Captured from |
|---|---|
| `uv_pip_install.txt` | `uv pip install --no-cache numpy httpx` (uv 0.9, 2026-09-10) — the cold path, with `Downloading`/`Downloaded` lines |
| `uv_pip_cached.txt` | the same install with a warm cache — no download lines at all |
| `git_clone.txt` | `git clone --progress --depth 1` of this repo (git 2.43, 2026-09-10), carriage returns converted to newlines |
| `uv_tool_install_offline_git.txt` | `uv tool install --offline` of a git source uv has not fetched (uv 0.13.17, 2026-12-17) |
| `uv_tool_install_offline_registry.txt` | `uv tool install tt-smi==6.7.0 --offline` with an empty cache (uv 0.13.17, 2026-12-17) |
| `uv_tool_install_offline_url.txt` | `uv tool install --offline` of a direct-URL wheel (TT-Robotics' CPU torch) with an empty cache (uv 0.13.17, 2026-12-17) |
| `uv_tool_install_build_failed.txt` | `uv tool install --force --offline` of a git commit uv has fetched whose build fails: a stand-in package with TT-Robotics' hatch hook, at a commit without web/dist (uv 0.13.17, 2026-12-17). The scratch dir it ran in is shortened to `/work` |

Re-capture with `tee` if a tool's output format changes; don't hand-edit these.
