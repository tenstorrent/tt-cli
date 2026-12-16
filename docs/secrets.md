# Secrets

> **Experimental.** `tt secrets` and the `tenstorrent.secrets` library may change in
> a later release without notice, including the backend: OpenBao is the first one,
> and the commands, Python API and error reasons may change when that does.

`tt secrets` keeps API keys, service passwords and similar credentials in
[OpenBao](https://openbao.org), which tt installs, configures, unseals and keeps
running for you. Applications built on tt (TT Studio, its plugins) reach their
secrets through tt's Python library instead of carrying their own secrets code: each
service gets its own identity, a token whose policy covers only its own paths.

## How it works

`tt secrets init` does everything, and is safe to re-run:

1. Pulls the OpenBao image pinned in `src/tenstorrent/tools/supplement.toml`
   (`[images.openbao]`, by tag and digest).
2. Writes OpenBao's config and runs it as a container (`tt-openbao`, restart policy
   `unless-stopped`), as your user, with its port published on `127.0.0.1:8200` only.
3. Initialises it on first run with one key share, and stores the unseal key and the
   root token in 0600 files under `<data dir>/secrets/openbao/` (`tt config path`'s
   sibling; `TT_DATA_DIR` moves it).
4. Unseals it and mounts a KV version 2 engine at `secret/`.
5. With `--network NAME` (or `secrets.network`), also attaches the container to that
   Docker network, where other containers reach it as `http://openbao:8200`. If the
   network doesn't exist, tt creates it as an internal network (`--internal`): no
   gateway, so joining it never changes how a service reaches the host or the
   internet. An existing network is used as it is.

OpenBao starts sealed whenever its container restarts. The container unseals itself:
its start script waits for the server and unseals it with the stored key, so a reboot
needs no one to run tt. Commands that use the store also unseal it if needed.

```
<data dir>/secrets/openbao/   0700
  config/config.hcl           written by tt (rewritten on every init)
  file/                       OpenBao's storage
  tt/start.sh, tt/unseal.json the container's start script and the unseal key (0600)
  root.token                  the root token (0600, never mounted into the container)
```

## Threat model

The store protects secrets from other users on the machine, from processes that
can reach the network but not the disk, and from services that hold one identity
token reaching another service's paths. It does not protect against someone with
root on the host or physical access to the disk: the unseal key sits next to the
data on purpose, so the store can come back after a reboot unattended. That trade is
by design. OpenBao listens on plain HTTP, reachable only on loopback and on Docker
networks you attach it to; do not point `secrets.address` at a routable interface.

## Commands

| Command | What it does |
|---|---|
| `tt secrets status` | Installed, running, initialised, sealed; address, image, version, networks |
| `tt secrets init [--network NAME] [--alias A]` | Start, initialise and unseal OpenBao (idempotent) |
| `tt secrets put KEY` | Store a value, read from stdin or a hidden prompt — never from the command line |
| `tt secrets get KEY [--reveal]` | Check that a secret exists; print the value only with `--reveal` |
| `tt secrets rm KEY` | Delete a secret and all its versions |
| `tt secrets ls [PREFIX]` | List names under a prefix; a trailing `/` marks a folder |
| `tt secrets identity create NAME --prefix P [--prefix P2] [--period 768h] [--replace]` | Issue a token limited to the prefixes. It is printed once, alone on stdout |
| `tt secrets identity revoke NAME` | Revoke the identity's tokens and delete its policy |
| `tt secrets identity ls` | Identities and their prefixes |

Every command takes `--json`. Keys are slash-separated paths inside `secret/`
(`tt-studio/plugins/com.example.chat/api_key`); each segment starts with a letter or
digit and uses only letters, digits, `.`, `_` and `-`.

```console
$ tt secrets init
✓ Starting OpenBao  2.1.0
OpenBao 2.1.0 is ready at http://127.0.0.1:8200
$ printf %s "$OPENAI_KEY" | tt secrets put tt-studio/plugins/com.example.chat/api_key
Stored tt-studio/plugins/com.example.chat/api_key
$ TOKEN=$(tt secrets identity create tt-studio-core --prefix tt-studio/plugins)
  ○ Identity tt-studio-core may use: tt-studio/plugins
  ! This token is shown once. Store it now, e.g. in a 0600 file.
```

Secret values and tokens never appear in tt's telemetry, in a command line, or in an
error message. Telemetry records only the command path and which flags were set; not
even key names, prefixes or identity names (see [TELEMETRY.md](../TELEMETRY.md)).

## Identities

An identity is an ACL policy plus a periodic, orphan token. For
`--prefix tt-studio/plugins` the policy is exactly:

```hcl
path "secret/data/tt-studio/plugins/*"     { capabilities = ["create", "read", "update", "delete"] }
path "secret/metadata/tt-studio/plugins/*" { capabilities = ["read", "delete", "list"] }
```

The token can do nothing outside those paths — not even read a sibling such as
`tt-studio/plugins-old` — besides managing itself (OpenBao's `default` policy). It
expires if it is not renewed within its period (768h by default); `SecretsClient`
renews it on its own, at most once an hour, so a service that uses its token keeps
it. A machine switched off for longer than the period needs a new token
(`tt secrets identity create NAME --prefix P --replace`).

## Configuration

| Key | Default | Meaning |
|---|---|---|
| `secrets.backend` | `openbao` | The only backend today |
| `secrets.address` | `http://127.0.0.1:8200` | Where OpenBao answers; the port is published on exactly this host and port |
| `secrets.image` | `""` | Empty = the pinned image; set a full reference only to override the pin |
| `secrets.container` | `tt-openbao` | Container name |
| `secrets.network` | `""` | Docker network to also attach to (alias `openbao`) |

Changing the image, address or data directory makes the next `tt secrets init`
re-create the container; the data is kept.

## Using it from an application

The library is `tenstorrent.secrets`. It writes nothing to the terminal, returns
typed results, and raises `tenstorrent.errors.TTError` with a stable `reason` on
failure.

The installer side, on the host, sets the store up and hands each service a token:

```python
from tenstorrent.secrets import SecretsManager

manager = SecretsManager.default()          # tt's own paths and config
manager.ensure_running(network="tt-secrets")  # idempotent; alias "openbao"
core = manager.create_identity("tt-studio-core", ["tt-studio/plugins"], replace=True)
# core.token is shown once: write it where the service will read it, mode 0600.
```

A service holding only its token needs nothing but the address and the token:

```python
from tenstorrent.secrets import SecretsClient

store = SecretsClient.from_token_file(
    "http://openbao:8200",
    "/run/tt-studio/core.openbao-token",
    namespace="tt-studio/plugins",
)
store.put("com.example.chat/api_key", value)
store.get("com.example.chat/api_key")      # -> str | None
store.exists("com.example.chat/api_key")   # -> bool
store.list("com.example.chat")             # -> ["api_key"]
store.delete("com.example.chat/api_key")
```

Values are stored as `{"value": "<string>"}`, the shape TT Studio's interim client
already wrote, so existing entries read back unchanged.

| `TTError.reason` | Meaning |
|---|---|
| `secrets.path.invalid` | A path, prefix or namespace broke the syntax rules (exit 2) |
| `secrets.unreachable` | Nothing answers at the address; run `tt secrets init` |
| `secrets.sealed` | OpenBao is sealed and this client has no key; `tt secrets init` unseals |
| `secrets.not_initialized` | OpenBao was never initialised; `tt secrets init` |
| `secrets.permission_denied` | The token's policy does not cover the path, or the token expired |
| `secrets.request_failed` | Any other refusal from OpenBao (its own message is in `why`) |
| `secrets.token.missing` / `secrets.token.unreadable` | No token, or the token file cannot be read |
| `secrets.value.invalid` / `secrets.value.empty` | A value that is not a string / an empty `put` from the CLI |
| `secrets.not_found` | `tt secrets get` of a missing key (the library returns `None` instead) |
| `secrets.runtime.missing` / `secrets.runtime.failed` | No docker or podman / a docker command failed |
| `secrets.port_in_use` | Something else listens on the configured port |
| `secrets.address.invalid` / `secrets.backend.unsupported` | Bad `secrets.address` / `secrets.backend` |
| `secrets.container.foreign` | A container with the configured name exists but tt did not create it |
| `secrets.keys.missing` | The server is initialised but tt has no unseal key or root token for it |
| `secrets.start.timeout` | The container started but OpenBao never answered |
| `secrets.image.offline` | `--offline` and the image is not present |
| `secrets.identity.invalid` / `secrets.identity.exists` / `secrets.identity.no_prefix` / `secrets.identity.period_invalid` | Identity name, duplicate, missing prefix, or bad `--period` |
| `secrets.network.invalid` | A Docker network or alias name that is not valid |
| `secrets.init.failed` / `secrets.unseal.failed` / `secrets.mount.conflict` / `secrets.identity.create_failed` | OpenBao answered, but not as expected (a foreign store, or a non-KV-v2 mount at `secret/`) |
