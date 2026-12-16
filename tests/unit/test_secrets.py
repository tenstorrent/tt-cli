# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt secrets: the OpenBao manager, the token client, and the CLI — all against fakes.

`FakeBao` is an in-memory OpenBao behind an httpx MockTransport: seal state, init,
KV v2, ACL policies (with the same path-glob rule OpenBao applies) and tokens.
`FakeDocker` stands in for the Runner, holding one container whose running state is
what makes FakeBao answer. Nothing here touches the network, Docker or hardware.
"""

from __future__ import annotations

import json
import os
import re
import stat
from typing import Any

import httpx
import pytest

from tenstorrent.cli import app
from tenstorrent.config.paths import get_paths
from tenstorrent.config.store import ConfigStore
from tenstorrent.errors import ExitCode, TTError
from tenstorrent.secrets import SecretsClient, SecretsManager, render_policy, validate_path
from tenstorrent.telemetry import TelemetrySession
from tenstorrent.tools.runner import CaptureResult

SECRET_VALUE = "sk-live-0123456789-do-not-leak"
ADDRESS = "http://127.0.0.1:18200"
UNSEAL_KEY = "unseal-key-b64=="
ROOT_TOKEN = "s.root-token-xyz"


# -- fakes ---------------------------------------------------------------------------------
class FakeBao:
    """Just enough OpenBao: the endpoints tt calls, with OpenBao's status codes."""

    def __init__(self) -> None:
        self.up = False
        self.initialized = False
        self.sealed = True
        self.kv: dict[str, str] = {}
        self.mounts: dict[str, dict] = {"sys/": {"type": "system"}}
        self.policies: dict[str, str] = {}
        self.tokens: dict[str, dict] = {}
        self.requests: list[tuple[str, str, str]] = []  # method, path, raw body
        self.fail_writes = False  # answer KV writes with a 500
        self._n = 0

    # -- plumbing
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.handle)

    def restart(self) -> None:
        """A restarted OpenBao comes back sealed; storage and tokens persist."""
        self.sealed = True

    def _json(self, code: int, body: Any = None) -> httpx.Response:
        if body is None:
            return httpx.Response(code)
        return httpx.Response(code, json=body)

    def _err(self, code: int, *errors: str) -> httpx.Response:
        return self._json(code, {"errors": list(errors)})

    def handle(self, request: httpx.Request) -> httpx.Response:
        if not self.up:
            raise httpx.ConnectError("connection refused", request=request)
        body_raw = request.content.decode() if request.content else ""
        self.requests.append((request.method, request.url.path, body_raw))
        body = json.loads(body_raw) if body_raw else {}
        path = request.url.path.removeprefix("/v1/")
        method = request.method
        if path == "sys/seal-status":
            return self._json(200, {"type": "shamir", "initialized": self.initialized,
                                    "sealed": self.sealed, "version": "2.1.0"})
        if path == "sys/init":
            if self.initialized:
                return self._err(400, "Vault is already initialized")
            assert body == {"secret_shares": 1, "secret_threshold": 1}
            self.initialized = True
            self.tokens[ROOT_TOKEN] = {"policies": ["root"], "accessor": "acc-root", "meta": {}}
            return self._json(200, {"keys": ["hex"], "keys_base64": [UNSEAL_KEY],
                                    "root_token": ROOT_TOKEN})
        if path == "sys/unseal":
            if body.get("key") == UNSEAL_KEY:
                self.sealed = False
            return self._json(200, {"sealed": self.sealed})
        if self.sealed:
            return self._err(503, "Vault is sealed")
        token = self.tokens.get(request.headers.get("X-Vault-Token", ""))
        if token is None:
            return self._err(403, "permission denied")
        return self._route(method, path, body, token)

    # -- ACL
    def _allowed(self, token: dict, path: str, capability: str) -> bool:
        if "root" in token["policies"]:
            return True
        for name in token["policies"]:
            for rule_path, caps in _parse_policy(self.policies.get(name, "")):
                matched = path.startswith(rule_path[:-1]) if rule_path.endswith("*") else path == rule_path
                if matched and capability in caps:
                    return True
        return False

    def _route(self, method: str, path: str, body: dict, token: dict) -> httpx.Response:
        root_only = path.startswith(("sys/", "auth/token/create", "auth/token/accessors",
                                     "auth/token/lookup-accessor", "auth/token/revoke-accessor"))
        if root_only and "root" not in token["policies"]:
            return self._err(403, "permission denied")
        if path == "sys/mounts" and method == "GET":
            return self._json(200, {"data": self.mounts})
        if path.startswith("sys/mounts/") and method == "POST":
            self.mounts[path.removeprefix("sys/mounts/") + "/"] = {
                "type": body["type"], "options": body.get("options") or {}}
            return self._json(204)
        if path == "sys/policies/acl" and method == "LIST":
            return self._json(200, {"data": {"keys": sorted(self.policies)}})
        if path.startswith("sys/policies/acl/"):
            name = path.removeprefix("sys/policies/acl/")
            if method == "PUT":
                self.policies[name] = body["policy"]
                return self._json(204)
            if method == "GET":
                if name not in self.policies:
                    return self._err(404)
                return self._json(200, {"data": {"name": name, "policy": self.policies[name]}})
            if method == "DELETE":
                self.policies.pop(name, None)
                return self._json(204)
        if path == "auth/token/create-orphan":
            self._n += 1
            new = f"s.identity-{self._n}"
            self.tokens[new] = {"policies": ["default", *body["policies"]],
                                "accessor": f"acc-{self._n}", "meta": body.get("meta") or {},
                                "period": body.get("period")}
            return self._json(200, {"auth": {"client_token": new, "accessor": f"acc-{self._n}",
                                             "policies": body["policies"]}})
        if path == "auth/token/accessors" and method == "LIST":
            return self._json(200, {"data": {"keys": [t["accessor"] for t in self.tokens.values()]}})
        if path == "auth/token/lookup-accessor":
            for t in self.tokens.values():
                if t["accessor"] == body["accessor"]:
                    return self._json(200, {"data": {"meta": t["meta"] or None}})
            return self._err(400, "invalid accessor")
        if path == "auth/token/revoke-accessor":
            for key, t in list(self.tokens.items()):
                if t["accessor"] == body["accessor"]:
                    del self.tokens[key]
            return self._json(204)
        if path == "auth/token/renew-self":
            return self._json(200, {"auth": {}})
        if path.startswith("secret/"):
            return self._kv(method, path, body, token)
        return self._err(404)

    def _kv(self, method: str, path: str, body: dict, token: dict) -> httpx.Response:
        kind, _, rest = path.removeprefix("secret/").partition("/")
        need = {("data", "POST"): "create", ("data", "GET"): "read",
                ("metadata", "GET"): "read", ("metadata", "DELETE"): "delete",
                ("metadata", "LIST"): "list"}[(kind, method)]
        if not self._allowed(token, path, need):
            return self._err(403, "1 error occurred:\n\t* permission denied\n\n")
        if method == "LIST":
            prefix = rest
            names = {k[len(prefix):].split("/")[0] + ("/" if "/" in k[len(prefix):] else "")
                     for k in self.kv if k.startswith(prefix)}
            return self._json(200, {"data": {"keys": sorted(names)}}) if names else self._err(404)
        if method == "POST":
            if self.fail_writes:
                return self._err(500, "internal error: storage is read-only")
            self.kv[rest] = body["data"]["value"]
            return self._json(200, {"data": {"version": 1}})
        if method == "DELETE":
            self.kv.pop(rest, None)
            return self._json(204)
        if rest not in self.kv:
            return self._err(404)
        if kind == "metadata":
            return self._json(200, {"data": {"current_version": 1}})
        return self._json(200, {"data": {"data": {"value": self.kv[rest]}, "metadata": {}}})


def _parse_policy(text: str) -> list[tuple[str, set[str]]]:
    rules = []
    for m in re.finditer(r'path "([^"]+)"\s*\{\s*capabilities\s*=\s*\[([^\]]*)\]', text):
        rules.append((m.group(1), set(re.findall(r'"([a-z]+)"', m.group(2)))))
    return rules


class FakeDocker:
    """The Runner, playing docker: one OpenBao container whose state drives FakeBao."""

    def __init__(self, bao: FakeBao) -> None:
        self.bao = bao
        self.calls: list[list[str]] = []
        self.container: dict | None = None
        self.images = {"present": False}
        self.networks: set[str] = set()
        self.internal: set[str] = set()

    def capture(self, argv, *, env=None, cwd=None, timeout=None, check=True, tool=None):
        argv = list(argv)
        self.calls.append(argv)
        args = argv[1:]
        ok = CaptureResult(0, "", "")
        missing = CaptureResult(1, "", "Error: No such object")
        if args[:3] == ["inspect", "--type", "container"]:
            if self.container is None or args[3] != self.container["Name"]:
                return CaptureResult(1, "[]", "Error: No such container")
            return CaptureResult(0, json.dumps([self.container]), "")
        if args[:2] == ["image", "inspect"]:
            return ok if self.images["present"] else missing
        if args[0] == "pull":
            self.images["present"] = True
            return ok
        if args[0] == "info":
            return CaptureResult(0, '["name=seccomp,profile=builtin"]', "")
        if args[0] == "run":
            labels = dict(a.split("=", 1) for a in _values(args, "--label"))
            self.container = {
                "Name": _values(args, "--name")[0],
                "Config": {"Image": args[args.index("/usr/bin/dumb-init") + 1], "Labels": labels},
                "State": {"Running": True},
                "NetworkSettings": {"Networks": {"bridge": {}}},
            }
            self.bao.up = True
            self.bao.restart()
            return CaptureResult(0, "abc123\n", "")
        if args[0] == "start":
            self.container["State"]["Running"] = True
            self.bao.up = True
            self.bao.restart()
            return ok
        if args[0] == "rm":
            self.container = None
            self.bao.up = False
            return ok
        if args[:2] == ["network", "inspect"]:
            return ok if args[2] in self.networks else missing
        if args[:2] == ["network", "create"]:
            self.networks.add(args[-1])
            if "--internal" in args:
                self.internal.add(args[-1])
            return ok
        if args[:2] == ["network", "connect"]:
            self.container["NetworkSettings"]["Networks"][args[4]] = {"Aliases": [args[3]]}
            return ok
        raise AssertionError(f"unexpected docker call: {argv}")

    def stop(self) -> None:
        self.container["State"]["Running"] = False
        self.bao.up = False

    def commands(self) -> list[str]:
        return [" ".join(c[1:3]) for c in self.calls]


def _values(args: list[str], flag: str) -> list[str]:
    return [args[i + 1] for i, a in enumerate(args) if a == flag]


# -- fixtures --------------------------------------------------------------------------------
@pytest.fixture
def bao() -> FakeBao:
    return FakeBao()


@pytest.fixture
def docker(bao) -> FakeDocker:
    return FakeDocker(bao)


@pytest.fixture
def config():
    store = ConfigStore(get_paths())
    store.set("secrets.address", ADDRESS)
    return store


@pytest.fixture
def make_manager(bao, docker, config):
    def make(**kwargs) -> SecretsManager:
        options = {
            "transport": bao.transport(),
            "which": lambda name: f"/usr/bin/{name}" if name == "docker" else None,
            "sleep": lambda s: None,
            "port_in_use": lambda host, port: False,
            **kwargs,
        }
        return SecretsManager(get_paths(), config, docker, **options)
    return make


@pytest.fixture
def manager(make_manager) -> SecretsManager:
    return make_manager()


@pytest.fixture
def ready(manager) -> SecretsManager:
    manager.ensure_running()
    return manager


# -- path validation -----------------------------------------------------------------------
@pytest.mark.parametrize("path", [
    "a", "tt-studio/plugins/com.example.chat/api_key", "A1/b_2/c-3/d.4", "x" * 128,
])
def test_valid_paths_pass(path):
    assert validate_path(path) == path


@pytest.mark.parametrize("path", [
    "", "/abs", "trailing/", "a//b", "../up", "a/../b", "./a", ".hidden", "a/*", "a/+/b",
    "sp ace", "new\nline", "q\"uote", "a\\b", "x" * 129, "/".join(["a"] * 17), "é",
])
def test_invalid_paths_are_refused(path):
    with pytest.raises(TTError) as err:
        validate_path(path)
    assert err.value.reason == "secrets.path.invalid"
    assert err.value.exit_code == ExitCode.USAGE


def test_namespace_is_validated_too():
    with pytest.raises(TTError):
        SecretsClient(ADDRESS, "t", namespace="tt-studio/*")


# -- init / unseal ---------------------------------------------------------------------------
def test_first_run_pulls_starts_initialises_unseals_and_mounts_kv(manager, bao, docker):
    result = manager.ensure_running()

    assert result.actions == (
        f"pulled {manager.settings.image}",
        "created container tt-openbao",
        "initialised (1 key share)",
        "unsealed",
        "enabled kv-v2 at secret/",
    )
    assert result.status.ready and result.status.version == "2.1.0"
    assert bao.mounts["secret/"] == {"type": "kv", "options": {"version": "2"}}
    # The keys tt keeps are private files.
    for path in (manager.unseal_file, manager.root_token_file):
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert json.loads(manager.unseal_file.read_text()) == {"key": UNSEAL_KEY}
    assert manager.root_token_file.read_text().strip() == ROOT_TOKEN
    assert stat.S_IMODE(manager.root.stat().st_mode) == 0o700


def test_the_container_is_pinned_loopback_only_and_restarts(manager, docker):
    manager.ensure_running()
    run = next(c for c in docker.calls if c[1] == "run")
    assert _values(run, "--restart") == ["unless-stopped"]
    assert _values(run, "--publish") == ["127.0.0.1:18200:8200"]
    assert run[run.index("/usr/bin/dumb-init") + 1] == manager.settings.image
    assert "@sha256:" in manager.settings.image  # the supplement pins a digest
    assert _values(run, "--user") == [f"{os.getuid()}:{os.getgid()}"]
    volumes = _values(run, "--volume")
    assert f"{manager.root / 'file'}:/openbao/file" in volumes
    assert f"{manager.root / 'config'}:/openbao/config:ro" in volumes
    # The root token is never mounted into the container.
    assert not any("root.token" in v for v in volumes)


def test_config_and_start_script_are_written_by_tt(ready):
    hcl = (ready.root / "config" / "config.hcl").read_text()
    assert 'path = "/openbao/file"' in hcl and "disable_mlock" not in hcl
    start = (ready.root / "tt" / "start.sh").read_text()
    assert "/openbao/tt/unseal.json" in start and "exec bao server" in start


def test_ensure_running_is_idempotent(ready, bao, docker):
    before = len(bao.requests)
    result = ready.ensure_running()
    assert result.actions == ()
    assert sum(1 for c in docker.calls if c[1] == "run") == 1
    assert not any(p == "/v1/sys/init" for _, p, _ in bao.requests[before:])


def test_a_restarted_server_is_unsealed_again(ready, bao):
    bao.restart()
    assert ready.status().sealed is True
    result = ready.ensure_running()
    assert result.actions == ("unsealed",)
    assert bao.sealed is False


def test_admin_access_auto_unseals(ready, bao):
    ready.put("app/key", SECRET_VALUE)
    bao.restart()
    assert ready.get("app/key") == SECRET_VALUE
    assert bao.sealed is False


def test_a_stopped_container_is_started(ready, docker, bao):
    docker.stop()
    assert ready.status().running is False
    assert ready.ensure_running().actions == ("started the container", "unsealed")


def test_changed_settings_recreate_the_container_and_keep_the_data(ready, docker, bao, config):
    ready.put("keep/me", SECRET_VALUE)
    config.set("secrets.image", "openbao/openbao:9.9.9")
    result = ready.ensure_running()
    assert result.actions[0].startswith("removed the container")
    assert "created container tt-openbao" in result.actions
    assert docker.container["Config"]["Image"] == "openbao/openbao:9.9.9"
    assert ready.get("keep/me") == SECRET_VALUE


def test_an_initialised_server_without_keys_is_refused(ready, bao):
    ready.unseal_file.unlink()
    bao.restart()
    with pytest.raises(TTError) as err:
        ready.ensure_running()
    assert err.value.reason == "secrets.keys.missing"


def test_a_foreign_container_with_our_name_is_left_alone(manager, docker):
    docker.container = {"Name": "tt-openbao", "Config": {"Labels": {}}, "State": {"Running": True}}
    with pytest.raises(TTError) as err:
        manager.ensure_running()
    assert err.value.reason == "secrets.container.foreign"
    assert not any(c[1] in ("rm", "run") for c in docker.calls)


def test_a_busy_port_is_refused_before_anything_runs(make_manager, docker):
    manager = make_manager(port_in_use=lambda host, port: True)
    with pytest.raises(TTError) as err:
        manager.ensure_running()
    assert err.value.reason == "secrets.port_in_use"
    assert not any(c[1] == "run" for c in docker.calls)


def test_no_container_runtime(make_manager, config):
    manager = make_manager()
    manager._which = lambda name: None
    with pytest.raises(TTError) as err:
        manager.ensure_running()
    assert err.value.exit_code == ExitCode.TOOL_MISSING
    assert err.value.reason == "secrets.runtime.missing"
    assert manager.status().runtime is None  # status never raises for this


def test_offline_refuses_to_pull(make_manager):
    with pytest.raises(TTError) as err:
        make_manager(offline=True).ensure_running()
    assert err.value.exit_code == ExitCode.OFFLINE


@pytest.mark.parametrize("address", ["https://127.0.0.1:8200", "http://bao.example.com:8200",
                                     "http://127.0.0.1:8200/v1", "ftp://127.0.0.1"])
def test_unusable_addresses_are_config_errors(manager, config, address):
    config.set("secrets.address", address)
    with pytest.raises(TTError) as err:
        manager.ensure_running()
    assert err.value.reason == "secrets.address.invalid"
    assert err.value.exit_code == ExitCode.CONFIG


def test_unsupported_backend(manager, config):
    config.set("secrets.backend", "vault")
    with pytest.raises(TTError) as err:
        manager.ensure_running()
    assert err.value.reason == "secrets.backend.unsupported"


def test_network_attach_creates_and_joins_with_alias(ready, docker):
    result = ready.ensure_running(network="tt-secrets", alias="openbao")
    assert "created internal network tt-secrets" in result.actions
    assert docker.internal == {"tt-secrets"}
    assert "attached to network tt-secrets as openbao" in result.actions
    assert docker.container["NetworkSettings"]["Networks"]["tt-secrets"] == {"Aliases": ["openbao"]}
    # Again: nothing to do.
    assert ready.ensure_running(network="tt-secrets").actions == ()


def test_existing_network_is_joined_as_it_is(ready, docker):
    docker.networks.add("shared")
    result = ready.ensure_running(network="shared", alias="openbao")
    assert not any(a.startswith("created") and "network" in a for a in result.actions)
    assert docker.internal == set()
    assert "shared" in docker.container["NetworkSettings"]["Networks"]


def test_network_comes_from_config(ready, docker, config):
    config.set("secrets.network", "studio-net")
    ready.ensure_running()
    assert "studio-net" in docker.container["NetworkSettings"]["Networks"]


def test_status_before_anything(manager):
    status = manager.status()
    assert (status.installed, status.running, status.reachable, status.ready) == (False, False, False, False)
    assert status.initialized is None and status.sealed is None


def test_admin_client_before_init_says_how_to_start(manager):
    with pytest.raises(TTError) as err:
        manager.get("a")
    assert err.value.reason == "secrets.unreachable"
    assert "tt secrets init" in err.value.next_step


# -- KV --------------------------------------------------------------------------------------
def test_put_get_exists_list_delete(ready):
    assert ready.get("app/key") is None
    assert ready.exists("app/key") is False
    ready.put("app/key", SECRET_VALUE)
    ready.put("app/sub/other", "v2")
    assert ready.get("app/key") == SECRET_VALUE
    assert ready.exists("app/key") is True
    assert ready.list("app") == ["key", "sub/"]
    assert ready.list("") == ["app/"]
    assert ready.list("nothing/here") == []
    ready.delete("app/key")
    ready.delete("app/key")  # deleting nothing is fine
    assert ready.get("app/key") is None


def test_values_are_stored_in_the_shape_studio_already_uses(ready, bao):
    ready.put("tt-studio/plugins/x/key", SECRET_VALUE)
    method, path, body = next(r for r in bao.requests if r[1].startswith("/v1/secret/data/"))
    assert (method, path) == ("POST", "/v1/secret/data/tt-studio/plugins/x/key")
    assert json.loads(body) == {"data": {"value": SECRET_VALUE}}


def test_namespace_scopes_every_call(ready, bao):
    with ready.client(namespace="tt-studio/plugins") as client:
        client.put("com.example/api_key", SECRET_VALUE)
        assert client.list("") == ["com.example/"]
    assert bao.kv == {"tt-studio/plugins/com.example/api_key": SECRET_VALUE}


def test_client_repr_and_errors_never_carry_the_token_or_value(ready, bao):
    client = SecretsClient(ADDRESS, "s.identity-secret", transport=bao.transport())
    assert "s.identity-secret" not in repr(client)
    with pytest.raises(TTError) as err:
        client.put("a/b", SECRET_VALUE)  # unknown token: 403
    text = json.dumps(err.value.to_dict())
    assert SECRET_VALUE not in text and "s.identity-secret" not in text
    assert err.value.reason == "secrets.permission_denied"


def test_sealed_server_is_a_clear_error_for_token_clients(ready, bao):
    identity = ready.create_identity("svc", ["svc"])
    bao.restart()
    client = SecretsClient(ADDRESS, identity.token, transport=bao.transport())
    with pytest.raises(TTError) as err:
        client.get("svc/x")
    assert err.value.reason == "secrets.sealed"


def test_unreachable_server(bao):
    client = SecretsClient(ADDRESS, "t", transport=bao.transport())
    with pytest.raises(TTError) as err:
        client.get("a")
    assert err.value.reason == "secrets.unreachable"


def test_from_token_file(tmp_path, ready, bao):
    identity = ready.create_identity("svc", ["svc"])
    token_file = tmp_path / "svc.token"
    token_file.write_text(identity.token + "\n")
    client = SecretsClient.from_token_file(ADDRESS, token_file, namespace="svc",
                                           transport=bao.transport())
    client.put("k", SECRET_VALUE)
    assert client.get("k") == SECRET_VALUE
    with pytest.raises(TTError) as err:
        SecretsClient.from_token_file(ADDRESS, tmp_path / "missing")
    assert err.value.reason == "secrets.token.unreadable"


# -- identities --------------------------------------------------------------------------------
def test_identity_policy_is_limited_to_its_prefixes():
    policy = render_policy("tt-studio-core", ["tt-studio/plugins", "shared/models"])
    rules = _parse_policy(policy)
    assert rules == [
        ("secret/data/tt-studio/plugins/*", {"create", "read", "update", "delete"}),
        ("secret/metadata/tt-studio/plugins/*", {"read", "delete", "list"}),
        ("secret/data/shared/models/*", {"create", "read", "update", "delete"}),
        ("secret/metadata/shared/models/*", {"read", "delete", "list"}),
    ]
    # Nothing outside secret/, no sudo, no wildcard above the prefix.
    assert "sudo" not in policy and "sys/" not in policy and "auth/" not in policy
    assert all(path.endswith("/*") and path.count("*") == 1 for path, _ in rules)


@pytest.mark.parametrize("prefix", ["*", "a/*", "a/+", "", "../x", "a/", "/a"])
def test_a_prefix_cannot_widen_the_policy(prefix):
    with pytest.raises(TTError) as err:
        render_policy("svc", [prefix])
    assert err.value.reason in ("secrets.path.invalid", "secrets.identity.no_prefix")


@pytest.mark.parametrize("name", ["", "Upper", "-lead", "has space", "a/b", "x" * 64])
def test_identity_names_are_validated(name):
    with pytest.raises(TTError) as err:
        render_policy(name, ["a"])
    assert err.value.reason == "secrets.identity.invalid"


def test_identity_token_works_inside_its_prefix_and_nowhere_else(ready, bao):
    ready.put("other/secret", "theirs")
    identity = ready.create_identity("plugin-chat", ["tt-studio/plugins/com.example.chat"])
    assert identity.token and identity.token not in repr(identity)
    assert bao.tokens[identity.token]["period"] == "768h"
    assert bao.tokens[identity.token]["meta"] == {"tt_identity": "plugin-chat"}

    scoped = SecretsClient(ADDRESS, identity.token, namespace="tt-studio/plugins/com.example.chat",
                           transport=bao.transport())
    scoped.put("api_key", SECRET_VALUE)
    assert scoped.get("api_key") == SECRET_VALUE
    assert scoped.exists("api_key") and scoped.list() == ["api_key"]
    scoped.delete("api_key")
    assert scoped.get("api_key") is None

    unscoped = SecretsClient(ADDRESS, identity.token, transport=bao.transport())
    for call in (lambda: unscoped.get("other/secret"),
                 lambda: unscoped.put("other/secret", "overwrite"),
                 lambda: unscoped.put("tt-studio/plugins/com.example.chatty/k", "v"),
                 lambda: unscoped.list("tt-studio/plugins")):
        with pytest.raises(TTError) as err:
            call()
        assert err.value.reason == "secrets.permission_denied"
    assert bao.kv["other/secret"] == "theirs"


def test_identity_is_not_issued_twice_without_replace(ready, bao):
    first = ready.create_identity("svc", ["svc"])
    with pytest.raises(TTError) as err:
        ready.create_identity("svc", ["svc"])
    assert err.value.reason == "secrets.identity.exists"
    second = ready.create_identity("svc", ["svc", "more"], replace=True)
    assert first.token not in bao.tokens and second.token in bao.tokens
    assert "more" in bao.policies["tt-identity-svc"]


def test_revoke_identity_revokes_tokens_and_policy(ready, bao):
    identity = ready.create_identity("svc", ["svc"])
    ready.create_identity("other", ["other"])
    assert ready.revoke_identity("svc") == 1
    assert identity.token not in bao.tokens
    assert "tt-identity-svc" not in bao.policies and "tt-identity-other" in bao.policies
    assert ready.revoke_identity("svc") == 0  # unknown: nothing to do
    client = SecretsClient(ADDRESS, identity.token, transport=bao.transport())
    with pytest.raises(TTError):
        client.get("svc/x")


def test_list_identities(ready):
    ready.create_identity("b-svc", ["b"])
    ready.create_identity("a-svc", ["a/x", "a/y"])
    assert [(i.name, i.prefixes) for i in ready.list_identities()] == [
        ("a-svc", ("a/x", "a/y")), ("b-svc", ("b",))]


def test_identity_clients_renew_their_token(ready, bao):
    identity = ready.create_identity("svc", ["svc"])
    client = SecretsClient(ADDRESS, identity.token, namespace="svc", transport=bao.transport())
    client.get("a")
    client.get("b")
    renewals = [r for r in bao.requests if r[1] == "/v1/auth/token/renew-self"]
    assert len(renewals) == 1  # once, not per call


def test_secret_values_and_tokens_never_reach_argv(ready, docker):
    ready.put("app/key", SECRET_VALUE)
    identity = ready.create_identity("svc", ["svc"])
    argv = json.dumps(docker.calls)
    for secret in (SECRET_VALUE, identity.token, ROOT_TOKEN, UNSEAL_KEY):
        assert secret not in argv


# -- CLI ---------------------------------------------------------------------------------------
@pytest.fixture
def cli(monkeypatch, make_manager):
    """Route `tt secrets` through the fakes."""
    holder: dict = {}

    def from_context(appctx, **kwargs):
        holder.setdefault("manager", make_manager())
        return holder["manager"]

    monkeypatch.setattr(SecretsManager, "from_context", staticmethod(from_context))
    return holder


def _run(runner, *args, input=None):
    return runner.invoke(app, ["secrets", *args], input=input)


def test_secrets_is_listed_as_experimental(runner, monkeypatch):
    monkeypatch.setenv("COLUMNS", "200")
    [listed] = [
        line for line in runner.invoke(app, ["--help"]).output.splitlines()
        if line.strip("│ ").startswith("secrets")
    ]
    assert "Experimental" in listed
    result = runner.invoke(app, ["secrets", "--help"])
    assert result.exit_code == 0
    assert "Experimental" in result.output


def test_cli_init_then_status(runner, cli):
    result = _run(runner, "init")
    assert result.exit_code == 0, result.output
    assert "OpenBao 2.1.0 is ready at http://127.0.0.1:18200" in result.stdout
    result = _run(runner, "status", "--json")
    payload = json.loads(result.stdout)
    assert payload["ready"] is True and payload["sealed"] is False
    assert payload["address"] == ADDRESS and payload["version"] == "2.1.0"


def test_cli_init_json(runner, cli):
    payload = json.loads(_run(runner, "init", "--json").stdout)
    assert "initialised (1 key share)" in payload["actions"]
    assert payload["status"]["ready"] is True
    again = json.loads(_run(runner, "init", "--json").stdout)
    assert again["actions"] == []


def test_cli_status_human_before_init(runner, cli):
    result = _run(runner, "status")
    assert result.exit_code == 0
    assert "not ready" in result.stdout and "tt secrets init" in result.output


def test_cli_put_reads_stdin_and_get_hides_the_value(runner, cli):
    _run(runner, "init")
    result = _run(runner, "put", "app/key", input=SECRET_VALUE + "\n")
    assert result.exit_code == 0, result.output
    assert "Stored app/key" in result.stdout
    assert cli["manager"].get("app/key") == SECRET_VALUE  # one trailing newline dropped

    hidden = _run(runner, "get", "app/key")
    assert hidden.exit_code == 0
    assert SECRET_VALUE not in hidden.output and "--reveal" in hidden.output
    assert json.loads(_run(runner, "get", "app/key", "--json").stdout) == {"key": "app/key", "exists": True}

    shown = _run(runner, "get", "app/key", "--reveal")
    assert shown.stdout == SECRET_VALUE + "\n"
    revealed = json.loads(_run(runner, "get", "app/key", "--reveal", "--json").stdout)
    assert revealed == {"key": "app/key", "exists": True, "value": SECRET_VALUE}


def test_cli_put_has_no_value_argument(runner, cli):
    _run(runner, "init")
    result = _run(runner, "put", "app/key", SECRET_VALUE)
    assert result.exit_code == ExitCode.USAGE


def test_cli_put_refuses_an_empty_value(runner, cli):
    _run(runner, "init")
    result = _run(runner, "put", "app/key", "--json", input="")
    assert result.exit_code == ExitCode.USAGE
    assert json.loads(result.stdout)["error"]["reason"] == "secrets.value.empty"


def test_cli_put_prompts_hidden_at_a_terminal(runner, cli, monkeypatch):
    _run(runner, "init")
    from tenstorrent.commands import secrets_cmd

    monkeypatch.setattr(secrets_cmd, "_stdin_isatty", lambda: True)
    monkeypatch.setattr(secrets_cmd.getpass, "getpass", lambda prompt, stream=None: SECRET_VALUE)
    result = _run(runner, "put", "app/key")
    assert result.exit_code == 0, result.output
    assert cli["manager"].get("app/key") == SECRET_VALUE
    assert SECRET_VALUE not in result.output


def test_cli_get_missing_and_invalid(runner, cli):
    _run(runner, "init")
    missing = _run(runner, "get", "nope", "--json")
    assert missing.exit_code == ExitCode.ERROR
    assert json.loads(missing.stdout)["error"]["reason"] == "secrets.not_found"
    invalid = _run(runner, "get", "../etc/passwd")
    assert invalid.exit_code == ExitCode.USAGE


def test_cli_ls_and_rm(runner, cli):
    _run(runner, "init")
    cli["manager"].put("app/a", "1")
    cli["manager"].put("app/b/c", "2")
    assert _run(runner, "ls", "app").stdout.split() == ["a", "b/"]
    assert json.loads(_run(runner, "ls", "--json").stdout) == {"prefix": "", "keys": ["app/"]}
    result = _run(runner, "rm", "app/a")
    assert "Deleted app/a" in result.stdout
    assert json.loads(_run(runner, "rm", "app/a", "--json").stdout) == {"key": "app/a", "deleted": False}
    empty = _run(runner, "ls", "nothing")
    assert empty.exit_code == 0 and empty.stdout == ""


def test_cli_identity_create_prints_the_token_alone_on_stdout(runner, cli):
    _run(runner, "init")
    result = _run(runner, "identity", "create", "tt-studio-core", "--prefix", "tt-studio/plugins")
    assert result.exit_code == 0, result.output
    token = result.stdout.strip()
    assert token.startswith("s.identity-") and "\n" not in token
    assert "shown once" in result.stderr
    payload = json.loads(_run(runner, "identity", "create", "svc", "-p", "a", "-p", "b", "--json").stdout)
    assert payload["prefixes"] == ["a", "b"] and payload["policy"] == "tt-identity-svc"
    assert payload["token"].startswith("s.identity-")
    listed = json.loads(_run(runner, "identity", "ls", "--json").stdout)
    assert [row["name"] for row in listed] == ["svc", "tt-studio-core"]
    revoked = json.loads(_run(runner, "identity", "revoke", "svc", "--json").stdout)
    assert revoked == {"name": "svc", "revoked_tokens": 1}


def test_cli_identity_create_twice_needs_replace(runner, cli):
    _run(runner, "init")
    _run(runner, "identity", "create", "svc", "-p", "a")
    again = _run(runner, "identity", "create", "svc", "-p", "a")
    assert again.exit_code == ExitCode.USAGE and "--replace" in again.output
    assert _run(runner, "identity", "create", "svc", "-p", "a", "--replace").exit_code == 0


def test_cli_errors_before_init(runner, cli):
    result = _run(runner, "ls", "--json")
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert json.loads(result.stdout)["error"]["reason"] == "secrets.unreachable"


@pytest.fixture
def collected(monkeypatch):
    """Telemetry on, events captured in memory (as in test_telemetry.py)."""
    monkeypatch.setenv("TT_TELEMETRY_FLUSH_MODE", "sync")
    monkeypatch.delenv("TT_TELEMETRY_DISABLED", raising=False)
    ConfigStore(get_paths()).set("telemetry.enabled", True)
    events: list[dict] = []
    monkeypatch.setattr(TelemetrySession, "_transport", staticmethod(lambda config: events.extend))
    return events


def test_telemetry_records_neither_names_nor_values(runner, cli, collected):
    _run(runner, "init")
    _run(runner, "put", "private-app/api_key", input=SECRET_VALUE)
    _run(runner, "get", "private-app/api_key", "--reveal")
    _run(runner, "ls", "private-app")
    created = _run(runner, "identity", "create", "secret-identity", "--prefix", "private-app")
    _run(runner, "get", "does-not-exist/private-name")
    token = created.stdout.strip()
    dumped = json.dumps(collected)
    assert [e["properties"]["command"] for e in collected] == [
        "tt secrets init", "tt secrets put", "tt secrets get", "tt secrets ls",
        "tt secrets identity create", "tt secrets get"]
    for needle in (SECRET_VALUE, token, "private-app", "api_key", "secret-identity",
                   "private-name", ROOT_TOKEN):
        assert needle not in dumped
    # The failure is recorded by its slug only.
    assert collected[-1]["properties"]["reason"] == "secrets.not_found"


@pytest.mark.parametrize("json_flag", [[], ["--json"]])
def test_errors_never_carry_the_value(runner, cli, bao, json_flag):
    _run(runner, "init")
    bao.fail_writes = True
    result = _run(runner, "put", "app/key", *json_flag, input=SECRET_VALUE)
    assert result.exit_code == ExitCode.TOOL_FAILED
    assert "storage is read-only" in result.output  # OpenBao's reason is shown...
    assert SECRET_VALUE not in result.output  # ...the value never is
