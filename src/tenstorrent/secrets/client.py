# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""A small OpenBao KV v2 client, usable with the root token or an identity token.

This is the part an application imports. It needs nothing but an address and a
token: a service that was handed an identity token (`tt secrets identity create`)
can put/get/exists/delete/list under the prefix its policy allows, and nowhere else,
without tt's config, data directory or a container runtime.

Values never appear in an exception, a repr or a log line. Error messages may carry
the *path* (the caller chose it) and OpenBao's own error text, never the request body.
"""

from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any

import httpx

from ..errors import ExitCode, TTError

# The KV v2 engine `tt secrets init` mounts. Fixed: a second mount would need its own
# policies, and nothing asks for one.
MOUNT = "secret"

# One path segment: starts with a letter or digit (so never "." or ".."), then letters,
# digits, dot, underscore or dash. No glob characters (`*`, `+`) can appear, which is
# what keeps a prefix from widening the policy written for it.
_SEGMENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_MAX_PATH_LEN = 512
_MAX_DEPTH = 16

# How long a client goes before renewing its own token again (see renew()).
_RENEW_EVERY_S = 3600.0


def validate_path(path: str, *, what: str = "Secret path", allow_empty: bool = False) -> str:
    """Return `path` if it is a strict, relative, slash-separated path; else TTError.

    Rejected: leading or trailing slashes, empty segments, `.`/`..`, whitespace, glob
    characters, anything outside [A-Za-z0-9._-]. The rules are deliberately narrower
    than OpenBao's so that a path can be put into a policy verbatim.
    """
    if not isinstance(path, str):
        raise _invalid(what, "it is not a string")
    if path == "":
        if allow_empty:
            return path
        raise _invalid(what, "it is empty")
    if len(path) > _MAX_PATH_LEN:
        raise _invalid(what, f"it is longer than {_MAX_PATH_LEN} characters")
    segments = path.split("/")
    if len(segments) > _MAX_DEPTH:
        raise _invalid(what, f"it is deeper than {_MAX_DEPTH} segments")
    for segment in segments:
        if not _SEGMENT_RE.match(segment):
            shown = segment if segment else "(empty)"
            raise _invalid(
                what,
                f"segment {shown!r} is not allowed: each segment starts with a letter or "
                "digit and uses only letters, digits, '.', '_' and '-'",
            )
    return path


def _invalid(what: str, why: str) -> TTError:
    return TTError(
        f"{what} is not valid.",
        why=f"{why[0].upper()}{why[1:]}.",
        next_step="Use slash-separated names such as `tt-studio/plugins/com.example/api_key`.",
        exit_code=ExitCode.USAGE,
        reason="secrets.path.invalid",
    )


def join_path(*parts: str) -> str:
    return "/".join(part for part in parts if part)


class SecretsClient:
    """KV v2 operations under `namespace` (a path prefix inside the `secret/` mount).

    `SecretsClient(address, token, namespace="tt-studio/plugins")` then
    `client.put("com.example/api_key", value)` writes
    `secret/data/tt-studio/plugins/com.example/api_key`. Every method raises TTError
    (see `reason`) on failure; `get` returns None for a missing secret.
    """

    def __init__(
        self,
        address: str,
        token: str,
        *,
        namespace: str = "",
        timeout: float = 5.0,
        transport: httpx.BaseTransport | None = None,
        auto_renew: bool = True,
    ) -> None:
        if not token or not isinstance(token, str):
            raise TTError(
                "No OpenBao token was given.",
                next_step="Pass the token `tt secrets identity create` printed.",
                exit_code=ExitCode.CONFIG,
                reason="secrets.token.missing",
            )
        self.address = address.rstrip("/")
        self.namespace = validate_path(namespace, what="Namespace", allow_empty=True)
        self._token = token
        self._auto_renew = auto_renew
        self._last_renewal: float | None = None
        # trust_env=False: OpenBao is local (loopback or a Docker network), and an
        # ambient HTTP_PROXY would otherwise route secrets through a proxy.
        self._http = httpx.Client(
            base_url=self.address,
            headers={"X-Vault-Token": token},
            timeout=timeout,
            transport=transport,
            trust_env=False,
        )

    @classmethod
    def from_token_file(
        cls, address: str, token_file: str | Path, *, namespace: str = "", **kwargs: Any
    ) -> "SecretsClient":
        """Build a client from a token file, the way a container is usually handed one."""
        path = Path(token_file)
        try:
            token = path.read_text().strip()
        except OSError as exc:
            raise TTError(
                f"Cannot read the OpenBao token file {path}.",
                why=exc.strerror or type(exc).__name__,
                next_step="Check the path and that this user can read it.",
                exit_code=ExitCode.CONFIG,
                reason="secrets.token.unreadable",
            ) from None
        return cls(address, token, namespace=namespace, **kwargs)

    def __repr__(self) -> str:  # never the token
        return f"SecretsClient(address={self.address!r}, namespace={self.namespace!r})"

    def __enter__(self) -> "SecretsClient":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    # -- KV v2 ---------------------------------------------------------------------
    def put(self, path: str, value: str) -> None:
        """Create or replace the secret at `path`."""
        if not isinstance(value, str):
            raise TTError(
                "A secret value must be a string.",
                exit_code=ExitCode.USAGE,
                reason="secrets.value.invalid",
            )
        full = self._full(path)
        self._request("POST", f"/v1/{MOUNT}/data/{full}", json={"data": {"value": value}},
                      op="write", path=full)

    def get(self, path: str) -> str | None:
        """The value at `path`, or None when there is no such secret."""
        full = self._full(path)
        body = self._request("GET", f"/v1/{MOUNT}/data/{full}", op="read", path=full,
                             missing_ok=True)
        if body is None:
            return None
        data = ((body.get("data") or {}).get("data")) or {}
        value = data.get("value")
        return value if isinstance(value, str) else None

    def exists(self, path: str) -> bool:
        full = self._full(path)
        body = self._request("GET", f"/v1/{MOUNT}/metadata/{full}", op="read", path=full,
                             missing_ok=True)
        return body is not None

    def delete(self, path: str) -> None:
        """Delete the secret and every version of it. Deleting nothing is not an error."""
        full = self._full(path)
        self._request("DELETE", f"/v1/{MOUNT}/metadata/{full}", op="delete", path=full,
                      missing_ok=True)

    def list(self, prefix: str = "") -> list[str]:
        """Names directly under `prefix`, sorted; a trailing '/' marks a folder."""
        full = self._full(prefix, allow_empty=True)
        url = f"/v1/{MOUNT}/metadata/{full}/" if full else f"/v1/{MOUNT}/metadata/"
        body = self._request("LIST", url, op="list", path=full or "/", missing_ok=True)
        if body is None:
            return []
        keys = (body.get("data") or {}).get("keys") or []
        return sorted(str(key) for key in keys)

    # -- token -----------------------------------------------------------------------
    def renew(self) -> None:
        """Renew this client's own token (identity tokens are periodic: unused for a
        whole period, they expire). Call it at start-up; the client also does it on its
        own, at most once an hour, before the first operation of each hour."""
        self._request("POST", "/v1/auth/token/renew-self", json={}, op="renew", path="token",
                      renew=False)
        self._last_renewal = time.monotonic()

    def _maybe_renew(self) -> None:
        if not self._auto_renew:
            return
        now = time.monotonic()
        if self._last_renewal is not None and now - self._last_renewal < _RENEW_EVERY_S:
            return
        self._last_renewal = now
        try:
            self._request("POST", "/v1/auth/token/renew-self", json={}, op="renew",
                          path="token", renew=False)
        except TTError:
            # The root token is not renewable, and a failed renewal must not fail the
            # operation the caller asked for; that one reports its own error.
            pass

    # -- plumbing --------------------------------------------------------------------
    def _full(self, path: str, *, allow_empty: bool = False) -> str:
        what = "Prefix" if allow_empty else "Secret path"
        return join_path(self.namespace, validate_path(path, what=what, allow_empty=allow_empty))

    def _request(
        self,
        method: str,
        url: str,
        *,
        op: str,
        path: str,
        json: Any = None,
        missing_ok: bool = False,
        renew: bool = True,
    ) -> dict | None:
        if renew:
            self._maybe_renew()
        try:
            response = self._http.request(method, url, json=json)
        except httpx.HTTPError as exc:
            raise unreachable_error(self.address, exc) from None
        if response.status_code == 404 and missing_ok:
            return None
        if response.status_code >= 400:
            raise http_error(response, op=op, path=path, address=self.address)
        if response.status_code == 204 or not response.content:
            return {}
        try:
            return response.json()
        except ValueError:
            return {}


def _bao_errors(response: httpx.Response) -> str:
    """OpenBao's own error text (it never echoes request bodies), bounded."""
    try:
        errors = response.json().get("errors") or []
    except (ValueError, AttributeError):
        errors = []
    text = "; ".join(str(e) for e in errors if e)
    return text[:300]


def unreachable_error(address: str, exc: Exception) -> TTError:
    return TTError(
        f"OpenBao is not answering at {address}.",
        why=f"{type(exc).__name__}: the container may be stopped or still starting.",
        next_step="Run `tt secrets status` to see why, or `tt secrets init` to start it.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="secrets.unreachable",
    )


def http_error(response: httpx.Response, *, op: str, path: str, address: str) -> TTError:
    code = response.status_code
    detail = _bao_errors(response)
    if code == 503 and "sealed" in detail.lower():
        return TTError(
            "OpenBao is sealed.",
            why="It starts sealed after a restart, and nothing has unsealed it yet.",
            next_step="Run `tt secrets init` on the host; it unseals with the key tt keeps.",
            exit_code=ExitCode.TOOL_FAILED,
            reason="secrets.sealed",
        )
    if code == 403:
        return TTError(
            f"Permission denied: this token may not {op} {path!r}.",
            why=detail or "The token's policy does not cover this path, or it has expired.",
            next_step="Use a path under the token's own prefix, or ask for an identity "
            "that covers it (`tt secrets identity create NAME --prefix P`).",
            exit_code=ExitCode.TOOL_FAILED,
            reason="secrets.permission_denied",
        )
    return TTError(
        f"OpenBao refused to {op} {path!r} (HTTP {code}).",
        why=detail or None,
        next_step="Run `tt secrets status` to check the server.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="secrets.request_failed",
        details={"status": code, "address": address},
    )
