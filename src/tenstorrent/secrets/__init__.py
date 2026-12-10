# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Secrets management for tt and the applications built on it (TT Studio).

tt installs, configures and unseals OpenBao; applications reach their secrets
through this package instead of carrying their own secrets code.

Two entry points:

* `SecretsManager` — the host side (what `tt secrets` uses): status, start /
  initialise / unseal (`ensure_running`), admin put/get/exists/delete/list with the
  root token, and identities (`create_identity` / `revoke_identity`), each a
  periodic token whose policy covers only its own path prefixes.
* `SecretsClient` — the service side: an address plus a token (root or identity),
  scoped to a namespace. This is all a container holding an identity token needs.

Library rules: no terminal output, typed results, and every failure is a
`tenstorrent.errors.TTError` with a stable `reason` (`secrets.*`). Secret values
never appear in errors, reprs or logs. See docs/secrets.md.
"""

from .client import MOUNT, SecretsClient, validate_path
from .openbao import (
    DEFAULT_ALIAS,
    DEFAULT_PERIOD,
    Identity,
    InitResult,
    SecretsManager,
    SecretsSettings,
    SecretsStatus,
    render_policy,
)

__all__ = [
    "DEFAULT_ALIAS",
    "DEFAULT_PERIOD",
    "MOUNT",
    "Identity",
    "InitResult",
    "SecretsClient",
    "SecretsManager",
    "SecretsSettings",
    "SecretsStatus",
    "render_policy",
    "validate_path",
]
