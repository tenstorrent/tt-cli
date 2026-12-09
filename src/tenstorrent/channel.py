# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Release channels: which tt releases an install follows and which features it shows."""

from __future__ import annotations

from enum import Enum
from typing import Any

CONFIG_KEY = "update.channel"


class Channel(str, Enum):
    STABLE = "stable"
    BETA = "beta"


def current_channel(config: Any) -> Channel:
    """The channel set in config; stable if unset, invalid or unreadable."""
    try:
        return Channel(config.get(CONFIG_KEY))
    except Exception:
        return Channel.STABLE
