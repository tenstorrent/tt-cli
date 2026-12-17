# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Release channel resolution."""

from __future__ import annotations

import pytest

from tenstorrent.channel import Channel, current_channel
from tenstorrent.config.paths import get_paths
from tenstorrent.config.store import ConfigStore
from tenstorrent.errors import TTError


def test_defaults_to_stable():
    assert current_channel(ConfigStore(get_paths())) is Channel.STABLE


def test_reads_the_configured_channel():
    store = ConfigStore(get_paths())
    store.set("update.channel", "beta")
    assert current_channel(store) is Channel.BETA


def test_an_unreadable_or_invalid_value_falls_back_to_stable():
    class Broken:
        def get(self, key):
            raise TTError("bad config")

    class Invalid:
        def get(self, key):
            return "nightly"

    assert current_channel(Broken()) is Channel.STABLE
    assert current_channel(Invalid()) is Channel.STABLE


def test_config_rejects_an_unknown_channel():
    with pytest.raises(TTError) as info:
        ConfigStore(get_paths()).set("update.channel", "nightly")
    assert info.value.exit_code == 9
