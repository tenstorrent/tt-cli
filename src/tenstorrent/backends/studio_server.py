# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2026 Tenstorrent USA, Inc.

"""TT Studio's server (tenstorrent/studio2) as a step of `tt update`.

Studio is installed on the card host by its own installer, which also installs the tt it
runs against and makes that the box's tt. `tt update` keeps an installed Studio at the
release pinned in the supplement's [studio] table, so updating the box updates both and
they stay in step. It never installs Studio where there is none (that needs the
installer's questions: firewall, enrollment port, usage data) and never moves it back to
an older release.

The update reruns the release bundle's own installer as `deploy/install.sh --update`,
which reads the options the box was installed with from /etc/tt-studio.
"""

from __future__ import annotations

import hashlib
import io
import re
import tarfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from packaging.version import InvalidVersion, Version

from ..errors import ExitCode, TTError

STUDIO_COMPONENT = "tt-studio"
# Written by Studio's installer; STUDIO2_VERSION is the release installed ("dev" from source).
STUDIO_ENV = Path("/etc/tt-studio/studio.env")


@dataclass(frozen=True)
class StudioPin:
    version: str
    url_template: str
    sha256: str | None = None

    @property
    def url(self) -> str:
        return self.url_template.format(version=self.version)


def installed_version(env_path: Path = STUDIO_ENV) -> str | None:
    """The Studio release installed on this machine, or None when there is none."""
    try:
        text = env_path.read_text()
    except OSError:
        return None
    match = re.search(r"^STUDIO2_VERSION=(.*)$", text, re.MULTILINE)
    if match is None:
        return None
    return match.group(1).strip().strip("\"'") or None


def plan_action(installed: str | None, pinned: str) -> str:
    """What `tt update` does to Studio: one of
    "not installed" (left alone), "external" (installed from a source checkout),
    "upgrade", "up-to-date" (also when the box already runs a newer release)."""
    if installed is None:
        return "not installed"
    try:
        have, want = Version(installed), Version(pinned)
    except InvalidVersion:
        return "external"  # "dev" and other non-release installs are the operator's
    return "upgrade" if have < want else "up-to-date"


def download_bundle(pin: StudioPin, fetch: Callable[[str], bytes]) -> bytes:
    data = fetch(pin.url)
    if pin.sha256:
        got = hashlib.sha256(data).hexdigest()
        if got != pin.sha256:
            raise TTError(
                f"The TT Studio {pin.version} release bundle failed its checksum.",
                why=f"Expected sha256 {pin.sha256}, got {got}.",
                next_step="Try again; if it persists, report it with `tt report issue`.",
                exit_code=ExitCode.TOOL_FAILED,
                reason="studio.checksum_mismatch",
            )
    return data


def extract_bundle(data: bytes, dest: Path) -> Path:
    """Unpack a release bundle into dest and return the folder holding deploy/install.sh."""
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        # "data" refuses absolute paths, links out of dest, devices and setuid bits.
        tar.extractall(dest, filter="data")
    for script in sorted(dest.glob("*/deploy/install.sh")) + [dest / "deploy" / "install.sh"]:
        if script.is_file():
            return script.parent.parent
    raise TTError(
        "The TT Studio release bundle has no deploy/install.sh.",
        exit_code=ExitCode.TOOL_FAILED,
        reason="studio.bundle_invalid",
    )


def update_argv(root: Path) -> list[str]:
    """The installer runs as root (it manages services, the firewall and /opt/studio2)."""
    return ["sudo", "bash", str(root / "deploy" / "install.sh"), "--update"]
