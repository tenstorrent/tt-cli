# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Hermes Agent adapter: a `tenstorrent` provider in Hermes's config.

The endpoint is saved with `hermes config set providers.tenstorrent.base_url` and
selected with `--provider tenstorrent`. Config, not environment: Hermes's long-lived
gateway keeps the environment it started with but re-reads config.yaml.
OPENAI_BASE_URL/OPENAI_API_KEY are still set because Hermes's first-run check needs them.

--web runs `hermes dashboard` and passes the provider and model through the variables
`hermes --tui` sets; HERMES_INFERENCE_PROVIDER alone loses to model.provider in config.yaml.

The Tenstorrent skin (every launch) and dashboard theme (--web) are copied from
`launchers/configs/hermes/` into the active profile's home and switched on only while
the user is still on Hermes's default.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING

from ...errors import ExitCode, TTError
from ..base import LaunchEnv, LaunchOptions, Preparation, RunningModel, free_web_port

if TYPE_CHECKING:  # pragma: no cover
    from ...tools.runner import CaptureResult

_PLACEHOLDER_KEY = "tt-local"
_NAME = "tenstorrent"
_PROVIDER_KEY = f"providers.{_NAME}"
_BASE_URL_KEY = f"{_PROVIDER_KEY}.base_url"
_SHIPPED_DEFAULTS = {"", "default"}
# A first `hermes config` call on a fresh home sets up Hermes's runtime for several seconds.
_CONFIG_TIMEOUT_S = 15
_NOTICE = (
    "Hermes will launch with the Tenstorrent theme. "
    "You can change it in Hermes's theme settings."
)


@dataclass(frozen=True)
class _Look:
    """A bundled skin or theme and the setting that selects it."""

    hermes_dir: str  # under both the Hermes home and configs/hermes/
    config_key: str


_SKIN = _Look("skins", "display.skin")
_THEME = _Look("dashboard-themes", "dashboard.theme")


class Hermes:
    id = "hermes"
    binaries = ("hermes",)
    install_hint = (
        "Install Hermes Agent (curl -fsSL "
        "https://hermes-agent.nousresearch.com/install.sh | bash): "
        "https://hermes-agent.nousresearch.com/docs/, then re-run."
    )
    requires_tool_calling = True
    hands_over_terminal = True
    web_ui = True

    def target(self) -> str:
        return f"a {_NAME} provider in Hermes's config.yaml, plus the Tenstorrent skin and theme"

    def plan(
        self,
        model: RunningModel,
        options: LaunchOptions,
        *,
        executable: str | None,
        runner,
    ) -> Preparation:
        config_file = self._config_file(executable, runner) if executable else None
        current = self._value(executable, runner, _BASE_URL_KEY) if executable else None
        where = config_file or "Hermes's config.yaml"
        consent = (
            None
            if current == model.base_url
            else f"{'Update' if current else 'Add'} {_PROVIDER_KEY} in {where}"
        )
        rows = {
            "config_path": str(config_file) if config_file else None,
            "config_key": _PROVIDER_KEY,
            "config_block": {"base_url": model.base_url},
        }
        env = {
            "OPENAI_BASE_URL": model.base_url,
            "OPENAI_API_KEY": _PLACEHOLDER_KEY,
        }
        exe = executable or self.binaries[0]
        if not options.web:
            return Preparation(
                rows=rows, consent=consent, env=env, steps=[self._argv(exe, model)]
            )
        env |= {
            "HERMES_TUI_PROVIDER": _NAME,
            "HERMES_INFERENCE_PROVIDER": _NAME,
            "HERMES_MODEL": model.served_id,
            "HERMES_INFERENCE_MODEL": model.served_id,
        }
        web_port = free_web_port(options)
        return Preparation(
            rows=rows,
            consent=consent,
            env=env,
            steps=[self._dashboard_argv(exe, web_port)],
            url=f"http://localhost:{web_port}",
        )

    def apply(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        if prep.consent:
            result = self._config(env.executable, env.runner, "set", _BASE_URL_KEY, model.base_url)
            if result is None or result.returncode != 0:
                raise TTError(
                    f"Could not save {_PROVIDER_KEY} in Hermes's config.",
                    why=(result.stderr.strip() or None) if result else None,
                    next_step=f"Run `hermes config set {_BASE_URL_KEY} {model.base_url}`, "
                    "then re-run.",
                    exit_code=ExitCode.TOOL_FAILED,
                )
        if prep.rows.get("config_path"):
            home = Path(prep.rows["config_path"]).parent
            looks = (_SKIN, _THEME) if prep.url is not None else (_SKIN,)
            switched = [look for look in looks if self._adopt(look, home, env)]
            if switched:
                env.output.status(_NOTICE)

    def _adopt(self, look: _Look, home: Path, env: LaunchEnv) -> bool:
        """Install the look and select it if the user hasn't chosen another. Never raises;
        True if it was switched on."""
        source = resources.files("tenstorrent.launchers").joinpath(
            "configs", "hermes", look.hermes_dir, f"{_NAME}.yaml"
        )
        target = home / look.hermes_dir / f"{_NAME}.yaml"
        try:
            content = source.read_bytes()
            if not (target.exists() and target.read_bytes() == content):
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(content)
        except OSError:
            return False
        if self._value(env.executable, env.runner, look.config_key) not in _SHIPPED_DEFAULTS:
            return False
        result = self._config(env.executable, env.runner, "set", look.config_key, _NAME)
        return result is not None and result.returncode == 0

    def _config_file(self, executable: str, runner) -> Path | None:
        """The active profile's config.yaml."""
        result = self._config(executable, runner, "path")
        if result is None or result.returncode != 0 or not result.stdout.strip():
            return None
        return Path(result.stdout.strip().splitlines()[-1])

    def _value(self, executable: str, runner, key: str) -> str | None:
        """The value, "" if unset, None if Hermes couldn't be asked."""
        result = self._config(executable, runner, "get", key)
        if result is None:
            return None
        # `config get` exits non-zero when the key is unset.
        return result.stdout.strip() if result.returncode == 0 else ""

    def _config(self, executable: str, runner, *args: str) -> CaptureResult | None:
        try:
            return runner.capture(
                [executable, "config", *args],
                check=False,
                timeout=_CONFIG_TIMEOUT_S,
                tool=self.id,
            )
        except TTError:
            return None

    def handoff(self, model: RunningModel, prep: Preparation, env: LaunchEnv) -> None:
        argv = [env.executable, *prep.steps[0][1:]]
        env.runner.exec_tty(argv, env=prep.env)

    def service_state(self, executable: str | None, runner) -> str:
        """running / stopped / unknown for the machine's one Hermes dashboard, tt's or not."""
        if executable is None:
            return "unknown"
        result = runner.capture([executable, "dashboard", "--status"], check=False, tool=self.id)
        if result.returncode != 0:
            return "unknown"
        return "stopped" if "no hermes" in result.stdout.lower() else "running"

    def stop(self, env: LaunchEnv) -> None:
        """Stops every Hermes web server, including ones tt didn't start."""
        env.runner.stream([env.executable, "dashboard", "--stop"], tool=self.id)

    def disconnect_plan(self, executable: str | None, runner) -> str | None:
        """Only the provider; the skin and theme are the user's to change."""
        if executable is None or not self._value(executable, runner, _BASE_URL_KEY):
            return None
        where = self._config_file(executable, runner) or "Hermes's config.yaml"
        return f"remove {_PROVIDER_KEY} from {where}"

    def disconnect(self, env: LaunchEnv) -> None:
        result = self._config(env.executable, env.runner, "unset", _PROVIDER_KEY)
        if result is None or result.returncode != 0:
            raise TTError(
                f"Could not remove {_PROVIDER_KEY} from Hermes's config.",
                why=(result.stderr.strip() or None) if result else None,
                next_step=f"Run `hermes config unset {_PROVIDER_KEY}`.",
                exit_code=ExitCode.TOOL_FAILED,
            )

    def _argv(self, executable: str, model: RunningModel) -> list[str]:
        return [executable, "chat", "--provider", _NAME, "--model", model.served_id]

    def _dashboard_argv(self, executable: str, web_port: int) -> list[str]:
        return [executable, "dashboard", "--port", str(web_port)]
