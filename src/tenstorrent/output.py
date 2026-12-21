# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Output management: data on stdout, status on stderr, three modes (human/json/quiet).

The contract that keeps `tt --json ... | jq` clean:
- *Data* (tables, JSON payloads) goes to stdout.
- *Status* (spinners, progress, warnings) goes to stderr.
- Errors are always shown: as a Rich panel on stderr in human/quiet mode, as an
  `{"error": {...}}` object on stdout in JSON mode.
- Long listings page (`less`) when stdout is a terminal and the output would not
  fit on one screen; a pipe, `--json`, `--no-pager`, TT_NO_PAGER=1 or
  `output.pager = false` in the config never pages. `--help` is never paged.
"""

from __future__ import annotations

import dataclasses
import json
import os
import shutil
import subprocess
import sys
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from rich.console import Console, RenderableType
from rich.panel import Panel
from rich.text import Text

if TYPE_CHECKING:  # pragma: no cover
    from .errors import TTError
    from .ui.console import Ui


def _stdout_isatty() -> bool:
    """Test seam: CliRunner swaps sys.stdout, so tests patch this, not isatty."""
    try:
        return sys.stdout.isatty()
    except (AttributeError, ValueError):  # closed or replaced stream
        return False


def _terminal_lines() -> int:
    return shutil.get_terminal_size(fallback=(80, 24)).lines


def pager_disabled() -> bool:
    """TT_NO_PAGER=1 is the environment form of --no-pager (git's GIT_PAGER=cat)."""
    return os.environ.get("TT_NO_PAGER", "") not in ("", "0")


def less_defaults(total_lines: int) -> str:
    """LESS for tt's pager: git's -FRX (quit if it fits, keep colour, leave the screen
    alone) plus K, so Ctrl+C quits less cleanly (systemd's default carries K for the
    same reason), and a prompt that says where you are, how to move and how to leave:
    "lines 1-40 of 200  Enter/Space for more, q to quit", and at the end
    "lines 161-200 of 200  (END)  q to quit".

    tt supplies the total because less reads a pipe lazily and does not know it until
    the end. The -P prompt runs to the end of the string, so it must stay last."""
    return (
        f"-FRXK -Pslines %lt-%lb of {total_lines}  ?e(END)  :Enter/Space for more, .q to quit"
    )


def _run_pager(pager: str, data: bytes, env: dict[str, str]) -> int | None:
    """Feed `data` to `pager` and wait for it to exit. None when it cannot start.

    The pager owns the terminal until it exits, so it is never killed. Ctrl+C reaches
    both processes, and killing less at that point (what subprocess.run does on
    KeyboardInterrupt) leaves the terminal with no echo until `reset`. With K in LESS,
    less quits on Ctrl+C by itself; any other pager is waited for, as git and Click
    do. Ctrl+C at the pager means "done reading", so it is not re-raised.
    """
    try:
        proc = subprocess.Popen(pager, shell=True, stdin=subprocess.PIPE, env=env)
    except OSError:
        return None
    try:
        try:
            proc.stdin.write(data)
        finally:
            proc.stdin.close()
    except (BrokenPipeError, KeyboardInterrupt):
        pass  # the user quit before reading it all, or pressed Ctrl+C mid-write
    while True:
        try:
            return proc.wait()
        except KeyboardInterrupt:
            continue


def maybe_page(text: str, *, disabled: bool = False) -> None:
    """Write `text` to stdout, through the user's pager when it will not fit.

    Pages only when every one of these holds: stdout is a terminal, paging is not
    switched off (`disabled`, TT_NO_PAGER, or a pager of `cat`), and the text is
    taller than the terminal. `less` gets less_defaults() unless LESS is already set:
    the user's own settings always win. A pager that cannot be started never loses
    the output: it falls back to a plain write.
    """
    if not text:
        return
    lines = text.count("\n") + (0 if text.endswith("\n") else 1)
    if (
        disabled
        or pager_disabled()
        or not _stdout_isatty()
        or lines < _terminal_lines()
    ):
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    pager = (os.environ.get("TT_PAGER") or os.environ.get("PAGER") or "less").strip()
    if pager in ("", "cat"):
        sys.stdout.write(text)
        sys.stdout.flush()
        return
    env = dict(os.environ)
    if os.path.basename(pager.split()[0]) == "less":
        env.setdefault("LESS", less_defaults(lines))
    sys.stdout.flush()
    returncode = _run_pager(pager, text.encode("utf-8", "replace"), env)
    # 126/127 are the shell saying "cannot run that" — nothing was shown, so show
    # it here. Any other exit is the pager's own business (`q` is 0 in less, Ctrl+C
    # with K is 2).
    if returncode is None or returncode in (126, 127):
        sys.stdout.write(text)
        sys.stdout.flush()


def to_jsonable(value: Any) -> Any:
    """Convert typed models (dataclasses, enums, paths) into JSON-serializable data."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {k: to_jsonable(v) for k, v in dataclasses.asdict(value).items()}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


class OutputManager:
    def __init__(
        self,
        *,
        json_mode: bool = False,
        quiet: bool = False,
        verbose: bool = False,
        no_color: bool = False,
        no_pager: bool = False,
    ) -> None:
        self.json_mode = json_mode
        self.quiet = quiet
        self.verbose = verbose
        self.no_pager = no_pager
        # The `output.pager` config setting. AppContext wires it to the config store;
        # it is only called when a listing is about to page.
        self.pager_enabled: Callable[[], bool] = lambda: True
        # NO_COLOR is the cross-tool convention; honouring it means a CI log or a
        # dumb terminal stays readable without anyone passing a flag.
        self.no_color = bool(no_color) or bool(os.environ.get("NO_COLOR"))
        # Imported here, not at module scope: keeps output.py import-cheap and
        # avoids a package-level cycle with ui/ (which type-hints OutputManager).
        from .ui.theme import THEME

        self.data_console = Console(highlight=False, theme=THEME, no_color=self.no_color)
        self.status_console = Console(
            stderr=True, highlight=False, theme=THEME, no_color=self.no_color
        )

    @property
    def ui(self) -> "Ui":
        """The terminal design layer: phases, collapsing steps, activity row, cards.

        Hung off OutputManager rather than AppContext because every backend
        already receives an OutputManager and none receives an AppContext — so
        `output.ui` costs zero signature changes. Lazy, and constructed once per
        invocation, which keeps phase/step state out of module globals (they would
        leak between in-process CliRunner runs).
        """
        cached = self.__dict__.get("_ui")
        if cached is None:
            from .ui.console import Ui

            cached = self.__dict__["_ui"] = Ui(self)
        return cached

    def release_ui(self) -> None:
        """Tear the UI down without building one that never existed."""
        cached = self.__dict__.get("_ui")
        if cached is not None:
            cached.release()

    def apply_flags(
        self,
        *,
        json_mode: bool = False,
        quiet: bool = False,
        verbose: bool = False,
        no_color: bool = False,
    ) -> None:
        """Leaf-command flags can only turn modes on, never back off a root flag."""
        self.json_mode = self.json_mode or json_mode
        self.quiet = self.quiet or quiet
        self.verbose = self.verbose or verbose
        self.no_color = self.no_color or bool(no_color)
        # The consoles already exist, so retint them rather than rebuilding.
        self.data_console.no_color = self.no_color
        self.status_console.no_color = self.no_color

    # -- status channel (stderr) ------------------------------------------------
    def status(
        self, message: str, *, style: str | None = None, soft_wrap: bool = False
    ) -> None:
        """`soft_wrap` as in emit(): for a message carrying a path or command line,
        which Rich would otherwise break mid-token at the terminal width."""
        if self.quiet or self.json_mode:
            return
        self.status_console.print(message, style=style, soft_wrap=soft_wrap)

    def warn(self, message: str) -> None:
        if self.quiet:
            return
        self.status_console.print(f"warning: {message}", style="yellow")

    def raw(self, line: str) -> None:
        """One line of a tool's own output, verbatim — only under --verbose.

        Markup and highlighting are off: a log line carrying `[core.py:98]` would
        otherwise be parsed as Rich markup and fail to render.
        """
        if self.verbose and not self.quiet and not self.json_mode:
            self.status_console.print(line, markup=False, highlight=False, style="dim")

    def debug(self, message: str) -> None:
        if self.verbose and not self.quiet:
            self.status_console.print(message, style="dim")

    # -- data channel (stdout) --------------------------------------------------
    def emit(
        self,
        data: Any,
        renderer: Callable[[Any], RenderableType | None] | None = None,
        *,
        soft_wrap: bool = False,
        page: bool = False,
    ) -> None:
        """Emit a command result. `data` defines the --json schema; `renderer`
        turns it into a Rich renderable for human mode.

        `soft_wrap` disables Rich's word wrapping for renderers whose layout is
        column-aligned: wrapping would break the alignment mid-line and, worse, Rich
        may crop rather than fold. The terminal wraps instead, so nothing is lost.

        `page` sends a listing through the pager when it is taller than the
        terminal (see `maybe_page`). JSON mode is never paged: it is for pipes.
        """
        if self.json_mode:
            # Plain print, not Rich: Rich wraps at terminal width, which would
            # corrupt long JSON lines in pipelines.
            print(json.dumps(to_jsonable(data), indent=2))
            return
        if self.quiet:
            return
        renderable: Any
        if renderer is not None:
            renderable = renderer(data)
            if renderable is None:
                return
        else:
            renderable = to_jsonable(data)
        if not page:
            self.data_console.print(renderable, soft_wrap=soft_wrap)
            return
        # Render to a string first: the pager needs the whole listing, and Rich
        # keeps the colour codes when stdout is a terminal, so `less -R` shows the
        # table exactly as a direct print would.
        with self.data_console.capture() as capture:
            self.data_console.print(renderable, soft_wrap=soft_wrap)
        maybe_page(capture.get(), disabled=self.no_pager or not self.pager_enabled())

    # -- errors (always shown) --------------------------------------------------
    def emit_error(self, err: "TTError") -> None:
        if self.json_mode:
            print(json.dumps(to_jsonable(err.to_dict()), indent=2))
            return
        body = Text()
        body.append(err.what, style="bold red")
        if err.why:
            body.append(f"\n{err.why}")
        if err.next_step:
            body.append(f"\n→ {err.next_step}", style="bold cyan")
        log_path = err.details.get("log_path")
        # A streamed tool's failure already names the log as its next step.
        if log_path and str(log_path) not in (err.next_step or ""):
            body.append(f"\nFull output: {log_path}", style="dim")
        self.status_console.print(
            Panel(body, title=f"error [{err.exit_code.name}]", border_style="red", expand=False)
        )
