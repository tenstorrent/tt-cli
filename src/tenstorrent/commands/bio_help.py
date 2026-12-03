# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""What `tt bio <command> --help` prints: tt-bio's own help, and what tt adds to it.

The options belong to tt-bio and change with every release, so they are never
copied here: the help is tt-bio's, asked for at the moment it is wanted. What tt
writes itself is only what tt does: which chips a run gets, and the compiler.
Plain text in click's own layout (a heading, two-space indent, the width click
used), so it reads as one page with the help above it.
"""

from __future__ import annotations

import re
import textwrap

HEADING = "Added by tt:"
# click lays help out for the terminal, and never wider than this.
MAX_WIDTH = 80

_FREE = "`tt bio status` shows which chips are free."
_HELD = "tt stops the run if one of them is held by a served model or another tt-bio run."

# One paragraph per way a command is given its chips; see `_CHIP_FLAG` in bio.py.
_SPREAD = (
    "Without `--devices`, this run gets every chip nothing else is using, and tt-bio "
    f"spreads its jobs across them. `--devices 0,1` picks the chips yourself; {_HELD} {_FREE}"
)
_PREDICT = (
    "Without `--devices`, this run gets every chip nothing else is using. Give it a "
    "directory instead of a file and it folds every target in it, spread across "
    f"those chips, one process per chip. `--devices 0,1` picks the chips yourself; "
    f"{_HELD} {_FREE}"
)
_DESIGN = (
    "Without `--devices`, this run gets every chip nothing else is using, and tt-bio "
    "spreads the designs across them. With `--model pxdesign` or `--model rfd4` a "
    "single design is one process on one chip, and tt gives it the first free one. "
    f"`--devices 0,1` picks the chips yourself; {_HELD} {_FREE}"
)
_ONE_CARD = (
    "This runs on one chip, picked from those nothing else is using. `--devices 0,1` "
    f"picks the chips yourself; {_HELD} {_FREE}"
)
_TRAIN = (
    "`--chips 2` is a count: tt-bio takes the first two chips of the machine, and "
    "one chip (the default) means chip 0. When one of those is in use, tt names "
    "free chips for the run instead, and it refuses a run that asks for more chips "
    "than are free rather than train on fewer. `--chips 0,2` picks the chips "
    "yourself; one chip is written with a trailing comma (`--chips 2,`) so that it "
    f"is not read as a count. {_FREE}"
)
_DEVICE_IDS = (
    "Without `--device_ids`, tt passes the chips nothing else is using. "
    f"`--device_ids 0,1` picks the chips yourself; {_HELD} {_FREE}"
)
_GRANT_ONLY = (
    "tt limits this run to the chips nothing else is using, and does not start it "
    f"while every chip is held. {_FREE}"
)
_PREFLIGHT = (
    "tt keeps the compiler tt-bio's kernels need, which this check does not look at: "
    "tt adds a line of its own when the compiler is not in place yet, and `--download` "
    "fetches it along with the weights."
)
_WEIGHTS = (
    "With `--download`, tt also puts the compiler tt-bio's kernels need in place, as "
    "`tt bio install-deps` does."
)

_CODE = re.compile(r"`[^`\n]+`")
_KEPT_SPACE = "\x00"


def _block(paragraph: str, width: int) -> str:
    """One paragraph in click's layout. Whatever is in backticks stays on one line:
    it is there to be copied, and half a command is not one."""
    whole = _CODE.sub(lambda code: code[0].replace(" ", _KEPT_SPACE), paragraph)
    filled = textwrap.fill(
        whole,
        width=max(width, 40),
        initial_indent="  ",
        subsequent_indent="  ",
        break_on_hyphens=False,  # `tt-bio` stays in one piece
        break_long_words=False,
    )
    return filled.replace(_KEPT_SPACE, " ")


def text_width(columns: int) -> int:
    """The width click wraps help to on a terminal `columns` wide (its own rule)."""
    return max(min(columns, MAX_WIDTH) - 2, 50)


def notes(
    command: str,
    *,
    chip_flag: str | None,
    opens_a_card: bool,
    behind: tuple[str, str] | None = None,
    width: int = MAX_WIDTH - 2,
) -> str | None:
    """tt's part of the help for `command`, or None when tt adds nothing to it.

    `behind` is (installed, pinned) when the tt-bio that answered is not the one the
    next run will install: then the options above are the old version's.
    """
    if command == "preflight":
        body = _PREFLIGHT
    elif command == "weights":
        body = _WEIGHTS
    elif not opens_a_card:
        body = None
    elif command == "predict":
        body = _PREDICT
    elif command == "design":
        body = _DESIGN
    elif chip_flag == "--devices":
        body = _SPREAD
    elif chip_flag == "--device_ids":
        body = _DEVICE_IDS
    elif chip_flag == "--chips":
        body = _TRAIN
    elif command in ("embed", "saprot"):
        body = _ONE_CARD
    else:
        body = _GRANT_ONLY
    paragraphs = [body] if body else []
    if behind:
        paragraphs.append(whose(behind))
    if not paragraphs:
        return None
    return HEADING + "\n" + "\n\n".join(_block(paragraph, width) for paragraph in paragraphs)


def whose(behind: tuple[str, str]) -> str:
    """Whose options these are, when the tt-bio that answered is not the one the next
    run installs. Said wherever tt-bio's own words are shown: a command's page, and
    the list of commands under `tt bio run --help`."""
    installed, pinned = behind
    return (
        f"This is the help of tt-bio {installed}, the version installed. The next "
        f"run installs tt-bio {pinned}, whose options may differ; "
        "`tt bio install-deps` installs it now."
    )


def not_installed(spelling: str, summary: str | None, *, width: int = MAX_WIDTH - 2) -> str:
    """The help for a forwarded command before tt-bio is on the machine.

    Help must not cost a multi-gigabyte install, and tt keeps no copy of options
    that are not its own, so this says what the command is and how to see the rest.
    """
    lines = [f"Usage: tt bio {spelling} [OPTIONS] [ARGS]...", ""]
    if summary:
        lines += [_block(summary, width), ""]
    lines.append(
        _block(
            "tt-bio is not installed yet, so its options for this command cannot be "
            "listed. `tt bio install-deps` installs it without running anything (about "
            "7 GB on disk; `tt bio notebook` and the first run of a model install it "
            "too). Then ask again.",
            width,
        )
    )
    return "\n".join(lines)


def compose(help_text: str, added: str | None) -> str:
    """tt-bio's help with tt's notes under it, where they are the last thing on screen."""
    body = help_text.rstrip("\n")
    return f"{body}\n\n{added}" if added else body


def command_list(
    top_level_help: str,
    named: frozenset[str] | set[str],
    *,
    behind: tuple[str, str] | None = None,
    width: int = MAX_WIDTH - 2,
) -> str | None:
    """The commands of `tt-bio --help` that `tt bio` does not have under their own
    name, headed for `tt bio run --help`.

    Rows are taken as tt-bio prints them rather than rewritten: the one-line
    descriptions are the useful part, and they are tt-bio's to word. A row whose
    command `tt bio` names is left out, because `tt bio run predict` is the long way
    round, and so is `install-deps`, whose description is of tt-bio's sudo installer
    and not of what `tt bio run install-deps` runs.
    """
    lines = top_level_help.splitlines()
    try:
        start = lines.index("Commands:") + 1
    except ValueError:
        return None
    rows: list[list[str]] = []
    for line in lines[start:]:
        if line and not line.startswith(" "):
            break
        if not line.strip():
            continue
        if line.startswith("   ") and rows:
            rows[-1].append(line)  # a description click wrapped
        else:
            rows.append([line])
    kept = [row for row in rows if row[0].split()[0] not in named]
    if not kept:
        return None
    listing = "\n".join(line for row in kept for line in row)
    head = _block("tt-bio's other commands, each run as `tt bio run <command>`:", width)
    tail = f"\n\n{_block(whose(behind), width)}" if behind else ""
    return f"{head}\n{listing}{tail}"


#: What `tt bio` reaches BoltzGen's own CLI by.
_GEN_PROGRAM = "tt bio run gen"


def as_run_gen(help_text: str) -> str:
    """BoltzGen's own CLI, reached as `tt-bio gen`, calls itself `boltzgen`. Its usage
    line is respelled as the command that reaches it from here.

    argparse lines the rest of the usage block up under the program's name, so those
    lines move with it; otherwise the block is left ragged by exactly the six columns
    the new name adds.
    """
    lines = help_text.splitlines(keepends=True)
    start = next(
        (i for i, line in enumerate(lines) if re.match(r"usage: boltzgen\b", line)), None
    )
    if start is None:
        return help_text
    shift = " " * (len(_GEN_PROGRAM) - len("boltzgen"))
    out = lines[:start] + [lines[start].replace("boltzgen", _GEN_PROGRAM, 1)]
    for line in lines[start + 1 :]:
        # The usage block is the run of indented lines under it.
        if not line.startswith(" ") or not line.strip():
            out.append(line)
            break
        out.append(shift + line)
    return "".join(out + lines[len(out) :])
