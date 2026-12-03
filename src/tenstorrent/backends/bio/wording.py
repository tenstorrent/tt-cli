# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""tt-bio's own words, turned into something a `tt` user can type.

tt-bio's help and hints name its own entry point: `Usage: tt-bio predict ...`,
`tt-bio preflight boltz2 --download`. Someone who came in through `tt bio` never
installed a `tt-bio`, and tt's tool directory is not on their PATH, so those lines
read as instructions and fail as commands. The fix is a spelling, not a rewrite:
`tt-bio <command>` becomes `tt bio <command>` for a command tt lists by name, and
`tt bio run <command>` for the rest.

Only a command line is respelled, not every place the two words meet. "Each tt-bio
worker holds one chip" is a sentence about workers, and `sudo tt-bio install-deps`
or `uvx tt-bio predict` are other ways of starting tt-bio that `tt bio` is not a
drop-in for. What tells them apart is how the text sets a command off (`_SET_OFF`).
"""

from __future__ import annotations

import re
from typing import Collection

# Every command tt-bio has (0.49.0). Used to recognise a command line, so a name
# missing from here costs one untranslated hint, never a wrong one.
UPSTREAM_COMMANDS = frozenset(
    {
        "affinity",
        "controller",
        "design",
        "dock",
        "embed",
        "evaluate",
        "gen",
        "install-deps",
        "json",
        "msa",
        "msa-server",
        "predict",
        "preflight",
        "prep",
        "saprot",
        "score",
        "train",
        "warmup",
        "weights",
        "worker",
    }
)


# The space between two words of a command line. click wraps help text wherever the
# column runs out, so it may be one line break with the next line's indentation. It
# is never a blank line: that is the end of a paragraph, and what follows it is not
# the rest of this command.
_GAP = r"[ \t]+|[ \t]*\n[ \t]*"


def _spelled(name: str) -> str:
    """`name` as it can appear in wrapped text: click breaks a line after a hyphen."""
    return r"-(?:[ \t]*\n[ \t]*)?".join(re.escape(part) for part in name.split("-"))


# One escape sequence, as a pattern and (below) compiled.
_STYLING_SOURCE = r"\x1b\[[0-?]*[ -/]*[@-~]"

# `tt-bio` followed by one of its commands, but not as the tail of a path or a
# repository name (`.../bin/tt-bio predict`, `moritztng/tt-bio`), where it is not a
# command line. Longest name first, so that `msa` does not win over `msa-server`.
#
# `tt-bio` is itself a hyphenated word, so click can break the line inside it, and on
# a terminal narrower than 80 columns it does: `a checkpoint `tt-\n   bio train`
# wrote`. The break is matched and kept, in the one place it can still go.
#
# The styling in front is matched rather than looked behind, because a look-behind in
# Python must be of one fixed width and an escape sequence is not. Without it, a
# command line that begins in the middle of a coloured run would be left alone.
_INVOCATION = re.compile(
    r"(?<![\w./-])((?:"
    + _STYLING_SOURCE
    + r")*)("
    + _spelled("tt-bio")
    + r")("
    + _GAP
    + r")("
    + "|".join(_spelled(name) for name in sorted(UPSTREAM_COMMANDS, key=len, reverse=True))
    + r")(?![\w-])"
)

# How text sets a command line off from the prose around it, read from what comes
# before it on its line. Either the line is nothing else (indentation, and perhaps a
# prompt, a list number or a bullet), or the command follows a quote, an opening
# bracket, a colon (`Usage:`, `Run:`, `add workers:`), an arrow, a shell `&&`, or the
# word that tells the reader to run it (but not `uv run`, which is a launcher).
#
# Measured against tt-bio 0.49.0: all 72 command lines on its help pages are set off
# in one of these ways, and no sentence on a help page is. The rule deliberately
# accepts forms tt-bio does not use today, so that a hint composed at run time is not
# missed. It does accept one thing that is not a command: the lines a worker signs
# about itself (`tt-bio worker 3: device open failed`), which begin a line like any
# example. Those are runtime output, which no help page carries.
_ALONE_ON_ITS_LINE = re.compile(r"[ \t]*(?:(?:[$>#]|\d+[.)]|[-*•])[ \t]+)?")
_SET_OFF = re.compile(
    r"(?:[`'\"(]"
    r"|(?::|&&|\|\||[;|]|->|→)[ \t]+"
    r"|(?<!\buv )(?<!\bpipx )\b(?:run|rerun|try|type|call)[ \t]+)\Z",
    re.IGNORECASE,
)
# Colour is not context: `ESC[1;36m` between a colon and the command changes nothing.
_STYLING = re.compile(_STYLING_SOURCE)


def is_command_line(lead: str) -> bool:
    """Whether a `tt-bio <command>` that comes after `lead` on its line is a command
    line. `lead` is the line so far, from its first character."""
    lead = _STYLING.sub("", lead)
    return bool(_ALONE_ON_ITS_LINE.fullmatch(lead) or _SET_OFF.search(lead))


def as_tt(text: str, named: Collection[str], *, before: str = "") -> str:
    """Respell tt-bio command lines in `text` as the `tt bio` ones that run them.

    `named` is the set of commands `tt bio` has under their own name. Anything that
    is not a tt-bio command line (`tt-bio is ...`, `tt-bio --version`, a command's
    name used as a word in a sentence) is left as it is. `before` is what precedes
    `text` on its first line, for text that arrives in pieces.
    """

    def respell(match: re.Match[str]) -> str:
        start = text.rfind("\n", 0, match.start()) + 1
        lead = text[start : match.start()]
        if not is_command_line(lead if start else before + lead):
            return match[0]
        styling, spelling, gap, command = match.groups()
        # Whatever click put between `tt-` and `bio`: a line break and the next
        # line's indentation, or nothing at all, where a plain space takes its place.
        broken = spelling[len("tt-") : -len("bio")]
        name = f"tt{broken or ' '}bio"
        if "".join(command.split()) in named:
            return f"{styling}{name}{gap}{command}"
        return f"{styling}{name} run{gap}{command}"

    return _INVOCATION.sub(respell, text)
