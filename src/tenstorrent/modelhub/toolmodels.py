# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""Models a tool of its own runs, as entries in tt's catalogue.

The tt-bio models are the case there is: they are run by `tt bio` and served by
tt-bio's controller, and everything about them is implemented in tt-bio-adapter
(`tools/adapter.py`). tt keeps what it takes to *list* them and to hand a
command over:

* `ToolModelsSource` is a `CatalogSource`, so the filtering, the `--json` shape
  and `tt model info` work on these entries without a second code path. Its rows
  come from the adapter (`tt-bio-adapter host models`), which also knows which
  weights are on disk. On a machine where the adapter is not installed they come
  from `bio_models.json` beside this file, a copy of the same document without
  the on-disk facts: a user who has never run `tt bio` still sees the models.
* `delegate` runs `tt model <verb>` or `tt serve` for one of them in the adapter,
  with the options the user gave. What is said and done there is the adapter's.
* `served_rows` are its running servers, for `tt model ps`.

`tt bio` is a beta feature (`features.py`), and so are these entries: on the stable
channel `available()` is false, the catalogue is built without them, and no
`tt model` command or `tt serve` has a tt-bio model to find.
"""

from __future__ import annotations

import dataclasses
import functools
import inspect
import json
from pathlib import Path

from ..features import enabled
from ..models.model import DeviceSupport, ModelInfo
from ..models.served import ServedModel
from ..tools import adapter

ADAPTER = adapter.BIO
BACKEND = "tt-bio"  # ModelInfo.backends, ServedModel.backend, the `source` column
SNAPSHOT = Path(__file__).with_name("bio_models.json")

# The rows of the last listing, by name: the adapter's own words for a model
# (`tt model info`). Filled by whichever catalogue was built last in this process.
_rows: dict[str, dict] = {}


def available() -> bool:
    """Whether this tt lists and runs the tt-bio models: `tt bio` is on."""
    return enabled("bio")


# What a stable tt says where one of these was asked for: `tt model list --bio`,
# or a tt-bio model by name.
BETA_WHY = "This tt follows the stable channel, which does not have it yet."
BETA_NEXT_STEP = "`tt self update --channel beta` switches to the beta channel."


def beta_only(name: str) -> bool:
    """Whether `name` is a tt-bio model this tt does not have, because `tt bio` is
    off here: a name to answer with where it is, and not as a typo."""
    if available():
        return False
    return name.lower() in {model["name"].lower() for model in _snapshot()["models"]}


def documented(extra: str):
    """Add `extra` to a command's help where the tt-bio models are available, so a
    stable `--help` does not describe models and commands that tt does not have."""

    def wrap(fn):
        if available():
            fn.__doc__ = f"{inspect.cleandoc(fn.__doc__)}\n\n{inspect.cleandoc(extra)}"
        return fn

    return wrap


@functools.lru_cache(maxsize=1)
def _snapshot() -> dict:
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def listing(appctx=None) -> dict:
    """The adapter's models: asked of it when it is installed, else the copy
    checked in here (which says nothing about the disk)."""
    doc = adapter.ask(appctx, ADAPTER, ["host", "models"])
    if doc is None or not isinstance(doc.get("models"), list):
        doc = _snapshot()
    _rows.clear()
    _rows.update({row["name"]: row for row in doc["models"]})
    return doc


def disk_unknown() -> bool:
    """Whether the last listing came from the checked-in copy, which does not say
    what is on disk. The weights column for these models is then only what the
    Hugging Face cache scan found under the one repo each entry names, and most of
    them keep weights elsewhere or in more than one repo."""
    return any(row.get("cached") is None for row in _rows.values())


# Said under `tt model list --bio` when that is so.
DISK_UNKNOWN_NOTE = (
    "The weights column is incomplete for these models until tt-bio's adapter is "
    "installed, which the first `tt bio` command does: tt cannot yet see weights "
    "kept outside the Hugging Face cache."
)


def owns(entry) -> bool:
    """Whether a catalogue entry is one of these. Reads `backends` rather than the
    name, so an entry that gained a second path would stop being tool-only here
    at the same moment `tt serve` learned to start it."""
    return list(getattr(entry, "backends", ())) == [BACKEND]


def row(name: str) -> dict | None:
    """What the adapter says about one model: its summary, the command that runs
    it, whether it is served."""
    if not _rows:
        listing()
    return _rows.get(name)


class ToolModelsSource:
    """The tt-bio models, as a catalogue source."""

    origin = "tt-bio model list"

    def __init__(self) -> None:
        self._doc: dict | None = None

    def _listing(self) -> dict:
        if self._doc is None:
            self._doc = listing()
        return self._doc

    def entries(self) -> list[ModelInfo]:
        entries = []
        for model in self._listing()["models"]:
            support = DeviceSupport(
                engines=list(model["engines"]), status=model["status"], supported=True
            )
            entries.append(
                ModelInfo(
                    name=model["name"],
                    hf_repo=model["hf_repo"],
                    model_type=model["model_type"],
                    engines=list(model["engines"]),
                    hardware=list(model["hardware"]),
                    devices={device: support for device in model["hardware"]},
                    backends=[BACKEND],
                )
            )
        return entries

    def on_disk(self, sizes: dict[str, int]) -> dict[str, int]:
        """`sizes` (repo id -> bytes, from the Hugging Face cache) with the
        adapter's answer written over it for its own models. Their weights are
        not all in that cache, and most need more than the one repo their entry
        names, so only the adapter can say whether a model is all there. Where it
        was not asked (`cached` is null), the scan stands."""
        sizes = dict(sizes)
        for model in self._listing()["models"]:
            if model.get("cached") is True:
                sizes[model["hf_repo"]] = int(model.get("cache_size_bytes") or 0)
            elif model.get("cached") is False:
                sizes.pop(model["hf_repo"], None)
        return sizes


def delegate(appctx, name: str, verb: str, /, **options) -> None:
    """Do `verb` for the model `name` in the adapter, as this command."""
    adapter.hand_over(
        appctx,
        ADAPTER,
        ["host", "model", verb, name, "--options", json.dumps(options)],
    )


def served_rows(appctx=None, *, probe: bool = True) -> list[ServedModel]:
    """The adapter's running servers (tt-bio's controllers, which are host
    processes it keeps a record of rather than containers a runtime can list)."""
    doc = adapter.ask(appctx, ADAPTER, ["host", "served", *([] if probe else ["--no-probe"])])
    rows = (doc or {}).get("rows")
    if not isinstance(rows, list):
        return []
    known = {f.name for f in dataclasses.fields(ServedModel)}
    served = []
    for each in rows:
        try:
            served.append(ServedModel(**{k: v for k, v in each.items() if k in known}))
        except TypeError:
            continue
    return served


def refuse_non_openai(appctx, what: str, *, wanted: str) -> None:
    """When the only servers on this machine are the adapter's, and `wanted` needs
    an OpenAI-compatible one: let the adapter say what is running and how to use
    it. Returns when there is none, for the caller's own error."""
    if served_rows(appctx, probe=False):
        delegate(appctx, "-", "not-openai", what=what, wanted=wanted)
