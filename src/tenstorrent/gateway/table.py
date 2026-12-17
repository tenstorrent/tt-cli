# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The route table: which model servers the gateway forwards to.

The table is rebuilt from `list_served()` rows (the listing behind `tt model
ps`) every few seconds. Only a server that answered its health probe is
routable, and one that stops answering stays in the table for one more refresh
so a container restart does not make its route, or the advertisement built from
it, flap.

A request names a model by its friendly name or by the id the server itself
reports; both match case-insensitively. When several servers run the same model
the table hands them out in turn, as tt-studio's coding-agent gateway does
(`_resolve_deploy_by_model_name`, Apache-2.0).

The table is not thread-safe. It is read and updated from one event loop; only
the listing itself runs in a thread."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Awaitable, Callable, Iterable

from ..models.served import ServedModel

REFRESH_INTERVAL_S = 5.0
# A route survives this many refreshes without its server before it is removed.
MISSES_BEFORE_REMOVAL = 2


@dataclass(frozen=True)
class Route:
    """One healthy model server the gateway can forward to."""

    name: str  # the friendly name, and the id GET /v1/models lists
    served_id: str  # the id the server expects in a request's `model`
    base_url: str  # http://127.0.0.1:<port>/v1
    backend: str
    task: str | None = None  # Hugging Face pipeline tag; None when not known

    def answers_to(self, model: str) -> bool:
        wanted = model.lower()
        return wanted in (self.name.lower(), self.served_id.lower())


TaskLookup = Callable[[ServedModel], "str | None"]


def catalog_task(row: ServedModel) -> str | None:
    """The row's task from the model catalog, as `tt model check` resolves it.
    None for a model the catalog does not know (a community bundle, a server tt
    did not start): it is still routed, it just is not advertised by kind."""
    from ..modelhub.catalog import TASK_BY_MODEL_TYPE, ModelCatalog

    catalog = ModelCatalog()
    for candidate in (row.name, row.served_id):
        entry = catalog.find(candidate, cached_sizes={}) if candidate else None
        if entry is not None:
            return TASK_BY_MODEL_TYPE.get(entry.model_type)
    return None


class RouteTable:
    def __init__(self, *, task_for: TaskLookup = catalog_task) -> None:
        self._task_for = task_for
        self._routes: dict[str, Route] = {}  # by base_url: one server, one route
        self._misses: dict[str, int] = {}
        self._turn: dict[str, int] = {}

    def routes(self) -> list[Route]:
        return list(self._routes.values())

    def update(self, rows: Iterable[ServedModel]) -> bool:
        """Apply one listing. True when the set of routes changed."""
        before = dict(self._routes)
        seen: set[str] = set()
        for row in rows:
            if row.health != "healthy" or not row.base_url:
                continue
            seen.add(row.base_url)
            known = self._routes.get(row.base_url)
            served_id = row.served_id or row.name
            if known is None or (known.name, known.served_id) != (row.name, served_id):
                self._routes[row.base_url] = Route(
                    name=row.name,
                    served_id=served_id,
                    base_url=row.base_url,
                    backend=row.backend,
                    task=self._task_for(row),
                )
            self._misses[row.base_url] = 0
        for base_url in [url for url in self._routes if url not in seen]:
            self._misses[base_url] += 1
            if self._misses[base_url] >= MISSES_BEFORE_REMOVAL:
                del self._routes[base_url]
                del self._misses[base_url]
        return self._routes != before

    def resolve(self, model: str) -> Route | None:
        """The route for a request's `model`, taking turns between servers that
        run the same model. None when nothing matches."""
        matches = [route for route in self._routes.values() if route.answers_to(model)]
        if not matches:
            return None
        key = model.lower()
        turn = self._turn.get(key, 0)
        self._turn[key] = (turn + 1) % len(matches)
        return matches[turn % len(matches)]


async def refresh_forever(
    table: RouteTable,
    list_rows: Callable[[], list[ServedModel]],
    *,
    on_change: Callable[[], Awaitable[None]] | None = None,
    on_error: Callable[[Exception], None] | None = None,
    interval_s: float = REFRESH_INTERVAL_S,
) -> None:
    """Keep `table` current until cancelled.

    `list_rows` is the blocking listing (docker and HTTP probes), so it runs in
    a thread. A listing that fails changes nothing: the table keeps its routes
    rather than dropping every model because docker hiccupped once."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            rows = await asyncio.to_thread(list_rows)
        except Exception as exc:  # noqa: BLE001 - the loop must outlive any one listing
            if on_error is not None:
                on_error(exc)
            continue
        if table.update(rows) and on_change is not None:
            await on_change()
