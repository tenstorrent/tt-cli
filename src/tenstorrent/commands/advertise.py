# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""`tt advertise`: one port in front of every served model, found over mDNS.

`start` runs the gateway in the foreground until Ctrl-C: it lists what is
served (the listing behind `tt model ps`) every few seconds, routes requests to
the model they name, and announces itself on the LAN as an `_ai-gateway._tcp`
service. `status` asks a running gateway which models it is routing and how
they appear over mDNS. The route table lives in the `start` process, so
`status` reads it over the gateway's own port (GET /status).

A test implementation: the gateway has no authentication, and says so both in
its start-up line, in its help text and in what it advertises (`auth=0`)."""

from __future__ import annotations

import asyncio
import socket

import typer

from ..backends.serving.inference_server import InferenceServerBackend
from ..backends.serving.ps import list_served
from ..cli import JsonFlag, NoColorFlag, QuietFlag, VerboseFlag, handle_tt_errors
from ..context import AppContext, get_app_context
from ..errors import ExitCode, TTError
from ..models.served import ServedModel

advertise_app = typer.Typer(
    # Not "[experimental]": the help renderer reads square brackets as markup
    # and drops them.
    help="Experimental: put every served model behind one port and advertise it "
    "on the local network. No authentication yet.",
    no_args_is_help=True,
)

# Clear of the ports tt gives model servers (20000 upward, one per model) and
# of TT-Studio's (3000, 4000, 8000, 8080, 8111).
DEFAULT_PORT = 21000
DEFAULT_HOST = "0.0.0.0"
GATEWAY_EXTRA = ("starlette", "uvicorn", "zeroconf")
STATUS_TIMEOUT_S = 3.0

# A route's task as the word the "Routing ..." line uses.
_TASK_LABELS = {
    "text-generation": "chat",
    "image-text-to-text": "chat",
    "automatic-speech-recognition": "transcription",
    "text-to-speech": "speech",
    "text-to-image": "image",
    "feature-extraction": "embeddings",
    "text-to-video": "video",
    "image-classification": "classification",
}

PortOption = typer.Option(
    DEFAULT_PORT, "--port", min=1, max=65535, help="The port the gateway listens on."
)


def _require_gateway_extra() -> None:
    """The gateway's dependencies are an optional extra; say how to get them."""
    import importlib.util

    missing = [name for name in GATEWAY_EXTRA if importlib.util.find_spec(name) is None]
    if missing:
        raise TTError(
            "`tt advertise` needs the gateway extra, which is not installed.",
            why=f"Missing: {', '.join(missing)}.",
            next_step="Install it into tt's environment: "
            "`uv tool install 'tenstorrent[gateway]'` "
            "(or `pipx install 'tenstorrent[gateway]'`, `pip install 'tenstorrent[gateway]'`).",
            exit_code=ExitCode.TOOL_MISSING,
            details={"extra": "gateway", "missing": missing},
        )


def _require_free_port(host: str, port: int) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            raise TTError(
                f"Cannot listen on {host}:{port}.",
                why=str(exc),
                next_step="Pass --port to use another port; `tt advertise status` shows "
                "whether a gateway is already running.",
                exit_code=ExitCode.ERROR,
            ) from exc


def _lister(appctx: AppContext):
    """The blocking listing the gateway refreshes from, as `tt model ps` runs it.
    Without a container runtime only bare-metal bundle servers can be listed."""
    try:
        runtime = InferenceServerBackend(
            appctx.registry, appctx.runner, appctx.config, appctx.output
        ).container_runtime()
    except TTError as exc:
        if exc.exit_code != ExitCode.TOOL_MISSING:
            raise
        runtime = None
    runner = appctx.runner

    def list_rows() -> list[ServedModel]:
        return list_served(runner, runtime)

    return list_rows


def _routing_line(routes) -> str:
    models: dict[str, str | None] = {}
    for route in routes:
        models.setdefault(route.name, route.task)
    if not models:
        return "Routing no models: nothing healthy is being served (see `tt model ps`)"
    described = [
        f"{name} ({_TASK_LABELS[task]})" if task in _TASK_LABELS else name
        for name, task in models.items()
    ]
    noun = "model" if len(models) == 1 else "models"
    return f"Routing {len(models)} {noun}: {', '.join(described)}"


def _status_doc(routes, announced) -> dict:
    """What GET /status reports: each routed model once, and how the gateway
    is advertised. `announced` is the mDNS record on the network, or None.

    A model is `advertised` when its kind is one of the protocols in that
    record. A model whose task tt does not know is routed all the same, but
    nothing in the record says so."""
    from ..gateway.mdns import SERVICE_TYPE, protocol_for

    on_network = (announced.txt.get("protocols") or "").split(",") if announced else []
    models: dict[str, dict] = {}
    for route in routes:
        protocol = protocol_for(route.task)
        entry = models.setdefault(
            route.name,
            {
                "name": route.name,
                "served_id": route.served_id,
                "task": route.task,
                "servers": 0,
                "protocol": protocol,
                "advertised": protocol is not None and protocol in on_network,
            },
        )
        entry["servers"] += 1
    mdns = None
    if announced is not None:
        mdns = {
            "instance": announced.instance,
            "host": f"{announced.host}.local",
            "service_type": SERVICE_TYPE,
            "protocols": [token for token in on_network if token],
        }
    return {"mdns": mdns, "models": list(models.values())}


async def _run_gateway(appctx: AppContext, *, host: str, port: int, mdns: bool) -> None:
    import uvicorn

    from ..gateway import mdns as discovery
    from ..gateway.proxy import create_app, new_client
    from ..gateway.table import RouteTable, refresh_forever

    output = appctx.output
    list_rows = _lister(appctx)
    table = RouteTable()
    table.update(await asyncio.to_thread(list_rows))

    emitter = None
    if mdns:
        addresses = discovery.lan_addresses(host)
        if addresses:
            emitter = discovery.Emitter(
                discovery.ZeroconfRegistrar(addresses),
                port=port,
                hostname=discovery.short_hostname(),
                instance_id=discovery.instance_id(),
            )
        else:
            output.warn(
                f"not advertising: {host} is not reachable from the local network. "
                "The gateway itself is unaffected."
            )

    async def announce() -> bool:
        """False once advertising has failed; the gateway keeps serving."""
        nonlocal emitter
        if emitter is None:
            return False
        try:
            await emitter.sync(table.routes())
        except Exception as exc:  # noqa: BLE001 - mDNS trouble must not stop the proxy
            output.warn(f"mDNS advertising stopped: {exc}. The gateway itself is unaffected.")
            emitter = None
            return False
        return True

    async def on_change() -> None:
        output.status(_routing_line(table.routes()))
        await announce()

    listing_failed = False

    def on_error(exc: Exception) -> None:
        nonlocal listing_failed
        if not listing_failed:  # once, not every five seconds
            output.warn(f"could not list served models ({exc}); keeping the current routes.")
        listing_failed = True

    async with new_client() as client:
        server = uvicorn.Server(
            uvicorn.Config(
                create_app(
                    table,
                    client,
                    # Reads `emitter` each time: it becomes None if advertising fails.
                    status=lambda: _status_doc(
                        table.routes(), emitter.announced if emitter is not None else None
                    ),
                ),
                host=host,
                port=port,
                log_level="debug" if output.verbose else "warning",
                access_log=output.verbose,
            )
        )
        serving = asyncio.create_task(server.serve())
        refresh = None
        try:
            while not server.started and not serving.done():
                await asyncio.sleep(0.05)
            if server.started:
                output.status(f"Gateway listening on http://{host}:{port}/v1 (no authentication)")
                instance = None
                if await announce():
                    instance = emitter.records(table.routes()).instance
                    output.status(f'Advertising "{instance}" as {discovery.SERVICE_TYPE}')
                output.status(_routing_line(table.routes()))
                # --json: the same start-up facts, once, for a script that
                # launches the gateway. Human mode has just printed them.
                output.emit(
                    {
                        "base_url": f"http://{host}:{port}/v1",
                        "authentication": False,
                        "advertised_as": instance,
                        "models": list(dict.fromkeys(r.name for r in table.routes())),
                    },
                    renderer=lambda data: None,
                )
                refresh = asyncio.create_task(
                    refresh_forever(table, list_rows, on_change=on_change, on_error=on_error)
                )
            await serving
        finally:
            if refresh is not None:
                refresh.cancel()
            if emitter is not None:
                await emitter.close()  # the mDNS goodbye


@advertise_app.command("start")
@handle_tt_errors
def start(
    ctx: typer.Context,
    port: int = PortOption,
    host: str = typer.Option(
        DEFAULT_HOST,
        "--host",
        help="The address to listen on. The default is every interface; "
        "127.0.0.1 keeps the gateway to this machine (and unadvertised).",
    ),
    no_mdns: bool = typer.Option(
        False, "--no-mdns", help="Serve the gateway without advertising it over mDNS."
    ),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Run the gateway in the foreground until Ctrl-C.

    Every healthy model `tt model ps` lists is reachable at
    http://<this machine>:<port>/v1 under its name; GET /v1/models lists them.
    The gateway has NO authentication: anyone who can reach the port can use
    the models.
    """
    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    _require_gateway_extra()
    _require_free_port(host, port)
    try:
        asyncio.run(_run_gateway(appctx, host=host, port=port, mdns=not no_mdns))
    except KeyboardInterrupt:
        # Ctrl-C is how a foreground gateway is stopped, not a failure.
        pass
    appctx.output.status("Gateway stopped.")


@advertise_app.command("status")
@handle_tt_errors
def status(
    ctx: typer.Context,
    port: int = PortOption,
    host: str = typer.Option("127.0.0.1", "--host", help="Where the gateway is listening."),
    json_mode: JsonFlag = False,
    quiet: QuietFlag = False,
    verbose: VerboseFlag = False,
    no_color: NoColorFlag = False,
) -> None:
    """Show the models a running gateway routes and how they appear over mDNS."""
    import httpx

    appctx = get_app_context(ctx)
    appctx.output.apply_flags(json_mode=json_mode, quiet=quiet, verbose=verbose, no_color=no_color)
    url = f"http://{host}:{port}"
    try:
        # trust_env=False: a local gateway is never reached through a proxy.
        with httpx.Client(timeout=STATUS_TIMEOUT_S, trust_env=False) as client:
            response = client.get(f"{url}/status")
            response.raise_for_status()
            doc = response.json()
            models, mdns = list(doc["models"]), doc["mdns"]
    except (httpx.HTTPError, ValueError, KeyError, TypeError) as exc:
        raise TTError(
            f"No gateway answered at {url}.",
            why=f"GET {url}/status failed ({exc}).",
            next_step="Start one with `tt advertise start`, or pass --port if it "
            "listens elsewhere.",
            exit_code=ExitCode.ERROR,
            details={"url": url},
        ) from exc
    appctx.output.emit(
        {"running": True, "base_url": f"{url}/v1", "mdns": mdns, "models": models},
        renderer=_status_view,
    )


def _status_view(data: dict):
    from rich.console import Group
    from rich.table import Table

    models, mdns = data["models"], data["mdns"]
    noun = "model" if len(models) == 1 else "models"
    lines = [f"Gateway running at {data['base_url']}, routing {len(models)} {noun}"]
    if mdns:
        lines.append('Advertised over mDNS as "{instance}" ({service_type})'.format(**mdns))
    else:
        lines.append("Not advertised over mDNS")
    if not models:
        return "\n".join(lines)
    table = Table(
        caption=(
            "mDNS: the protocol a model is advertised under. — means the gateway "
            "routes it but the mDNS record does not show it."
        )
        if mdns
        else None,
    )
    table.add_column("model", overflow="fold")
    table.add_column("kind")
    table.add_column("servers")
    table.add_column("mDNS")
    for model in models:
        table.add_row(
            model["name"],
            _TASK_LABELS.get(model["task"], "—"),
            str(model["servers"]),
            model["protocol"] if model["advertised"] else "—",
        )
    return Group(*lines, table)
