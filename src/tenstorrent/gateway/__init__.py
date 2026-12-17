# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: 2025-2026 Tenstorrent USA, Inc.

"""The gateway behind `tt advertise`: one HTTP port in front of every model
served on this machine, announced on the LAN over mDNS.

Three parts share one in-memory table:

* `table`  — which models are routable, refreshed from `tt model ps`' listing
* `proxy`  — the ASGI app that forwards a request to the model it names
* `mdns`   — the DNS-SD records describing the gateway, and their registration

`proxy` and `mdns` need the `gateway` extra (starlette, uvicorn, zeroconf);
`table` does not."""
