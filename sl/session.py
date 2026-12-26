"""Run a complete server + N clients session inside one process.

Used by the tests and the experiment runner. Nothing is short-circuited:
the server and every client talk over real TCP sockets on 127.0.0.1 using
exactly the same code as the stand-alone programs, so byte counts and
behaviour are identical to a multi-machine run (minus network latency).
"""
from __future__ import annotations

import threading

from .client import SplitClient
from .config import SessionConfig
from .server import SplitServer


def run_local(cfg: SessionConfig, curious: bool = False, client_opts: dict | None = None,
              verbose: bool = False, dash_port: int | None = None, run_dir: str | None = None,
              timeout: float = 600.0):
    client_opts = client_opts or {}
    server = SplitServer(cfg, host="127.0.0.1", port=0, dash_port=dash_port, curious=curious,
                         run_dir=run_dir, verbose=verbose, client_timeout=60.0)
    server.start()
    clients, threads, errors = [], [], {}
    for cid in range(1, cfg.num_clients + 1):
        opts = {"retry_delay": 0.3, "max_retries": 20, **client_opts.get(cid, {})}
        c = SplitClient("127.0.0.1", server.port, cid, verbose=verbose, **opts)

        def work(c=c):
            try:
                c.run()
            except Exception as e:      # recorded for the caller / tests
                errors[c.id] = e

        t = threading.Thread(target=work, daemon=True, name=f"client-{cid}")
        t.start()
        clients.append(c)
        threads.append(t)
    try:
        server.run()
    finally:
        for t in threads:
            t.join(timeout=timeout)
        server.stop()
    server.client_errors = errors
    return server, clients
