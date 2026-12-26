"""One-command local demo: server + N clients, each in its OWN terminal window.

    python scripts/demo_local.py                         # vanilla, 2 clients
    python scripts/demo_local.py --clients 3 --mode splitfed
    python scripts/demo_local.py --mode vanilla --cut conv1 --curious --throttle 0.05

Any option not listed below is passed straight to the server (see
`python -m sl.server --help`). The dashboard opens in your browser.
Close the server window (or Ctrl+C here) to stop everything.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--clients", type=int, default=2)
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--dash-port", type=int, default=8000)
    p.add_argument("--throttle", type=float, default=0.03,
                   help="client sleep per batch, so the dashboard is watchable (0 = full speed)")
    p.add_argument("--no-browser", action="store_true")
    a, server_args = p.parse_known_args()

    new_console = {"creationflags": subprocess.CREATE_NEW_CONSOLE} if os.name == "nt" else {}
    py = sys.executable
    procs = []
    server = subprocess.Popen([py, "-m", "sl.server", "--clients", str(a.clients), "--port", str(a.port),
                               "--dash-port", str(a.dash_port), *server_args], cwd=ROOT, **new_console)
    procs.append(server)
    time.sleep(2.5)
    if server.poll() is not None:
        sys.exit("server failed to start (port busy? try --port 5001 --dash-port 8001)")
    for cid in range(1, a.clients + 1):
        procs.append(subprocess.Popen([py, "-m", "sl.client", "--host", "127.0.0.1", "--port", str(a.port),
                                       "--id", str(cid), "--throttle", str(a.throttle)], cwd=ROOT, **new_console))
        time.sleep(0.4)
    url = f"http://localhost:{a.dash_port}/"
    print(f"server + {a.clients} clients started. dashboard: {url}")
    if not a.no_browser:
        webbrowser.open(url)
    try:
        server.wait()
    except KeyboardInterrupt:
        pass
    finally:
        for pr in procs:
            if pr.poll() is None:
                pr.terminate()


if __name__ == "__main__":
    main()
