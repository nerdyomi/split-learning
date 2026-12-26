"""Network check: can this machine reach the server, and how fast is the link?

    python -m sl.check --host 192.168.0.10 --port 5000

Run it on the client laptop BEFORE the demo. It connects, measures the
round-trip time and the upload throughput with a few MB of dummy data.
"""
from __future__ import annotations

import argparse
import socket
import sys
import time

import torch

from .protocol import Channel


def main(argv=None):
    p = argparse.ArgumentParser(description="Check connectivity to a split learning server")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--mb", type=float, default=4.0, help="MB of dummy data for the throughput test")
    a = p.parse_args(argv)
    print(f"connecting to {a.host}:{a.port} ...")
    try:
        sock = socket.create_connection((a.host, a.port), timeout=5)
    except OSError as e:
        print(f"FAILED: {e}")
        print("  - is the server running?  python -m sl.server ...")
        print("  - same Wi-Fi / hotspot?  is the IP right?  (server prints its addresses)")
        print("  - Windows firewall on the server laptop: allow Python, or run scripts/open_firewall.ps1 as admin")
        return 1
    ch = Channel(sock, "client")
    t0 = time.perf_counter()
    ch.send("PING", {})
    m = ch.recv("PONG")
    print(f"OK: server answered ({m.meta.get('session')}, status {m.meta.get('status')})")
    rtts = []
    for _ in range(10):
        t = time.perf_counter()
        ch.send("PING", {})
        ch.recv("PONG")
        rtts.append((time.perf_counter() - t) * 1000)
    print(f"round-trip time: min {min(rtts):.2f} ms, avg {sum(rtts) / len(rtts):.2f} ms")
    blob = torch.zeros(int(a.mb * 1e6 / 4))
    t = time.perf_counter()
    ch.send("SPEED", {}, {"x": blob})
    ch.recv("PONG")
    dt = time.perf_counter() - t
    print(f"upload throughput: {a.mb / dt:.1f} MB/s ({a.mb * 8 / dt:.0f} Mbit/s)")
    ch.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
