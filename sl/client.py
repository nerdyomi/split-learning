"""Split learning CLIENT (a data owner: hospital, bank, ISP, ...).

    python -m sl.client --host 192.168.0.10 --port 5000 --id 1

The client owns its raw data (and, in U-shaped mode, its labels). Raw data
never leaves this process. The client:

  1. connects, says HELLO, receives the session config from the server,
  2. loads ONLY its own data shard and builds ONLY its own model part,
  3. waits for commands:
       TRAIN    - run its local epoch(s), exchanging activations/gradients
                  with the server batch by batch, then return its weights
       EVAL     - evaluate on its local test data, report a confusion matrix
       SHUTDOWN - training finished
  4. if the connection drops it reconnects and rejoins automatically.

Per training batch (vanilla / SplitFed):
     a = f_client(x)              --ACT(a, y)-->        server: loss, backward
     a.backward(g); step          <--GRAD(g = dL/da)--  server: step
Per training batch (U-shaped, labels never leave the client):
     a = f_front(x)               --ACT(a)-->           server: b = f_server(a)
     loss = CE(f_tail(b), y)      <--SRV_OUT(b)--
     backward through tail        --GRAD_OUT(dL/db)-->  server: backward, step
     a.backward(g); step          <--GRAD(g = dL/da)--
"""
from __future__ import annotations

import argparse
import socket
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .config import DATA_DIR, PROTOCOL_VERSION, SessionConfig
from .metrics import confusion
from .models import DATASETS, build_split
from .privacy import distance_correlation
from .protocol import Channel, ConnectionClosed, ProtocolError, Traffic, module_state

REVEAL_N = 6


class Rejected(RuntimeError):
    pass


class SimulatedCrash(RuntimeError):
    pass


class SplitClient:
    def __init__(self, host: str, port: int, client_id: int, data_dir: str = DATA_DIR,
                 retry: bool = True, retry_delay: float = 2.0, max_retries: int | None = None,
                 throttle: float = 0.0, crash_after: int | None = None, verbose: bool = True):
        self.host, self.port, self.id = host, port, client_id
        self.data_dir = data_dir
        self.retry, self.retry_delay, self.max_retries = retry, retry_delay, max_retries
        self.throttle = throttle
        self.crash_after = crash_after          # testing: drop the connection after N batches, once
        self.verbose = verbose
        self.traffic = Traffic()
        self.cfg: SessionConfig | None = None
        self._batches_total = 0
        self.finished = False

    def log(self, *a):
        if self.verbose:
            print(f"[client {self.id}]", *a, flush=True)

    # ------------------------------------------------------------ lifecycle

    def run(self) -> bool:
        failures = 0
        while True:
            try:
                if self._session():
                    self.finished = True
                    return True
            except Rejected as e:
                self.log(f"rejected by server: {e}")
                return False
            except SimulatedCrash:
                self.log("SIMULATED CRASH: connection dropped on purpose; will rejoin")
                failures = 0
            except (ConnectionClosed, ConnectionError, TimeoutError, OSError, ProtocolError) as e:
                failures += 1
                if not self.retry or (self.max_retries is not None and failures > self.max_retries):
                    self.log(f"connection failed: {e}")
                    raise
                self.log(f"connection problem ({e}); retrying in {self.retry_delay:.0f}s ...")
            time.sleep(self.retry_delay)

    def _session(self) -> bool:
        sock = socket.create_connection((self.host, self.port), timeout=15)
        ch = Channel(sock, "client", self.traffic, peer=f"{self.host}:{self.port}")
        try:
            ch.send("HELLO", {"client_id": self.id, "hostname": socket.gethostname(),
                              "version": PROTOCOL_VERSION})
            m = ch.recv(("WELCOME", "REJECT"))
            if m.type == "REJECT":
                raise Rejected(m.meta.get("reason", "?"))
            cfg = SessionConfig.from_dict(m.meta["config"])
            self._setup(cfg)
            ch.send("READY", {"n_train": len(self.ytr), "n_test": len(self.yte),
                              "class_hist": D.class_histogram(self.ytr, self.spec["n_classes"])})
            sock.settimeout(None)   # we may legitimately wait a long time for our turn
            self.log(f"joined {self.host}:{self.port} | mode={cfg.mode} dataset={cfg.dataset} "
                     f"cut={cfg.cut} | my data: {len(self.ytr)} train / {len(self.yte)} test")
            while True:
                m = ch.recv()
                if m.type == "TRAIN":
                    self._train(ch, m)
                elif m.type == "EVAL":
                    self._eval(ch, m)
                elif m.type == "SHUTDOWN":
                    self.log("server finished training; bye")
                    return True
                else:
                    raise ProtocolError(f"unexpected {m.type}")
        finally:
            ch.close()

    def _setup(self, cfg: SessionConfig):
        if self.cfg == cfg:
            return                      # reconnect with the same session: keep model/optimizer
        self.cfg = cfg
        self.spec = DATASETS[cfg.dataset]
        self.Xtr, self.ytr, self.Xte, self.yte = D.client_shard(cfg, self.id, self.data_dir)
        self.sm = build_split(cfg.dataset, cfg.cut, cfg.mode, cfg.seed)
        self.model = self.sm.client_modules()          # front (+ tail): all this client owns
        self.opt = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.loader = D.train_loader(self.Xtr, self.ytr, cfg.batch_size, D.loader_seed(cfg, self.id))
        self.tloader = D.test_loader(self.Xte, self.yte)

    # -------------------------------------------------------------- training

    def _train(self, ch: Channel, m):
        cfg = self.cfg
        if m.t:
            self.model.load_state_dict(m.t)      # relayed / averaged client-side weights
        reveal = bool(m.meta.get("reveal"))
        self.model.train()
        t0, losses, n = time.time(), [], 0
        for _ in range(int(m.meta.get("epochs", cfg.local_epochs))):
            for x, y in self.loader:
                if self.crash_after is not None and self._batches_total >= self.crash_after:
                    self.crash_after = None
                    ch.close()
                    raise SimulatedCrash()
                if reveal and n == 0:
                    # DEMO ONLY: lets the dashboard show originals next to the curious
                    # server's reconstructions. A real client never sends this.
                    ch.send("DEBUG_REVEAL", {}, {"x": x[:REVEAL_N], "y": y[:REVEAL_N]})
                losses.append(self._step(ch, x, y))
                n += 1
                self._batches_total += 1
                if self.throttle:
                    time.sleep(self.throttle)
        loss = float(np.mean(losses)) if losses else 0.0
        dt = time.time() - t0
        ch.send("TURN_DONE", {"batches": n, "loss": loss, "seconds": dt}, module_state(self.model))
        self.log(f"round {m.meta.get('round')}: trained {n} batches in {dt:.1f}s, loss {loss:.4f}")

    def _send_act(self, a: torch.Tensor) -> torch.Tensor:
        a = a.detach()
        if self.cfg.noise_std > 0:
            a = a + self.cfg.noise_std * torch.randn_like(a)
        return a

    def _step(self, ch: Channel, x, y) -> float:
        cfg = self.cfg
        self.opt.zero_grad()
        if cfg.mode == "fedavg":                     # whole model is local
            loss = F.cross_entropy(self.sm.front(x), y)
            loss.backward()
            self.opt.step()
            return loss.item()

        a = self.sm.front(x)                         # forward up to the cut
        if cfg.mode == "ushaped":
            ch.send("ACT", {}, {"a": self._send_act(a)}, cfg.compress)
            b = ch.recv("SRV_OUT").t["b"].requires_grad_(True)
            out = self.sm.tail(b)
            loss_t = F.cross_entropy(out, y)         # labels stay here
            loss_t.backward()                        # tail grads + dL/db
            ch.send("GRAD_OUT", {"loss": loss_t.item(),
                                 "acc": (out.argmax(1) == y).float().mean().item()},
                    {"g": b.grad}, cfg.compress)
            g = ch.recv("GRAD").t["g"]
            loss = loss_t.item()
        else:
            ch.send("ACT", {}, {"a": self._send_act(a), "y": y}, cfg.compress)
            r = ch.recv("GRAD")
            g, loss = r.t["g"], r.meta.get("loss", 0.0)

        if cfg.nopeek > 0:
            leak = cfg.nopeek * distance_correlation(x, a)
            torch.autograd.backward([a, leak], [g, None])
        else:
            a.backward(g)                            # finish backprop on the client
        self.opt.step()
        return loss

    # ------------------------------------------------------------ evaluation

    @torch.no_grad()
    def _eval(self, ch: Channel, m):
        cfg = self.cfg
        if m.t:
            self.model.load_state_dict(m.t)
        self.model.eval()
        preds, ys, loss_sum = [], [], 0.0
        for x, y in self.tloader:
            a = self.sm.front(x)
            if cfg.mode == "fedavg":
                out = a
            else:
                ch.send("ACT", {"phase": "eval"}, {"a": self._send_act(a)}, cfg.compress)
                b = ch.recv("SRV_OUT").t["b"]
                out = self.sm.tail(b) if cfg.mode == "ushaped" else b
            loss_sum += float(F.cross_entropy(out, y, reduction="sum"))
            preds.append(out.argmax(1).numpy())
            ys.append(y.numpy())
        y_true, y_pred = np.concatenate(ys), np.concatenate(preds)
        C = confusion(y_true, y_pred, self.spec["n_classes"])
        acc = float((y_true == y_pred).mean())
        ch.send("EVAL_DONE", {"confusion": C.tolist(), "loss": loss_sum / len(y_true), "acc": acc})
        self.log(f"eval: local test accuracy {acc * 100:.2f}% on {len(y_true)} samples")
        self.model.train()


def main(argv=None):
    p = argparse.ArgumentParser(description="Split learning client")
    p.add_argument("--host", default="127.0.0.1", help="server IP address")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--id", type=int, required=True, help="client id, 1..num_clients")
    p.add_argument("--data-dir", default=DATA_DIR)
    p.add_argument("--throttle", type=float, default=0.0,
                   help="seconds to sleep after each batch (slows training so a live demo is watchable)")
    p.add_argument("--no-retry", action="store_true", help="exit instead of reconnecting on failure")
    p.add_argument("--crash-after", type=int, default=None,
                   help="testing: drop the connection after N batches (once) to demo fault tolerance")
    a = p.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads() // 2))
    c = SplitClient(a.host, a.port, a.id, a.data_dir, retry=not a.no_retry,
                    throttle=a.throttle, crash_after=a.crash_after)
    try:
        ok = c.run()
    except KeyboardInterrupt:
        print(f"\n[client {a.id}] stopped by user")
        return 130
    t = c.traffic.snapshot()
    print(f"[client {a.id}] sent {sum(t['up'].values()) / 1e6:.2f} MB, "
          f"received {sum(t['down'].values()) / 1e6:.2f} MB")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
