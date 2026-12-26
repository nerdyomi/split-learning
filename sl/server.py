"""Split learning SERVER (the compute provider / coordinator).

    python -m sl.server --mode vanilla --dataset mnist --clients 2 --rounds 5

The server owns the middle of the network and never sees raw data. It:

  * accepts client connections (any time; late joiners and reconnecting
    clients are picked up at the next turn),
  * runs training rounds:
      sequential modes (vanilla, ushaped): clients train one after another;
          the client-side weights are relayed from one client to the next
          (Gupta & Raskar 2018, "centralised" weight-passing variant)
      parallel modes (splitfed, fedavg): all clients train at the same time;
          client-side weights are averaged with FedAvg after every round
          (SplitFed: Thapa et al. 2022; server part shared, updated per batch)
  * serves each training batch: forward + backward through its layers,
    returns the gradient at the cut,
  * evaluates after every round (clients report confusion matrices),
  * checkpoints after every round (resume with --resume),
  * survives client crashes (the client is dropped, the round continues),
  * optionally plays an honest-but-curious attacker (--curious) and tries to
    reconstruct client inputs from the activations it receives,
  * serves a live dashboard at http://<host>:<dash-port>/.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
from collections import deque
from datetime import datetime
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
import torch.nn.functional as F

from .config import PROTOCOL_VERSION, RUNS_DIR, SessionConfig
from .metrics import from_confusion
from .models import DATASETS, build_split, describe_split
from .privacy import invert, psnr, ssim
from .protocol import (Channel, ConnectionClosed, ProtocolError, Traffic, average_states,
                       module_state, update_norms)

DASHBOARD_HTML = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard", "index.html")
NET_ERRORS = (ConnectionClosed, ConnectionError, TimeoutError, ProtocolError, OSError)


class ClientHandle:
    def __init__(self, cid: int, ch: Channel, addr: str, hostname: str):
        self.id, self.ch, self.addr, self.hostname = cid, ch, addr, hostname
        self.status = "joining"
        self.n_train = self.n_test = 0
        self.class_hist: list[int] = []
        self.batches = 0
        self.turns = 0
        self.last_acc = None
        self.joined = time.time()

    @property
    def active(self):
        return self.status != "disconnected"

    def info(self) -> dict:
        t = self.ch.local.snapshot()
        return {"id": self.id, "addr": self.addr, "host": self.hostname, "status": self.status,
                "n_train": self.n_train, "n_test": self.n_test, "class_hist": self.class_hist,
                "batches": self.batches, "turns": self.turns, "acc": self.last_acc,
                "up": sum(t["up"].values()), "down": sum(t["down"].values())}


class SplitServer:
    def __init__(self, cfg: SessionConfig, host: str = "0.0.0.0", port: int = 5000,
                 dash_port: int | None = 8000, curious: bool = False, run_dir: str | None = None,
                 resume: str | None = None, client_timeout: float = 120.0, verbose: bool = True):
        self.cfg = cfg
        self.host, self.req_port, self.dash_port = host, port, dash_port
        self.curious = curious
        self.run_dir = run_dir
        self.client_timeout = client_timeout
        self.verbose = verbose
        self.spec = DATASETS[cfg.dataset]

        # Model: build the full network from the shared seed, keep the server part.
        self.sm = build_split(cfg.dataset, cfg.cut, cfg.mode, cfg.seed)
        self.server_model = self.sm.middle
        params = list(self.server_model.parameters())
        self.opt = torch.optim.Adam(params, lr=cfg.lr) if params else None
        # Client-side weights the server relays / averages (it never trains them).
        self.client_global = module_state(self.sm.client_modules())
        self.split_info = describe_split(self.sm, cfg.dataset)

        self.traffic = Traffic()
        self.clients: dict[int, ClientHandle] = {}
        self.clients_lock = threading.Lock()
        self.model_lock = threading.Lock()      # server layers are shared by all clients
        self.state_lock = threading.Lock()      # dashboard state

        self.status = "starting"
        self.round = 0
        self.start_round = 1
        self.current: list[int] = []
        self.step = 0
        self.history: list[dict] = []
        self.loss_log: list[list] = []
        self.events: deque = deque(maxlen=80)
        self.smashed = None
        self.privacy = None
        self._capture = None
        self._inverting = False
        self.t_start = time.time()
        self._stop = threading.Event()
        self.listener = None
        self.httpd = None
        if resume:
            self._load_checkpoint(resume)

    # ================================================================ logging

    def log(self, msg: str, event: bool = True):
        if self.verbose:
            print(f"[server] {msg}", flush=True)
        if event:
            with self.state_lock:
                self.events.append({"t": round(time.time() - self.t_start, 1), "msg": msg})

    # ============================================================ networking

    @property
    def port(self) -> int:
        return self.listener.getsockname()[1]

    def start(self):
        self.listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.listener.bind((self.host, self.req_port))
        self.listener.listen(32)
        self.listener.settimeout(0.5)
        threading.Thread(target=self._accept_loop, daemon=True, name="accept").start()
        if self.dash_port is not None:
            handler = partial(_DashboardHandler, self)
            self.httpd = ThreadingHTTPServer((self.host, self.dash_port), handler)
            self.httpd.daemon_threads = True
            threading.Thread(target=self.httpd.serve_forever, daemon=True, name="dashboard").start()

    def stop(self):
        self._stop.set()
        with self.clients_lock:
            handles = list(self.clients.values())
        for c in handles:
            c.ch.close()
        if self.listener:
            self.listener.close()
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                sock, addr = self.listener.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handshake, args=(sock, addr), daemon=True).start()

    def _handshake(self, sock: socket.socket, addr):
        sock.settimeout(30)
        peer = f"{addr[0]}:{addr[1]}"
        ch = Channel(sock, "server", self.traffic, peer=peer)
        try:
            m = ch.recv()
            if m.type == "PING":                       # connectivity / bandwidth check
                ch.send("PONG", {"server": "split-learning", "session": self.cfg.short(),
                                 "status": self.status, "version": PROTOCOL_VERSION})
                while True:
                    m = ch.recv()
                    ch.send("PONG", {"received": m.nbytes})
            if m.type != "HELLO":
                raise ProtocolError(f"expected HELLO, got {m.type}")
            cid = int(m.meta.get("client_id", 0))
            if m.meta.get("version") != PROTOCOL_VERSION:
                ch.send("REJECT", {"reason": f"protocol version mismatch (server {PROTOCOL_VERSION})"})
                return ch.close()
            if not 1 <= cid <= self.cfg.num_clients:
                ch.send("REJECT", {"reason": f"client id must be 1..{self.cfg.num_clients}"})
                return ch.close()
            if self.status == "finished":
                ch.send("REJECT", {"reason": "training already finished"})
                return ch.close()
            ch.send("WELCOME", {"config": self.cfg.to_dict(), "client_id": cid, "split": self.split_info})
            r = ch.recv("READY")
            sock.settimeout(self.client_timeout)
            h = ClientHandle(cid, ch, peer, str(m.meta.get("hostname", "?")))
            h.n_train, h.n_test = int(r.meta["n_train"]), int(r.meta["n_test"])
            h.class_hist = r.meta.get("class_hist", [])
            h.status = "idle"
            with self.clients_lock:
                old = self.clients.get(cid)
                self.clients[cid] = h
            if old is not None and old.active:
                old.status = "disconnected"
                old.ch.close()
                self.log(f"client {cid} reconnected from {peer} (old connection replaced)")
            else:
                self.log(f"client {cid} joined from {peer} ({h.hostname}), "
                         f"{h.n_train} train / {h.n_test} test samples")
        except NET_ERRORS as e:
            if not isinstance(e, ConnectionClosed):
                self.log(f"handshake with {peer} failed: {e}")
            ch.close()

    def _active(self) -> list[ClientHandle]:
        with self.clients_lock:
            return sorted((c for c in self.clients.values() if c.active), key=lambda c: c.id)

    def _drop(self, c: ClientHandle, reason: str):
        if c.active:
            c.status = "disconnected"
            c.ch.close()
            self.log(f"client {c.id} DROPPED ({reason}); training continues without it")

    def _safe(self, fn, c, *args):
        try:
            return fn(c, *args)
        except NET_ERRORS as e:
            self._drop(c, f"{type(e).__name__}: {e}")
            return None

    # ============================================================== training

    def _serve_train_batch(self, c: ClientHandle, m) -> float:
        cfg = self.cfg
        a = m.t["a"].requires_grad_(True)
        if cfg.mode == "ushaped":
            with self.model_lock:
                b = self.server_model(a)
                c.ch.send("SRV_OUT", {}, {"b": b.detach()}, cfg.compress)
                m2 = c.ch.recv("GRAD_OUT")               # dL/db from the label owner
                self.opt.zero_grad()
                b.backward(m2.t["g"])
                self.opt.step()
            loss, acc = float(m2.meta.get("loss", 0.0)), m2.meta.get("acc")
        else:
            y = m.t["y"]
            with self.model_lock:
                out = self.server_model(a)
                loss_t = F.cross_entropy(out, y)
                self.opt.zero_grad()
                loss_t.backward()                          # server grads + dL/da
                self.opt.step()
            loss, acc = loss_t.item(), float((out.argmax(1) == y).float().mean())
        c.ch.send("GRAD", {"loss": loss}, {"g": a.grad}, cfg.compress)
        self._log_step(c, loss, acc, m.t["a"])
        return loss

    def _train_turn(self, c: ClientHandle, rnd: int, weights: dict):
        """One client's local training for this round. Returns (client weights, stats)."""
        c.status = "training"
        c.ch.send("TRAIN", {"round": rnd, "epochs": self.cfg.local_epochs, "reveal": self.curious}, weights)
        captured = {"weights": weights, "client": c.id, "round": rnd}
        losses = []
        while True:
            m = c.ch.recv()
            if m.type == "ACT":
                if "act" not in captured:
                    captured["act"] = m.t["a"][:6].clone()   # what a curious server keeps
                losses.append(self._serve_train_batch(c, m))
            elif m.type == "DEBUG_REVEAL":
                captured["x"], captured["y"] = m.t["x"], m.t.get("y")
            elif m.type == "TURN_DONE":
                c.status, c.turns = "idle", c.turns + 1
                if self.curious and "act" in captured:
                    self._capture = captured
                loss = float(np.mean(losses)) if losses else float(m.meta.get("loss", 0.0))
                return m.t, {"loss": loss, "batches": m.meta.get("batches", 0), "n": c.n_train}
            else:
                raise ProtocolError(f"unexpected {m.type} during training")

    def _eval_client(self, c: ClientHandle, weights: dict):
        c.status = "evaluating"
        c.ch.send("EVAL", {}, weights)
        while True:
            m = c.ch.recv()
            if m.type == "ACT":
                with torch.no_grad(), self.model_lock:
                    out = self.server_model(m.t["a"])
                c.ch.send("SRV_OUT", {"phase": "eval"}, {"b": out}, self.cfg.compress)
            elif m.type == "EVAL_DONE":
                c.status = "idle"
                c.last_acc = m.meta.get("acc")
                return m.meta
            else:
                raise ProtocolError(f"unexpected {m.type} during evaluation")

    def _run_parallel(self, fn, clients, *args) -> dict:
        results = {}

        def work(c):
            results[c.id] = self._safe(fn, c, *args)

        ts = [threading.Thread(target=work, args=(c,), daemon=True) for c in clients]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        return results

    def _wait_for_clients(self, n: int):
        last = -1
        while not self._stop.is_set():
            k = len(self._active())
            if k >= n:
                return
            if k != last:
                self.log(f"waiting for clients: {k}/{n} connected", event=(last == -1))
                last = k
            time.sleep(0.2)

    def run(self) -> list[dict]:
        if self.listener is None:
            self.start()
        cfg = self.cfg
        self.status = "waiting"
        self._wait_for_clients(cfg.num_clients)
        self.log(f"all {cfg.num_clients} clients connected - starting {cfg.mode} training "
                 f"({cfg.rounds} rounds, cut after '{cfg.cut}')")
        try:
            for rnd in range(self.start_round, cfg.rounds + 1):
                if self._stop.is_set():
                    break
                self._round(rnd)
        finally:
            self._finish()
        return self.history

    def _round(self, rnd: int):
        cfg = self.cfg
        self.round = rnd
        t0 = time.time()
        active = self._active()
        while not active and not self._stop.is_set():
            self.status = "waiting"
            self._wait_for_clients(1)
            active = self._active()
        server_before = module_state(self.server_model)
        client_before = {k: v.clone() for k, v in self.client_global.items()}
        self.status = "training"
        stats = []

        if cfg.sequential:
            # Each client trains in turn, starting from the previous client's weights.
            for c in active:
                if not c.active:
                    continue
                self.current = [c.id]
                self.log(f"round {rnd}: client {c.id} training (sequential turn)", event=True)
                res = self._safe(self._train_turn, c, rnd, self.client_global)
                if res is not None:
                    self.client_global = res[0]
                    stats.append(res[1])
        else:
            # All clients in parallel from the same global client weights; then FedAvg.
            self.current = [c.id for c in active]
            self.log(f"round {rnd}: clients {self.current} training in parallel")
            res = self._run_parallel(self._train_turn, active, rnd, self.client_global)
            ok = [r for r in res.values() if r is not None]
            if ok:
                self.client_global = average_states([w for w, _ in ok], [s["n"] for _, s in ok])
                stats = [s for _, s in ok]
                self.log(f"round {rnd}: averaged client-side weights of {len(ok)} clients (FedAvg)")
        self.current = []
        train_time = time.time() - t0

        # Evaluation on every client's local test data.
        self.status = "evaluating"
        evals = self._run_parallel(self._eval_client, self._active(), self.client_global)
        mats = [np.array(r["confusion"]) for r in evals.values() if r]
        metrics = from_confusion(sum(mats)) if mats else {"acc": 0.0, "f1": 0.0, "recall": []}

        server_after = module_state(self.server_model)
        rec = {
            "round": rnd,
            "acc": metrics["acc"], "f1": metrics["f1"], "recall": metrics.get("recall", []),
            "confusion": sum(mats).tolist() if mats else None,
            "train_loss": float(np.average([s["loss"] for s in stats], weights=[s["n"] for s in stats])) if stats else None,
            "clients_trained": len(stats),
            "train_time": train_time, "round_time": time.time() - t0,
            "elapsed": time.time() - self.t_start,
            "bytes": self.traffic.snapshot(),
            "per_client_acc": {str(k): (v or {}).get("acc") for k, v in evals.items()},
            "update_norms": {"client": update_norms(client_before, self.client_global, strip=1),
                             "server": update_norms(server_before, server_after, strip=0)},
        }
        with self.state_lock:
            self.history.append(rec)
        self.log(f"round {rnd}/{cfg.rounds} done: test acc {metrics['acc'] * 100:.2f}% | "
                 f"macro-F1 {metrics['f1']:.3f} | traffic so far {rec['bytes']['total'] / 1e6:.2f} MB | "
                 f"{rec['round_time']:.1f}s")
        self._checkpoint(rnd)
        if self.curious:
            self._start_inversion()

    def _finish(self):
        self.status = "finished"
        for c in self._active():
            try:
                c.ch.send("SHUTDOWN", {})
            except NET_ERRORS:
                pass
            c.status = "finished"
        if self.run_dir:
            os.makedirs(self.run_dir, exist_ok=True)
            with open(os.path.join(self.run_dir, "history.json"), "w") as f:
                json.dump({"config": self.cfg.to_dict(), "split": self.split_info,
                           "history": self.history}, f, indent=1)
        if self.history:
            h = self.history[-1]
            self.log(f"FINISHED: final accuracy {h['acc'] * 100:.2f}%, total traffic "
                     f"{h['bytes']['total'] / 1e6:.2f} MB, time {h['elapsed']:.1f}s")

    # ============================================================ checkpoints

    def _checkpoint(self, rnd: int):
        if not self.run_dir:
            return
        os.makedirs(self.run_dir, exist_ok=True)
        path = os.path.join(self.run_dir, "checkpoint.pt")
        torch.save({"config": self.cfg.to_dict(), "round": rnd,
                    "server_state": self.server_model.state_dict(),
                    "opt_state": self.opt.state_dict() if self.opt else None,
                    "client_global": self.client_global, "history": self.history}, path + ".tmp")
        os.replace(path + ".tmp", path)

    def _load_checkpoint(self, path: str):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        saved = SessionConfig.from_dict(ck["config"])
        for k in ("mode", "dataset", "cut", "seed"):
            if getattr(saved, k) != getattr(self.cfg, k):
                raise ValueError(f"checkpoint {k}={getattr(saved, k)!r} does not match {getattr(self.cfg, k)!r}")
        self.server_model.load_state_dict(ck["server_state"])
        if self.opt and ck["opt_state"]:
            self.opt.load_state_dict(ck["opt_state"])
        self.client_global = ck["client_global"]
        self.history = ck["history"]
        self.start_round = ck["round"] + 1
        self.log(f"resumed from {path}: continuing at round {self.start_round}")

    # ==================================================== dashboard state

    def _log_step(self, c: ClientHandle, loss: float, acc, a: torch.Tensor):
        with self.state_lock:
            self.step += 1
            c.batches += 1
            self.loss_log.append([self.step, c.id, round(loss, 5), None if acc is None else round(acc, 4)])
            if len(self.loss_log) > 4000:
                self.loss_log = self.loss_log[::2]
            if self.step % 5 == 1:
                self.smashed = {"client": c.id, "step": self.step, **_smashed_view(a[0])}

    def snapshot(self) -> dict:
        with self.clients_lock:
            clients = [c.info() for c in sorted(self.clients.values(), key=lambda c: c.id)]
        with self.state_lock:
            return {
                "config": self.cfg.to_dict(), "split": self.split_info, "curious": self.curious,
                "status": self.status, "round": self.round, "current": self.current,
                "elapsed": round(time.time() - self.t_start, 1), "step": self.step,
                "clients": clients, "loss": self.loss_log[-1500:], "history": self.history,
                "traffic": self.traffic.snapshot(), "events": list(self.events)[-40:],
                "smashed": self.smashed, "privacy": self.privacy,
                "class_names": self.spec["class_names"],
            }

    # ====================================================== curious server

    def _start_inversion(self):
        cap = self._capture
        if cap is None or not self.spec["is_image"] or self._inverting:
            return
        self._inverting = True
        threading.Thread(target=self._invert, args=(cap,), daemon=True).start()

    def _invert(self, cap: dict):
        """Honest-but-curious server: reconstruct client inputs from smashed data.

        It uses the client-side weights it relayed at the start of that turn,
        i.e. exactly the function that produced the activations it received.
        """
        try:
            sm = build_split(self.cfg.dataset, self.cfg.cut, self.cfg.mode, self.cfg.seed)
            sm.client_modules().load_state_dict(cap["weights"])
            rec = invert(sm.front, cap["act"], self.spec["input_shape"], image=True, steps=300)
            out = {"round": cap["round"], "client": cap["client"],
                   "recon": [_img(r) for r in rec], "orig": None, "psnr": None, "ssim": None}
            if "x" in cap:
                x = cap["x"][: len(rec)]
                out["orig"] = [_img(o) for o in x]
                out["psnr"] = [round(psnr(r, o), 2) for r, o in zip(rec, x)]
                out["ssim"] = round(ssim(rec, x), 3)
                out["labels"] = cap["y"][: len(rec)].tolist() if cap.get("y") is not None else None
            with self.state_lock:
                self.privacy = out
            msg = f"curious server reconstructed {len(rec)} inputs of client {cap['client']} from smashed data"
            if out["psnr"]:
                msg += f" (mean PSNR {np.mean(out['psnr']):.1f} dB, SSIM {out['ssim']:.2f})"
            self.log(msg)
        except Exception as e:     # never let the attacker thread kill training
            self.log(f"inversion failed: {e}")
        finally:
            self._inverting = False


def _img(t: torch.Tensor) -> list:
    return np.round(t.reshape(t.shape[-2], t.shape[-1]).float().numpy(), 3).tolist()


def _smashed_view(a0: torch.Tensor) -> dict:
    """A few channels of one sample's activation, normalised to [0,1] for display."""
    a0 = a0.detach().float()
    if a0.dim() == 3:
        maps = []
        for ch in a0[:8]:
            lo, hi = float(ch.min()), float(ch.max())
            maps.append(np.round(((ch - lo) / (hi - lo + 1e-8)).numpy(), 3).tolist())
        return {"shape": list(a0.shape), "maps": maps}
    v = a0.flatten()
    w = 16
    pad = (-len(v)) % w
    v = torch.cat([v, torch.zeros(pad)])
    lo, hi = float(v.min()), float(v.max())
    grid = ((v - lo) / (hi - lo + 1e-8)).reshape(-1, w)
    return {"shape": list(a0.shape), "maps": [np.round(grid.numpy(), 3).tolist()]}


class _DashboardHandler(BaseHTTPRequestHandler):
    def __init__(self, server_obj: SplitServer, *args, **kw):
        self.sl = server_obj
        super().__init__(*args, **kw)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(DASHBOARD_HTML, "rb") as f:
                body, ctype = f.read(), "text/html; charset=utf-8"
        elif path == "/api/state":
            body, ctype = json.dumps(self.sl.snapshot(), default=_json_default).encode(), "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def _json_default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and o != o:
        return None
    raise TypeError(type(o))


def lan_addresses() -> list[str]:
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))        # no packet is sent; just picks the LAN interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
            if not ip.startswith("127."):
                ips.add(ip)
    except OSError:
        pass
    return sorted(ips) or ["127.0.0.1"]


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Split learning server")
    g = p.add_argument_group("session")
    g.add_argument("--mode", default="vanilla", choices=["vanilla", "ushaped", "splitfed", "fedavg"])
    g.add_argument("--dataset", default="mnist", choices=["mnist", "nslkdd"])
    g.add_argument("--cut", default="auto", help="last client-side block (mnist: conv1|conv2|fc1, nslkdd: h1|h2|h3)")
    g.add_argument("--clients", type=int, default=2, help="number of clients to wait for")
    g.add_argument("--rounds", type=int, default=5)
    g.add_argument("--epochs", type=int, default=1, help="local epochs per client turn")
    g.add_argument("--batch", type=int, default=64)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--partition", default="iid", choices=["iid", "dirichlet"])
    g.add_argument("--alpha", type=float, default=0.5, help="Dirichlet alpha for non-IID")
    g.add_argument("--max-train", type=int, default=3000, help="train samples per client (0 = all)")
    g.add_argument("--max-test", type=int, default=1000, help="test samples per client (0 = all)")
    g.add_argument("--compress", action="store_true", help="float16 activations/gradients on the wire")
    g.add_argument("--noise", type=float, default=0.0, help="defence: Gaussian noise std on activations")
    g.add_argument("--nopeek", type=float, default=0.0, help="defence: NoPeek dCor loss weight")
    n = p.add_argument_group("server")
    n.add_argument("--host", default="0.0.0.0", help="interface to listen on (0.0.0.0 = all)")
    n.add_argument("--port", type=int, default=5000)
    n.add_argument("--dash-port", type=int, default=8000)
    n.add_argument("--no-dashboard", action="store_true")
    n.add_argument("--curious", action="store_true", help="act as honest-but-curious server (inversion attack)")
    n.add_argument("--resume", default=None, help="checkpoint.pt to resume from")
    n.add_argument("--run-dir", default=None, help="where to write history/checkpoints (default runs/<time>_<session>)")
    n.add_argument("--timeout", type=float, default=120.0, help="seconds before a silent client is dropped")
    n.add_argument("--exit", action="store_true", help="exit when training finishes (default: keep dashboard up)")
    return p


def config_from_args(a) -> SessionConfig:
    return SessionConfig(mode=a.mode, dataset=a.dataset, cut=a.cut, num_clients=a.clients, rounds=a.rounds,
                         local_epochs=a.epochs, batch_size=a.batch, lr=a.lr, seed=a.seed,
                         partition=a.partition, alpha=a.alpha, max_train_per_client=a.max_train,
                         max_test_per_client=a.max_test, compress=a.compress, noise_std=a.noise,
                         nopeek=a.nopeek)


def main(argv=None):
    a = build_arg_parser().parse_args(argv)
    cfg = config_from_args(a)
    run_dir = a.run_dir or os.path.join(RUNS_DIR, datetime.now().strftime("%Y%m%d-%H%M%S") + "_" + cfg.short())
    srv = SplitServer(cfg, a.host, a.port, None if a.no_dashboard else a.dash_port, a.curious,
                      run_dir, a.resume, a.timeout)
    srv.start()
    info = srv.split_info
    print("=" * 72)
    print(f" SPLIT LEARNING SERVER   mode={cfg.mode}  dataset={cfg.dataset}  cut={cfg.cut}")
    print(f" client part: {info['client_params']:,} params | server part: {info['server_params']:,} params"
          f" | smashed data: {info['activation_shape']} per sample")
    print(f" listening on port {srv.port}; this machine's addresses: {', '.join(lan_addresses())}")
    for ip in lan_addresses()[:1]:
        print(f" start clients with:  python -m sl.client --host {ip} --port {srv.port} --id <1..{cfg.num_clients}>")
    if srv.httpd:
        print(f" dashboard:           http://localhost:{a.dash_port}/")
    print(f" run directory:       {run_dir}")
    print("=" * 72, flush=True)
    try:
        srv.run()
        if not a.exit and srv.httpd:
            print("[server] training finished; dashboard still running - Ctrl+C to exit", flush=True)
            while True:
                time.sleep(1)
    except KeyboardInterrupt:
        print("\n[server] interrupted; shutting down")
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
