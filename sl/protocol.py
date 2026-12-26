"""Wire protocol: length-prefixed frames carrying a JSON header + raw tensor bytes.

Frame layout (network byte order):

    +--------+-------------+--------------+-------------------+------------------+
    | magic  | header_len  | payload_len  | header (UTF-8     | payload (tensor  |
    | 4 B    | uint32      | uint64       | JSON)             | bytes, concat.)  |
    +--------+-------------+--------------+-------------------+------------------+

    header = {"type": "ACT", "meta": {...},
              "tensors": [{"name": "a", "dtype": "float32", "wire": "float16",
                           "shape": [64, 32, 7, 7], "offset": 0, "nbytes": 200704}, ...]}

Why not pickle / torch.save? Unpickling data from the network can execute
arbitrary code. This format only ever decodes numbers, so a malicious peer
can at worst send wrong numbers. Every byte sent or received is counted per
category (activations, gradients, labels, weights, ...) so communication
cost is MEASURED, not estimated.

Message types
  client -> server : HELLO, READY, ACT, GRAD_OUT, TURN_DONE, EVAL_DONE,
                     DEBUG_REVEAL, PING, SPEED
  server -> client : WELCOME, REJECT, TRAIN, EVAL, GRAD, SRV_OUT, SHUTDOWN,
                     PONG
"""
from __future__ import annotations

import json
import socket
import struct
import threading
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import torch

MAGIC = b"SL\x00\x01"
_FRAME = struct.Struct("!4sIQ")
MAX_HEADER = 4 * 1024 * 1024
MAX_PAYLOAD = 2 * 1024 ** 3

_TORCH = {"float32": torch.float32, "float16": torch.float16, "int64": torch.int64,
          "uint8": torch.uint8, "float64": torch.float64}
_NUMPY = {"float32": np.float32, "float16": np.float16, "int64": np.int64,
          "uint8": np.uint8, "float64": np.float64}
_NAME = {v: k for k, v in _TORCH.items()}


class ConnectionClosed(ConnectionError):
    """The peer closed the connection (or it broke)."""


class ProtocolError(RuntimeError):
    """The peer sent something that violates the protocol."""


@dataclass
class Message:
    type: str
    meta: dict = field(default_factory=dict)
    t: dict = field(default_factory=dict)     # name -> torch.Tensor
    nbytes: int = 0


def category(msg_type: str, meta: dict, tensor_name: str | None) -> str:
    """Which traffic bucket a tensor belongs to (used for byte accounting)."""
    if tensor_name is None:
        return "control"
    if msg_type in ("PING", "PONG", "SPEED"):
        return "diagnostics"
    if meta.get("phase") == "eval":
        return "eval"
    if tensor_name == "y":
        return "labels"
    if msg_type in ("ACT", "SRV_OUT"):
        return "activations"
    if msg_type in ("GRAD", "GRAD_OUT"):
        return "gradients"
    if msg_type in ("TRAIN", "TURN_DONE", "EVAL"):
        return "weights"
    if msg_type == "DEBUG_REVEAL":
        return "debug"
    return "other"


def encode(msg_type: str, meta: dict | None = None, tensors: dict | None = None,
           compress: bool = False) -> tuple[bytes, dict]:
    """Serialise a message. Returns (frame bytes, {category: bytes})."""
    meta = meta or {}
    tensors = tensors or {}
    specs, blobs, offset = [], [], 0
    acct = Counter()
    for name, t in tensors.items():
        t = t.detach().cpu().contiguous()
        dtype = _NAME[t.dtype]
        wire = "float16" if (compress and t.dtype == torch.float32) else dtype
        arr = t.numpy().astype(_NUMPY[wire], copy=False)
        b = arr.tobytes()
        specs.append({"name": name, "dtype": dtype, "wire": wire, "shape": list(t.shape),
                      "offset": offset, "nbytes": len(b)})
        blobs.append(b)
        offset += len(b)
        acct[category(msg_type, meta, name)] += len(b)
    header = json.dumps({"type": msg_type, "meta": meta, "tensors": specs},
                        separators=(",", ":")).encode()
    frame = _FRAME.pack(MAGIC, len(header), offset) + header + b"".join(blobs)
    acct["control"] += _FRAME.size + len(header)
    return frame, acct


def decode(header: bytes, payload: bytes) -> Message:
    h = json.loads(header)
    t = {}
    for s in h["tensors"]:
        if s["dtype"] not in _TORCH or s["wire"] not in _NUMPY:
            raise ProtocolError(f"bad dtype in {s}")
        end = s["offset"] + s["nbytes"]
        if end > len(payload):
            raise ProtocolError("tensor exceeds payload")
        arr = np.frombuffer(payload, dtype=_NUMPY[s["wire"]], count=int(np.prod(s["shape"], dtype=np.int64)),
                            offset=s["offset"]).reshape(s["shape"])
        t[s["name"]] = torch.from_numpy(arr.copy()).to(_TORCH[s["dtype"]])
    return Message(h["type"], h.get("meta", {}), t, _FRAME.size + len(header) + len(payload))


class Traffic:
    """Thread-safe byte counters: {direction: {category: bytes}}."""

    def __init__(self):
        self._lock = threading.Lock()
        self.up = Counter()      # client -> server
        self.down = Counter()    # server -> client

    def add(self, direction: str, acct: Counter):
        with self._lock:
            (self.up if direction == "up" else self.down).update(acct)

    def snapshot(self) -> dict:
        with self._lock:
            cats = sorted(set(self.up) | set(self.down))
            return {
                "up": dict(self.up), "down": dict(self.down),
                "by_category": {c: self.up[c] + self.down[c] for c in cats},
                "total": sum(self.up.values()) + sum(self.down.values()),
            }


class Channel:
    """A framed, accounted, thread-safe-for-sending TCP connection.

    `side` is "server" or "client"; it decides whether sends count as
    downstream or upstream traffic.
    """

    def __init__(self, sock: socket.socket, side: str, traffic: Traffic | None = None, peer: str = ""):
        self.sock = sock
        self.side = side
        self.peer = peer
        self.traffic = traffic or Traffic()
        self.local = Traffic()
        self._send_lock = threading.Lock()
        self.closed = False
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass

    # direction of traffic for this endpoint
    @property
    def _out(self):
        return "down" if self.side == "server" else "up"

    @property
    def _in(self):
        return "up" if self.side == "server" else "down"

    def send(self, msg_type: str, meta: dict | None = None, tensors: dict | None = None,
             compress: bool = False) -> int:
        frame, acct = encode(msg_type, meta, tensors, compress)
        with self._send_lock:
            try:
                self.sock.sendall(frame)
            except OSError as e:
                self.closed = True
                raise ConnectionClosed(str(e)) from e
        self.traffic.add(self._out, acct)
        self.local.add(self._out, acct)
        return len(frame)

    def _recv_exact(self, n: int) -> bytes:
        buf = bytearray(n)
        view = memoryview(buf)
        got = 0
        while got < n:
            try:
                k = self.sock.recv_into(view[got:], n - got)
            except socket.timeout:
                raise
            except OSError as e:
                self.closed = True
                raise ConnectionClosed(str(e)) from e
            if k == 0:
                self.closed = True
                raise ConnectionClosed("peer closed the connection")
            got += k
        return bytes(buf)

    def recv(self, expect: str | tuple | None = None) -> Message:
        magic, hlen, plen = _FRAME.unpack(self._recv_exact(_FRAME.size))
        if magic != MAGIC:
            raise ProtocolError("bad magic (not a split-learning peer?)")
        if hlen > MAX_HEADER or plen > MAX_PAYLOAD:
            raise ProtocolError("frame too large")
        header = self._recv_exact(hlen)
        payload = self._recv_exact(plen) if plen else b""
        msg = decode(header, payload)
        acct = Counter()
        acct["control"] += _FRAME.size + hlen
        for s in json.loads(header)["tensors"]:
            acct[category(msg.type, msg.meta, s["name"])] += s["nbytes"]
        self.traffic.add(self._in, acct)
        self.local.add(self._in, acct)
        if msg.type == "ERROR":
            raise ProtocolError(f"peer reported error: {msg.meta.get('error')}")
        if expect is not None:
            ok = (msg.type == expect) if isinstance(expect, str) else (msg.type in expect)
            if not ok:
                raise ProtocolError(f"expected {expect}, got {msg.type}")
        return msg

    def close(self):
        self.closed = True
        try:
            self.sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass
        try:
            self.sock.close()
        except OSError:
            pass


# ------------------------------------------------------------ state dicts

def module_state(module: torch.nn.Module) -> dict:
    return {k: v.detach().clone() for k, v in module.state_dict().items()}


def average_states(states: list[dict], weights: list[float]) -> dict:
    total = float(sum(weights))
    return {k: sum(s[k].float() * (w / total) for s, w in zip(states, weights)).to(states[0][k].dtype)
            for k in states[0]}


def update_norms(before: dict, after: dict, strip: int = 0) -> dict:
    """||W_after - W_before|| and relative size, grouped by block name.

    Keys look like 'front.conv1.0.weight'; `strip` removes leading components
    so the group is the block name ('conv1').
    """
    groups: dict[str, list] = {}
    for k in after:
        if k not in before:
            continue
        parts = k.split(".")
        g = parts[strip] if len(parts) > strip else k
        d = (after[k].float() - before[k].float())
        acc = groups.setdefault(g, [0.0, 0.0])
        acc[0] += float((d * d).sum())
        acc[1] += float((before[k].float() ** 2).sum())
    return {g: {"delta": v[0] ** 0.5, "rel": (v[0] ** 0.5) / max(v[1] ** 0.5, 1e-12)}
            for g, v in groups.items()}
