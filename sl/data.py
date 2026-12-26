"""Datasets and simulated data ownership.

In a real deployment every client already owns its data. Here we simulate
that: every client process loads the dataset file and keeps ONLY its own
shard, chosen deterministically from (seed, num_clients, client_id), so no
coordination or data exchange is needed to agree on who owns what.

  MNIST    - handwritten digits, 28x28 grey images, 10 classes. Visual demo.
  NSL-KDD  - network-intrusion records (41 features -> 122 after one-hot),
             5 classes: Normal, DoS, Probe, R2L, U2R. Real-world use case:
             several organisations train one attack detector without
             sharing their traffic logs.
"""
from __future__ import annotations

import functools
import gzip
import os
import struct

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import DATA_DIR

# ---------------------------------------------------------------------- MNIST


def _read_idx_images(path):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    _, n, rows, cols = struct.unpack(">IIII", buf[:16])
    return np.frombuffer(buf, dtype=np.uint8, offset=16).reshape(n, 1, rows, cols)


def _read_idx_labels(path):
    with gzip.open(path, "rb") as f:
        buf = f.read()
    n = struct.unpack(">I", buf[4:8])[0]
    return np.frombuffer(buf, dtype=np.uint8, offset=8).reshape(n)


def load_mnist(data_dir=DATA_DIR):
    d = os.path.join(data_dir, "mnist")
    Xtr = _read_idx_images(os.path.join(d, "train-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
    ytr = _read_idx_labels(os.path.join(d, "train-labels-idx1-ubyte.gz")).astype(np.int64)
    Xte = _read_idx_images(os.path.join(d, "t10k-images-idx3-ubyte.gz")).astype(np.float32) / 255.0
    yte = _read_idx_labels(os.path.join(d, "t10k-labels-idx1-ubyte.gz")).astype(np.int64)
    return Xtr, ytr, Xte, yte


# -------------------------------------------------------------------- NSL-KDD

ATTACK_TO_CLASS = {
    "normal": 0,
    # DoS
    "back": 1, "land": 1, "neptune": 1, "pod": 1, "smurf": 1, "teardrop": 1,
    "mailbomb": 1, "apache2": 1, "processtable": 1, "udpstorm": 1, "worm": 1,
    # Probe
    "satan": 2, "ipsweep": 2, "nmap": 2, "portsweep": 2, "mscan": 2, "saint": 2,
    # R2L
    "guess_passwd": 3, "ftp_write": 3, "imap": 3, "phf": 3, "multihop": 3,
    "warezmaster": 3, "warezclient": 3, "spy": 3, "xlock": 3, "xsnoop": 3,
    "snmpguess": 3, "snmpgetattack": 3, "httptunnel": 3, "sendmail": 3, "named": 3,
    # U2R
    "buffer_overflow": 4, "loadmodule": 4, "rootkit": 4, "perl": 4,
    "sqlattack": 4, "xterm": 4, "ps": 4,
}
CAT_COLS = [1, 2, 3]   # protocol_type, service, flag


def load_nslkdd(data_dir=DATA_DIR):
    import pandas as pd

    d = os.path.join(data_dir, "nsl_kdd")
    names = [f"f{i}" for i in range(43)]   # 41 features + label + difficulty
    tr = pd.read_csv(os.path.join(d, "KDDTrain+.txt"), header=None, names=names)
    te = pd.read_csv(os.path.join(d, "KDDTest+.txt"), header=None, names=names)

    def labels(df):
        s = df["f41"].astype(str).str.strip()
        unknown = sorted(set(s) - set(ATTACK_TO_CLASS))
        if unknown:
            raise ValueError(f"unknown NSL-KDD labels: {unknown}")
        return s.map(ATTACK_TO_CLASS).to_numpy(dtype=np.int64)

    # One-hot categories are a fixed public vocabulary (protocol / service / flag names),
    # and z-score statistics come from the public training file only.
    parts_tr, parts_te = [], []
    for c in CAT_COLS:
        col = f"f{c}"
        cats = sorted(set(tr[col].astype(str)) | set(te[col].astype(str)))
        parts_tr.append(pd.get_dummies(pd.Categorical(tr[col].astype(str), categories=cats), dtype=np.float32).to_numpy())
        parts_te.append(pd.get_dummies(pd.Categorical(te[col].astype(str), categories=cats), dtype=np.float32).to_numpy())
    num = [f"f{c}" for c in range(41) if c not in CAT_COLS]
    ntr, nte = tr[num].to_numpy(np.float32), te[num].to_numpy(np.float32)
    mu, sd = ntr.mean(0), ntr.std(0) + 1e-6
    Xtr = np.concatenate(parts_tr + [(ntr - mu) / sd], 1).astype(np.float32)
    Xte = np.concatenate(parts_te + [(nte - mu) / sd], 1).astype(np.float32)
    return Xtr, labels(tr), Xte, labels(te)


@functools.lru_cache(maxsize=4)
def load_dataset(name: str, data_dir: str = DATA_DIR):
    if name == "mnist":
        return load_mnist(data_dir)
    if name == "nslkdd":
        return load_nslkdd(data_dir)
    raise ValueError(name)


# --------------------------------------------------------------- partitioning

def partition(y: np.ndarray, num_clients: int, scheme: str = "iid", alpha: float = 0.5,
              seed: int = 0) -> list[np.ndarray]:
    """Split sample indices among clients.

    iid       - random equal split.
    dirichlet - label skew: for each class, its samples are divided among
                clients in proportions drawn from Dirichlet(alpha). Small
                alpha (e.g. 0.1-0.5) -> each client sees mostly a few classes.
    """
    rng = np.random.default_rng(seed)
    if scheme == "iid":
        return [np.sort(s) for s in np.array_split(rng.permutation(len(y)), num_clients)]
    if scheme != "dirichlet":
        raise ValueError(scheme)
    shards = [[] for _ in range(num_clients)]
    for c in np.unique(y):
        idx = rng.permutation(np.where(y == c)[0])
        props = rng.dirichlet([alpha] * num_clients)
        cuts = (np.cumsum(props)[:-1] * len(idx)).astype(int)
        for k, part in enumerate(np.split(idx, cuts)):
            shards[k].extend(part.tolist())
    return [np.sort(np.array(s, dtype=np.int64)) for s in shards]


def client_shard(cfg, client_id: int, data_dir: str = DATA_DIR):
    """(Xtr, ytr, Xte, yte) owned by client `client_id` (1-based).

    Training data follows cfg.partition. Test data is always an IID shard so
    the averaged accuracy reflects performance on the global distribution.
    """
    if not 1 <= client_id <= cfg.num_clients:
        raise ValueError(f"client_id must be in 1..{cfg.num_clients}")
    Xtr, ytr, Xte, yte = load_dataset(cfg.dataset, data_dir)
    k = client_id - 1
    tr = partition(ytr, cfg.num_clients, cfg.partition, cfg.alpha, cfg.seed)[k]
    te = partition(yte, cfg.num_clients, "iid", seed=cfg.seed + 1)[k]
    # take a random (but deterministic) subset if capped
    rng = np.random.default_rng(cfg.seed + 100 + client_id)
    if cfg.max_train_per_client and len(tr) > cfg.max_train_per_client:
        tr = np.sort(rng.choice(tr, cfg.max_train_per_client, replace=False))
    if cfg.max_test_per_client and len(te) > cfg.max_test_per_client:
        te = np.sort(rng.choice(te, cfg.max_test_per_client, replace=False))
    return Xtr[tr], ytr[tr], Xte[te], yte[te]


def train_loader(X, y, batch_size: int, seed: int) -> DataLoader:
    """Shuffled loader with its own generator, so batch order is reproducible."""
    g = torch.Generator().manual_seed(seed)
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(y)))
    return DataLoader(ds, batch_size=batch_size, shuffle=True, generator=g)


def test_loader(X, y, batch_size: int = 256) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(np.ascontiguousarray(X)), torch.from_numpy(np.ascontiguousarray(y)))
    return DataLoader(ds, batch_size=batch_size, shuffle=False)


def loader_seed(cfg, client_id: int) -> int:
    return cfg.seed * 7919 + client_id


def class_histogram(y: np.ndarray, n_classes: int) -> list[int]:
    return np.bincount(y, minlength=n_classes).tolist()
