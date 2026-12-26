"""Centralised baseline: all clients' data pooled in one place (the upper bound
on accuracy, and the zero-privacy reference). FedAvg is a mode of the real
server/client system, so it needs no separate implementation here."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F

from . import data as D
from .config import SessionConfig
from .metrics import confusion, from_confusion
from .models import DATASETS, build_split


def pooled(cfg: SessionConfig):
    parts = [D.client_shard(cfg, k) for k in range(1, cfg.num_clients + 1)]
    return tuple(np.concatenate([p[i] for p in parts]) for i in range(4))


def train_centralized(cfg: SessionConfig) -> dict:
    Xtr, ytr, Xte, yte = pooled(cfg)
    spec = DATASETS[cfg.dataset]
    model = build_split(cfg.dataset, cfg.cut, cfg.mode, cfg.seed).full
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loader = D.train_loader(Xtr, ytr, cfg.batch_size, cfg.seed)
    tl = D.test_loader(Xte, yte)
    hist, t0 = [], time.time()
    for ep in range(1, cfg.rounds * cfg.local_epochs + 1):
        model.train()
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(model(x), y).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            pred = np.concatenate([model(x).argmax(1).numpy() for x, _ in tl])
        m = from_confusion(confusion(yte, pred, spec["n_classes"]))
        hist.append({"round": ep, "acc": m["acc"], "f1": m["f1"], "recall": m["recall"],
                     "elapsed": time.time() - t0})
    # communication: every client uploads its raw training set once (float32 features + int64 labels)
    raw = Xtr.size * 4 + ytr.size * 8
    return {"history": hist, "bytes": raw, "model": model}
