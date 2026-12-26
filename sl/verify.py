"""Equivalence check shared by the tests and the experiment report.

Split learning with ONE client must reproduce ordinary training exactly:
same initial weights, same batches, same optimiser -> same final weights.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from . import data as D
from .config import SessionConfig
from .models import build_split
from .session import run_local


def centralized_reference(cfg: SessionConfig) -> dict:
    Xtr, ytr, _, _ = D.client_shard(cfg, 1)
    full = build_split(cfg.dataset, cfg.cut, cfg.mode, cfg.seed).full     # identical init
    opt = torch.optim.Adam(full.parameters(), lr=cfg.lr)
    loader = D.train_loader(Xtr, ytr, cfg.batch_size, D.loader_seed(cfg, 1))  # identical batch order
    for _ in range(cfg.rounds * cfg.local_epochs):
        for x, y in loader:
            opt.zero_grad()
            F.cross_entropy(full(x), y).backward()
            opt.step()
    return {k: v.detach().clone() for k, v in full.state_dict().items()}


def split_weights(server) -> dict:
    """Reassemble the full model's weights from the server part and the client part."""
    w = dict(server.server_model.state_dict())
    for k, v in server.client_global.items():
        w[k.split(".", 1)[1]] = v                # 'front.conv1.0.weight' -> 'conv1.0.weight'
    return w


def max_weight_difference(cfg: SessionConfig) -> float:
    server, _ = run_local(cfg)
    if server.client_errors:
        raise RuntimeError(server.client_errors)
    a, b = split_weights(server), centralized_reference(cfg)
    assert set(a) == set(b), (sorted(a), sorted(b))
    return max(float((a[k] - b[k]).abs().max()) for k in a)
