"""Privacy: what a curious server can learn, and two defences.

Attacks (run by an honest-but-curious server, i.e. it follows the protocol
but tries to learn from the messages it legitimately receives)

  1. Input reconstruction (feature inversion / "model inversion").
     The server sees the smashed data a = f_client(x). Because the server
     RELAYS client-side weights between clients (sequential SL) or AVERAGES
     them (SplitFed), it also knows f_client. It optimises a dummy input x'
     so that f_client(x') ~ a.   Threat model: white-box client model.

  2. Label leakage from gradients (U-shaped mode).
     In U-shaped SL the client keeps the labels, but it sends back
     g = dL/d(server output). For cross-entropy, g = W^T (softmax - onehot),
     so gradients of the same class point in similar directions. The server
     clusters g with k-means and checks how well clusters match classes.

Defences (applied on the client before anything leaves the machine)

  * Gaussian noise on activations:  a_sent = a + N(0, sigma^2)
  * NoPeek (Vepakomma et al., 2020): add  alpha * dCor(x, a)  to the client's
    loss, which trains the client layers to produce activations that are
    statistically less dependent on the raw input.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

# ---------------------------------------------------------------- NoPeek


def _pairwise_dist(x: torch.Tensor) -> torch.Tensor:
    sq = (x * x).sum(1)
    d2 = (sq[:, None] + sq[None, :] - 2.0 * x @ x.t()).clamp_min(0.0)
    return torch.sqrt(d2 + 1e-10)


def distance_correlation(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Sample distance correlation dCor(X, Z) in [0, 1] (Szekely et al., 2007)."""
    x, z = x.flatten(1), z.flatten(1)
    a, b = _pairwise_dist(x), _pairwise_dist(z)
    A = a - a.mean(0, keepdim=True) - a.mean(1, keepdim=True) + a.mean()
    B = b - b.mean(0, keepdim=True) - b.mean(1, keepdim=True) + b.mean()
    dcov_xz = (A * B).mean().clamp_min(0.0)
    dvar = ((A * A).mean() * (B * B).mean()).sqrt().clamp_min(1e-12)
    return torch.sqrt(dcov_xz / dvar + 1e-12)


# ------------------------------------------------------- input reconstruction


def total_variation(x: torch.Tensor) -> torch.Tensor:
    return (x[..., 1:, :] - x[..., :-1, :]).abs().mean() + (x[..., :, 1:] - x[..., :, :-1]).abs().mean()


def invert(front: torch.nn.Module, target: torch.Tensor, input_shape, image: bool = True,
           steps: int = 400, lr: float = 0.1, tv: float = 0.02, seed: int = 0) -> torch.Tensor:
    """Find x' with front(x') ~ target. For images x' = sigmoid(z) keeps pixels in [0,1]."""
    front = front.eval()
    for p in front.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(seed)
    z = (torch.randn(target.shape[0], *input_shape, generator=g) * 0.1).requires_grad_(True)
    opt = torch.optim.Adam([z], lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        x = torch.sigmoid(z) if image else z
        loss = F.mse_loss(front(x), target)
        if image and tv > 0:
            loss = loss + tv * total_variation(x)
        loss.backward()
        opt.step()
    for p in front.parameters():
        p.requires_grad_(True)
    with torch.no_grad():
        return torch.sigmoid(z) if image else z.detach()


def psnr(x: torch.Tensor, ref: torch.Tensor) -> float:
    """Peak signal-to-noise ratio for images in [0,1]; higher = better reconstruction."""
    mse = float(F.mse_loss(x, ref))
    return 99.0 if mse == 0 else 10 * math.log10(1.0 / mse)


def ssim(x: torch.Tensor, ref: torch.Tensor) -> float:
    """Mean SSIM (single scale, 7x7 uniform window) for batches of 1-channel images."""
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    k = torch.ones(1, 1, 7, 7) / 49.0
    mu_x, mu_y = F.conv2d(x, k), F.conv2d(ref, k)
    sxx = F.conv2d(x * x, k) - mu_x ** 2
    syy = F.conv2d(ref * ref, k) - mu_y ** 2
    sxy = F.conv2d(x * ref, k) - mu_x * mu_y
    s = ((2 * mu_x * mu_y + c1) * (2 * sxy + c2)) / ((mu_x ** 2 + mu_y ** 2 + c1) * (sxx + syy + c2))
    return float(s.mean())


# ------------------------------------------------------------ label leakage


def kmeans_cosine(x: torch.Tensor, k: int, iters: int = 50, seed: int = 0) -> torch.Tensor:
    """k-means on L2-normalised vectors (spherical k-means) with k-means++ init."""
    x = F.normalize(x.flatten(1).float(), dim=1)
    g = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    centers = [x[torch.randint(n, (1,), generator=g)].squeeze(0)]
    for _ in range(1, k):
        d = 1 - (x @ torch.stack(centers).t()).max(1).values
        p = (d.clamp_min(0) ** 2)
        p = p / p.sum() if p.sum() > 0 else torch.full_like(p, 1.0 / n)
        centers.append(x[torch.multinomial(p, 1, generator=g)].squeeze(0))
    c = torch.stack(centers)
    for _ in range(iters):
        assign = (x @ c.t()).argmax(1)
        for j in range(k):
            m = assign == j
            if m.any():
                c[j] = F.normalize(x[m].mean(0), dim=0)
    return (x @ c.t()).argmax(1)


def cluster_label_accuracy(assign: np.ndarray, labels: np.ndarray, k: int) -> float:
    """Accuracy after mapping clusters to classes one-to-one (greedy matching).

    Greedy matching can only under-estimate the optimal (Hungarian) mapping,
    so the reported leakage is a conservative lower bound.
    """
    C = np.zeros((k, k), dtype=np.int64)
    for a, l in zip(assign, labels):
        C[a, l] += 1
    correct, used_r, used_c = 0, set(), set()
    for idx in np.argsort(-C, axis=None):
        r, c = divmod(int(idx), k)
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        correct += C[r, c]
    return correct / max(len(labels), 1)


def label_leakage(grads: torch.Tensor, labels: np.ndarray, n_classes: int, seed: int = 0) -> float:
    assign = kmeans_cosine(grads, n_classes, seed=seed).numpy()
    return cluster_label_accuracy(assign, np.asarray(labels), n_classes)
