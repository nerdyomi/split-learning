"""Models as ordered lists of named blocks, and how to cut them.

A model is a list of (name, module) blocks. A cut is the name of the LAST
block that stays on the client:

  vanilla / splitfed :  client = blocks[..cut]          server = blocks[cut+1..]
  ushaped            :  client = blocks[..cut] + last   server = blocks[cut+1..-1]
  fedavg             :  client = all blocks             server = nothing

Both sides build the full model from the same seed and keep only their own
part, so the split model starts from exactly the same weights as a
centralised model would (this is what makes the equivalence test possible).
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass

import torch
import torch.nn as nn


def mnist_blocks():
    return [
        ("conv1", nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))),   # -> 16x14x14
        ("conv2", nn.Sequential(nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))),  # -> 32x7x7
        ("fc1", nn.Sequential(nn.Flatten(), nn.Linear(32 * 7 * 7, 128), nn.ReLU())),            # -> 128
        ("fc2", nn.Linear(128, 10)),                                                            # -> 10 logits
    ]


def nslkdd_blocks(in_dim=122, n_classes=5):
    return [
        ("h1", nn.Sequential(nn.Linear(in_dim, 128), nn.ReLU())),
        ("h2", nn.Sequential(nn.Linear(128, 64), nn.ReLU())),
        ("h3", nn.Sequential(nn.Linear(64, 32), nn.ReLU())),
        ("out", nn.Linear(32, n_classes)),
    ]


DATASETS = {
    "mnist": {
        "blocks": mnist_blocks,
        "input_shape": (1, 28, 28),
        "n_classes": 10,
        "class_names": [str(i) for i in range(10)],
        "cuts": ["conv1", "conv2", "fc1"],
        "default_cut": "conv2",
        "is_image": True,
    },
    "nslkdd": {
        "blocks": nslkdd_blocks,
        "input_shape": (122,),
        "n_classes": 5,
        "class_names": ["Normal", "DoS", "Probe", "R2L", "U2R"],
        "cuts": ["h1", "h2", "h3"],
        "default_cut": "h2",
        "is_image": False,
    },
}


@dataclass
class SplitModel:
    front: nn.Sequential          # client-side bottom (sees raw data)
    middle: nn.Sequential         # server-side part (sees only activations)
    tail: nn.Sequential | None    # client-side top, only in U-shaped mode (sees labels)
    full: nn.Sequential           # the whole network (shares modules with the parts)

    def client_modules(self) -> nn.ModuleDict:
        """Everything the client owns, as one module so state_dict keys are unique."""
        d = OrderedDict(front=self.front)
        if self.tail is not None:
            d["tail"] = self.tail
        return nn.ModuleDict(d)


def build_split(dataset: str, cut: str, mode: str, seed: int = 0) -> SplitModel:
    spec = DATASETS[dataset]
    torch.manual_seed(seed)
    blocks = spec["blocks"]()
    names = [n for n, _ in blocks]
    if cut not in spec["cuts"]:
        raise ValueError(f"cut {cut!r} not valid for {dataset}; choose from {spec['cuts']}")
    k = names.index(cut) + 1

    full = nn.Sequential(OrderedDict(blocks))
    if mode == "fedavg":
        front, middle, tail = blocks, [], None
    elif mode == "ushaped":
        if k >= len(blocks) - 1:
            raise ValueError(f"U-shaped mode needs at least one server block between "
                             f"cut {cut!r} and the output layer; use an earlier cut")
        front, middle, tail = blocks[:k], blocks[k:-1], blocks[-1:]
    else:
        front, middle, tail = blocks[:k], blocks[k:], None

    seq = lambda bs: nn.Sequential(OrderedDict(bs))
    return SplitModel(seq(front), seq(middle), seq(tail) if tail is not None else None, full)


# ------------------------------------------------------------- introspection

def n_params(module: nn.Module | None) -> int:
    return 0 if module is None else sum(p.numel() for p in module.parameters())


def count_macs(module: nn.Module, x: torch.Tensor) -> tuple[int, torch.Tensor]:
    """Multiply-accumulate operations for ONE sample through `module`."""
    total = 0

    def hook(m, inp, out):
        nonlocal total
        if isinstance(m, nn.Conv2d):
            k = m.kernel_size[0] * m.kernel_size[1] * m.in_channels // m.groups
            total += out[0].numel() * k
        elif isinstance(m, nn.Linear):
            total += m.in_features * m.out_features

    hs = [m.register_forward_hook(hook) for m in module.modules() if isinstance(m, (nn.Conv2d, nn.Linear))]
    with torch.no_grad():
        y = module(x[:1])
    for h in hs:
        h.remove()
    return total, y


def describe_split(sm: SplitModel, dataset: str) -> dict:
    """Parameter / compute / activation size per side; used by dashboard and reports."""
    x = torch.zeros(1, *DATASETS[dataset]["input_shape"])
    macs_front, a = count_macs(sm.front, x)
    macs_mid, b = count_macs(sm.middle, a) if len(sm.middle) else (0, a)
    macs_tail = count_macs(sm.tail, b)[0] if sm.tail is not None else 0

    def layers(seq):
        return [] if seq is None else [{"name": n, "params": n_params(m), "repr": _short_repr(m)}
                                       for n, m in seq.named_children()]

    return {
        "client_layers": layers(sm.front),
        "server_layers": layers(sm.middle),
        "tail_layers": layers(sm.tail),
        "client_params": n_params(sm.front) + n_params(sm.tail),
        "server_params": n_params(sm.middle),
        "client_macs": macs_front + macs_tail,
        "server_macs": macs_mid,
        "activation_shape": list(a.shape[1:]),
        "activation_size": int(a[0].numel()),
        "input_size": int(x[0].numel()),
    }


def _short_repr(m: nn.Module) -> str:
    parts = []
    for sub in (m.children() if len(list(m.children())) else [m]):
        if isinstance(sub, nn.Conv2d):
            parts.append(f"Conv{sub.in_channels}->{sub.out_channels} k{sub.kernel_size[0]}")
        elif isinstance(sub, nn.Linear):
            parts.append(f"Linear {sub.in_features}->{sub.out_features}")
        elif isinstance(sub, nn.MaxPool2d):
            parts.append("MaxPool2")
        elif isinstance(sub, nn.ReLU):
            parts.append("ReLU")
        elif isinstance(sub, nn.Flatten):
            parts.append("Flatten")
        else:
            parts.append(type(sub).__name__)
    return " · ".join(parts)
