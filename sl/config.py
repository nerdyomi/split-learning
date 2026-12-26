"""Session configuration shared by the server and every client.

The server is the single source of truth: it is started with a SessionConfig,
and sends it to each client in the WELCOME message. Clients therefore only
need to know the server address and their own client id.
"""
from __future__ import annotations

import os
from dataclasses import asdict, dataclass, fields

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.environ.get("SL_DATA_DIR", os.path.join(PROJECT_ROOT, "data"))
RUNS_DIR = os.path.join(PROJECT_ROOT, "runs")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

PROTOCOL_VERSION = 1

MODES = ("vanilla", "ushaped", "splitfed", "fedavg")
SEQUENTIAL_MODES = ("vanilla", "ushaped")      # one client at a time, weights relayed
PARALLEL_MODES = ("splitfed", "fedavg")        # all clients at once, weights averaged


@dataclass
class SessionConfig:
    # --- what is trained -------------------------------------------------
    mode: str = "vanilla"          # vanilla | ushaped | splitfed | fedavg
    dataset: str = "mnist"         # mnist | nslkdd
    cut: str = "auto"              # name of the last client-side block (see models.py)
    # --- federation -------------------------------------------------------
    num_clients: int = 2           # clients the server waits for before round 1
    rounds: int = 5
    local_epochs: int = 1          # passes over the local data per client turn
    # --- optimisation ------------------------------------------------------
    batch_size: int = 64
    lr: float = 1e-3
    seed: int = 0
    # --- simulated data ownership -----------------------------------------
    partition: str = "iid"         # iid | dirichlet (non-IID label skew)
    alpha: float = 0.5             # Dirichlet concentration (smaller = more skewed)
    max_train_per_client: int = 3000   # 0 = use the whole shard
    max_test_per_client: int = 1000
    # --- communication / privacy options ----------------------------------
    compress: bool = False         # send activations & gradients as float16
    noise_std: float = 0.0         # Gaussian noise added to activations before sending
    nopeek: float = 0.0            # weight of the NoPeek distance-correlation loss

    def __post_init__(self):
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.dataset not in ("mnist", "nslkdd"):
            raise ValueError(f"unknown dataset {self.dataset!r}")
        if self.cut == "auto":
            from .models import DATASETS
            self.cut = DATASETS[self.dataset]["default_cut"]

    @property
    def sequential(self) -> bool:
        return self.mode in SEQUENTIAL_MODES

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "SessionConfig":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def short(self) -> str:
        return f"{self.mode}-{self.dataset}-{self.cut}"
