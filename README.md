# Split Learning: a real distributed implementation

**CSE711 Advanced Machine Learning, final project**

A working split learning system in which a **server** and several **clients** run as separate programs, on
separate machines, and train one neural network together over TCP **without the clients' raw data ever
leaving them**. It includes three split-learning variants, a FedAvg baseline, a live dashboard, fault
tolerance, checkpoint/resume, a curious-server privacy attack with defences, and a reproducible
experiment suite.

```
   Client (hospital / bank / ISP)                         Server (compute provider)
 ┌─────────────────────────────────┐                ┌──────────────────────────────┐
 │ private x ─► layers ≤ cut ─► a ─┼── activations ─►│ layers > cut ─► loss          │
 │ update own weights ◄── ∂L/∂a ◄──┼─── gradient ────┼─ backprop, update own weights │
 └─────────────────────────────────┘                └──────────────────────────────┘
```

## What makes it a real system, not a notebook

| | |
|---|---|
| **Real networking** | Server and clients are separate processes over TCP, on one laptop or several. |
| **Correctness proof** | Split training gives **bit-identical** weights to centralised training (max difference 0.0) in every mode and cut, on both datasets ([test](tests/test_equivalence.py)). |
| **4 training modes** | `vanilla` (Gupta & Raskar), `ushaped` (labels never leave the client), `splitfed` (parallel + FedAvg, Thapa et al.), `fedavg` baseline. |
| **Measured communication** | A custom framed protocol (JSON header + raw tensor bytes, no pickle). Every byte is counted by type. Optional float16 compression. |
| **Live dashboard** | Topology, model split, loss per batch per client, accuracy, traffic, weight-update norms, the activations the server sees, and the attack results. |
| **Fault tolerance** | Clients can crash, rejoin or join late. The server drops silent clients and keeps training. `--resume` from checkpoints. |
| **Privacy analysis** | A curious-server input-reconstruction attack (live on the dashboard), label leakage from gradients, and noise / NoPeek defences. |
| **Two datasets** | MNIST (visual) and NSL-KDD network intrusion detection (a real-world multi-organisation use case). |
| **Experiments** | One command regenerates every figure and table in [results/](results/RESULTS.md). |

## Quick start (one laptop)

```bash
pip install -r requirements.txt
python -m pytest tests -q                     # 18 tests, including the equivalence proof

python scripts/demo_local.py                  # server + 2 clients in separate windows, opens the dashboard
python scripts/demo_local.py --clients 3 --mode splitfed --curious --cut conv1
```

Or start each program yourself, in separate terminals:

```bash
python -m sl.server --mode vanilla --dataset mnist --clients 2 --rounds 5    # dashboard: http://localhost:8000
python -m sl.client --host 127.0.0.1 --id 1
python -m sl.client --host 127.0.0.1 --id 2
```

## Two-laptop demo

1. Both laptops: clone the repo and run `pip install -r requirements.txt` (the datasets are in `data/`).
2. Server laptop: open the firewall once (Administrator PowerShell):
   `powershell -ExecutionPolicy Bypass -File scripts\open_firewall.ps1`
3. Server laptop: `python -m sl.server --clients 2 --rounds 6 --curious`. It prints its IP address.
4. Client laptop: `python -m sl.check --host <server-ip>` (connectivity and bandwidth), then
   `python -m sl.client --host <server-ip> --id 2`
5. Server laptop (second terminal): `python -m sl.client --host 127.0.0.1 --id 1`

The full presenter script, with what to say and fallbacks, is in [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md).

## Modes

| mode | client keeps | server keeps | server receives | clients train |
|---|---|---|---|---|
| `vanilla` | layers up to `--cut` | the rest (incl. loss) | activations + labels | one at a time, weights relayed |
| `ushaped` | layers up to `--cut` **and** the output layer | the middle | activations + ∂L/∂output | one at a time, weights relayed |
| `splitfed` | layers up to `--cut` | the rest | activations + labels | in parallel, client halves FedAvg'd |
| `fedavg` | the whole model | nothing (aggregator) | weights | in parallel |

Cuts: MNIST `conv1 | conv2 | fc1` (default `conv2`); NSL-KDD `h1 | h2 | h3` (default `h2`).

## Main options (`python -m sl.server --help`)

| option | meaning |
|---|---|
| `--mode`, `--dataset`, `--cut` | what is trained and where it is split |
| `--clients N`, `--rounds R`, `--epochs E` | federation size, rounds, local epochs per turn |
| `--partition dirichlet --alpha 0.3` | non-IID clients (label skew) |
| `--max-train`, `--max-test` | samples per client (0 = whole shard) |
| `--compress` | float16 activations and gradients on the wire |
| `--noise σ`, `--nopeek α` | privacy defences applied by the clients |
| `--curious` | the server runs the input-reconstruction attack after each round |
| `--resume runs/<run>/checkpoint.pt` | continue after a crash |
| client `--throttle s` | sleep per batch so a live demo is watchable |
| client `--crash-after N` | drop the connection after N batches, to demo fault tolerance |

## Experiments

```bash
python scripts/run_experiments.py           # full suite, about 15 min on a laptop CPU
python scripts/run_experiments.py --quick   # about 1.5 min sanity run
```

| | question |
|---|---|
| E0 | Does split learning reproduce centralised training exactly? |
| E1 | Centralised vs FedAvg vs SL vanilla vs U-shaped vs SplitFed: accuracy, measured traffic by type, time |
| E2 | Where to cut: client compute vs traffic vs reconstruction leakage |
| E3 | IID vs non-IID clients |
| E4 | Number of clients: sequential SL vs parallel SplitFed |
| E5 | Defences (noise, NoPeek): privacy-utility trade-off |
| E6 | Label leakage from gradients in U-shaped SL |
| E7 | NSL-KDD intrusion detection (per-class recall, confusion matrix) |
| E8 | float16 compression |
| E9 | Analytic communication model vs measurements: when is SL cheaper than FL? |

Results, figures and tables: [results/RESULTS.md](results/RESULTS.md).

## Project layout

```
sl/                 the system (see docs/ARCHITECTURE.md)
  server.py         coordinator, batch serving, eval, checkpoints, fault tolerance, attack, dashboard
  client.py         data owner: handshake, local shard, train/eval loops, reconnect
  protocol.py       wire format + byte accounting + FedAvg / update-norm helpers
  models.py         models as named blocks, the cut, parameter/MAC counting
  data.py           MNIST, NSL-KDD, IID / Dirichlet partitioning
  privacy.py        inversion attack, label-leakage attack, NoPeek, PSNR/SSIM
  session.py        server + N clients in one process (tests / experiments)
  check.py          network check before a demo
  dashboard/        live dashboard (single HTML file, no external dependencies)
scripts/            demo launcher, experiment runner, firewall helper
tests/              equivalence proof, protocol, system/fault-tolerance tests
docs/               ARCHITECTURE, WALKTHROUGH, DEMO_SCRIPT, VIVA_QA, PAPER_NOTES
data/               MNIST (idx.gz) and NSL-KDD (KDDTrain+/KDDTest+)
results/            generated figures, tables, RESULTS.md
```

## Documentation

* [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md): design, protocol, message sequence diagrams, concurrency, fault tolerance, threat model
* [docs/WALKTHROUGH.md](docs/WALKTHROUGH.md): read the code in this order, with exercises
* [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): the live demo, step by step
* [docs/VIVA_QA.md](docs/VIVA_QA.md): expected questions with answers
* [docs/PAPER_NOTES.md](docs/PAPER_NOTES.md): material for the report: motivation, method, results, references

## Limitations

Plain TCP (no TLS or client authentication). In the relay design the server sees the client-side weights. The
defences are noise and NoPeek (no differential privacy). Single-machine experiments understate network latency.
See the threat model in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#9-threat-model-and-honest-limitations).
