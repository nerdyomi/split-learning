# Architecture

## 1. The idea in one paragraph

A neural network is cut into two (or three) consecutive parts. The **client** (data owner) runs the
first layers on its private data and sends only the output of the cut layer (the *activations*, also
called *smashed data*) to the **server**. The server runs the remaining layers, computes the loss,
back-propagates down to the cut, and sends back only the **gradient of the loss with respect to the
activations**. The client finishes back-propagation through its own layers. Both sides update only
their own weights. Raw data never leaves the client; the server never has the client's half of the
model in order to train it.

Mathematically this is ordinary back-propagation, because of the chain rule:

```
L = loss(f_s(f_c(x; θc); θs), y)

∂L/∂θs = computed entirely on the server
∂L/∂θc = (∂L/∂a) · (∂a/∂θc)        with a = f_c(x; θc)
          └─ sent by server ─┘ └─ computed on client ─┘
```

So split training gives **exactly** the same result as training the whole model in one place.
`tests/test_equivalence.py` checks this: the weights match bit for bit.

## 2. Components

```
┌──────────────────────── sl/ ───────────────────────────────────────────────────────┐
│ config.py    SessionConfig: mode, dataset, cut, rounds, ... (server → clients)     │
│ models.py    models as named blocks; build_split() cuts them; param/MAC counting   │
│ data.py      MNIST + NSL-KDD loaders; IID / Dirichlet partition = data ownership   │
│ protocol.py  framed TCP messages (JSON header + raw tensor bytes), byte accounting │
│ server.py    SplitServer: accept/handshake, rounds, batches, eval, checkpoints,    │
│              fault tolerance, curious-server attack, HTTP dashboard                │
│ client.py    SplitClient: handshake, local shard, train/eval loops, reconnect      │
│ privacy.py   inversion attack, label-leakage attack, NoPeek dCor, PSNR/SSIM        │
│ metrics.py   accuracy / macro-F1 from summed confusion matrices                    │
│ session.py   run server + N clients in one process over 127.0.0.1 (tests, expts)   │
│ baselines.py centralised training baseline                                         │
│ verify.py    the split == centralised equivalence check                            │
│ check.py     network check (reachability, RTT, throughput)                         │
│ dashboard/   index.html: live dashboard (plain JS, polls /api/state)               │
└────────────────────────────────────────────────────────────────────────────────────┘
```

## 3. Model split

Models are lists of named blocks; `--cut` names the **last block kept on the client**.

MNIST CNN (206,922 parameters):

| block | layers | output shape | params |
|---|---|---|---|
| conv1 | Conv 1→16, 3×3 · ReLU · MaxPool 2 | 16×14×14 = 3,136 | 160 |
| conv2 | Conv 16→32, 3×3 · ReLU · MaxPool 2 | 32×7×7 = 1,568 | 4,640 |
| fc1 | Flatten · Linear 1568→128 · ReLU | 128 | 200,832 |
| fc2 | Linear 128→10 | 10 logits | 1,290 |

NSL-KDD MLP: h1 (122→128), h2 (128→64), h3 (64→32), out (32→5).

| mode | client holds | server holds | server sees labels? |
|---|---|---|---|
| vanilla | blocks ≤ cut | blocks > cut (incl. output + loss) | yes |
| ushaped | blocks ≤ cut **and** the output block | blocks between | **no** |
| splitfed | blocks ≤ cut | blocks > cut | yes |
| fedavg (baseline) | everything | nothing (averages weights) | no |

Both sides build the *whole* model from the shared seed and keep only their part, so the split model
starts from exactly the same weights a centralised model would.

## 4. Wire protocol (`sl/protocol.py`)

Every message is one frame:

```
magic "SL\0\1" (4 B) | header_len uint32 | payload_len uint64 | header JSON | payload bytes
```

The JSON header names the message type, carries small metadata (round, loss, ...), and describes
each tensor (`name, dtype, wire dtype, shape, offset, nbytes`). The payload is the raw tensor bytes
concatenated.

* **No pickle.** Decoding only creates numbers, so a malicious peer cannot run code on us
  (`torch.load` / `pickle` on network data allows remote code execution).
* **Measured cost.** Every byte is counted by category: `activations`, `gradients`, `labels`,
  `weights`, `eval`, `control` (headers), `debug`, `diagnostics`.
* **Compression.** With `--compress`, float32 activations and gradients travel as float16 and
  are converted back on arrival, which halves the traffic (experiment E8).
* **TCP_NODELAY** is on, because the protocol is request/response per batch and Nagle's algorithm would add delay.

| type | direction | tensors | purpose |
|---|---|---|---|
| HELLO | C→S | – | client id, hostname, protocol version |
| WELCOME / REJECT | S→C | – | session config (single source of truth) / reason |
| READY | C→S | – | local sample counts, label histogram |
| TRAIN | S→C | client weights | start your turn (relayed / averaged weights) |
| ACT | C→S | a [, y] | activations at the cut (+ labels in vanilla/SplitFed) |
| SRV_OUT | S→C | b | server output (U-shaped training; and eval in all modes) |
| GRAD_OUT | C→S | dL/db | U-shaped only: gradient of the client's loss w.r.t. server output |
| GRAD | S→C | dL/da | gradient at the cut |
| TURN_DONE | C→S | client weights | end of turn |
| EVAL / EVAL_DONE | S→C / C→S | weights / – | evaluate; reply with a confusion matrix |
| DEBUG_REVEAL | C→S | x, y | **demo only** (`--curious`): originals for the dashboard comparison |
| SHUTDOWN | S→C | – | training finished |
| PING/PONG/SPEED | both | dummy | `sl.check` connectivity and bandwidth test |

## 5. Message sequences

### Vanilla (and SplitFed): per training batch

```mermaid
sequenceDiagram
    participant C as Client (data + layers ≤ cut)
    participant S as Server (layers > cut)
    Note over C: a = f_c(x)
    C->>S: ACT(a, y)
    Note over S: out = f_s(a), loss = CE(out, y)<br/>backward → ∂L/∂θs and g = ∂L/∂a<br/>server optimizer step
    S->>C: GRAD(g)
    Note over C: a.backward(g) → ∂L/∂θc<br/>client optimizer step
```

### U-shaped: per training batch (labels never leave the client)

```mermaid
sequenceDiagram
    participant C as Client (front + output head + labels)
    participant S as Server (middle)
    Note over C: a = f_front(x)
    C->>S: ACT(a)
    Note over S: b = f_mid(a)
    S->>C: SRV_OUT(b)
    Note over C: loss = CE(f_head(b), y)<br/>backward → head grads, h = ∂L/∂b
    C->>S: GRAD_OUT(h)
    Note over S: b.backward(h) → ∂L/∂θs, g = ∂L/∂a<br/>server step
    S->>C: GRAD(g)
    Note over C: a.backward(g), client step
```

### One round

```mermaid
sequenceDiagram
    participant S as Server
    participant C1 as Client 1
    participant C2 as Client 2
    rect rgb(235,243,255)
    Note over S,C2: sequential (vanilla / U-shaped): weights relayed C1 → server → C2
    S->>C1: TRAIN(W_client)
    C1-->>S: ACT/GRAD × batches
    C1->>S: TURN_DONE(W1)
    S->>C2: TRAIN(W1)
    C2-->>S: ACT/GRAD × batches
    C2->>S: TURN_DONE(W2)
    end
    rect rgb(255,243,230)
    Note over S,C2: parallel (SplitFed / FedAvg): same start, then FedAvg
    par
    S->>C1: TRAIN(W)
    and
    S->>C2: TRAIN(W)
    end
    C1->>S: TURN_DONE(W1)
    C2->>S: TURN_DONE(W2)
    Note over S: W = (n1·W1 + n2·W2)/(n1+n2)
    end
    S->>C1: EVAL(W)
    S->>C2: EVAL(W)
    C1->>S: EVAL_DONE(confusion)
    C2->>S: EVAL_DONE(confusion)
    Note over S: sum confusions → accuracy, macro-F1<br/>checkpoint
```

## 6. Server concurrency model

* **accept thread**: accepts sockets; one short-lived **handshake thread** per connection
  (HELLO → WELCOME → READY), after which the client is registered as idle.
* **coordinator** (`run()`): runs rounds. Sequential modes talk to one client at a time. Parallel modes
  start one thread per client, and those threads share the server layers through `model_lock`, so each
  batch's forward, backward and optimizer step is atomic (SplitFed-V2 style: one server model, updated by
  whichever client's batch arrives).
* **dashboard thread**: `ThreadingHTTPServer` serving `index.html` and `/api/state` (a JSON snapshot taken
  under `state_lock`).
* **inversion thread** (`--curious`): runs the attack after each round without blocking training.

## 7. Fault tolerance

| failure | what happens |
|---|---|
| client process killed / network drops mid-turn | the server's `recv` fails (or times out after `--timeout` s), the client is marked **disconnected** and the round continues with the others. In sequential mode its partial client weights are discarded (the last good relay weights are kept). |
| client comes back | it reconnects automatically (retries every 2 s), handshakes again with the same id, replaces the old entry, and is included from the next turn. Its model and optimizer persist across reconnects. |
| late joiner | accepted at any time; trains from the next round. |
| server crash | restart with `--resume runs/<run>/checkpoint.pt`. The server layers, optimizer, relayed client weights and history are restored, and training continues at the next round. |
| wrong id / version / garbage | the handshake replies REJECT, or the frame is rejected with ProtocolError (bad magic, oversize frame). |

`tests/test_system.py` crashes a client on purpose mid-training and checks that it rejoins and the run completes.

## 8. Simulated data ownership

Each client process loads the dataset file but **keeps only its own shard**, chosen deterministically
from `(seed, num_clients, client_id)`, so no coordination is needed. Training shards are IID or
non-IID (Dirichlet label skew, `--partition dirichlet --alpha 0.3`). Each client also holds an IID
slice of the test set, so the summed confusion matrix measures global accuracy. In a real deployment
the shard would simply be the organisation's own database.

## 9. Threat model and honest limitations

* **Honest-but-curious server**: it follows the protocol but tries to learn from what it receives.
* In the **relay** design (sequential SL) and in SplitFed, the server *sees the client-side weights*.
  That is what makes the white-box inversion attack realistic here. Mitigations (not implemented):
  peer-to-peer weight passing between clients, or encrypting the relayed weights with a key that only the
  clients share.
* **Vanilla SL leaks labels** to the server by design. **U-shaped SL** hides labels from the channel, but
  the gradients still leak them (experiment E6).
* **No transport encryption**: messages are plaintext TCP. In production you would wrap the socket in TLS
  (`ssl.SSLContext.wrap_socket`, about 10 lines of code), or run over a VPN. This is out of scope for a course project and is stated as future work.
* There is no authentication of clients beyond their id. A real deployment needs mutual TLS or tokens.
* Defences evaluated (E5): Gaussian noise (a gradual trade-off; digits remain recognisable) and NoPeek (α=20
  defeats the optimisation attack for about 1% accuracy; there is no formal guarantee, and a stronger learned-decoder attack is untested).
