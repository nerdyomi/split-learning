# Code walkthrough: read the code in this order

The system (`sl/`) is about 2,000 lines of Python plus one HTML file. Read it in the order below. After
steps 1–4 you understand the algorithm; after 5–7 you understand the system.

## 1. The model and the cut: [sl/models.py](../sl/models.py)

* [`mnist_blocks`](../sl/models.py#L23) / [`nslkdd_blocks`](../sl/models.py#L32): each model is a list of *named blocks*.
* [`build_split`](../sl/models.py#L78): **the cut.** It builds the full model from a seed and slices the blocks into
  `front` (client), `middle` (server) and `tail` (client, U-shaped only). Everyone builds from the same seed, so
  everyone starts from the same weights.
* [`describe_split`](../sl/models.py#L128): the parameter, MAC and activation sizes shown on the dashboard.

## 2. The client's training step (the heart of split learning): [sl/client.py `_step`](../sl/client.py#L174)

```python
a = self.sm.front(x)                                   # forward to the cut
ch.send("ACT", {}, {"a": a.detach(), "y": y})          # smashed data (+labels) → server
g = ch.recv("GRAD").t["g"]                             # ∂L/∂a ← server
a.backward(g)                                          # finish backprop locally (chain rule)
self.opt.step()                                        # update client weights only
```

The U-shaped branch adds one round trip: the server returns `b`, the client computes the loss with its own
labels, and sends `∂L/∂b` back. The NoPeek branch adds `α·dCor(x, a)` to the client loss.

## 3. The server's side of the same step: [sl/server.py `_serve_train_batch`](../sl/server.py#L238)

```python
a = m.t["a"].requires_grad_(True)     # treat received activations as a leaf that needs a gradient
out = self.server_model(a)
loss = F.cross_entropy(out, y)
self.opt.zero_grad(); loss.backward(); self.opt.step()
ch.send("GRAD", {"loss": loss}, {"g": a.grad})       # a.grad = ∂L/∂a
```

`requires_grad_(True)` makes autograd compute ∂L/∂a. That tensor is the only thing sent back.

## 4. Why it is exactly right: [tests/test_equivalence.py](../tests/test_equivalence.py) and [sl/verify.py](../sl/verify.py)

The test trains with split learning over TCP, reassembles the full weights (server part plus relayed client part),
trains the same model centrally on the same batches, and asserts they are equal. Run it with
`python -m pytest tests -q -s -k equivalence`.

## 5. The wire: [sl/protocol.py](../sl/protocol.py)

* [`encode`](../sl/protocol.py#L87) / [`decode`](../sl/protocol.py#L112): a frame is magic, lengths, a JSON header and raw bytes. No pickle.
* [`category`](../sl/protocol.py#L66): which traffic bucket each tensor belongs to (activations, gradients, labels, ...).
* [`Channel`](../sl/protocol.py#L149): a socket wrapper. `send` / `recv(expect=...)` count every byte.
* [`average_states`](../sl/protocol.py#L250): FedAvg. [`update_norms`](../sl/protocol.py#L256): the weight-update chart.

## 6. The client program: [sl/client.py](../sl/client.py)

* [`run`](../sl/client.py#L76): the reconnect loop. Connection errors mean wait and retry. `Rejected` means stop.
* [`_session`](../sl/client.py#L97): HELLO → WELCOME(config) → load own shard → READY → command loop
  (TRAIN / EVAL / SHUTDOWN).
* [`_setup`](../sl/client.py#L127): loads **only its own shard**, builds **only its own model part**, and keeps the optimizer across reconnects.
* [`_train`](../sl/client.py#L141): loads the relayed or averaged weights, runs local epochs, returns its weights in TURN_DONE.
* [`_eval`](../sl/client.py#L211): local test set, forward through the server, replies with a confusion matrix.

## 7. The server program: [sl/server.py](../sl/server.py)

* [`_handshake`](../sl/server.py#L173): PING (network check) or HELLO; validates the version and id; sends the config; registers the client;
  replaces a stale connection on reconnect.
* [`_round`](../sl/server.py#L343): **one round.** Sequential: each client in turn, relaying `client_global`. Parallel: threads per
  client, then FedAvg. Then evaluation, the history record, the checkpoint, and the optional attack.
* [`_train_turn`](../sl/server.py#L263): one client's turn. It serves ACT messages until TURN_DONE. It also keeps the first
  activations of the turn (what a curious server would store).
* [`_safe`](../sl/server.py#L229) / [`_drop`](../sl/server.py#L223): **fault tolerance.** Any network error drops that client, and the round continues.
* [`_checkpoint`](../sl/server.py#L430) / [`_load_checkpoint`](../sl/server.py#L441): resume after a server crash.
* [`_invert`](../sl/server.py#L490): the honest-but-curious server's reconstruction attack, run in the background.
* [`snapshot`](../sl/server.py#L467) + [`_DashboardHandler`](../sl/server.py#L542): the JSON behind the dashboard.

## 8. Data ownership: [sl/data.py](../sl/data.py)

* [`partition`](../sl/data.py#L115): IID or Dirichlet non-IID split of indices.
* [`client_shard`](../sl/data.py#L139): what client *k* owns. It is deterministic, so no coordination is needed.

## 9. Privacy: [sl/privacy.py](../sl/privacy.py)

* [`invert`](../sl/privacy.py#L60): feature inversion, min ‖f_c(x') − a‖² + λ·TV(x').
* [`label_leakage`](../sl/privacy.py#L145): spherical k-means on gradients, mapped to classes.
* [`distance_correlation`](../sl/privacy.py#L42): the NoPeek regulariser.

## 10. Experiments: [scripts/run_experiments.py](../scripts/run_experiments.py)

Each `exp_*` function runs real sessions via [`run_local`](../sl/session.py) and writes figures, CSV tables and a section of
`results/RESULTS.md`.

---

## Exercises to make it yours (30 minutes, recommended before the viva)

1. Run `python -m sl.server --cut fc1 ...` and then `--cut conv1`. Watch the "smashed data" size and the traffic change.
2. Put `print(a.shape, g.shape)` in `client._step` and check they match (the gradient has the activation's shape).
3. In `server._serve_train_batch`, temporarily remove `.requires_grad_(True)`. Training breaks (`a.grad` is None).
   This shows why that line matters. Undo it afterwards.
4. Change the relay in `_round` so the server always sends the *initial* weights. The equivalence test fails, which proves
   the test really detects mistakes. Undo it afterwards.
5. Kill a client mid-round and read the server log: `DROPPED`, then `joined` again.
