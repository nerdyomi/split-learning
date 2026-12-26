# Viva preparation: questions your faculty may ask, with answers

Numbers in brackets refer to experiments in `results/RESULTS.md`.

## A. Fundamentals

**Q1. What is split learning, in one sentence?**
A neural network is cut at a layer. The data owner runs the layers before the cut and sends only the cut-layer
activations. The server runs the rest and sends back only the gradient at the cut. So the model is trained
jointly without raw data ever leaving the client.

**Q2. Why does it work? Isn't the gradient path broken?**
No. It's the chain rule: ∂L/∂θc = (∂L/∂a)·(∂a/∂θc). The server computes ∂L/∂a and sends it. The client
multiplies it by its local Jacobian (that's `a.backward(g)` in `client.py`). Nothing is approximated, which is why
our equivalence test shows a weight difference of exactly 0 [E0].

**Q3. How do you prove your implementation is correct, not just "it trains"?**
`tests/test_equivalence.py`: with one client, the same initialisation, the same batch order and the same optimiser, the
model trained by split learning over TCP ends with *bit-identical* weights to the same model trained centrally.
That's checked for vanilla, U-shaped, SplitFed, FedAvg, every MNIST cut, and NSL-KDD. A wrong gradient, a wrong
cut or a protocol bug would make it fail.

**Q4. What's the difference between split learning and federated learning?**
FL (FedAvg): every client holds and trains the *whole* model locally and sends *weights*. SL: each client holds only
the first layers and exchanges *activations and gradients per batch*. SL puts less compute on the client and the
client never has the full model. FL has fewer, larger messages and parallel clients. In our measurements
[E1, E9], SL traffic grows with the *amount of data*, and FL traffic grows with the *model size*.

**Q5. What is SplitFed?**
Thapa et al. (AAAI 2022). Plain SL is sequential: clients wait for each other. SplitFed lets all clients train in parallel
against the server, then averages the client-side halves with FedAvg after each round. Ours is the variant with one
shared server model, where each batch's forward, backward and optimizer step is atomic under a lock.

**Q6. What is U-shaped split learning, and why?**
In vanilla SL the server needs the labels to compute the loss, so labels leak. In U-shaped SL the client also keeps the
*last* layer: it receives the server's output, computes the loss locally, and sends back dL/d(server output).
The server sees neither the inputs nor the labels. It costs one extra round trip per batch.

**Q7. What does the server actually see?**
In vanilla/SplitFed: activations at the cut plus labels. In U-shaped: activations plus dL/d(server output). In
our relay design it also sees the client-side weights between turns (it forwards them). Never the raw input. The
dashboard panel "What the server receives" shows it live.

## B. Your implementation

**Q8. Is this a simulation?**
No. The server and the clients are separate programs that talk over TCP sockets. In the demo they run on two laptops.
`sl/session.py` runs the same programs in one process over 127.0.0.1 for tests and experiments, using the same
sockets and the same code paths. The only simulated part is *data ownership*: each client process keeps only
its own shard of a public dataset.

**Q9. Why didn't you use PySyft / Flower / gRPC?**
To show we understand every layer. Our protocol is about 200 lines: a length-prefixed frame with a JSON header and
raw tensor bytes. We can explain every byte, and we measure every byte. Frameworks hide exactly what the course
asks us to understand. gRPC would be the production choice.

**Q10. Why not send tensors with pickle or torch.save?**
Unpickling network data lets the sender execute arbitrary code on the receiver. Our decoder only interprets bytes
as numbers of a whitelisted dtype. A malicious peer can send wrong numbers, but it can't take over the machine.

**Q11. Walk me through one training batch in your code.**
Client `_step`: `a = front(x)`, then `send ACT(a, y)`. Server `_serve_train_batch`: `a.requires_grad_()`,
`out = middle(a)`, `loss = CE(out, y)`, `loss.backward()`, `opt.step()`, `send GRAD(a.grad)`.
Client: `a.backward(g)`, `opt.step()`. The `requires_grad_()` on the server side is what makes PyTorch compute
∂L/∂a for us.

**Q12. How are the client weights shared between clients in sequential SL?**
Gupta & Raskar describe two options: peer-to-peer, or through the server. We relay through the server. After
its turn, a client sends its weights in TURN_DONE, and the server forwards them in the next client's TRAIN. It's
simple and NAT-friendly, but it means the server knows the client model. We state this, and our attack uses it.

**Q13. How do you evaluate, given the server has no data?**
After each round every client evaluates on its own local test shard through the split model. The server
serves the forward passes, and the client computes predictions and sends back only a *confusion matrix*. The
server sums the matrices, so global accuracy and macro-F1 are exact.

**Q14. What happens if a client crashes?**
The server's `recv` fails (or the `--timeout` expires), and the client is marked disconnected and skipped. The round
continues. The client auto-reconnects with the same id and trains from the next round. Shown live in the demo,
and tested in `test_client_crash_and_rejoin`. Server crash: restart with `--resume checkpoint.pt`.

**Q15. How do clients agree on the model and settings?**
The server is the single source of truth: it sends the `SessionConfig` in WELCOME. Both sides build the full
model from the same seed and keep only their part, so the initial weights agree without being transmitted.

**Q16. Why measure communication instead of computing it?**
Formulas ignore headers, labels, evaluation traffic and the weight relay. We count every byte at the socket,
split by category. Our analytic model [E9] matches the measurements, which is a cross-check of both.

**Q17. Why do loss values on the dashboard jump between clients?**
In sequential mode each client starts its turn from the previous client's weights, on different data. A
small jump at a hand-over is expected. With non-IID data it's larger, which is the classic weakness [E3].

**Q18. What does the weight-update chart show?**
‖W_after − W_before‖ / ‖W_before‖ for each block in a round. It proves both halves actually learn (client blocks via the
relayed or averaged weights, server blocks directly). The updates shrink as training converges.

## C. Design trade-offs

**Q19. How do you choose the cut layer?** [E2]
Three-way trade-off:
(1) *client compute*: a later cut means more work on the client (conv1: 9%, conv2: 83%, fc1: 99.9% of the MACs);
(2) *communication*: traffic is proportional to the activation size (conv1 3,136 floats per sample, conv2 1,568, fc1 128);
(3) *privacy*: earlier cuts leak more (reconstruction PSNR conv1 > conv2 > fc1).
There's no free lunch. conv2 is our default compromise.

**Q20. When is SL cheaper than FL in communication?** [E9]
Per round, SL ≈ K·n·2|a|·4 B (it grows with the data), and FL ≈ K·2·|θ|·4 B (it grows with the model). SL wins with big models,
few samples per client and small activations. FL wins for small models and lots of data. On our small CNN, FedAvg
uses less traffic. For a modern model with millions of parameters, SL would win.

**Q21. Why is FedAvg accuracy lower in early rounds?**
FedAvg averages models trained separately for a whole local epoch. Averaging diverged models is less efficient per round
than SL, which updates one consistent model after every batch. With non-IID data the gap grows [E3].

**Q22. Sequential vs parallel: what scales?** [E4]
Vanilla SL's time per round is roughly constant in the number of clients (the same total data passes through one at a time).
SplitFed runs clients concurrently. On one laptop the speed-up is limited by the shared CPU. On separate
machines the client computation is truly parallel and only the server part is serialised.

**Q23. Why float16 compression?** [E8]
It halves activation and gradient traffic with no measurable accuracy loss. It's an easy real-world optimisation.

## D. Privacy and security

**Q24. Is split learning private?**
Not by itself. It's *structurally* private: raw data isn't sent. But activations carry information about the input. We
demonstrate a reconstruction attack: at the conv1 cut the server recovers the digits almost perfectly [E2, dashboard].

**Q25. Explain your reconstruction attack.**
Threat model: honest-but-curious server, which follows the protocol. It has the activations a, and it knows f_c because it
relays the client weights. It solves min over x' of ‖f_c(x') − a‖² + λ·TV(x'), with x' = sigmoid(z) to keep pixels in [0,1], using
Adam. This is feature inversion (He et al., ACSAC 2019; Mahendran & Vedaldi, 2015). We measure PSNR and SSIM against the
true images.

**Q26. What if the server did NOT know the client weights?**
Then the attack is harder but still possible. The server can train an inverse network on public look-alike data, or
hijack training (Pasquini et al., "Unleashing the Tiger", CCS 2021). Using peer-to-peer weight passing removes our
white-box assumption. That's future work.

**Q27. Explain label leakage in U-shaped SL.** [E6]
The client sends h = ∂L/∂b. For softmax cross-entropy, ∂L/∂logits = softmax − onehot(y), so h = Wᵀ(p − e_y): samples of
the same class produce gradients pointing in similar directions. The server runs spherical k-means on h with
k = number of classes and maps clusters to classes. It recovers most labels without ever receiving one (Li et al., ICLR 2022).
At initialisation the leakage is essentially 100%, because p ≈ uniform, so h ≈ −Wᵀe_y plus a constant.

**Q28. What defences did you implement and how well do they work?** [E5]
All measured at the most exposed cut (conv1), against the white-box attacker:
(1) **Gaussian noise** on the activations before sending gives a smooth trade-off. σ=0.3: SSIM 0.79 → 0.71 for −1.2% accuracy.
σ=1.0: SSIM 0.60 for −3.7%. The digits stay recognisable even at σ=1.0, so noise alone is a weak defence.
(2) **NoPeek**: add α·dCor(x, a) to the client loss, so the client layers learn activations that are statistically less dependent
on the input. α=5 does nothing. α=20 makes the attack fail completely (SSIM 0.005: the reconstruction is a flat grey image) for
only about −1% accuracy. It's the best trade-off we measured.
Caveats we state: the threshold is sharp (α matters), and a stronger attacker (for example a learned decoder network instead of
optimisation) might still recover something. NoPeek gives no formal guarantee; differential privacy would, at a higher accuracy cost.

**Q28b. Why does NoPeek defeat the attack while dCor only drops from 0.99 to 0.87?**
dCor measures *statistical* dependence on a batch. The attack needs the client map to be *invertible by gradient descent*. NoPeek
reshapes the conv1 filters so that most activations are zero for every input. We measured this: 87% of conv1 activations are zero with
NoPeek-20, against 52% without, and per-channel variation across inputs is about 5× smaller. Behind a ReLU that outputs zero, the
attacker's optimisation gets no gradient, so it stays at a flat image. The dependence is reduced, and what remains is no longer exploitable by this attack.

**Q29. Is the connection encrypted?**
No. It's plain TCP, which is fine on a private LAN for a demo. Production would wrap the socket in TLS (`ssl` module, a few lines) and
authenticate clients with mutual TLS. Both are listed as limitations.

**Q30. Can a malicious client poison the model?**
Yes. Like FL, SL trusts clients to send honest activations and weights. Defences (robust aggregation, anomaly detection) are
out of scope. Our protocol does reject malformed frames, wrong ids and protocol-version mismatches.

**Q31. Why does the `DEBUG_REVEAL` message exist? Isn't that leaking data?**
It's only sent when the server runs with `--curious`, purely so the audience can compare originals with
reconstructions. It's counted in its own traffic category, `debug`, and it's never part of a normal run. The attack
itself only uses activations.

## E. Data and results

**Q32. Why MNIST and NSL-KDD?**
MNIST: images make privacy leakage *visible*, and it's the standard benchmark in SL papers. NSL-KDD is the real-world use case:
several organisations want a shared intrusion detector but can't share traffic logs (privacy, legal, competitive reasons).
That's exactly SL's setting. Both train fast on a CPU.

**Q33. Why is R2L/U2R recall low on NSL-KDD?**
KDDTest+ deliberately contains attack types that never appear in KDDTrain+, and U2R has only 52 training samples. Centralised
training has the same problem [E7]. It's a property of the dataset, not of split learning.

**Q34. How did you simulate non-IID data?**
Dirichlet label skew (standard in FL papers): for each class, its samples are divided among clients in proportions drawn
from Dir(α). α = 0.3 gives each client a few dominant classes. The dashboard's "label mix" bars show it.

**Q35. Why is accuracy below the state of the art?**
The faculty asked for a working system, not a high score. We use a small CNN, a few rounds and sample caps so a
round takes seconds on a CPU. The equivalence test shows SL loses *nothing* compared to centralised training of the same model, so
accuracy is purely a function of model, data and epochs.

## F. Limitations and future work (say these before they ask)

* No TLS or authentication. Client weights are visible to the relaying server.
* Defences: noise and NoPeek only. Not yet differential privacy, secure aggregation, or protection against a malicious server.
* SplitFed's server part is shared under a lock (V2-style). SFL-V1 keeps a server copy per client.
* Single-machine experiments understate network latency. The two-laptop demo shows real Wi-Fi behaviour.
* Asynchronous SL, label-leakage defences (gradient perturbation), and larger models are natural next steps.
