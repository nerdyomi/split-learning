# Notes for the project report

Material for writing the report. All numbers come from `results/RESULTS.md` (full run, CPU, 729 s), and all figures
are in `results/figures/`. Suggested structure, with what goes in each section.

---

## 1. Introduction / motivation

* Organisations (hospitals, banks, ISPs) hold data they can't share for privacy, legal or competitive reasons, but a model
  trained on all of it would be better.
* **Split learning (SL)** (Gupta & Raskar 2018; Vepakomma et al. 2018) trains one network jointly. Each data owner computes the
  first layers locally and shares only cut-layer activations; a server computes the rest and returns gradients.
* Compared with federated learning (FedAvg; McMahan et al. 2017), clients never hold the full model and do less computation.
* **Contributions of this project:**
  1. a complete networked SL system (server + clients over TCP, on multiple machines) with vanilla, U-shaped and SplitFed variants
     and a FedAvg baseline;
  2. a bit-exact correctness verification against centralised training;
  3. measured (not estimated) communication analysis, with a validated analytic model;
  4. a privacy evaluation with an honest-but-curious server: input reconstruction, label leakage, and two defences;
  5. a real-world use case (network intrusion detection on NSL-KDD) and fault tolerance (client crash and rejoin, server resume).

## 2. Background and related work (references at the end)

* SL: Gupta & Raskar 2018 (sequential multi-client, weight passing); Vepakomma et al. 2018 (configurations incl. U-shaped / no label sharing).
* SplitFed: Thapa et al. 2022, which combines SL and FL for parallel training.
* Attacks: feature/model inversion against split models (He et al. 2019); Feature-Space Hijacking (Pasquini et al. 2021);
  label leakage from gradients (Li et al. 2022).
* Defences: NoPeek distance-correlation regularisation (Vepakomma et al. 2020); noise / differential privacy.

## 3. Method

* Use the **chain-rule formulation** in `docs/ARCHITECTURE.md` §1: the server sends ∂L/∂a, and the client computes ∂L/∂θc = (∂L/∂a)(∂a/∂θc).
* The four modes (a table is in the README): who holds which layers, what is sent per batch, sequential vs parallel.
* The sequence diagrams in ARCHITECTURE §5 can be redrawn as figures.
* **System design:** the custom protocol (framed JSON header + raw tensors, no pickle), per-category byte accounting, the threading
  model, fault tolerance, checkpointing, and the dashboard. A dashboard screenshot makes a good system figure: run a demo and take one.
* **Models:** MNIST CNN, 206,922 parameters (conv1 → conv2 → fc1 → fc2). NSL-KDD MLP 122-128-64-32-5. Adam, lr 1e-3, batch 64 (MNIST) / 256 (KDD).
* **Data ownership:** IID shards, or non-IID Dirichlet label skew (α = 0.3). Each client holds an IID slice of the test set.
  Evaluation sums the clients' confusion matrices.
* **Threat model:** honest-but-curious server. It relays (sequential) or averages (SplitFed) the client weights, so it knows f_c (white-box).

## 4. Experimental setup

MNIST: 3 clients × 4,000 training samples (1,000 test samples each), 5 rounds, 1 local epoch, cut = conv2 unless stated.
NSL-KDD: 3 clients, the full KDDTrain+ split IID (≈42k each), the full KDDTest+, 5 rounds. Hardware: one laptop CPU. All SL
numbers come from the real implementation over TCP (loopback). Live demo: two laptops over Wi-Fi.

## 5. Results (copy the tables from RESULTS.md; key points below)

**E0 Correctness.** In every mode (vanilla, U-shaped, SplitFed, FedAvg), on both datasets and at every cut, the maximum absolute weight
difference between split training and centralised training is **0** (bit-identical). This is the strongest evidence that the
implementation is right.

**E1 Methods (MNIST).** Final accuracy: centralised 97.87%, SL vanilla 97.67%, U-shaped 97.53%, SplitFed 97.47%, FedAvg 96.47%.
SL matches centralised accuracy per round. FedAvg is slower per round (81.8% after round 1 vs 93.1% for SL). But SL used
**754 MB** of training traffic against **37 MB** for FedAvg: activations 376 MB plus gradients 376 MB, labels 0.5 MB, weight relay 0.9 MB.
U-shaped costs about 8% more traffic (the extra round trip). SplitFed halves wall-clock time vs sequential SL (12.9 s vs 24.5 s).
→ Figures `e1_methods_mnist.png`, `e1_traffic_breakdown.png`.

**E2 Cut layer.** conv1 / conv2 / fc1:
client compute share 9.3% / 83.4% / 99.9%; traffic per round 301 / 151 / 20 MB; reconstruction PSNR 31.5 / 17.5 / 8.3 dB
(SSIM 0.79 / 0.65 / 0.23); accuracy unchanged (≈97.7%). **The cut trades client compute against communication and privacy.**
→ `e2_cut_tradeoff.png`, `e2_reconstructions_by_cut.png` (a striking figure for the report).

**E3 Non-IID (α = 0.3).** Accuracy drops: FedAvg 96.5 → 93.8, SplitFed 97.0 → 95.5, **sequential SL 97.7 → 86.6**. Sequential SL
suffers most, because each client's turn overwrites what the previous client taught (catastrophic forgetting across clients).
Averaging (SplitFed, FedAvg) is more robust. → `e3_noniid.png`, `e3_noniid_shards.png`.

**E4 Scaling (8,000 samples split among N clients).** Sequential SL's time per round is flat (≈3.5 s for N = 1..8), because the
same data passes through serially. SplitFed drops to about 1.6–1.7 s at N = 4–8 (parallelism, limited by one shared CPU here).
SplitFed's accuracy decreases with N (96.8 → 93.0% at N = 8), because averaging more, smaller local models per round converges more
slowly. → `e4_scaling.png`.

**E5 Defences (cut = conv1).** No defence: PSNR 30.8 dB / SSIM 0.79, acc 96.2%. Noise σ = 0.3: 20.9 dB / 0.71, 95.0%. σ = 1.0:
15.6 dB / 0.60, 92.5% (digits still recognisable). NoPeek α = 5: no effect. **NoPeek α = 20: 7.4 dB / SSIM 0.005 (the attack fails
completely: flat grey output) at 95.1% accuracy.** Mechanism (measured): NoPeek makes 87% of conv1 activations zero (vs 52%), so the
attacker's gradient vanishes. Caveat: no formal guarantee; learned-decoder attacks were not evaluated. → `e5_defence_tradeoff.png`,
`e5_reconstructions_by_defence.png`.

**E6 Label leakage (U-shaped).** The server never receives labels, yet clustering the returned gradients recovers them:
MNIST **99.7%** after training (100% at initialisation; the majority-class baseline is 12.1%); NSL-KDD 65.4% after training (100% at init;
baseline 43.9%). **U-shaped SL hides labels from the channel, but not from gradient analysis.**

**E7 NSL-KDD.** Accuracy / macro-F1: centralised 76.6% / 0.544; SL vanilla 74.2% / 0.561; U-shaped 74.7% / 0.550; SplitFed
77.0% / 0.527; FedAvg 74.8% / 0.483. Normal / DoS / Probe are detected well; R2L / U2R recall is low for *all* methods, because
KDDTest+ contains attack types absent from training (a known property of the dataset; Tavallaee et al. 2009).
SL's traffic here (333 MB) is far above FedAvg's (4.8 MB), because the MLP is tiny: a clear instance of E9. → `e7_nslkdd.png`.

**E8 Compression.** float16 activations and gradients: −49.9% traffic (754 → 378 MB), with accuracy 97.67% → 97.63%.

**E9 Communication model.** SL per round ≈ K·[n·(2|a|·4 B + 8 B) + 2|θ_c|·4 B]; FedAvg ≈ K·2|θ|·4 B. The measured points
lie on the predicted lines. SL is cheaper only when n·|a| is small relative to |θ| (few samples, small activations, large models).
→ `e9_comm_model.png`.

## 6. Discussion points

* SL gives **identical accuracy to centralised training** for the same model (E0/E1). The cost is communication, which scales with data.
* **Where to cut** is the central design decision (E2): there's no setting that is good for compute, bandwidth *and* privacy at once.
* **"Raw data never leaves the client" is not "private".** Activations allow reconstruction (E2), and gradients leak labels even in
  U-shaped SL (E6). Defences help (E5), but they need tuning and give no formal guarantee.
* **Sequential SL is fragile under non-IID data** (E3). SplitFed fixes both speed (E4) and robustness (E3).
* System lessons: per-batch request/response makes **latency** matter (TCP_NODELAY, compression), and fault tolerance is necessary
  with real clients.

## 7. Limitations and future work

No TLS or client authentication. The server sees the client weights in the relay design (peer-to-peer passing would fix this). No differential
privacy. Learned-decoder and hijacking attacks were not evaluated. Experiments ran on one CPU over loopback. SplitFed uses a single shared
server model (SFL-V2 style). Future work: TLS, asynchronous SL, label-leakage defences (gradient perturbation), larger models where SL's
communication advantage appears.

## 8. Conclusion (draft)

We built and verified a complete split learning system that trains across machines over real network connections and reproduces
centralised training exactly. Our measurements show the three-way trade-off governed by the cut layer, the conditions under which SL
communicates less than FL, the fragility of sequential SL under non-IID data, and that SL's structural privacy must be backed by explicit
defences: activations can be inverted and gradients leak labels.

---

## References

1. O. Gupta and R. Raskar. Distributed learning of deep neural network over multiple agents. *Journal of Network and Computer Applications*, 116:1–8, 2018.
2. P. Vepakomma, O. Gupta, T. Swedish, R. Raskar. Split learning for health: Distributed deep learning without sharing raw patient data. arXiv:1812.00564, 2018.
3. C. Thapa, M. A. P. Chamikara, S. Camtepe, L. Sun. SplitFed: When federated learning meets split learning. *AAAI*, 2022.
4. B. McMahan, E. Moore, D. Ramage, S. Hampson, B. Agüera y Arcas. Communication-efficient learning of deep networks from decentralized data. *AISTATS*, 2017.
5. P. Vepakomma, A. Singh, O. Gupta, R. Raskar. NoPeek: Information leakage reduction to share activations in distributed deep learning. *ICDM Workshops*, 2020.
6. Z. He, T. Zhang, R. B. Lee. Model inversion attacks against collaborative inference. *ACSAC*, 2019.
7. D. Pasquini, G. Ateniese, M. Bernaschi. Unleashing the tiger: Inference attacks on split learning. *ACM CCS*, 2021.
8. O. Li, J. Sun, X. Yang, W. Gao, H. Zhang, J. Xie, V. Smith, C. Wang. Label leakage and protection in two-party split learning. *ICLR*, 2022.
9. G. J. Székely, M. L. Rizzo, N. K. Bakirov. Measuring and testing dependence by correlation of distances. *Annals of Statistics*, 35(6), 2007.
10. A. Mahendran and A. Vedaldi. Understanding deep image representations by inverting them. *CVPR*, 2015.
11. M. Tavallaee, E. Bagheri, W. Lu, A. A. Ghorbani. A detailed analysis of the KDD CUP 99 data set. *IEEE CISDA*, 2009.
12. Y. LeCun, L. Bottou, Y. Bengio, P. Haffner. Gradient-based learning applied to document recognition. *Proc. IEEE*, 86(11), 1998.

*(Check every reference against the original paper before submitting.)*
