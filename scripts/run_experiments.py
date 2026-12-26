"""Run every experiment and write figures, tables and a results report.

    python scripts/run_experiments.py            # full run (~10-15 min on a laptop CPU)
    python scripts/run_experiments.py --quick    # small version (~3 min) to check everything works
    python scripts/run_experiments.py --only methods cuts

All split-learning numbers come from the REAL server/client code talking over
TCP on 127.0.0.1 (sl.session.run_local), so communication is measured bytes.

Outputs (results/):
  figures/*.png      figures for the report / slides
  tables/*.csv       raw numbers
  RESULTS.md         summary tables + figure list, regenerated each run
  results.json       everything, machine-readable
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import torch
import torch.nn.functional as F

from sl import data as D
from sl.baselines import train_centralized
from sl.config import RESULTS_DIR, SessionConfig
from sl.models import DATASETS, build_split, describe_split
from sl.privacy import distance_correlation, invert, label_leakage, psnr, ssim
from sl.session import run_local
from sl.verify import max_weight_difference

FIG = os.path.join(RESULTS_DIR, "figures")
TAB = os.path.join(RESULTS_DIR, "tables")

# Validated categorical palette (fixed order; colour follows the entity, never its rank).
PAL = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
METHOD_COLOR = {"Centralized": "#666666", "FedAvg": PAL[1], "SL vanilla": PAL[0],
                "SL U-shaped": PAL[2], "SplitFed": PAL[6]}
MODE_NAME = {"vanilla": "SL vanilla", "ushaped": "SL U-shaped", "splitfed": "SplitFed", "fedavg": "FedAvg"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 200, "font.size": 10, "axes.titlesize": 11,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "lines.linewidth": 2.0, "lines.markersize": 6, "legend.frameon": False,
})

RESULTS: dict = {}
REPORT: list[str] = []


# =================================================================== helpers

def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def save(fig, name):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


def write_csv(name, rows):
    os.makedirs(TAB, exist_ok=True)
    if not rows:
        return
    keys = list(rows[0].keys())
    with open(os.path.join(TAB, name), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def md_table(rows, cols=None):
    cols = cols or list(rows[0].keys())
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for r in rows:
        out.append("| " + " | ".join(_fmt(r[c]) for c in cols) + " |")
    return "\n".join(out)


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.4g}" if abs(v) < 1000 else f"{v:,.0f}"
    return str(v)


def session(cfg, **kw):
    t = time.time()
    server, _ = run_local(cfg, **kw)
    if server.client_errors:
        raise RuntimeError(server.client_errors)
    server.wall = time.time() - t
    return server


def summary(server, name):
    h = server.history[-1]
    by = h["bytes"]["by_category"]
    train = sum(by.get(k, 0) for k in ("activations", "gradients", "labels", "weights", "control"))
    return {"method": name, "acc": h["acc"], "macro_f1": h["f1"],
            "train_MB": train / 1e6, "eval_MB": by.get("eval", 0) / 1e6, "total_MB": h["bytes"]["total"] / 1e6,
            "activations_MB": by.get("activations", 0) / 1e6, "gradients_MB": by.get("gradients", 0) / 1e6,
            "labels_MB": by.get("labels", 0) / 1e6, "weights_MB": by.get("weights", 0) / 1e6,
            "train_time_s": sum(r["train_time"] for r in server.history), "wall_s": server.wall}


def trained_client(server, cfg):
    sm = build_split(cfg.dataset, cfg.cut, cfg.mode, cfg.seed)
    sm.client_modules().load_state_dict(server.client_global)
    sm.middle.load_state_dict(server.server_model.state_dict())
    return sm


def inversion_attack(sm, cfg, X, steps=400):
    """Curious server with the relayed client weights inverts what it receives."""
    x = torch.from_numpy(X)
    with torch.no_grad():
        a = sm.front(x)
        if cfg.noise_std > 0:
            a = a + cfg.noise_std * torch.randn(a.shape, generator=torch.Generator().manual_seed(1))
    rec = invert(sm.front, a, DATASETS[cfg.dataset]["input_shape"], image=True, steps=steps)
    return rec, psnr(rec, x), ssim(rec, x)


def attack_images(n):
    _, _, Xte, yte = D.load_dataset("mnist")
    idx = [int(np.where(yte == c)[0][k]) for k in range(max(1, n // 10 + 1)) for c in range(10)][:n]
    return Xte[idx]


def base_mnist(Q, **kw):
    d = dict(dataset="mnist", num_clients=3, rounds=Q["rounds"], max_train_per_client=Q["mnist_train"],
             max_test_per_client=Q["mnist_test"])
    d.update(kw)
    return SessionConfig(**d)


# ============================================================== experiments

def exp_equivalence(Q):
    log("E0 equivalence: split learning vs centralised training, bit-for-bit")
    rows = []
    for mode, ds in [("vanilla", "mnist"), ("ushaped", "mnist"), ("splitfed", "mnist"), ("fedavg", "mnist"),
                     ("vanilla", "nslkdd"), ("ushaped", "nslkdd")]:
        cfg = SessionConfig(mode=mode, dataset=ds, num_clients=1, rounds=2, max_train_per_client=1280,
                            max_test_per_client=128)
        rows.append({"mode": mode, "dataset": ds, "cut": cfg.cut, "max_abs_weight_diff": max_weight_difference(cfg)})
    write_csv("e0_equivalence.csv", rows)
    RESULTS["equivalence"] = rows
    REPORT.append("## E0 - Correctness: split learning reproduces centralised training exactly\n\n"
                  "One client, same initial weights, same batch order, same optimiser (Adam). Split training "
                  "runs over real TCP; the reference trains the whole model in one place. A difference of 0 "
                  "means the cut, the activation/gradient exchange and the protocol are exact.\n\n" + md_table(rows))


def exp_methods(Q):
    log("E1 methods on MNIST: centralised vs FedAvg vs SL vanilla vs U-shaped vs SplitFed")
    curves, rows = {}, []
    cfg = base_mnist(Q)
    c = train_centralized(cfg)
    curves["Centralized"] = (c["history"], None)
    rows.append({"method": "Centralized", "acc": c["history"][-1]["acc"], "macro_f1": c["history"][-1]["f1"],
                 "train_MB": c["bytes"] / 1e6, "eval_MB": 0.0, "total_MB": c["bytes"] / 1e6,
                 "activations_MB": 0.0, "gradients_MB": 0.0, "labels_MB": 0.0, "weights_MB": 0.0,
                 "train_time_s": c["history"][-1]["elapsed"], "wall_s": c["history"][-1]["elapsed"]})
    for mode in ("fedavg", "vanilla", "ushaped", "splitfed"):
        s = session(base_mnist(Q, mode=mode))
        curves[MODE_NAME[mode]] = (s.history, s)
        rows.append(summary(s, MODE_NAME[mode]))
    write_csv("e1_methods_mnist.csv", rows)
    RESULTS["methods_mnist"] = rows

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for name, (h, s) in curves.items():
        r = [x["round"] for x in h]
        ax[0].plot(r, [100 * x["acc"] for x in h], marker="o", color=METHOD_COLOR[name], label=name,
                   linestyle="--" if name == "Centralized" else "-")
        if s is not None:
            mb = [x["bytes"]["total"] / 1e6 for x in h]
            ax[1].plot(mb, [100 * x["acc"] for x in h], marker="o", color=METHOD_COLOR[name], label=name)
    ax[0].set(xlabel="round (epoch for centralised)", ylabel="test accuracy (%)", title="Accuracy per round")
    ax[1].set(xlabel="cumulative traffic, measured (MB)", ylabel="test accuracy (%)", title="Accuracy vs communication")
    ax[1].set_xscale("log")
    ax[1].xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax[1].xaxis.set_minor_formatter(FuncFormatter(lambda v, _: ""))
    ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].legend(loc="lower right")
    save(fig, "e1_methods_mnist.png")

    fig, ax = plt.subplots(figsize=(7, 3.4))
    names = [r["method"] for r in rows if r["method"] != "Centralized"]
    cats = [("activations_MB", "activations", PAL[0]), ("gradients_MB", "gradients", PAL[1]),
            ("labels_MB", "labels", PAL[7]), ("weights_MB", "weights", PAL[6])]
    left = np.zeros(len(names))
    for key, lab, col in cats:
        v = np.array([next(r for r in rows if r["method"] == n)[key] for n in names])
        ax.barh(names, v, left=left, color=col, label=lab, edgecolor="white", linewidth=1.5)
        left += v
    for i, n in enumerate(names):
        ax.text(left[i], i, f"  {left[i]:.1f} MB", va="center", color=TEXT, fontsize=9)
    ax.set(xlabel="training traffic (MB, measured)", title=f"What crosses the network ({cfg.rounds} rounds, 3 clients)")
    ax.legend(loc="lower right", ncol=4)
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0, left.max() * 1.25)
    save(fig, "e1_traffic_breakdown.png")
    REPORT.append(f"## E1 - Methods compared (MNIST, 3 clients x {Q['mnist_train']} samples, {cfg.rounds} rounds, cut=conv2)\n\n"
                  + md_table(rows, ["method", "acc", "macro_f1", "train_MB", "activations_MB", "gradients_MB",
                                    "labels_MB", "weights_MB", "train_time_s"])
                  + "\n\nCentralised traffic = uploading the raw training set once (float32). "
                    "![methods](figures/e1_methods_mnist.png)\n![traffic](figures/e1_traffic_breakdown.png)")


def exp_cuts(Q):
    log("E2 cut layer sweep (vanilla, MNIST): compute split, traffic, accuracy, privacy")
    rows, recs = [], {}
    X = attack_images(Q["attack_n"])
    for cut in ("conv1", "conv2", "fc1"):
        cfg = base_mnist(Q, cut=cut)
        s = session(cfg)
        info = describe_split(build_split("mnist", cut, "vanilla"), "mnist")
        rec, p, ss = inversion_attack(trained_client(s, cfg), cfg, X)
        recs[cut] = rec
        sm = summary(s, cut)
        rows.append({"cut": cut, "activation_floats": info["activation_size"],
                     "client_params": info["client_params"], "client_param_pct": 100 * info["client_params"] / (info["client_params"] + info["server_params"]),
                     "client_compute_pct": 100 * info["client_macs"] / (info["client_macs"] + info["server_macs"]),
                     "train_MB_per_round": sm["train_MB"] / cfg.rounds, "acc": sm["acc"],
                     "attack_PSNR_dB": p, "attack_SSIM": ss})
    write_csv("e2_cut_sweep.csv", rows)
    RESULTS["cuts"] = rows

    fig, ax = plt.subplots(1, 3, figsize=(11, 3.3))
    cuts = [r["cut"] for r in rows]
    cols = [PAL[0], PAL[1], PAL[2]]
    for a, key, lab in [(ax[0], "client_compute_pct", "client share of compute (%)"),
                        (ax[1], "train_MB_per_round", "training traffic per round (MB)"),
                        (ax[2], "attack_PSNR_dB", "reconstruction PSNR (dB)\nhigher = more leakage")]:
        v = [r[key] for r in rows]
        a.bar(cuts, v, color=cols, width=0.55, edgecolor="white", linewidth=2)
        for i, x in enumerate(v):
            a.text(i, x, f"{x:.1f}", ha="center", va="bottom", fontsize=9, color=TEXT)
        a.set(ylabel=lab, xlabel="cut after")
        a.grid(axis="x", visible=False)
    fig.suptitle("Where to cut: client compute vs communication vs privacy (vanilla SL, MNIST)", fontsize=11)
    save(fig, "e2_cut_tradeoff.png")
    _recon_grid(X, recs, "e2_reconstructions_by_cut.png", "Curious-server reconstruction from smashed data, by cut layer")
    REPORT.append("## E2 - Choice of cut layer (vanilla SL, MNIST)\n\n" + md_table(rows)
                  + "\n\n![cut](figures/e2_cut_tradeoff.png)\n![recon](figures/e2_reconstructions_by_cut.png)")


def _recon_grid(X, recs: dict, name, title):
    n = min(8, len(X))
    fig, ax = plt.subplots(len(recs) + 1, n, figsize=(1.1 * n, 1.2 * (len(recs) + 1)))
    for j in range(n):
        ax[0, j].imshow(X[j, 0], cmap="gray", vmin=0, vmax=1)
        for i, (k, r) in enumerate(recs.items(), start=1):
            ax[i, j].imshow(r[j, 0].numpy(), cmap="gray", vmin=0, vmax=1)
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([]); a.grid(False)
        for s in a.spines.values():
            s.set_visible(False)
    ax[0, 0].set_ylabel("original", fontsize=9)
    for i, k in enumerate(recs, start=1):
        ax[i, 0].set_ylabel(k, fontsize=9)
    fig.suptitle(title, fontsize=10)
    save(fig, name)


def exp_noniid(Q):
    log("E3 IID vs non-IID (Dirichlet alpha=0.3)")
    rows = []
    for part in ("iid", "dirichlet"):
        for mode in ("fedavg", "vanilla", "splitfed"):
            s = session(base_mnist(Q, mode=mode, partition=part, alpha=0.3))
            rows.append({"partition": part if part == "iid" else "non-IID (a=0.3)", "method": MODE_NAME[mode],
                         "acc": s.history[-1]["acc"], "macro_f1": s.history[-1]["f1"],
                         "curve": [h["acc"] for h in s.history]})
    write_csv("e3_noniid.csv", [{k: v for k, v in r.items() if k != "curve"} for r in rows])
    RESULTS["noniid"] = rows
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    methods = ["FedAvg", "SL vanilla", "SplitFed"]
    x = np.arange(len(methods))
    for k, (part, hatch) in enumerate([("iid", None), ("non-IID (a=0.3)", "//")]):
        v = [100 * next(r for r in rows if r["method"] == m and r["partition"] == part)["acc"] for m in methods]
        bars = ax.bar(x + (k - 0.5) * 0.36, v, 0.34, color=[METHOD_COLOR[m] for m in methods],
                      hatch=hatch, edgecolor="white", linewidth=1.5, label=part)
        for b, val in zip(bars, v):
            ax.text(b.get_x() + b.get_width() / 2, val, f"{val:.1f}", ha="center", va="bottom", fontsize=8.5)
    ax.set_xticks(x, methods)
    ax.set(ylabel="final test accuracy (%)", ylim=(min(50, ax.get_ylim()[0]), 100), title="Effect of non-IID client data")
    ax.legend(loc="lower right")
    ax.grid(axis="x", visible=False)
    save(fig, "e3_noniid.png")
    hist = []
    for k in range(1, 4):
        cfg = base_mnist(Q, partition="dirichlet", alpha=0.3)
        hist.append(D.class_histogram(D.client_shard(cfg, k)[1], 10))
    RESULTS["noniid_hist"] = hist
    fig, ax = plt.subplots(figsize=(6.5, 2.6))
    left = np.zeros(3)
    for c in range(10):
        v = np.array([h[c] for h in hist])
        ax.barh([f"client {k}" for k in range(1, 4)], v, left=left, color=plt.cm.Blues(0.25 + 0.07 * c),
                edgecolor="white", linewidth=1)
        left += v
    ax.set(xlabel="training samples (stacked by digit 0..9, light to dark)", title="Non-IID shards: label mix per client (alpha=0.3)")
    ax.grid(axis="y", visible=False)
    save(fig, "e3_noniid_shards.png")
    REPORT.append("## E3 - Non-IID data (label skew, Dirichlet alpha=0.3)\n\n"
                  + md_table([{k: v for k, v in r.items() if k != "curve"} for r in rows])
                  + "\n\n![noniid](figures/e3_noniid.png)\n![shards](figures/e3_noniid_shards.png)")


def exp_scaling(Q):
    log("E4 scaling with number of clients: sequential SL vs parallel SplitFed")
    rows = []
    total = Q["scale_total"]
    for n in Q["scale_clients"]:
        for mode in ("vanilla", "splitfed"):
            cfg = SessionConfig(mode=mode, num_clients=n, rounds=Q["scale_rounds"], max_train_per_client=total // n,
                                max_test_per_client=2000 // n)
            s = session(cfg)
            rows.append({"clients": n, "method": MODE_NAME[mode], "acc": s.history[-1]["acc"],
                         "train_time_per_round_s": float(np.mean([h["train_time"] for h in s.history]))})
    write_csv("e4_scaling.csv", rows)
    RESULTS["scaling"] = rows
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.4))
    for m in ("SL vanilla", "SplitFed"):
        r = [x for x in rows if x["method"] == m]
        ax[0].plot([x["clients"] for x in r], [x["train_time_per_round_s"] for x in r], marker="o", color=METHOD_COLOR[m], label=m)
        ax[1].plot([x["clients"] for x in r], [100 * x["acc"] for x in r], marker="o", color=METHOD_COLOR[m], label=m)
    ax[0].set(xlabel="number of clients (total data fixed)", ylabel="training time per round (s)", title="Wall-clock per round")
    ax[1].set(xlabel="number of clients (total data fixed)", ylabel="final test accuracy (%)", title="Accuracy")
    for a in ax:
        a.set_xticks(Q["scale_clients"])
    ax[0].legend()
    save(fig, "e4_scaling.png")
    REPORT.append(f"## E4 - Number of clients ({total} training samples split among N clients, {Q['scale_rounds']} rounds)\n\n"
                  "All processes share one laptop CPU here, so SplitFed's parallel speed-up is limited by cores; "
                  "on separate machines client computation runs truly in parallel.\n\n"
                  + md_table(rows) + "\n\n![scaling](figures/e4_scaling.png)")


def exp_defenses(Q):
    log("E5 privacy defences at cut=conv1: Gaussian noise and NoPeek")
    X = attack_images(Q["attack_n"])
    global DC_IMAGES
    DC_IMAGES = D.load_dataset("mnist")[2][:512]
    rows, recs = [], {}
    settings = [("none", {})] + [(f"noise {s}", {"noise_std": s}) for s in Q["noise"]] \
               + [(f"NoPeek {a}", {"nopeek": a}) for a in Q["nopeek"]]
    for name, kw in settings:
        cfg = base_mnist(Q, cut="conv1", rounds=Q["def_rounds"], **kw)
        s = session(cfg)
        sm = trained_client(s, cfg)
        rec, p, ss = inversion_attack(sm, cfg, X)
        with torch.no_grad():
            xt = torch.from_numpy(DC_IMAGES)
            dc = float(distance_correlation(xt, sm.front(xt)))
        recs[name] = rec
        rows.append({"defence": name, "acc": s.history[-1]["acc"], "attack_PSNR_dB": p, "attack_SSIM": ss,
                     "dCor(x, a)": dc})
        log(f"   {name:12s} acc={rows[-1]['acc']:.4f} PSNR={p:.2f} SSIM={ss:.3f} dCor={dc:.3f}")
    write_csv("e5_defences.csv", rows)
    RESULTS["defences"] = rows
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for i, r in enumerate(rows):
        col = "#666666" if r["defence"] == "none" else PAL[1] if r["defence"].startswith("noise") else PAL[6]
        ax.scatter(r["attack_SSIM"], 100 * r["acc"], s=70, color=col, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(r["defence"], (r["attack_SSIM"], 100 * r["acc"]), textcoords="offset points", xytext=(6, 4), fontsize=8.5)
    ax.set(xlabel="reconstruction SSIM (lower = better privacy)", ylabel="test accuracy (%)",
           title="Privacy-utility trade-off of defences (cut=conv1)")
    ax.invert_xaxis()
    save(fig, "e5_defence_tradeoff.png")
    _recon_grid(X, recs, "e5_reconstructions_by_defence.png", "What the curious server reconstructs under each defence (cut=conv1)")
    REPORT.append("## E5 - Defences against input reconstruction (cut=conv1, most exposed)\n\n"
                  "Attacker = honest-but-curious server that knows the client-side weights (it relays them). "
                  "Noise is added by the client before sending; NoPeek adds alpha*dCor(x, a) to the client loss.\n\n"
                  + md_table(rows) + "\n\n![tradeoff](figures/e5_defence_tradeoff.png)\n![recon](figures/e5_reconstructions_by_defence.png)")


def exp_labels(Q):
    log("E6 label leakage from gradients in U-shaped SL")
    rows = []
    for ds in ("mnist", "nslkdd"):
        spec = DATASETS[ds]
        if ds == "mnist":
            cfg = base_mnist(Q, mode="ushaped")
        else:
            cfg = SessionConfig(mode="ushaped", dataset="nslkdd", num_clients=3, rounds=Q["rounds"], batch_size=256,
                                max_train_per_client=Q["kdd_train"], max_test_per_client=Q["kdd_test"])
        _, _, Xte, yte = D.load_dataset(ds)
        rng = np.random.default_rng(0)
        idx = rng.choice(len(yte), 2000, replace=False)
        x, y = torch.from_numpy(Xte[idx]), torch.from_numpy(yte[idx])

        def leak(sm):
            b = sm.middle(sm.front(x)).detach().requires_grad_(True)
            F.cross_entropy(sm.tail(b), y, reduction="sum").backward()
            return label_leakage(b.grad, y.numpy(), spec["n_classes"])

        untrained = build_split(ds, cfg.cut, "ushaped", cfg.seed)
        s = session(cfg)
        trained = trained_client(s, cfg)
        majority = float(np.bincount(y.numpy()).max() / len(y))
        rows.append({"dataset": ds, "classes": spec["n_classes"], "majority_class_baseline": majority,
                     "leak_acc_untrained": leak(untrained), "leak_acc_trained": leak(trained),
                     "model_acc": s.history[-1]["acc"]})
        log(f"   {ds}: {rows[-1]}")
    write_csv("e6_label_leakage.csv", rows)
    RESULTS["label_leakage"] = rows
    REPORT.append("## E6 - Label leakage in U-shaped SL\n\n"
                  "The server never receives labels, but it receives dL/d(server output) for every sample. "
                  "It clusters those gradients (spherical k-means, k = number of classes) and maps clusters to "
                  "classes one-to-one (greedy, so this is a lower bound). 'leak_acc' = fraction of samples whose "
                  "label the server recovers, measured on 2000 test samples.\n\n" + md_table(rows))


def exp_nslkdd(Q):
    log("E7 NSL-KDD intrusion detection: real-world use case")
    rows, mats, curves = [], {}, {}
    base = dict(dataset="nslkdd", num_clients=3, rounds=Q["rounds"], batch_size=256,
                max_train_per_client=Q["kdd_train"], max_test_per_client=Q["kdd_test"])
    c = train_centralized(SessionConfig(**base))
    names = DATASETS["nslkdd"]["class_names"]
    rows.append({"method": "Centralized", "acc": c["history"][-1]["acc"], "macro_f1": c["history"][-1]["f1"],
                 "train_MB": c["bytes"] / 1e6, **{f"recall_{n}": v for n, v in zip(names, c["history"][-1]["recall"])}})
    curves["Centralized"] = c["history"]
    for mode in ("fedavg", "vanilla", "ushaped", "splitfed"):
        s = session(SessionConfig(mode=mode, **base))
        sm = summary(s, MODE_NAME[mode])
        rows.append({"method": MODE_NAME[mode], "acc": sm["acc"], "macro_f1": sm["macro_f1"], "train_MB": sm["train_MB"],
                     **{f"recall_{n}": v for n, v in zip(names, s.history[-1]["recall"])}})
        mats[MODE_NAME[mode]] = np.array(s.history[-1]["confusion"])
        curves[MODE_NAME[mode]] = s.history
    write_csv("e7_nslkdd.csv", rows)
    RESULTS["nslkdd"] = rows
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 3.8), gridspec_kw={"width_ratios": [1.1, 1]})
    for name, h in curves.items():
        ax[0].plot([x["round"] for x in h], [x["f1"] for x in h], marker="o", color=METHOD_COLOR[name], label=name,
                   linestyle="--" if name == "Centralized" else "-")
    ax[0].xaxis.set_major_locator(MaxNLocator(integer=True))
    ax[0].set(xlabel="round", ylabel="macro-F1 (KDDTest+)", title="NSL-KDD: macro-F1 per round")
    ax[0].legend(loc="lower right", fontsize=8.5)
    C = mats["SL vanilla"]
    Cn = C / C.sum(1, keepdims=True).clip(min=1)
    ax[1].imshow(Cn, cmap="Blues", vmin=0, vmax=1)
    ax[1].grid(False)
    for i in range(len(names)):
        for j in range(len(names)):
            ax[1].text(j, i, f"{100 * Cn[i, j]:.0f}", ha="center", va="center", fontsize=8.5,
                       color="white" if Cn[i, j] > 0.55 else TEXT)
    ax[1].set_xticks(range(len(names)), names, rotation=30)
    ax[1].set_yticks(range(len(names)), names)
    ax[1].set(xlabel="predicted", ylabel="true", title="SL vanilla: confusion (% of true class)")
    save(fig, "e7_nslkdd.png")
    REPORT.append(f"## E7 - Real-world use case: NSL-KDD intrusion detection (3 organisations, {Q['rounds']} rounds)\n\n"
                  "KDDTest+ contains attack types that never appear in training, so R2L/U2R recall is low for every "
                  "method, including centralised training: this is a known property of the dataset, not of split learning.\n\n"
                  + md_table(rows) + "\n\n![kdd](figures/e7_nslkdd.png)")


def exp_compression(Q):
    log("E8 float16 compression of activations/gradients")
    rows = []
    for comp in (False, True):
        s = session(base_mnist(Q, compress=comp))
        sm = summary(s, "fp16" if comp else "fp32")
        rows.append({"wire_format": sm["method"], "acc": sm["acc"], "train_MB": sm["train_MB"]})
    rows[1]["saving_pct"] = 100 * (1 - rows[1]["train_MB"] / rows[0]["train_MB"])
    rows[0]["saving_pct"] = 0.0
    write_csv("e8_compression.csv", rows)
    RESULTS["compression"] = rows
    REPORT.append("## E8 - Communication compression (vanilla SL, MNIST, cut=conv2)\n\n" + md_table(rows))


def exp_comm_model(Q):
    log("E9 analytic communication model vs measurements")
    K = 3
    P = sum(p.numel() for p in build_split("mnist", "conv2", "vanilla").full.parameters())
    n = np.logspace(2, 5, 60)
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.plot(n, np.full_like(n, K * 2 * P * 4 / 1e6), color=METHOD_COLOR["FedAvg"], label="FedAvg (2 x model per client)")
    meas = {r["cut"]: r for r in RESULTS.get("cuts", [])}
    for cut, col in zip(("conv1", "conv2", "fc1"), (PAL[0], PAL[2], PAL[6])):
        info = describe_split(build_split("mnist", cut, "vanilla"), "mnist")
        per = K * (n * (2 * info["activation_size"] * 4 + 8) + 2 * info["client_params"] * 4) / 1e6
        ax.plot(n, per, color=col, label=f"SL, cut={cut}")
        if cut in meas:
            ax.scatter([Q["mnist_train"]], [meas[cut]["train_MB_per_round"]], color=col, s=60, edgecolor="white",
                       linewidth=2, zorder=4)
    ax.set(xscale="log", yscale="log", xlabel="training samples per client", ylabel="traffic per round (MB)",
           title="When is split learning cheaper than FedAvg? (dots = measured)")
    ax.legend(fontsize=8.5)
    save(fig, "e9_comm_model.png")
    RESULTS["comm_model"] = {"model_params": P}
    REPORT.append("## E9 - Communication model\n\nPer round with K clients of n samples each:\n\n"
                  "- SL: K x [ n x (2 x |a| x 4 B + 8 B label) + 2 x |client params| x 4 B ]\n"
                  "- FedAvg: K x 2 x |all params| x 4 B\n\n"
                  "SL traffic grows with the amount of data; FedAvg traffic grows with model size. SL wins for large "
                  "models / little data per client and for small activations (late cuts); FedAvg wins for small models "
                  "and lots of data. Dots are measured values from E2, lines are the formula.\n\n"
                  "![comm](figures/e9_comm_model.png)")


EXPERIMENTS = {"equivalence": exp_equivalence, "methods": exp_methods, "cuts": exp_cuts, "noniid": exp_noniid,
               "scaling": exp_scaling, "defenses": exp_defenses, "labels": exp_labels, "nslkdd": exp_nslkdd,
               "compression": exp_compression, "comm": exp_comm_model}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--quick", action="store_true")
    p.add_argument("--only", nargs="*", choices=list(EXPERIMENTS))
    a = p.parse_args()
    Q = dict(rounds=5, mnist_train=4000, mnist_test=1000, attack_n=16, scale_total=8000, scale_rounds=3,
             scale_clients=[1, 2, 4, 8], noise=[0.1, 0.3, 1.0], nopeek=[5.0, 20.0], def_rounds=3,
             kdd_train=0, kdd_test=0)
    if a.quick:
        Q.update(rounds=2, mnist_train=800, mnist_test=300, attack_n=8, scale_total=1600, scale_rounds=1,
                 scale_clients=[1, 2, 4], noise=[0.3], nopeek=[20.0], def_rounds=1, kdd_train=3000, kdd_test=1000)
    torch.manual_seed(0)
    t0 = time.time()
    for name in a.only or list(EXPERIMENTS):
        t = time.time()
        EXPERIMENTS[name](Q)
        log(f"   done in {time.time() - t:.0f}s")
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "results.json"), "w") as f:
        json.dump({"settings": Q, "results": RESULTS}, f, indent=1, default=float)
    head = ("# Experiment results\n\nGenerated by `python scripts/run_experiments.py"
            + (" --quick" if a.quick else "") + f"` on {time.strftime('%Y-%m-%d %H:%M')} "
            f"(CPU, {time.time() - t0:.0f}s total). All split-learning numbers are measured on the real "
            "client/server implementation over TCP.\n\n")
    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w", encoding="utf-8") as f:
        f.write(head + "\n\n".join(REPORT) + "\n")
    log(f"all done in {time.time() - t0:.0f}s -> {RESULTS_DIR}")


if __name__ == "__main__":
    main()
