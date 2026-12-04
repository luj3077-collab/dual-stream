# -*- coding: utf-8 -*-
"""recall 相关实验的英文版图（论文英文版用）。

生成：
- exp-mention-en.png    蓄水池 vs 随机
- exp-ssi-en.png        SSI 对比
- exp-wp-en.png         W_p 三条验证
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out", "en")
os.makedirs(OUT, exist_ok=True)


# ---------- mention: reservoir vs random ----------
def plot_mention():
    rng = np.random.default_rng(23)
    N = 120
    urge = np.clip(0.35 + 0.25 * rng.normal(size=N) + 0.4 * (rng.random(N) < 0.15), 0, 1)
    inhibition = 0.15

    out_a = np.zeros(N, dtype=bool)
    p = 1 / (1 + np.exp(-(urge - inhibition - 0.3) * 6))
    for i in range(N):
        out_a[i] = rng.random() < p[i]

    energy = 0.0
    out_b = np.zeros(N, dtype=bool)
    energies = np.zeros(N)
    for i in range(N):
        energy = energy * 0.75 + urge[i]
        energies[i] = energy
        th = 0.8 + rng.uniform(-0.05, 0.05)
        if energy > th:
            out_b[i] = True
            energy = 0.0

    fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)
    axes[0].plot(urge, label="Urge (stimulus)", color="gray", alpha=0.6, linewidth=1.2)
    axes[0].scatter(np.where(out_a)[0], urge[out_a], color="tab:blue", s=40, zorder=3, label=f"Random sampling ({out_a.sum()} says)")
    axes[0].set_ylabel("Urge")
    axes[0].set_title("Random sampling: independent decision each turn")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].plot(urge, label="Urge (stimulus)", color="gray", alpha=0.6, linewidth=1.2)
    axes[1].plot(energies, label="Expression energy", color="tab:orange", linewidth=1.5)
    axes[1].axhline(0.8, color="red", linestyle="--", alpha=0.6, label="Threshold 0.8")
    axes[1].scatter(np.where(out_b)[0], urge[out_b], color="tab:green", s=40, zorder=3, label=f"Reservoir ({out_b.sum()} says)")
    axes[1].set_xlabel("Conversation turn")
    axes[1].set_ylabel("Energy")
    axes[1].set_title("Expression reservoir: accumulate + leak + dynamic threshold")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-mention-en.png"), dpi=130)
    plt.close(fig)
    print("saved exp-mention-en.png")


# ---------- SSI: geo mean vs evidence ----------
def plot_ssi():
    def features(cur_len, prev_lens, gap, topic, tone, quest):
        avg_len = max(sum(prev_lens) / len(prev_lens), 5.0) if prev_lens else 20.0
        f_len = min(1.0, cur_len / avg_len)
        if cur_len > 15:
            f_len = max(0.8, f_len)
        f_time = math.exp(-max(0, gap - 60) / 300)
        f_topic = max(0.5, topic)
        f_tone = 1.0 if tone else 0.4
        ev = 0.0
        if cur_len < avg_len * 0.4 and cur_len < 5:
            ev -= 1.5
        if gap > max(60, 60 * 3):
            ev -= 1.0
        if topic < 0.2:
            ev -= 0.5
        if not tone:
            ev -= 1.0
        if not quest:
            ev -= 1.0
        return {"f_len": f_len, "f_time": f_time, "f_topic": f_topic, "f_tone": f_tone, "ev": ev}

    def geo(f):
        w = {"f_len": 2.0, "f_time": 1.5, "f_topic": 0.5, "f_tone": 1.0}
        prod = 1.0
        for k, wt in w.items():
            prod *= f[k] ** wt
        return prod ** (1.0 / sum(w.values()))

    scenarios = {
        "Normal": ("normal", [(25, 30, 0.9, True, True)] * 8),
        "Single anomaly (topic)": ("s", [(25, 30, 0.1, True, True)] * 8),
        "Double (+ short)": ("d", [(3, 30, 0.1, True, True)] * 8),
        "Triple (+ long gap)": ("t", [(3, 200, 0.1, True, True)] * 8),
        "Fragile baseline": ("f", [(2, 20, 0.5, False, False)] * 3 + [(25, 20, 0.8, True, True)] * 5),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    colors = plt.cm.tab10.colors
    for idx, (name, (_, rows)) in enumerate(scenarios.items()):
        prev = []
        gs, evs = [], []
        for (cl, gap, topic, tone, quest) in rows:
            f = features(cl, prev, gap, topic, tone, quest)
            gs.append(geo(f))
            evs.append(f["ev"])
            prev.append(cl)
        axes[0].plot(gs, "o-", label=name, color=colors[idx], markersize=4)
        axes[1].plot(evs, "s-", label=name, color=colors[idx], markersize=4)

    axes[0].axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="Anomaly reference")
    axes[0].set_xlabel("Turn")
    axes[0].set_ylabel("SSI (geometric mean)")
    axes[0].set_title("Geometric mean: 5 scenarios")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=7)

    axes[1].axhline(-2.5, color="red", linestyle="--", alpha=0.7, label="Alarm threshold -2.5")
    axes[1].set_xlabel("Turn")
    axes[1].set_ylabel("Evidence score (linear accumulation)")
    axes[1].set_title("Bayesian evidence accumulation: 5 scenarios")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-ssi-en.png"), dpi=130)
    plt.close(fig)
    print("saved exp-ssi-en.png")


# ---------- W_p: three validations ----------
def plot_wp():
    LAMBDA_RECALL = 0.15
    LAMBDA_VALENCE = 0.01
    W_BASE = 0.6
    BETA = 0.5
    VALENCE_SLOW = 0.05
    PEAK = 0.9

    class Mem:
        def __init__(self, v):
            self.valence = v
            self.salience = 0.8
            self.arousal = 0.6
            self.n = 0

    def wp(mem, dim="sal"):
        base = min(1.0, W_BASE * (1.0 + BETA * 0.0))
        lam = LAMBDA_RECALL if dim != "valence" else LAMBDA_VALENCE
        return base * math.exp(-lam * mem.n)

    def recall(mem, target):
        ws = wp(mem, "sal")
        wv = wp(mem, "valence")
        mem.salience += ws * (PEAK - mem.salience) * 0.5
        mem.valence += wv * VALENCE_SLOW * (target - mem.valence)
        mem.n += 1
        return ws

    mem = Mem(-0.8)
    vals = []
    for _ in range(30):
        recall(mem, 0.5)
        vals.append(mem.valence)

    mem2 = Mem(-0.5)
    wps = []
    for _ in range(30):
        wps.append(recall(mem2, 0.3))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].plot(range(30), vals, "o-", color="tab:red", markersize=4, label="valence")
    axes[0].axhline(0, color="gray", linestyle="--", alpha=0.6, label="Neutral")
    axes[0].set_xlabel("Recall count")
    axes[0].set_ylabel("valence")
    axes[0].set_title("Forgiveness: valence slowly turns positive")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=9)

    axes[1].plot(range(30), wps, "o-", color="tab:green", markersize=4, label="W_p")
    axes[1].set_xlabel("Recall count")
    axes[1].set_ylabel("Write privilege W_p")
    axes[1].set_title("Fossilization: W_p decays with recalls")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=9)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-wp-en.png"), dpi=130)
    plt.close(fig)
    print("saved exp-wp-en.png")


if __name__ == "__main__":
    plot_mention()
    plot_ssi()
    plot_wp()
    print("done")
