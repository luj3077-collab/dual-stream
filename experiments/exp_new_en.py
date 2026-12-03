# -*- coding: utf-8 -*-
"""英文版：对照实验三张图（baseline / fair / recall）。

输出到 out/en/exp-*-en.png。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out", "en")
os.makedirs(OUT, exist_ok=True)

HOURS, DT = 2000.0, 0.5
N = int(HOURS / DT)
t = np.arange(N) * DT
rng = np.random.default_rng(42)

NEVT = 100
event_t = rng.uniform(0, HOURS * 0.9, NEVT)
event_imp = rng.uniform(0.05, 1.0, NEVT)
HI = event_imp >= 0.6
LO = event_imp < 0.6
TOTAL_IMP = event_imp.sum()


def auc(sp, sn):
    pos, neg = np.array(sp), np.array(sn)
    if not len(pos) or not len(neg):
        return 0.5
    w = 0.0
    for p in pos:
        w += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return w / (len(pos) * len(neg))


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx, ry = rx - rx.mean(), ry - ry.mean()
    d = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / d) if d > 0 else 0.0


def single_curve(tau=100.0):
    out = np.zeros(N)
    for i in range(NEVT):
        s = int(event_t[i] / DT)
        if s >= N:
            continue
        dur = N - s
        tt = np.arange(dur) * DT
        out[s:] += event_imp[i] * np.exp(-tt / tau)
    return out


def three_curve(alpha=2.0):
    out = np.zeros(N)
    for i in range(NEVT):
        s = int(event_t[i] / DT)
        if s >= N:
            continue
        dur = N - s
        tt = np.arange(dur) * DT
        imp = event_imp[i]
        w = [0.2, 0.5, 0.3 + alpha * imp]
        tot = sum(w)
        out[s:] += imp * ((w[0] / tot) * np.exp(-tt / 6.0) + (w[1] / tot) * np.exp(-tt / 100.0) + (w[2] / tot) * np.exp(-tt / 500.0))
    return out


# ---------- Figure: baseline ----------
A = single_curve(100.0)
B = three_curve(2.0)

ws = [100, 300, 600, 1000, 1500, 2000]
rows = []
for when in ws:
    idx = min(int(when / DT), N - 1)
    a_s, b_s = [], []
    for i in range(NEVT):
        s = int(event_t[i] / DT)
        if s > idx:
            a_s.append(0.0)
            b_s.append(0.0)
            continue
        de = (idx - s) * DT
        a_s.append(event_imp[i] * np.exp(-de / 100.0))
        imp = event_imp[i]
        w = [0.2, 0.5, 0.3 + 2.0 * imp]
        tot = sum(w)
        b_s.append(imp * ((w[0] / tot) * np.exp(-de / 6.0) + (w[1] / tot) * np.exp(-de / 100.0) + (w[2] / tot) * np.exp(-de / 500.0)))
    a_s, b_s = np.array(a_s), np.array(b_s)
    rows.append({
        "when": when,
        "auc_a": auc(a_s[HI], a_s[LO]),
        "auc_b": auc(b_s[HI], b_s[LO]),
        "sp_a": spearman(a_s, event_imp),
        "sp_b": spearman(b_s, event_imp),
    })

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
mask = t <= 1200
axes[0].plot(t[mask], A[mask], label="Baseline (single τ=100h)", linewidth=1.8)
axes[0].plot(t[mask], B[mask], label="Three-tier (6/100/500h)", linewidth=1.8)
axes[0].set_xlabel("Time (hours)")
axes[0].set_ylabel("Total recall intensity")
axes[0].set_title("Total recall curve (first 1200h)")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=9)

axes[1].plot(ws, [r["auc_a"] for r in rows], "o-", label="Baseline AUC", linewidth=1.6)
axes[1].plot(ws, [r["auc_b"] for r in rows], "s-", label="Three-tier AUC", linewidth=1.6)
axes[1].set_xlabel("Evaluation time (hours)")
axes[1].set_ylabel("AUC (important vs ordinary)")
axes[1].set_title("Discriminability over time")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-baseline-en.png"), dpi=130)
plt.close(fig)
print("saved baseline-en")

# ---------- Figure: fair comparison (bar chart) ----------
models = ["Single layer", "Three-tier", "Three-tier\n+ recall reset"]
selectivity = [0.88, 1.05, 1.38]
colors = ["tab:blue", "tab:orange", "tab:green"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(models, selectivity, color=colors, width=0.55)
for b, v in zip(bars, selectivity):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}×", ha="center", fontsize=12, fontweight="bold")
ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="No selectivity (1.0×)")
ax.set_ylabel("Selectivity (important / ordinary retention)")
ax.set_title("Fair comparison: same total retention (50%)")
ax.set_ylim(0, 1.6)
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-fair-en.png"), dpi=130)
plt.close(fig)
print("saved fair-en")

# ---------- Figure: recall reset effect ----------
# 单条重要事件 + 定期 recall 重置
def recall_trajectory(tau, recall_interval, hours=800):
    n = int(hours / DT)
    out = np.zeros(n)
    last = 0.0
    for k in range(n):
        tt = k * DT
        if tt > 0 and abs(tt % recall_interval) < DT / 2:
            last = tt
        out[k] = np.exp(-(tt - last) / tau)
    return out

fig, ax = plt.subplots(figsize=(10, 5))
for interval, label, color in [(1e9, "No recall", "tab:blue"), (100.0, "Recall every 100h", "tab:orange"), (30.0, "Recall every 30h", "tab:green")]:
    y = recall_trajectory(100.0, interval, 800)
    ax.plot(np.arange(len(y)) * DT, y, label=label, linewidth=1.8, color=color)
ax.set_xlabel("Time (hours)")
ax.set_ylabel("Memory strength")
ax.set_title("Recall reset keeps important memories alive")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-recall-en.png"), dpi=130)
plt.close(fig)
print("saved recall-en")

print("done")
