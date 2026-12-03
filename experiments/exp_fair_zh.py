# -*- coding: utf-8 -*-
"""中文版：公平对照图 + recall 重置效果图。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

DT = 1.0

# ---------- 公平对照柱状图 ----------
models = ["单层", "三层", "三层\n+ recall 重置"]
selectivity = [0.88, 1.05, 1.38]
colors = ["tab:blue", "tab:orange", "tab:green"]

fig, ax = plt.subplots(figsize=(10, 5))
bars = ax.bar(models, selectivity, color=colors, width=0.55)
for b, v in zip(bars, selectivity):
    ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}×", ha="center", fontsize=12, fontweight="bold")
ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="无选择性（1.0×）")
ax.set_ylabel("选择性（重要保留 / 普通保留）")
ax.set_title("公平比较：总保留量相同（50%）")
ax.set_ylim(0, 1.6)
ax.grid(alpha=0.3, axis="y")
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-fair.png"), dpi=130)
plt.close(fig)
print("saved exp-fair.png")

# ---------- recall 重置效果 ----------
def recall_traj(tau, interval, hours=800):
    n = int(hours / DT)
    out = np.zeros(n)
    last = 0.0
    for k in range(n):
        tt = k * DT
        if tt > 0 and abs(tt % interval) < DT / 2:
            last = tt
        out[k] = np.exp(-(tt - last) / tau)
    return out

fig, ax = plt.subplots(figsize=(10, 5))
for interval, label, color in [(1e9, "从不回忆", "tab:blue"), (100.0, "每 100h 回忆一次", "tab:orange"), (30.0, "每 30h 回忆一次", "tab:green")]:
    y = recall_traj(100.0, interval, 800)
    ax.plot(np.arange(len(y)) * DT, y, label=label, linewidth=1.8, color=color)
ax.set_xlabel("时间（小时）")
ax.set_ylabel("记忆强度")
ax.set_title("recall 重置让重要记忆不衰减")
ax.grid(alpha=0.3)
ax.legend(fontsize=9)
plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-recall.png"), dpi=130)
plt.close(fig)
print("saved exp-recall.png")
