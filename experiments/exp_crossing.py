# -*- coding: utf-8 -*-
"""实验 2：轨迹历史（交叉）——峰值版。

修正：B 独立脉冲衰减，A 单向受 B 影响，放开上界。
这样 A 会被 B"拉起"，B 衰减后 A 回落——能看到峰值形状。

对比三种耦合强度 κ：0.3 / 0.6 / 1.0
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

HOURS = 600.0
DT = 0.25
N = int(HOURS / DT)
t = np.arange(N) * DT

TAU_A = 100.0   # A 的衰减
TAU_B = 30.0    # B 的衰减（比 A 快）
B_TRIGGER = 60.0
KAPPAS = [0.3, 0.6, 1.0]


def simulate(kappa):
    a = 0.0
    b = 0.0
    sA = np.zeros(N)
    sB = np.zeros(N)
    for k in range(N):
        if k == 0:
            a = 1.0
        if abs(t[k] - B_TRIGGER) < DT / 2:
            b = 1.0
        da = -a / TAU_A + kappa * b
        db = -b / TAU_B
        a = max(0.0, a + DT * da)
        b = max(0.0, b + DT * db)
        sA[k] = a
        sB[k] = b
    return sA, sB


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左：A 的轨迹，三种 κ
for kappa in KAPPAS:
    sA, _ = simulate(kappa)
    axes[0].plot(t, sA, label=f"A（κ={kappa}）", linewidth=1.8)
_, sB = simulate(0.0)
axes[0].plot(t, sB, "k--", label="B（独立脉冲）", linewidth=1.5)
axes[0].axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.6)
axes[0].set_xlabel("时间（小时）")
axes[0].set_ylabel("状态强度")
axes[0].set_title("A 的轨迹：B 拉起后的峰值与回落")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

# 右：焦点看 0-300h
mask = t <= 300
for kappa in KAPPAS:
    sA, _ = simulate(kappa)
    axes[1].plot(t[mask], sA[mask], label=f"A（κ={kappa}）", linewidth=1.8)
axes[1].plot(t[mask], sB[mask], "k--", label="B", linewidth=1.5)
axes[1].set_xlabel("时间（小时）")
axes[1].set_ylabel("状态强度")
axes[1].set_title("前 300 小时放大")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-crossing.png"), dpi=130)
print("写入", os.path.join(OUT, "exp-crossing.png"))

# 峰值统计
print("\nA 的峰值：")
print(f"{'κ':>6} {'峰值':>8} {'峰值时刻':>10} {'150h':>8} {'300h':>8}")
for kappa in KAPPAS:
    sA, _ = simulate(kappa)
    peak = sA.max()
    peak_t = t[int(np.argmax(sA))]
    print(f"{kappa:>6} {peak:>8.3f} {peak_t:>9.0f}h {sA[int(150/DT)]:>8.3f} {sA[int(300/DT)]:>8.3f}")
