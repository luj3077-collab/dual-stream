# -*- coding: utf-8 -*-
"""实验 3：持续性压力 vs 突发冲击（κ 十梯度）。

两个版本并列：
- 持续版：B 恒定存在（长期压力源），A 被持续灌注 κ·b，平衡点 = τ_A·κ
- 冲击版：B 在 t=60 一次性冲击，A 瞬间抬高 κ，然后按 τ_A 回落

κ 从 0.1 到 0.6 十等分，看曲线怎么一步步变。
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

TAU_A = 100.0
B_TRIGGER = 60.0
KAPPAS = np.linspace(0.1, 0.6, 10)

cmap = plt.cm.viridis


def sustained(kappa):
    """持续压力：B 从 t=60 起恒定为 1，A 被持续灌注。

    归一化：灌注量用 κ/τ_A（而不是 κ），这样平衡点 = τ_A·(κ/τ_A) = κ，
    和冲击版的峰值同尺度。
    """
    a = 0.0
    out = np.zeros(N)
    for k in range(N):
        b = 1.0 if t[k] >= B_TRIGGER else 0.0
        da = -a / TAU_A + (kappa / TAU_A) * b
        a = max(0.0, a + DT * da)
        out[k] = a
    return out


def impulse(kappa):
    """突发冲击：t=60 时 A 瞬间抬高 κ，之后自由衰减。"""
    a = 0.0
    out = np.zeros(N)
    fired = False
    for k in range(N):
        da = -a / TAU_A
        a = max(0.0, a + DT * da)
        if not fired and t[k] >= B_TRIGGER:
            a += kappa
            fired = True
        out[k] = a
    return out


fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, kappa in enumerate(KAPPAS):
    color = cmap(i / (len(KAPPAS) - 1))
    axes[0].plot(t, sustained(kappa), color=color, linewidth=1.6)
    axes[1].plot(t, impulse(kappa), color=color, linewidth=1.6)

for ax, title in [(axes[0], "持续压力（B 恒定灌注）"), (axes[1], "突发冲击（t=60 一次性）")]:
    ax.axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.5)
    ax.set_xlabel("时间（小时）")
    ax.set_ylabel("A 的状态强度")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend([f"κ={k:.2f}" for k in KAPPAS], fontsize=7, loc="upper left", ncol=2)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-pressure.png"), dpi=130)
print("写入", os.path.join(OUT, "exp-pressure.png"))

# 数值对比
print("\n持续版：A 在 600h 时的平衡点（理论 τ_A·κ = 100·κ）")
print(f"{'κ':>6} {'实测':>8} {'理论':>8}")
for kappa in KAPPAS:
    s = sustained(kappa)
    print(f"{kappa:>6.2f} {s[-1]:>8.2f} {TAU_A*kappa:>8.2f}")

print("\n冲击版：峰值与 100h 后剩余")
print(f"{'κ':>6} {'峰值':>8} {'100h后':>8} {'剩%':>8}")
for kappa in KAPPAS:
    s = impulse(kappa)
    peak = s.max()
    left = s[int((B_TRIGGER + 100) / DT)]
    print(f"{kappa:>6.2f} {peak:>8.3f} {left:>8.3f} {left/peak*100 if peak else 0:>7.1f}%")
