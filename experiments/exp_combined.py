# -*- coding: utf-8 -*-
"""实验 4：合起来——三层 τ + 交叉 + 两版压力。

一条记忆 A 有三层状态（快 6h / 中 100h / 慢 500h），
另一条记忆 B 触发（冲击 or 持续），看三层各自怎么响应、叠加成什么形状。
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

HOURS = 2000.0
DT = 0.5
N = int(HOURS / DT)
t = np.arange(N) * DT

TIERS = [("快 τ=6h", 6.0, "tab:blue"), ("中 τ=100h", 100.0, "tab:orange"), ("慢 τ=500h", 500.0, "tab:green")]
KAPPA = 0.5
B_TRIGGER = 60.0

print("先跑峰值检查：B 拉起后各层峰值")
for label, tau, _ in TIERS:
    a = 0.0
    peak = 0.0
    for k in range(N):
        b = 1.0 if abs(t[k] - B_TRIGGER) < DT / 2 else 0.0
        da = -a / tau + (KAPPA / tau) * b
        a = max(0.0, a + DT * da)
        peak = max(peak, a)
    print(f"  {label}: 峰值 {peak:.4f}")

# ---------- 冲击版：B 一次性冲击（直接给三层各加 κ） ----------
def run_impulse():
    trajs = {label: np.zeros(N) for label, _, _ in TIERS}
    states = {label: 0.0 for label, _, _ in TIERS}
    fired = False
    for k in range(N):
        if not fired and t[k] >= B_TRIGGER:
            fired = True
            for label, _, _ in TIERS:
                states[label] += KAPPA  # 一次性冲击
        for label, tau, _ in TIERS:
            da = -states[label] / tau
            states[label] = max(0.0, states[label] + DT * da)
            trajs[label][k] = states[label]
    return trajs

# ---------- 持续版：B 一直存在 ----------
def run_sustained():
    trajs = {label: np.zeros(N) for label, _, _ in TIERS}
    states = {label: 0.0 for label, _, _ in TIERS}
    for k in range(N):
        b_val = 1.0 if t[k] >= B_TRIGGER else 0.0
        for label, tau, _ in TIERS:
            da = -states[label] / tau + (KAPPA / tau) * b_val
            states[label] = max(0.0, states[label] + DT * da)
            trajs[label][k] = states[label]
    return trajs


fig, axes = plt.subplots(2, 2, figsize=(14, 9))

for row, (name, trajs) in enumerate([
    ("突发冲击", run_impulse()),
    ("持续压力", run_sustained()),
]):
    # 左列：三层各自
    for label, _, color in TIERS:
        axes[row][0].plot(t, trajs[label], label=label, color=color, linewidth=1.6)
    axes[row][0].axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.5)
    axes[row][0].set_xlabel("时间（小时）")
    axes[row][0].set_ylabel("状态强度")
    axes[row][0].set_title(f"{name}：三层各自响应")
    axes[row][0].grid(alpha=0.3)
    axes[row][0].legend(fontsize=8)

    # 右列：叠加总状态
    total = sum(trajs[label] for label, _, _ in TIERS)
    axes[row][1].plot(t, total, "k-", linewidth=2, label="叠加总状态")
    axes[row][1].axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.5)
    axes[row][1].set_xlabel("时间（小时）")
    axes[row][1].set_ylabel("状态强度")
    axes[row][1].set_title(f"{name}：叠加后的回味曲线")
    axes[row][1].grid(alpha=0.3)
    axes[row][1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-combined.png"), dpi=130)
print("\n写入", os.path.join(OUT, "exp-combined.png"))

# 关键数值
print("\n冲击版：叠加总状态在关键时刻的值")
trajs = run_impulse()
total = sum(trajs[label] for label, _, _ in TIERS)
print(f"{'时间':>8} {'总状态':>10}")
for h in [60, 90, 150, 300, 600, 1000, 1500, 2000]:
    idx = min(int(h / DT), N - 1)
    print(f"{h:>7}h {total[idx]:>10.4f}")
