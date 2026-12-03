# -*- coding: utf-8 -*-
"""实验 1：多时间尺度叠加（脉冲响应版）。

一次事件（脉冲）触发三层：
- 快层 τ=6h（情绪冲动，几个小时就过）
- 中层 τ=100h（心情，几天才淡）
- 慢层 τ=500h（长期倾向，几周还在）

画的是衰减曲线 exp(-t/τ)，不是阶跃——看的是事件过后的余波。
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Windows 中文字体
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

HOURS = 2000.0
DT = 0.5
t = np.arange(0, HOURS, DT)

TIERS = [
    ("快层 τ=6h（情绪冲动）", 6.0),
    ("中层 τ=100h（心情）", 100.0),
    ("慢层 τ=500h（长期倾向）", 500.0),
]

curves = [(label, np.exp(-t / tau)) for label, tau in TIERS]
total = sum(y for _, y in curves)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# 左：对数时间轴，三层都看得见
for label, y in curves:
    axes[0].plot(t + 0.5, y, label=label, linewidth=1.8)
axes[0].plot(t + 0.5, total, "k--", label="三层叠加", linewidth=2.2)
axes[0].set_xscale("log")
axes[0].set_xlabel("时间（小时，对数轴）")
axes[0].set_ylabel("剩余强度")
axes[0].set_title("三层脉冲响应（对数时间轴）")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

# 右：线性时间轴，看叠加形状
axes[1].plot(t, total, "k-", label="三层叠加", linewidth=2)
for label, y in curves:
    axes[1].plot(t, y, alpha=0.45, linewidth=1.2)
axes[1].set_xlabel("时间（小时）")
axes[1].set_ylabel("剩余强度")
axes[1].set_title("叠加后的回味曲线（线性轴）")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-multiscale.png"), dpi=130)
print("写入", os.path.join(OUT, "exp-multiscale.png"))

print("\n关键时间点（各层剩余强度）：")
print(f"{'时间':>8} {'快':>8} {'中':>8} {'慢':>8} {'叠加':>8}")
for h in [1, 6, 24, 100, 300, 1000, 2000]:
    idx = min(int(h / DT), len(t) - 1)
    vals = [y[idx] for _, y in curves]
    print(f"{h:>7}h {vals[0]:>8.3f} {vals[1]:>8.3f} {vals[2]:>8.3f} {sum(vals):>8.3f}")

# 推算：三层各自"基本消失"的时间（衰减到 5%）
print("\n各层衰减到 5% 需要：")
for label, tau in TIERS:
    print(f"  {label}: {tau * 3:.0f} 小时（≈{tau*3/24:.1f} 天）")
