# -*- coding: utf-8 -*-
"""mention 决策对比：随机抽样 vs 表达蓄水池（LIF 版）。

同一串刺激（Urge 序列），两种决策方式：
A. 随机抽样：p = sigmoid(Urge − Inhibition)，每轮独立抽
B. 蓄水池：Energy = Energy*(1-leakage) + Urge，超过动态阈值才说

看输出时机分布、总次数、与 Urge 的相关性。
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

rng = np.random.default_rng(23)
N = 120  # 轮数

# 刺激序列：Urge 在 0~1 波动，偶尔有高峰
urge = np.clip(0.35 + 0.25 * rng.normal(size=N) + 0.4 * (rng.random(N) < 0.15), 0, 1)
# Inhibition 恒定（模拟“说过几次”的抑制基线）
inhibition = 0.15

# ---------- A：随机抽样 ----------
def random_sampling():
    out = np.zeros(N, dtype=bool)
    p = 1 / (1 + np.exp(-(urge - inhibition - 0.3) * 6))  # 逻辑回归式
    for i in range(N):
        out[i] = rng.random() < p[i]
    return out, p

# ---------- B：蓄水池（LIF） ----------
def reservoir(leakage=0.25, base_threshold=0.8, noise=0.05):
    energy = 0.0
    out = np.zeros(N, dtype=bool)
    energies = np.zeros(N)
    for i in range(N):
        energy = energy * (1 - leakage) + urge[i]
        energies[i] = energy
        th = base_threshold + rng.uniform(-noise, noise)
        if energy > th:
            out[i] = True
            energy = 0.0  # 释放
    return out, energies

out_a, p_a = random_sampling()
out_b, energies = reservoir()

print(f"刺激 {N} 轮，Urge 范围 {urge.min():.2f}~{urge.max():.2f}")
print(f"\n{'方法':12} {'输出次数':>8} {'输出与Urge相关':>16} {'平均间隔':>10} {'高峰捕获率':>10}")
for name, out in [("随机抽样", out_a), ("蓄水池", out_b)]:
    n_out = out.sum()
    corr = np.corrcoef(urge[out].mean() if n_out else 0, 0)[0, 1] if n_out > 1 else 0
    # 输出时的平均 Urge
    avg_urge_out = urge[out].mean() if n_out else 0
    # 高峰捕获：Urge > 0.7 的轮次里，多少被说出来了
    peak_mask = urge > 0.7
    capture = out[peak_mask].sum() / max(peak_mask.sum(), 1)
    # 平均间隔
    idx = np.where(out)[0]
    gap = np.mean(np.diff(idx)) if len(idx) > 1 else 0
    print(f"{name:12} {n_out:>8} {avg_urge_out:>16.3f} {gap:>10.1f} {capture*100:>9.1f}%")

# 画图
fig, axes = plt.subplots(2, 1, figsize=(14, 8), sharex=True)

axes[0].plot(urge, label="Urge（刺激）", color="gray", alpha=0.6, linewidth=1.2)
axes[0].scatter(np.where(out_a)[0], urge[out_a], color="tab:blue", s=40, zorder=3, label=f"随机抽样说出（{out_a.sum()} 次）")
axes[0].set_ylabel("Urge")
axes[0].set_title("随机抽样：每轮独立决定")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=9)

axes[1].plot(urge, label="Urge（刺激）", color="gray", alpha=0.6, linewidth=1.2)
axes[1].plot(energies, label="Energy（能量池）", color="tab:orange", linewidth=1.5)
axes[1].axhline(0.8, color="red", linestyle="--", alpha=0.6, label="阈值 0.8")
axes[1].scatter(np.where(out_b)[0], urge[out_b], color="tab:green", s=40, zorder=3, label=f"蓄水池说出（{out_b.sum()} 次）")
axes[1].set_xlabel("对话轮次")
axes[1].set_ylabel("能量")
axes[1].set_title("表达蓄水池：能量累积 + 泄漏 + 动态阈值")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-mention.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-mention.png')}")

# 输出序列对比
print("\n前 30 轮输出对比（1=说出）：")
print("轮次   ", " ".join(f"{i:2d}" for i in range(30)))
print("随机   ", " ".join(" ✓" if out_a[i] else "  " for i in range(30)))
print("蓄水池 ", " ".join(" ✓" if out_b[i] else "  " for i in range(30)))
