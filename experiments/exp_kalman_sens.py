# -*- coding: utf-8 -*-
"""卡尔曼预测框架的敏感性分析。

检验老爹的统筹方程：
    W_p = K = σ^2_trait / (σ^2_trait + σ^2_obs)
    SSI = Σ π_i · ε_i

扫描 σ^2_trait × σ^2_obs，看两个核心结论是否稳定：
1. 冷启动不误报（σ^2_trait 大 → π 低 → ε 被压低）
2. 三特征异常能报警（正常先验下大 ε 触发）

如果结论随参数翻转 → 方程或结论有问题。
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

ALERT = 2.0  # SSI 报警阈值（归一化后）


def kalman_ssi(cur_len, baseline_L3, baseline_L2, sigma2_trait, sigma2_obs):
    """
    ε_L1: 当前 vs 当前会话基线（L2）
    ε_L2: 会话基线 vs 长期特质基线（L3）
    π_L1 = 1/(σ^2_obs + σ^2_L1)  观测精度
    π_L2 = 1/(σ^2_trait + σ^2_L2) 先验精度
    SSI = Σ π·|ε| / Σ π  （归一化，保证量纲一致）
    """
    eps_L1 = abs(cur_len - baseline_L2)
    eps_L2 = abs(baseline_L2 - baseline_L3)

    # 每个特征的观测噪声（简化为 1.0）
    sigma2_L1 = 1.0
    sigma2_L2 = 1.0

    pi_L1 = 1.0 / (sigma2_obs + sigma2_L1)
    pi_L2 = 1.0 / (sigma2_trait + sigma2_L2)

    ssi = (pi_L1 * eps_L1 + pi_L2 * eps_L2) / (pi_L1 + pi_L2)
    wp = sigma2_trait / (sigma2_trait + sigma2_obs)  # 卡尔曼增益
    return ssi, wp


# 场景
SCENARIOS = {
    "正常（25字 vs 先验15）": (25, 15, 15),
    "冷启动（2字 vs 先验15）": (2, 15, 15),
    "三特征（3字 vs 会话基线25）": (3, 25, 20),
}

# 参数网格
sigma2_traits = [0.5, 1.0, 2.0]
sigma2_obss = [0.25, 0.5, 1.0]

print(f"SSI 报警阈值 = {ALERT}\n")
print(f"{'场景':28} " + " ".join(f"σ^2o={so:<5}" for so in sigma2_obss))

results = {}
for name, (cur, bl2, bl3) in SCENARIOS.items():
    row = {}
    for st in sigma2_traits:
        for so in sigma2_obss:
            ssi, wp = kalman_ssi(cur, bl3, bl2, st, so)
            row[(st, so)] = (ssi, wp)
    results[name] = row

for name, row in results.items():
    parts = []
    for st in sigma2_traits:
        for so in sigma2_obss:
            ssi, _ = row[(st, so)]
            parts.append(f"{ssi:>5.2f}")
    print(f"{name:28} " + " ".join(parts))

# 结论检查：冷启动应低于阈值，三特征应高于阈值
print("\n结论稳定性检查：")
for name in SCENARIOS:
    vals = [results[name][(st, so)][0] for st in sigma2_traits for so in sigma2_obss]
    if "冷启动" in name:
        ok = all(v < ALERT for v in vals)
        print(f"  {name}: 全部 < {ALERT}？{'✓ 是' if ok else '✗ 否，翻转了！'}")
    elif "三特征" in name:
        ok = all(v > ALERT for v in vals)
        print(f"  {name}: 全部 > {ALERT}？{'✓ 是' if ok else '✗ 否，翻转了！'}")
    else:
        print(f"  {name}: SSI 范围 {min(vals):.2f}~{max(vals):.2f}")

# 画热力图
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
for ax, (name, row) in zip(axes, results.items()):
    mat = np.array([[row[(st, so)][0] for so in sigma2_obss] for st in sigma2_traits])
    im = ax.imshow(mat, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=max(ALERT * 2, mat.max()))
    ax.set_xticks(range(len(sigma2_obss)))
    ax.set_xticklabels([f"{v}" for v in sigma2_obss])
    ax.set_yticks(range(len(sigma2_traits)))
    ax.set_yticklabels([f"{v}" for v in sigma2_traits])
    ax.set_xlabel("σ^2_obs")
    ax.set_ylabel("σ^2_trait")
    ax.set_title(name, fontsize=10)
    for i in range(len(sigma2_traits)):
        for j in range(len(sigma2_obss)):
            ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=9)
    fig.colorbar(im, ax=ax)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-kalman-sens.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-kalman-sens.png')}")
