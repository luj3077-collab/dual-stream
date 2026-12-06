# -*- coding: utf-8 -*-
"""PDE 应激/疲惫对比：正常 R=1.0 vs 极度疲惫 R=0.1。

核心：儿茶酚胺倒 U 型曲线（Arnsten 经典 PFC 理论）
- 正常：NE 帮 PFC 集中注意
- 疲惫：PFC 摄取暴增 + 海马/杏仁核爆发放大 → PFC 宕机，海马疯狂刻录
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


class ChemicalPDE:
    def __init__(self, dt=0.1):
        self.dt = dt
        D = 0.5
        dist = np.array([[0, 1, 3, 2], [1, 0, 2, 1], [3, 2, 0, 2], [2, 1, 2, 0]], dtype=float)
        L = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                if i != j:
                    L[i, j] = D / dist[i, j]
            L[i, i] = -np.sum(L[i, :])
        self.L = L
        self.I = np.eye(4)

    def step(self, C_current, spike_intensity, R_state):
        # 1. 疲惫时：PFC 摄取暴增（抽水机超载），海马摄取变慢
        uptake_pfc = 0.2 + (1.0 - R_state) * 0.8
        uptake_hpc = 0.15 - (1.0 - R_state) * 0.1
        self.uptake = np.diag([0.1, uptake_hpc, uptake_pfc, 0.2])

        M = self.L - self.uptake
        A = self.I - (self.dt / 2) * M
        B = self.I + (self.dt / 2) * M

        # 2. 疲惫时：海马/杏仁核爆发更猛
        S_base = np.array([0.1, 0.05 + (1 - R_state) * 0.1, 0.05, 0.05 + (1 - R_state) * 0.15])
        base_burst = np.array([1.0, 0.3, 0.1, 0.4])
        fatigue_boost = np.array([0, 0.5, 0, 0.6])
        release_pattern = base_burst + (1.0 - R_state) * fatigue_boost

        S = S_base + release_pattern * spike_intensity
        C_next = np.linalg.solve(A, B @ C_current + self.dt * S)
        return np.clip(C_next, 0, None)


def run(R_state, ticks=150, spike_time=20):
    pde = ChemicalPDE()
    C = np.array([0.1, 0.1, 0.1, 0.1])
    hist = []
    for t in range(ticks):
        spike = 1.0 if t == spike_time else 0.0
        C = pde.step(C, spike, R_state=R_state)
        hist.append(C.copy())
    return np.array(hist)


hist_A = run(R_state=1.0)
hist_B = run(R_state=0.1)

print("=== 峰值对比 ===")
print(f"{'节点':8} {'正常R=1':>10} {'疲惫R=0.1':>10} {'变化':>10}")
for i, name in enumerate(["LC", "海马", "PFC", "杏仁核"]):
    pa, pb = hist_A[:, i].max(), hist_B[:, i].max()
    print(f"{name:8} {pa:>10.3f} {pb:>10.3f} {pb/pa if pa>0 else 0:>9.1%}")

# 对比图
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].set_title("正常状态 (R=1.0)：经典响应")
axes[0].plot(hist_A[:, 1], label="海马 (HPC)", color="green", linewidth=1.8)
axes[0].plot(hist_A[:, 2], label="前额叶 (PFC)", color="blue", linewidth=1.8)
axes[0].plot(hist_A[:, 3], label="杏仁核 (AMY)", color="orange", linewidth=1.2, alpha=0.7)
axes[0].axvline(x=20, color="gray", linestyle="--", alpha=0.5, label="刺激")
axes[0].set_xlabel("tick")
axes[0].set_ylabel("浓度")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].set_title("极度疲惫 (R=0.1)：PFC 宕机，海马疯狂刻录")
axes[1].plot(hist_B[:, 1], label="海马 (HPC) - 刻录", color="green", linewidth=1.8)
axes[1].plot(hist_B[:, 2], label="前额叶 (PFC) - 宕机", color="blue", linewidth=1.8)
axes[1].plot(hist_B[:, 3], label="杏仁核 (AMY)", color="orange", linewidth=1.2, alpha=0.7)
axes[1].axvline(x=20, color="gray", linestyle="--", alpha=0.5, label="刺激")
axes[1].set_xlabel("tick")
axes[1].set_ylabel("浓度")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-pde-stress.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-pde-stress.png')}")
