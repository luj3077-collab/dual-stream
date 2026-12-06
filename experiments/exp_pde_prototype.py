# -*- coding: utf-8 -*-
"""神经递质 PDE 原型：4 隔室反应-扩散 + LNN 局部受体。

验证目标：
1. 同一个 NE 爆发，海马和 PFC 的浓度真的不同（距离+摄取差异）
2. 海马 tau 急剧下降（可塑性飙升），PFC tau 保持（迟钝）——自动分化

节点：0=LC/VTA(源)  1=海马  2=PFC  3=杏仁核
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
        self.n = 4
        # 距离矩阵（0=LC, 1=海马, 2=PFC, 3=杏仁核）
        dist = np.array([
            [0, 1, 3, 2],
            [1, 0, 2, 1],
            [3, 2, 0, 2],
            [2, 1, 2, 0],
        ], dtype=float)
        D = 0.5
        L = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                if i != j:
                    L[i, j] = D / dist[i, j]
            L[i, i] = -np.sum(L[i, :])
        # 差异化局部摄取：PFC 是抽水机(0.5)，海马慢(0.1)，杏仁核中等(0.2)
        self.uptake = np.diag([0.1, 0.1, 0.5, 0.2])
        self.M = L - self.uptake
        I = np.eye(4)
        self.A = I - (dt / 2) * self.M
        self.B = I + (dt / 2) * self.M
        # 局部基础释放
        self.S_base = np.array([0.1, 0.05, 0.05, 0.05])

    def step(self, C_current, spike_intensity):
        # 分布式爆发释放：LC 1.0，海马 0.3，PFC 0.1，杏仁核 0.4
        release_pattern = np.array([1.0, 0.3, 0.1, 0.4])
        S = self.S_base + release_pattern * spike_intensity
        C_next = np.linalg.solve(self.A, self.B @ C_current + self.dt * S)
        return np.clip(C_next, 0, None)

    def step(self, C, release):
        S = np.zeros(4)
        S[0] = release
        C_next = np.linalg.solve(self.A, self.B @ C + self.dt * S)
        return np.clip(C_next, 0, None)


def tau_hippocampus(c):
    """海马：α2 受体，高敏感。c 升高 → tau 急剧缩小"""
    return 10.0 / (1.0 + 5.0 * c)


def tau_prefrontal(c):
    """PFC：α1 受体，低敏感。c 升高 → tau 保持较大"""
    return 20.0 / (1.0 + 0.5 * c)


# 模拟：一次 NE 爆发
pde = ChemicalPDE(dt=0.1)
C = np.array([0.3, 0.3, 0.1, 0.25])  # 基线浓度（局部稳态）
hist = []
taus_h = []
taus_p = []

for t in range(200):
    spike = 1.0 if t == 5 else 0.0  # 第 5 步爆发
    C = pde.step(C, spike)
    hist.append(C.copy())
    taus_h.append(tau_hippocampus(C[1]))
    taus_p.append(tau_prefrontal(C[2]))

hist = np.array(hist)
taus_h = np.array(taus_h)
taus_p = np.array(taus_p)

print("=== 爆发后各节点浓度峰值 ===")
for i, name in enumerate(["源(LC)", "海马", "PFC", "杏仁核"]):
    print(f"  {name:8} 峰值 {hist[:, i].max():.3f}  终值 {hist[-1, i]:.3f}")

print("\n=== tau 分化 ===")
print(f"  海马 tau: {taus_h[0]:.2f} → 最低 {taus_h.min():.2f}（记忆强写）")
print(f"  PFC  tau: {taus_p[0]:.2f} → 最低 {taus_p.min():.2f}（反应迟钝）")
print(f"  终值比：海马 {taus_h[-1]:.2f} / PFC {taus_p[-1]:.2f}")

# 画图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for i, (name, color) in enumerate(
    [("源(LC)", "tab:red"), ("海马", "tab:green"), ("PFC", "tab:blue"), ("杏仁核", "tab:orange")]
):
    axes[0].plot(hist[:, i], label=name, color=color, linewidth=1.8)
axes[0].axvline(5, color="gray", linestyle="--", alpha=0.5, label="NE 爆发")
axes[0].set_xlabel("tick")
axes[0].set_ylabel("浓度")
axes[0].set_title("4 隔室 PDE：同一个爆发，不同脑区不同浓度")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].plot(taus_h, label="海马 τ（α2 高敏）", color="tab:green", linewidth=1.8)
axes[1].plot(taus_p, label="PFC τ（α1 低敏）", color="tab:blue", linewidth=1.8)
axes[1].axvline(5, color="gray", linestyle="--", alpha=0.5)
axes[1].set_xlabel("tick")
axes[1].set_ylabel("τ（时间常数）")
axes[1].set_title("LNN 局部受体：同一个信号，τ 分化")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-pde-prototype.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-pde-prototype.png')}")
