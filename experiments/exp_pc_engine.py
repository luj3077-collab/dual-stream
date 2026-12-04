# -*- coding: utf-8 -*-
"""预测编码引擎：验证老爹的 PredictiveCodingEngine + 过程噪声对比。

对比：
- v1：老爹原版（无过程噪声）
- v2：加过程噪声 Q（防止 sigma2_trait 无限收缩）

场景：
A. 稳定用户（25 字左右）
B. 用户变化（前 10 轮 15 字，后 10 轮 40 字）——看系统能否跟上
C. 冷启动误报（前 3 轮 2 字）

敏感性：sigma2_trait × obs_sigma2。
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


class Engine:
    def __init__(self, mu=15.0, sigma2_trait=100.0, obs_sigma2=10.0, process_noise=0.0):
        self.mu = mu
        self.sigma2_trait = sigma2_trait
        self.obs_sigma2 = obs_sigma2
        self.Q = process_noise  # 过程噪声

    def step(self, x_obs, history_turns, R_state=0.5):
        if self.Q > 0:
            self.sigma2_trait += self.Q  # 每步增加不确定性

        epsilon = x_obs - self.mu
        total_variance = self.sigma2_trait + self.obs_sigma2
        z_score = abs(epsilon) / np.sqrt(total_variance)
        W_p = self.sigma2_trait / total_variance

        if history_turns < 3:
            W_p = W_p * 0.1
        W_p = W_p * (0.5 + 0.5 * R_state)

        self.mu = self.mu + W_p * epsilon
        self.sigma2_trait = (1.0 - W_p) * self.sigma2_trait

        return z_score, self.mu, W_p, self.sigma2_trait


def run_scenario(name, series, Q=0.0, sigma2_trait=100.0):
    eng = Engine(sigma2_trait=sigma2_trait, process_noise=Q)
    zs, mus, wps, s2s = [], [], [], []
    for i, x in enumerate(series):
        z, mu, wp, s2 = eng.step(x, history_turns=i, R_state=0.5)
        zs.append(z)
        mus.append(mu)
        wps.append(wp)
        s2s.append(s2)
    return np.array(zs), np.array(mus), np.array(wps), np.array(s2s)


# 场景
stable = [25] * 20
shift = [15] * 10 + [40] * 10  # 用户变了
cold = [2, 2, 2] + [25] * 17   # 冷启动

print("=== 场景对比（无过程噪声 vs 有 Q=5） ===\n")
for name, series in [("稳定用户", stable), ("用户变化", shift), ("冷启动", cold)]:
    z1, mu1, wp1, s21 = run_scenario(name, series, Q=0.0)
    z2, mu2, wp2, s22 = run_scenario(name, series, Q=5.0)
    print(f"【{name}】")
    print(f"  无Q：最终 mu={mu1[-1]:.1f}  最终 σ^2={s21[-1]:.1f}  最终 W_p={wp1[-1]:.3f}  Z 均值={z1.mean():.2f}")
    print(f"  有Q：最终 mu={mu2[-1]:.1f}  最终 σ^2={s22[-1]:.1f}  最终 W_p={wp2[-1]:.3f}  Z 均值={z2.mean():.2f}")
    print()

# 用户变化场景：看 mu 跟不跟得上
print("=== 用户变化场景：mu 追踪（用户从15字变成40字） ===")
z1, mu1, _, _ = run_scenario("shift", shift, Q=0.0)
z2, mu2, _, _ = run_scenario("shift", shift, Q=5.0)
print(f"  无Q：第 10 轮 mu={mu1[9]:.1f} → 第 20 轮 mu={mu1[-1]:.1f}（差 {mu1[-1]-mu1[9]:.1f}）")
print(f"  有Q：第 10 轮 mu={mu2[9]:.1f} → 第 20 轮 mu={mu2[-1]:.1f}（差 {mu2[-1]-mu2[9]:.1f}）")

# 敏感性分析（有 Q 版本）
print("\n=== 敏感性分析（冷启动误报率 + 三特征检出率，有 Q） ===")
print(f"{'σ^2_trait':>10} {'obs^2':>6} {'冷启动Z均值':>12} {'用户变化Z峰值':>14}")
for st in [50, 100, 200]:
    for os2 in [5, 10, 20]:
        zc, _, _, _ = run_scenario("cold", cold, Q=5.0, sigma2_trait=st)
        zs2, _, _, _ = run_scenario("shift", shift, Q=5.0, sigma2_trait=st)
        # 重建引擎以换 obs_sigma2
        eng = Engine(sigma2_trait=st, obs_sigma2=os2, process_noise=5.0)
        zc2 = [eng.step(x, i, 0.5)[0] for i, x in enumerate(cold)]
        eng2 = Engine(sigma2_trait=st, obs_sigma2=os2, process_noise=5.0)
        zs3 = [eng2.step(x, i, 0.5)[0] for i, x in enumerate(shift)]
        print(f"{st:>10} {os2:>6} {np.mean(zc2):>12.2f} {max(zs3):>14.2f}")

# 画图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for label, Q, color in [("无过程噪声", 0.0, "tab:blue"), ("有 Q=5", 5.0, "tab:orange")]:
    z, mu, wp, s2 = run_scenario("shift", shift, Q=Q)
    axes[0].plot(mu, label=f"{label}：mu", color=color, linewidth=1.8)
axes[0].axvline(10, color="gray", linestyle="--", alpha=0.5, label="用户行为改变")
axes[0].set_xlabel("轮次")
axes[0].set_ylabel("mu（预期字长）")
axes[0].set_title("用户变化场景：mu 追踪能力")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

for label, Q, color in [("无过程噪声", 0.0, "tab:blue"), ("有 Q=5", 5.0, "tab:orange")]:
    z, mu, wp, s2 = run_scenario("shift", shift, Q=Q)
    axes[1].plot(wp, label=f"{label}：W_p", color=color, linewidth=1.8)
axes[1].axvline(10, color="gray", linestyle="--", alpha=0.5)
axes[1].set_xlabel("轮次")
axes[1].set_ylabel("W_p（改写权限）")
axes[1].set_title("W_p 随时间：会趋近 0 吗")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-pc-engine.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-pc-engine.png')}")
