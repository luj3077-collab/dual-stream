# -*- coding: utf-8 -*-
"""HGF 动态 Q 验证：volatility 学习。

对比三种：
- 无 Q：僵化（sigma2_trait 收缩到 0）
- 固定 Q=5：适应但无法区分“正常波动”和“真变了”
- HGF 动态 Q：volatility 学习，稳定时低、突变时高

场景：
A. 稳定用户
B. 突然变化（15 → 40）
C. 变化后稳定（15 → 40 → 40，看 Q 是否回落）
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


class Kalman:
    """无 Q / 固定 Q 的简单版本。"""

    def __init__(self, mu=15.0, sigma2_trait=100.0, obs_sigma2=10.0, Q=0.0):
        self.mu = mu
        self.sigma2_trait = sigma2_trait
        self.obs_sigma2 = obs_sigma2
        self.Q = Q

    def step(self, x_obs, i, R=0.5):
        if self.Q > 0:
            self.sigma2_trait += self.Q
        e = x_obs - self.mu
        tv = self.sigma2_trait + self.obs_sigma2
        z = abs(e) / np.sqrt(tv)
        wp = self.sigma2_trait / tv
        if i < 3:
            wp *= 0.1
        wp *= (0.5 + 0.5 * R)
        self.mu += wp * e
        self.sigma2_trait = (1.0 - wp) * self.sigma2_trait
        return z, self.mu, wp, self.sigma2_trait, self.Q


class HGF:
    """动态 Q：volatility 学习（老爹的 HGF 版本）。"""

    def __init__(self, mu=15.0, sigma2_trait=100.0, obs_sigma2=10.0):
        self.mu = mu
        self.sigma2_trait = sigma2_trait
        self.obs_sigma2 = obs_sigma2
        self.Q_base = 1.0
        self.Q_current = self.Q_base
        self.volatility = 0.0

    def step(self, x_obs, i, R=0.5):
        # 1. 使用当前 Q
        self.sigma2_trait += self.Q_current

        # 2. 预测
        e = x_obs - self.mu
        tv = self.sigma2_trait + self.obs_sigma2
        z = abs(e) / np.sqrt(tv)
        wp = self.sigma2_trait / tv

        # 3. 更新
        if i < 3:
            wp *= 0.1
        wp *= (0.5 + 0.5 * R)
        self.mu += wp * e
        self.sigma2_trait = (1.0 - wp) * self.sigma2_trait

        # 4. 核心：波动率学习
        alpha = 0.1
        self.volatility = (1 - alpha) * self.volatility + alpha * (z ** 2)
        self.Q_current = min(self.Q_base + self.volatility * 2.0, 20.0)

        return z, self.mu, wp, self.sigma2_trait, self.Q_current


def run(model_cls, series, **kw):
    m = model_cls(**kw)
    zs, mus, wps, s2s, qs = [], [], [], [], []
    for i, x in enumerate(series):
        z, mu, wp, s2, q = m.step(x, i)
        zs.append(z); mus.append(mu); wps.append(wp); s2s.append(s2); qs.append(q)
    return (np.array(zs), np.array(mus), np.array(wps), np.array(s2s), np.array(qs))


# 场景
stable = [25] * 30
change = [15] * 15 + [40] * 15
recover = [15] * 15 + [40] * 10 + [40] * 10  # 变化后保持

print("=== 三模型对比 ===\n")
for name, series in [("稳定", stable), ("突变", change), ("变化后稳定", recover)]:
    z0, mu0, _, s20, _ = run(Kalman, series, Q=0.0)
    z1, mu1, _, s21, _ = run(Kalman, series, Q=5.0)
    z2, mu2, _, s22, q2 = run(HGF, series)
    print(f"【{name}】")
    print(f"  无Q  : 最终 mu={mu0[-1]:.1f}  sigma2={s20[-1]:.1f}")
    print(f"  固定Q: 最终 mu={mu1[-1]:.1f}  sigma2={s21[-1]:.1f}")
    print(f"  HGF  : 最终 mu={mu2[-1]:.1f}  sigma2={s22[-1]:.1f}  最终 Q={q2[-1]:.1f}  Q峰值={q2.max():.1f}")
    print()

# 画图
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for label, arr, color in [
    ("无 Q", run(Kalman, change, Q=0.0)[1], "tab:blue"),
    ("固定 Q=5", run(Kalman, change, Q=5.0)[1], "tab:orange"),
    ("HGF 动态 Q", run(HGF, change)[1], "tab:green"),
]:
    axes[0].plot(arr, label=label, color=color, linewidth=1.8)
axes[0].axvline(15, color="gray", linestyle="--", alpha=0.5, label="用户变化")
axes[0].set_xlabel("轮次")
axes[0].set_ylabel("mu")
axes[0].set_title("突变场景：mu 追踪")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

_, _, _, _, q_series = run(HGF, change)
axes[1].plot(q_series, color="tab:green", linewidth=1.8, label="HGF 的 Q")
axes[1].axvline(15, color="gray", linestyle="--", alpha=0.5, label="用户变化")
axes[1].set_xlabel("轮次")
axes[1].set_ylabel("Q（过程噪声）")
axes[1].set_title("HGF：Q 随波动率自动升降")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

_, _, _, _, q_rec = run(HGF, recover)
axes[2].plot(q_rec, color="tab:purple", linewidth=1.8, label="HGF 的 Q")
axes[2].axvline(15, color="gray", linestyle="--", alpha=0.5, label="变化开始")
axes[2].axvline(25, color="gray", linestyle=":", alpha=0.5, label="变化后稳定")
axes[2].set_xlabel("轮次")
axes[2].set_ylabel("Q")
axes[2].set_title("变化后稳定：Q 会回落吗")
axes[2].grid(alpha=0.3)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-hgf.png"), dpi=130)
print(f"写入 {os.path.join(OUT, 'exp-hgf.png')}")
