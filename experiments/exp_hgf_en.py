# -*- coding: utf-8 -*-
"""HGF 动态 Q 英文版图（论文英文版专用）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out", "en")
os.makedirs(OUT, exist_ok=True)


class Kalman:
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
    def __init__(self, mu=15.0, sigma2_trait=100.0, obs_sigma2=10.0):
        self.mu = mu
        self.sigma2_trait = sigma2_trait
        self.obs_sigma2 = obs_sigma2
        self.Q_base = 1.0
        self.Q_current = self.Q_base
        self.volatility = 0.0

    def step(self, x_obs, i, R=0.5):
        self.sigma2_trait += self.Q_current
        e = x_obs - self.mu
        tv = self.sigma2_trait + self.obs_sigma2
        z = abs(e) / np.sqrt(tv)
        wp = self.sigma2_trait / tv
        if i < 3:
            wp *= 0.1
        wp *= (0.5 + 0.5 * R)
        self.mu += wp * e
        self.sigma2_trait = (1.0 - wp) * self.sigma2_trait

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


stable = [25] * 30
change = [15] * 15 + [40] * 15
recover = [15] * 15 + [40] * 20

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for label, arr, color in [
    ("No Q", run(Kalman, change, Q=0.0)[1], "tab:blue"),
    ("Fixed Q=5", run(Kalman, change, Q=5.0)[1], "tab:orange"),
    ("HGF dynamic Q", run(HGF, change)[1], "tab:green"),
]:
    axes[0].plot(arr, label=label, color=color, linewidth=1.8)
axes[0].axvline(15, color="gray", linestyle="--", alpha=0.5, label="User changes")
axes[0].set_xlabel("Turn")
axes[0].set_ylabel("mu")
axes[0].set_title("Abrupt change: mu tracking")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

_, _, _, _, q_series = run(HGF, change)
axes[1].plot(q_series, color="tab:green", linewidth=1.8, label="HGF Q")
axes[1].axvline(15, color="gray", linestyle="--", alpha=0.5, label="User changes")
axes[1].set_xlabel("Turn")
axes[1].set_ylabel("Q (process noise)")
axes[1].set_title("HGF: Q rises with volatility")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

_, _, _, _, q_rec = run(HGF, recover)
axes[2].plot(q_rec, color="tab:purple", linewidth=1.8, label="HGF Q")
axes[2].axvline(15, color="gray", linestyle="--", alpha=0.5, label="Change starts")
axes[2].set_xlabel("Turn")
axes[2].set_ylabel("Q")
axes[2].set_title("After adaptation: does Q fall back")
axes[2].grid(alpha=0.3)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-hgf-en.png"), dpi=130)
print("saved exp-hgf-en.png")
