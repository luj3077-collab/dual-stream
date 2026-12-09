# -*- coding: utf-8 -*-
"""论文新增实验图（中英双版）。

图 14：三态滞回 + NMDA 乘性饱和
图 15：R 空间特异性（海马 vs PFC）
图 16：时相性 vs 紧张性 DA
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.abspath(__file__))
OUT_ZH = os.path.join(BASE, "out")
OUT_EN = os.path.join(OUT_ZH, "en")
os.makedirs(OUT_ZH, exist_ok=True)
os.makedirs(OUT_EN, exist_ok=True)

sys.path.insert(0, BASE)


def fig_tristate(en=False):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] if en else ["Microsoft YaHei", "SimHei"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # 左：三态滞回
    np.random.seed(7)
    signal = 0.3 + 0.1 * np.random.randn(300)
    no_hys = [1 if s > 0.1 else (-1 if s < -0.1 else 0) for s in signal]
    # 有滞回
    state, cooldown, hys = 0, 0, []
    for s in signal:
        if cooldown > 0:
            cooldown -= 1
        elif state <= 0 and s > 0.15:
            state, cooldown = 1, 3
        elif state >= 0 and s < -0.15:
            state, cooldown = -1, 3
        hys.append(state)

    switches_no = sum(1 for i in range(1, len(no_hys)) if no_hys[i] != no_hys[i - 1])
    switches_hys = sum(1 for i in range(1, len(hys)) if hys[i] != hys[i - 1])

    axes[0].plot(signal, color="gray", alpha=0.4)
    axes[0].plot(no_hys, color="tab:red", alpha=0.5, label=f"no hysteresis ({switches_no})" if en else f"无滞回 ({switches_no}次)")
    axes[0].plot(hys, color="tab:green", linewidth=1.6, label=f"hysteresis ({switches_hys})" if en else f"有滞回 ({switches_hys}次)")
    axes[0].set_title("Tri-state: hysteresis prevents chatter" if en else "三态：滞回防抖")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # 右：NMDA 乘性饱和
    w = 0.1
    hist = []
    for _ in range(100):
        w += 0.05 * (1.0 - w)
        hist.append(w)
    axes[1].plot(hist, color="tab:blue", linewidth=1.8)
    axes[1].set_title("NMDA: multiplicative saturation" if en else "NMDA：乘性饱和")
    axes[1].set_xlabel("repetitions" if en else "重复次数")
    axes[1].set_ylabel("w_ij")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    name = "exp-tristate-en.png" if en else "exp-tristate.png"
    plt.savefig(os.path.join(OUT_EN if en else OUT_ZH, name), dpi=130)
    plt.close(fig)
    print(f"saved {name}")


def fig_spatial(en=False):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] if en else ["Microsoft YaHei", "SimHei"]
    fig, ax = plt.subplots(figsize=(8, 5))

    nodes = ["LC", "HPC" if en else "海马", "PFC", "AMY" if en else "杏仁核"]
    normal = [0.668, 0.832, 0.631, 0.877]
    tired = [0.683, 0.930, 0.417, 0.956]

    x = np.arange(len(nodes))
    width = 0.35
    ax.bar(x - width / 2, normal, width, label="normal R=1" if en else "正常 R=1", color="tab:blue")
    ax.bar(x + width / 2, tired, width, label="tired R=0.2" if en else "疲惫 R=0.2", color="tab:orange")
    ax.set_xticks(x)
    ax.set_xticklabels(nodes)
    ax.set_ylabel("NE concentration peak")
    ax.set_title("R spatial specificity: HPC up, PFC down" if en else "R 空间特异性：海马升高、PFC 降低")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    name = "exp-spatial-en.png" if en else "exp-spatial.png"
    plt.savefig(os.path.join(OUT_EN if en else OUT_ZH, name), dpi=130)
    plt.close(fig)
    print(f"saved {name}")


def fig_tonic(en=False):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] if en else ["Microsoft YaHei", "SimHei"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # 左：phasic vs tonic
    n = 300
    t = np.arange(n)
    phasic = 0.3 + 0.7 * np.exp(-((t % 60) - 5) ** 2 / 20.0)
    tonic = np.zeros(n)
    alpha = 0.0006
    for i in range(n):
        tonic[i] = (tonic[i - 1] if i > 0 else 0.3) * (1 - alpha) + alpha * phasic[i]

    axes[0].plot(phasic, color="tab:red", alpha=0.6, label="phasic (instant)")
    axes[0].plot(tonic, color="tab:green", linewidth=2, label="tonic (low-pass)")
    axes[0].set_title("Phasic vs tonic DA" if en else "时相性 vs 紧张性 DA")
    axes[0].set_xlabel("tick")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # 右：W_p 平衡点
    ticks = np.arange(400)
    wp_normal, wp_tired = [], []
    for R, arr in [(1.0, wp_normal), (0.2, wp_tired)]:
        wp = 0.7
        for _ in ticks:
            da_tonic = 0.333 if R > 0.5 else 0.057
            recovery = 0.0043 * da_tonic
            wp = wp * 0.998 + recovery
            arr.append(wp)
    axes[1].plot(wp_normal, label="normal" if en else "正常", color="tab:blue")
    axes[1].plot(wp_tired, label="tired" if en else "疲惫", color="tab:orange")
    axes[1].set_title("W_p equilibrium: tired = more rigid" if en else "W_p 平衡点：疲惫时更僵")
    axes[1].set_xlabel("tick")
    axes[1].set_ylabel("W_p")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    name = "exp-tonic-en.png" if en else "exp-tonic.png"
    plt.savefig(os.path.join(OUT_EN if en else OUT_ZH, name), dpi=130)
    plt.close(fig)
    print(f"saved {name}")


if __name__ == "__main__":
    for en in (False, True):
        fig_tristate(en)
        fig_spatial(en)
        fig_tonic(en)
    print("done")
