# -*- coding: utf-8 -*-
"""生成论文 4.7.5 / 4.7.7 的实验图（中英双版）。

图 12：预测编码门控四场景
图 13：预测编码轴（动态阈值 + 共享波动率）
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT_ZH = os.path.join(os.path.dirname(__file__), "out")
OUT_EN = os.path.join(OUT_ZH, "en")
os.makedirs(OUT_ZH, exist_ok=True)
os.makedirs(OUT_EN, exist_ok=True)


def plot_gating(en=False):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] if en else ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    # 习惯化曲线：gated 从 0.92 衰减到 0.2
    exposures = np.arange(0, 11)
    gated = np.maximum(0.2, 1.0 - 0.08 * exposures)

    # 惊讶：第 11 次击穿
    surprise = 1.700

    # 情感偏见
    bias = 1.140

    # 现实检验：W_p 衰减
    wp = [0.95, 0.95 * (1 / (1 + (1.0 - 0.8) * 3.0))]
    wp_cum = [wp[0], wp[0] * 0.5]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    # 左上：习惯化
    axes[0, 0].plot(exposures, gated, "o-", color="tab:blue", linewidth=1.8)
    axes[0, 0].set_xlabel("Repeated exposures" if en else "重复暴露次数")
    axes[0, 0].set_ylabel("gated_signal")
    axes[0, 0].set_title("Habituation: gradual decay" if en else "习惯化：逐渐衰减")
    axes[0, 0].grid(alpha=0.3)

    # 右上：惊讶击穿
    axes[0, 1].bar(["habitual\n(10th)", "surprise\n(11th)"],
                   [0.2, surprise], color=["tab:gray", "tab:red"])
    axes[0, 1].axhline(0.5, color="orange", linestyle="--", label="Threshold" if en else "阈值")
    axes[0, 1].set_ylabel("gated_signal")
    axes[0, 1].set_title("Dishabituation: surprise breaks through" if en else "去习惯化：惊讶击穿")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    # 左下：情感偏见
    axes[1, 0].bar(["neutral prior\n(no bias)", "negative memory\n(bias)"],
                   [0.6, bias], color=["tab:gray", "tab:orange"])
    axes[1, 0].set_ylabel("gated_signal")
    axes[1, 0].set_title("Affective bias: neutral amplified" if en else "情感偏见：中性被放大")
    axes[1, 0].grid(alpha=0.3)

    # 右下：现实检验
    axes[1, 1].plot([0, 1], wp_cum, "o-", color="tab:purple", linewidth=1.8)
    axes[1, 1].set_xticks([0, 1])
    axes[1, 1].set_xticklabels(["before", "after"] if en else ["检验前", "检验后"])
    axes[1, 1].set_ylabel("W_p")
    axes[1, 1].set_title("Reality check: precision decay" if en else "现实检验：预测精度衰减")
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    name = "exp-pred-gating-en.png" if en else "exp-pred-gating.png"
    path = os.path.join(OUT_EN if en else OUT_ZH, name)
    plt.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


def plot_axis(en=False):
    plt.rcParams["font.sans-serif"] = ["DejaVu Sans"] if en else ["Microsoft YaHei", "SimHei"]
    plt.rcParams["axes.unicode_minus"] = False

    # 动态阈值 vs volatility
    vols = np.linspace(0, 0.6, 50)
    thresholds = 0.8 + vols * 0.5 - 0.9 * 0.2

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(vols, thresholds, color="tab:blue", linewidth=2)
    axes[0].axhline(0.8, color="gray", linestyle="--", alpha=0.5, label="Fixed 0.8" if en else "固定 0.8")
    axes[0].set_xlabel("System volatility" if en else "系统波动率")
    axes[0].set_ylabel("Dynamic threshold" if en else "动态阈值")
    axes[0].set_title("Threshold flows with volatility" if en else "阈值跟着波动率流动")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    # 共享：volatility → learning rate
    Q = vols * 10.0
    lr = 1.0 - np.exp(-Q)
    axes[1].plot(vols, lr, color="tab:green", linewidth=2)
    axes[1].set_xlabel("System volatility" if en else "系统波动率")
    axes[1].set_ylabel("Learning rate" if en else "学习率")
    axes[1].set_title("Exit axis: same volatility drives Q" if en else "出口轴：同一波动率驱动 Q")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    name = "exp-pred-axis-en.png" if en else "exp-pred-axis.png"
    path = os.path.join(OUT_EN if en else OUT_ZH, name)
    plt.savefig(path, dpi=130)
    plt.close(fig)
    print(f"saved {path}")


if __name__ == "__main__":
    plot_gating(en=False)
    plot_gating(en=True)
    plot_axis(en=False)
    plot_axis(en=True)
    print("done")
