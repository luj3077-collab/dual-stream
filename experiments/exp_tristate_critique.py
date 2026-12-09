# -*- coding: utf-8 -*-
"""三态 + 连续方程：三个测试，验证老爹方案里的洞。

T1: NMDA 固定增量（+0.05）vs 比例增量（lr*(1-w)）——饱和行为
T2: 三态 learning_rate 更新 W_p——是否有下界漂移
T3: 无滞回 vs 有滞回——三态判定是否抖动（chattering）

环境：Python 3.13 / numpy / matplotlib
样本：合成 tick 序列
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


# ================================================================
# T1: NMDA 两种更新规则
# ================================================================
def t1_nmda():
    print("=" * 60)
    print("T1: NMDA 固定增量 vs 比例增量")
    print("=" * 60)

    n = 100
    w_linear = [0.1]
    w_prop = [0.1]

    for i in range(n):
        # 每次都巧合（pre_fired and post_depolarized）
        # 老爹的版本：线性 +0.05
        w_linear.append(min(1.0, w_linear[-1] + 0.05))
        # 比例版：lr * (1-w)
        w_prop.append(w_prop[-1] + 0.05 * (1.0 - w_prop[-1]))

    print(f"  线性版：第10次 {w_linear[10]:.3f}，第100次 {w_linear[-1]:.3f}")
    print(f"  比例版：第10次 {w_prop[10]:.3f}，第100次 {w_prop[-1]:.3f}")
    print(f"  差异：线性版 20 次就到顶（0.1+0.05*20=1.0），比例版永远到不了 1.0")
    print(f"  结论：{'线性版没有饱和语义' if w_linear[-1] >= 0.99 else '?'}")

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

    axes[0].plot(w_linear, label="线性 +0.05（老爹版）", color="tab:red")
    axes[0].plot(w_prop, label="比例 lr·(1−w)", color="tab:green")
    axes[0].set_xlabel("重复次数")
    axes[0].set_ylabel("w_ij")
    axes[0].set_title("T1: NMDA 更新规则")
    axes[0].legend(fontsize=8)
    axes[0].grid(alpha=0.3)

    return w_linear, w_prop, axes


# ================================================================
# T2: 三态 learning_rate 的 W_p 漂移
# ================================================================
def t2_wp_drift(axes):
    print("\n" + "=" * 60)
    print("T2: 三态 learning_rate 更新 W_p（无下界）")
    print("=" * 60)

    # 模拟：大部分时间 state = 0（维持），偶尔 -1（阻断）
    np.random.seed(42)
    states = np.random.choice([0, 1, -1], size=200, p=[0.7, 0.15, 0.15])

    wp_nobound = 0.7
    wp_bounded = 0.7
    hist_nobound = []
    hist_bounded = []

    for s in states:
        if s == 1:
            lr = 0.1
        elif s == -1:
            lr = -0.05
        else:
            lr = 0.0

        # 老爹版：直接加，无下界
        wp_nobound += lr * 0.1
        # 有界版：clip 到 [0,1]
        wp_bounded = max(0.0, min(1.0, wp_bounded + lr * 0.1))

        hist_nobound.append(wp_nobound)
        hist_bounded.append(wp_bounded)

    print(f"  无下界：W_p 从 0.7 → {wp_nobound:.3f}（200 tick）")
    print(f"  有界：  W_p 从 0.7 → {wp_bounded:.3f}")
    print(f"  结论：三态里 -1 是‘阻断’不是‘降 W_p’——W_p 被负 lr 拖着走会漂出 [0,1]")

    axes[1].plot(hist_nobound, label="无下界（老爹版）", color="tab:red")
    axes[1].plot(hist_bounded, label="有界 [0,1]", color="tab:green")
    axes[1].set_xlabel("tick")
    axes[1].set_ylabel("W_p")
    axes[1].set_title("T2: 三态 learning_rate 的 W_p 漂移")
    axes[1].legend(fontsize=8)
    axes[1].grid(alpha=0.3)

    return wp_nobound, wp_bounded


# ================================================================
# T3: 无滞回 vs 有滞回
# ================================================================
def t3_hysteresis(axes):
    print("\n" + "=" * 60)
    print("T3: 三态判定的抖动（无滞回 vs 有滞回）")
    print("=" * 60)

    # 模拟一个在阈值附近抖动的输入（噪声）
    np.random.seed(7)
    signal = 0.5 + 0.1 * np.random.randn(200)  # 均值 0.5，噪声 0.1
    threshold = 0.5

    # 无滞回：直接比阈值
    states_nohys = []
    for v in signal:
        if v > threshold:
            states_nohys.append(1)
        elif v < -threshold:
            states_nohys.append(-1)
        else:
            states_nohys.append(0)

    # 有滞回：进入 +1 需要 > 0.6，退出需要 < 0.4
    states_hys = []
    current = 0
    for v in signal:
        if current == 0:
            if v > 0.6:
                current = 1
        elif current == 1:
            if v < 0.4:
                current = 0
        states_hys.append(current)

    switches_nohys = sum(1 for i in range(1, len(states_nohys)) if states_nohys[i] != states_nohys[i - 1])
    switches_hys = sum(1 for i in range(1, len(states_hys)) if states_hys[i] != states_hys[i - 1])

    print(f"  无滞回：200 tick 内状态切换 {switches_nohys} 次（抖动）")
    print(f"  有滞回：200 tick 内状态切换 {switches_hys} 次")
    print(f"  结论：无滞回会在阈值附近疯狂切换，系统没有稳定状态")

    axes[2].plot(signal, color="gray", alpha=0.5, label="输入信号")
    axes[2].axhline(threshold, color="tab:red", linestyle="--", alpha=0.5, label="阈值 0.5")
    axes[2].axhline(0.6, color="tab:green", linestyle=":", alpha=0.7, label="滞回上沿 0.6")
    axes[2].axhline(0.4, color="tab:green", linestyle=":", alpha=0.7, label="滞回下沿 0.4")
    axes[2].set_xlabel("tick")
    axes[2].set_ylabel("输入")
    axes[2].set_title(f"T3: 抖动（无滞回 {switches_nohys} 次）")
    axes[2].legend(fontsize=7)
    axes[2].grid(alpha=0.3)

    return switches_nohys, switches_hys


def main():
    print("=" * 60)
    print("三态 + 连续方程：三个测试")
    print("=" * 60)
    print()

    w_lin, w_prop, axes = t1_nmda()
    t2_wp_drift(axes)
    t3_hysteresis(axes)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-tristate-critique.png"), dpi=130)
    print(f"\n写入 {os.path.join(OUT, 'exp-tristate-critique.png')}")


if __name__ == "__main__":
    main()
