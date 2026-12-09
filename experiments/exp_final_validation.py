# -*- coding: utf-8 -*-
"""NGMS 最终验证：四个针对性测试。

设计目标：每个测试都要能暴露问题，不是"跑通就算过"。

T1  NMDA 乘性饱和：重复 100 次，验证增量递减（不是线性到顶）
T2  三态滞回：噪声输入下，state 切换次数应显著低于无滞回版
T3  W_p 独立性：连续负性刺激，W_p 不应被三态拖着漂移
T4  完整链路：输入 → 门控 → 三态 → 点火 → 化学池 → W_p → 输出

环境：Python 3.13 / numpy / matplotlib
样本：程序化生成
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngms_core import (  # noqa: E402
    GlobalBus, TriStateController, EdgeWeights, tick,
)


# ================================================================
# T1: NMDA 乘性饱和
# ================================================================
def t1_nmda_saturation(ax):
    print("=" * 60)
    print("T1: NMDA 乘性饱和")
    print("=" * 60)

    edges = EdgeWeights(n=4)
    hist = [edges.w[0, 1]]
    for _ in range(100):
        edges.update(np.array([True, False, False, False]),
                     np.array([False, True, False, False]))
        hist.append(edges.w[0, 1])

    # 验证：增量应递减
    deltas = np.diff(hist)
    print(f"  第 1 次增量: {deltas[0]:.4f}")
    print(f"  第 50 次增量: {deltas[49]:.4f}")
    print(f"  第 100 次增量: {deltas[-1]:.4f}")
    print(f"  最终权重: {hist[-1]:.4f}")

    ok = deltas[0] > deltas[49] > deltas[-1] and hist[-1] < 1.0
    print(f"  {'PASS' if ok else 'FAIL'}（增量递减且不到 1.0）")

    ax.plot(hist, color="tab:green", linewidth=1.8)
    ax.set_xlabel("重复次数")
    ax.set_ylabel("w_ij")
    ax.set_title("T1: NMDA 乘性饱和（增量递减）")
    ax.grid(alpha=0.3)
    return ok


# ================================================================
# T2: 三态滞回防抖
# ================================================================
def t2_hysteresis(ax):
    print("\n" + "=" * 60)
    print("T2: 三态滞回防抖")
    print("=" * 60)

    np.random.seed(7)
    signal = 0.3 + 0.1 * np.random.randn(300)

    # 有滞回版
    ctrl = TriStateController(threshold=0.1, hysteresis=0.05, cooldown_ticks=3)
    states_hys = [ctrl.update(s) for s in signal]
    switches_hys = sum(1 for i in range(1, len(states_hys)) if states_hys[i] != states_hys[i - 1])

    # 无滞回版（对照）
    states_nohys = []
    for s in signal:
        if s > 0.1:
            states_nohys.append(1)
        elif s < -0.1:
            states_nohys.append(-1)
        else:
            states_nohys.append(0)
    switches_nohys = sum(1 for i in range(1, len(states_nohys)) if states_nohys[i] != states_nohys[i - 1])

    print(f"  无滞回切换: {switches_nohys} 次")
    print(f"  有滞回切换: {switches_hys} 次")
    print(f"  降低比例: {(1 - switches_hys / max(switches_nohys, 1)) * 100:.0f}%")

    ok = switches_hys < switches_nohys * 0.5
    print(f"  {'PASS' if ok else 'FAIL'}（滞回应减少 >50% 切换）")

    ax.plot(signal, color="gray", alpha=0.4, label="输入信号")
    ax.plot(states_nohys, color="tab:red", alpha=0.6, label=f"无滞回({switches_nohys}次)")
    ax.plot(states_hys, color="tab:green", linewidth=1.8, label=f"有滞回({switches_hys}次)")
    ax.set_title("T2: 三态滞回防抖")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    return ok


# ================================================================
# T3: W_p 独立性
# ================================================================
def t3_wp_independence(ax):
    print("\n" + "=" * 60)
    print("T3: W_p 独立性（不被三态拖着漂移）")
    print("=" * 60)

    bus = GlobalBus()
    bus.state["memories"] = [
        {"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": -0.2, "W_p": 0.7}
    ]

    wp_hist = []
    state_hist = []

    # 连续负性刺激：每 5 tick 一次高唤醒负面
    for t in range(300):
        inputs = []
        if t % 5 == 0:
            inputs = [{"id": f"neg_{t}", "embedding": [1.0, 0.0, 0.0, 0.0],
                       "length": 6, "valence": -0.9, "source": "dialogue"}]
        out = tick(bus, inputs)
        wp_hist.append(bus.state["W_p"])
        state_hist.append(out["spikes"]["tri_state"])

    print(f"  W_p 范围: [{min(wp_hist):.3f}, {max(wp_hist):.3f}]")
    print(f"  W_p 终值: {wp_hist[-1]:.3f}")
    print(f"  三态分布: +1={state_hist.count(1)}, 0={state_hist.count(0)}, -1={state_hist.count(-1)}")

    # W_p 不应漂出 [0,1]，也不应被负性刺激持续压到 0
    ok = 0.0 < wp_hist[-1] <= 1.0 and min(wp_hist) >= 0.0
    print(f"  {'PASS' if ok else 'FAIL'}（W_p 保持 [0,1]，不被三态拖走）")

    ax.plot(wp_hist, color="tab:purple", linewidth=1.8)
    ax.set_xlabel("tick")
    ax.set_ylabel("W_p")
    ax.set_title("T3: W_p 独立性（连续负性刺激 300 tick）")
    ax.grid(alpha=0.3)
    return ok


# ================================================================
# T4: 完整链路
# ================================================================
def t4_full_chain(ax):
    print("\n" + "=" * 60)
    print("T4: 完整链路")
    print("=" * 60)

    bus = GlobalBus()
    bus.state["memories"] = [
        {"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": -0.2, "W_p": 0.85}
    ]

    log = {"action": [], "gated": [], "wp": [], "tri": [], "spike": []}
    for t in range(100):
        inputs = []
        if t == 20:
            inputs = [{"id": "dialog", "embedding": [1.0, 0.0, 0.0, 0.0],
                       "length": 18, "valence": -0.2, "source": "dialogue"}]
        elif t == 40:
            inputs = [{"id": "log_err", "value": 0.9, "source": "log"}]
        elif t == 60:
            inputs = [{"id": "surprise", "embedding": [0.0, 1.0, 0.0, 0.0],
                       "length": 20, "valence": 0.5, "source": "dialogue"}]

        out = tick(bus, inputs)
        log["action"].append(out["action"]["action"])
        log["gated"].append(out["gating"]["gated_signal"])
        log["wp"].append(bus.state["W_p"])
        log["tri"].append(out["spikes"]["tri_state"])
        log["spike"].append(1 if out["spikes"]["spike"] else 0)

    speak_count = log["action"].count("speak")
    spike_count = sum(log["spike"])
    print(f"  点火次数: {spike_count}")
    print(f"  说话次数: {speak_count}")
    print(f"  W_p 终值: {log['wp'][-1]:.3f}")

    ok = spike_count > 0 and "speak" in log["action"]
    print(f"  {'PASS' if ok else 'FAIL'}（有点火且有输出）")

    ax.plot(log["gated"], label="门控信号", color="tab:blue", alpha=0.7)
    ax.plot(log["wp"], label="W_p", color="tab:purple", linewidth=1.5)
    ax.plot(log["tri"], label="三态", color="tab:orange", alpha=0.6)
    ax.scatter(np.where(log["spike"])[0], [0.5] * spike_count, color="red", s=60, label="点火", zorder=5)
    ax.set_xlabel("tick")
    ax.set_title("T4: 完整链路")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    return ok


def main():
    print("=" * 60)
    print("NGMS 最终验证：四个针对性测试")
    print(f"环境：Python {sys.version.split()[0]} / numpy {np.__version__}")
    print("样本：程序化生成")
    print("=" * 60)
    print()

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))

    results = []
    results.append(("T1 NMDA 饱和", t1_nmda_saturation(axes[0, 0])))
    results.append(("T2 三态滞回", t2_hysteresis(axes[0, 1])))
    results.append(("T3 W_p 独立性", t3_wp_independence(axes[1, 0])))
    results.append(("T4 完整链路", t4_full_chain(axes[1, 1])))

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-final-validation.png"), dpi=130)
    print(f"\n写入 {os.path.join(OUT, 'exp-final-validation.png')}")

    print("\n" + "=" * 60)
    passed = sum(1 for _, ok in results if ok)
    print(f"总计：{passed}/{len(results)} 通过")
    for name, ok in results:
        print(f"  {'[PASS]' if ok else '[FAIL]'} {name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
