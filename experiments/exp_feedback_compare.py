# -*- coding: utf-8 -*-
"""回写对照测试：无回写 vs 有回写。

两个回写：
  A. L4 → L1.5 自我感知（说出去的话变成下一轮输入）
  B. L3 → L0 资源调制（负性记忆消耗 R）

场景：
  S1 负性记忆积累（看 R 是否被拖下来）
  S2 连续说话（看自我感知是否自激）
  S3 完整混合（情绪 + 对话 + 日志）

指标：
  R 终值、R 范围、speak 次数、gated 均值、W_p 终值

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
from ngms_core import GlobalBus, tick  # noqa: E402


def run_scenario(scenario, enable_feedback, n_ticks=300):
    """跑一个场景，返回指标。"""
    bus = GlobalBus()
    # 预置负性记忆（S1/S3 用）
    if scenario in ("negative", "mixed"):
        bus.state["memories"] = [
            {"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": -0.8, "W_p": 0.9},
            {"embedding": np.array([0.0, 1.0, 0.0, 0.0]), "valence": -0.6, "W_p": 0.7},
        ]

    log = {"action": [], "gated": [], "R": [], "wp": [], "self_input": []}

    for t in range(n_ticks):
        inputs = []
        if scenario == "negative":
            # 每 10 tick 一次负面输入
            if t % 10 == 0:
                inputs = [{"id": f"neg_{t}", "embedding": [1.0, 0.0, 0.0, 0.0],
                           "length": 8, "valence": -0.9, "source": "dialogue"}]
        elif scenario == "talk":
            # 每 5 tick 一次正常对话（高信息量）
            if t % 5 == 0:
                inputs = [{"id": f"talk_{t}", "embedding": [1.0, 0.0, 0.0, 0.0],
                           "length": 25, "valence": 0.0, "source": "dialogue"}]
        elif scenario == "mixed":
            if t % 8 == 0:
                inputs = [{"id": f"talk_{t}", "embedding": [1.0, 0.0, 0.0, 0.0],
                           "length": 20, "valence": -0.3, "source": "dialogue"}]
            elif t % 20 == 0:
                inputs = [{"id": f"log_{t}", "value": 0.5, "source": "log"}]

        out = tick(bus, inputs, enable_feedback=enable_feedback)
        log["action"].append(out["action"]["action"])
        log["gated"].append(out["gating"]["gated_signal"])
        log["R"].append(out["R"])
        log["wp"].append(bus.state["W_p"])
        log["self_input"].append(bus.state["self_input"])

    return {k: np.array(v) for k, v in log.items()}


def main():
    print("=" * 70)
    print("回写对照测试：无回写 vs 有回写")
    print(f"环境：Python {sys.version.split()[0]} / numpy {np.__version__}")
    print("样本：程序化生成")
    print("=" * 70)

    scenarios = [
        ("negative", "S1 负性记忆积累"),
        ("talk", "S2 连续说话"),
        ("mixed", "S3 完整混合"),
    ]

    results = {}
    for key, name in scenarios:
        no_fb = run_scenario(key, enable_feedback=False)
        with_fb = run_scenario(key, enable_feedback=True)
        results[key] = (no_fb, with_fb)

        print(f"\n[{name}]")
        print(f"  {'指标':14} {'无回写':>10} {'有回写':>10} {'差异':>10}")
        for metric, label in [("R", "R 终值"), ("R", "R 最小值"), ("action", "speak 次数"), ("gated", "gated 均值"), ("wp", "W_p 终值")]:
            if metric == "action":
                v1 = (no_fb[metric] == "speak").sum()
                v2 = (with_fb[metric] == "speak").sum()
            elif metric == "R" and label == "R 最小值":
                v1 = no_fb[metric].min()
                v2 = with_fb[metric].min()
            else:
                v1 = no_fb[metric][-1] if metric != "gated" else no_fb[metric].mean()
                v2 = with_fb[metric][-1] if metric != "gated" else with_fb[metric].mean()
            print(f"  {label:14} {v1:>10.3f} {v2:>10.3f} {v2 - v1:>+10.3f}")

    # 画图
    fig, axes = plt.subplots(3, 2, figsize=(14, 10))

    for row, (key, name) in enumerate(scenarios):
        no_fb, with_fb = results[key]

        axes[row, 0].plot(no_fb["R"], label="无回写", color="tab:gray", alpha=0.7)
        axes[row, 0].plot(with_fb["R"], label="有回写", color="tab:blue", linewidth=1.8)
        axes[row, 0].set_ylabel("R")
        axes[row, 0].set_title(f"{name}: 资源 R")
        axes[row, 0].legend(fontsize=8)
        axes[row, 0].grid(alpha=0.3)

        axes[row, 1].plot(no_fb["gated"], label="无回写", color="tab:gray", alpha=0.7)
        axes[row, 1].plot(with_fb["gated"], label="有回写", color="tab:orange", linewidth=1.8)
        axes[row, 1].set_ylabel("gated")
        axes[row, 1].set_title(f"{name}: 门控信号")
        axes[row, 1].legend(fontsize=8)
        axes[row, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-feedback-compare.png"), dpi=130)
    print(f"\n写入 {os.path.join(OUT, 'exp-feedback-compare.png')}")


if __name__ == "__main__":
    main()
