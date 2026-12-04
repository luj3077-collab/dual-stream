# -*- coding: utf-8 -*-
"""SSI v2：加入贝叶斯先验 + 温启动 + EMA 基线。

对比：
- v1：原始（avg 从历史算，无先验，无温启动）
- v2：先验（avg_len=15, avg_gap=30）+ 温启动（前 3 轮不报警）+ EMA(α=0.2)

5 个场景，重点看 v2 是否消除冷启动误报。
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

ALPHA = 0.2
PRIOR_LEN = 15.0
PRIOR_GAP = 30.0
WARMUP = 3
THRESHOLD = -2.5


class State:
    def __init__(self):
        self.avg_len = PRIOR_LEN
        self.avg_gap = PRIOR_GAP
        self.turns = 0
        self.avg_tone = 0.5
        self.avg_quest = 0.5
        self.history_tone = []
        self.history_quest = []


def evidence_v1(cur_len, prev_lens, gap, topic, tone, quest):
    avg = (sum(prev_lens) / len(prev_lens)) if prev_lens else 20.0
    avg = max(avg, 5.0)
    ev = 0.0
    if cur_len < avg * 0.4 and cur_len < 5:
        ev -= 1.5
    if gap > 180:
        ev -= 1.0
    if topic < 0.2:
        ev -= 0.5
    if not tone:
        ev -= 1.0
    if not quest:
        ev -= 1.0
    return ev


def evidence_v2(state, cur_len, gap, topic, tone, quest):
    # 温启动：前 3 轮只更新基线
    if state.turns < WARMUP:
        _update(state, cur_len, gap, tone, quest)
        return 0.0

    ev = 0.0
    # 句长：必须同时满足"很短(<4字)"和"远低于基线(<40%)"
    if cur_len < 4 and cur_len < state.avg_len * 0.4:
        ev -= 1.5
    # 间隔：超过 max(60, 3×平均)
    if gap > max(60, state.avg_gap * 3):
        ev -= 1.0
    # 话题偏离
    if topic < 0.2:
        ev -= 0.5
    # 语气词：只在"历史上爱用语气词"时才算
    if state.avg_tone > 0.5 and not tone:
        ev -= 1.0
    # 问句：只在"历史上常问"时才算
    if state.avg_quest > 0.4 and not quest:
        ev -= 1.0

    _update(state, cur_len, gap, tone, quest)
    return ev


def _update(state, cur_len, gap, tone, quest):
    state.avg_len = (1 - ALPHA) * state.avg_len + ALPHA * cur_len
    state.avg_gap = (1 - ALPHA) * state.avg_gap + ALPHA * gap
    state.history_tone.append(1.0 if tone else 0.0)
    state.history_quest.append(1.0 if quest else 0.0)
    if len(state.history_tone) > 5:
        state.history_tone = state.history_tone[-5:]
    if len(state.history_quest) > 5:
        state.history_quest = state.history_quest[-5:]
    state.avg_tone = sum(state.history_tone) / len(state.history_tone) if state.history_tone else 0.5
    state.avg_quest = sum(state.history_quest) / len(state.history_quest) if state.history_quest else 0.5
    state.turns += 1


def run_v1(rows):
    prev = []
    out = []
    for (cl, gap, topic, tone, quest) in rows:
        out.append(evidence_v1(cl, prev, gap, topic, tone, quest))
        prev.append(cl)
    return np.array(out)


def run_v2(rows):
    state = State()
    out = []
    for (cl, gap, topic, tone, quest) in rows:
        out.append(evidence_v2(state, cl, gap, topic, tone, quest))
    return np.array(out)


# 场景
NORMAL = (25, 30, 0.9, True, True)
SINGLE = (25, 30, 0.1, True, True)
DOUBLE = (3, 30, 0.1, True, True)
TRIPLE = (3, 200, 0.1, True, True)
FRAGILE = (2, 20, 0.5, False, False)
SUSTAINED_SHORT = (2, 20, 0.5, False, False)

scenarios = {
    "正常对话": [NORMAL] * 8,
    "单特征（换话题）": [SINGLE] * 8,
    "三特征（+句短+间隔）": [TRIPLE] * 8,
    "冷启动脆弱（前3轮嗯/哦）": [FRAGILE] * 3 + [NORMAL] * 5,
    "持续短对话（一直嗯/哦）": [SUSTAINED_SHORT] * 10,
}

print(f"{'场景':32} {'v1 报警轮数':>12} {'v2 报警轮数':>12} {'v2 首轮证据':>12}")
results = {}
for name, rows in scenarios.items():
    e1 = run_v1(rows)
    e2 = run_v2(rows)
    a1 = int((e1 <= THRESHOLD).sum())
    a2 = int((e2 <= THRESHOLD).sum())
    results[name] = (e1, e2)
    print(f"{name:32} {a1:>12} {a2:>12} {e2[0]:>12.2f}")

# 画图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = plt.cm.tab10.colors
for idx, (name, (e1, e2)) in enumerate(results.items()):
    axes[0].plot(e1, "o-", label=name, color=colors[idx], markersize=4)
    axes[1].plot(e2, "s-", label=name, color=colors[idx], markersize=4)

for ax, title in [(axes[0], "v1 原始（无先验/无温启动）"), (axes[1], "v2 先验 + 温启动 + EMA")]:
    ax.axhline(THRESHOLD, color="red", linestyle="--", alpha=0.7, label="报警阈值 -2.5")
    ax.set_xlabel("轮次")
    ax.set_ylabel("证据分")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-ssi-v2.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-ssi-v2.png')}")
