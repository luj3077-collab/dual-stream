# -*- coding: utf-8 -*-
"""AUC 上限探索：三层到底能到多高？

扫两个旋钮：
1. 重要性→慢层权重的斜率 α（越大，重要事件越偏向慢层）
2. τ 的绝对尺度（快/中/慢比例不变，整体拉长）

看 2000h 时 AUC 能到多少，以及是否值得。
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

HOURS = 2000.0
DT = 1.0
N = int(HOURS / DT)
rng = np.random.default_rng(42)

NEVT = 100
event_t = rng.uniform(0, HOURS * 0.9, NEVT)
event_imp = rng.uniform(0.05, 1.0, NEVT)
HI = event_imp >= 0.6
LO = event_imp < 0.6


def auc(scores_pos, scores_neg):
    pos = np.array(scores_pos)
    neg = np.array(scores_neg)
    if not len(pos) or not len(neg):
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / (len(pos) * len(neg))


def scores_at(when, alpha, tau_scale, n_layers):
    """计算每个事件到 when 时刻的回想强度。"""
    idx = min(int(when / DT), N - 1)
    out = []
    taus = [6.0 * tau_scale, 100.0 * tau_scale, 500.0 * tau_scale]
    if n_layers >= 4:
        taus.append(2000.0 * tau_scale)
    for i in range(NEVT):
        start = int(event_t[i] / DT)
        if start > idx:
            out.append(0.0)
            continue
        dt_elapsed = (idx - start) * DT
        imp = event_imp[i]
        if n_layers == 3:
            w = [0.2, 0.5, 0.3 + alpha * imp]
        else:
            w = [0.15, 0.35, 0.2 + alpha * imp * 0.6, 0.3 + alpha * imp * 0.4]
        tot = sum(w)
        s = sum((w[k] / tot) * np.exp(-dt_elapsed / taus[k]) for k in range(len(w)))
        out.append(imp * s)
    return np.array(out)


print("2000h 时的 AUC（重要 vs 普通）：")
print(f"{'α':>6} {'τ尺度':>8} {'层数':>6} {'AUC':>8}")
best = (0, 0, 0, 0)
for alpha in [0.5, 1.0, 2.0, 3.0, 5.0, 8.0]:
    for tau_scale in [1.0, 2.0, 4.0]:
        for n_layers in [3, 4]:
            sc = scores_at(2000, alpha, tau_scale, n_layers)
            a = auc(sc[HI], sc[LO])
            print(f"{alpha:>6.1f} {tau_scale:>8.1f} {n_layers:>6} {a:>8.4f}")
            if a > best[3]:
                best = (alpha, tau_scale, n_layers, a)

print(f"\n最高 AUC：α={best[0]}, τ尺度={best[1]}, {best[2]} 层 → AUC {best[3]:.4f}")

# 对照：如果把所有事件都当成"永不遗忘"
print("\n参照：")
print(f"  完美记忆（永不衰减）的 AUC = {auc(event_imp[HI], event_imp[LO]):.4f}")
print("  即：区分度的理论上限由'重要性本身的分布'决定，不由记忆曲线决定")
