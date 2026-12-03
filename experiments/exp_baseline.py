# -*- coding: utf-8 -*-
"""实验 10（对照）：三层轨迹 vs 静态权重 + 单层指数衰减。

核心问题：三层设计到底有没有带来可测量的增益，还是只是曲线好看？

设计：
- 100 个事件，随机时间 0~2000h，各自有重要性 imp ∈ [0,1]
- 模型 A（基线）：单层指数衰减，τ = 100h，强度 = imp · exp(-Δ/100)
- 模型 B（三层）：快 6h / 中 100h / 慢 500h 叠加，τ 按重要性分配

测三个指标：
1. 区分度 AUC：重要事件 vs 普通事件的当前回想强度
2. 时间排序一致性 Spearman：回想强度 vs 重要性
3. 长期保留：2000h 时重要事件的剩余强度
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

HOURS = 2000.0
DT = 0.5
N = int(HOURS / DT)
t = np.arange(N) * DT
rng = np.random.default_rng(42)

# 100 个事件
NEVT = 100
event_t = rng.uniform(0, HOURS * 0.9, NEVT)
event_imp = rng.uniform(0.05, 1.0, NEVT)


def recall_curve(tau_map):
    """给定每个事件的 τ（标量或数组），算总回想强度曲线。"""
    out = np.zeros(N)
    for i in range(NEVT):
        tau = tau_map[i]
        start = int(event_t[i] / DT)
        if start >= N:
            continue
        dur = N - start
        decay = np.exp(-np.arange(dur) * DT / tau)
        out[start:] += event_imp[i] * decay
    return out


# 模型 A：单层 τ=100h（基线）
tau_a = np.full(NEVT, 100.0)
A = recall_curve(tau_a)

# 模型 B：三层叠加。重要性高的给慢层权重更大
def three_tier(i):
    imp = event_imp[i]
    w_fast = 0.2
    w_mid = 0.5
    w_slow = 0.3 + 0.5 * imp  # 重要的慢层更重
    total = w_fast + w_mid + w_slow
    return (w_fast / total) * np.exp(-0.0)  # 占位，下面按层算


B = np.zeros(N)
for i in range(NEVT):
    imp = event_imp[i]
    start = int(event_t[i] / DT)
    if start >= N:
        continue
    dur = N - start
    tt = np.arange(dur) * DT
    w_fast, w_mid, w_slow = 0.2, 0.5, 0.3 + 0.5 * imp
    tot = w_fast + w_mid + w_slow
    decay = (w_fast / tot) * np.exp(-tt / 6.0) + (w_mid / tot) * np.exp(-tt / 100.0) + (w_slow / tot) * np.exp(-tt / 500.0)
    B[start:] += imp * decay


def snapshot(curve, when):
    idx = min(int(when / DT), N - 1)
    return curve[idx]


def auc(scores_pos, scores_neg):
    pos = np.array(scores_pos)
    neg = np.array(scores_neg)
    if not len(pos) or not len(neg):
        return 0.5
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / (len(pos) * len(neg))


def spearman(x, y):
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


# 评估：在若干时刻，用"每个事件过去的贡献"当回想强度
print(f"事件 {NEVT} 个，时间跨度 0~{HOURS:.0f}h")
print(f"{'时刻':>8} {'A_基线下重要':>12} {'A_基线普通':>10} {'B_三层重要':>10} {'B_三层普通':>10} {'B增益':>8}")

rows = []
for when in [100, 300, 600, 1000, 1500, 2000]:
    a_scores, b_scores = [], []
    for i in range(NEVT):
        start = int(event_t[i] / DT)
        idx = min(int(when / DT), N - 1)
        if start > idx:
            a_scores.append(0.0)
            b_scores.append(0.0)
            continue
        dt_elapsed = (idx - start) * DT
        a_scores.append(event_imp[i] * np.exp(-dt_elapsed / 100.0))
        imp = event_imp[i]
        w_fast, w_mid, w_slow = 0.2, 0.5, 0.3 + 0.5 * imp
        tot = w_fast + w_mid + w_slow
        b_scores.append(event_imp[i] * (
            (w_fast / tot) * np.exp(-dt_elapsed / 6.0)
            + (w_mid / tot) * np.exp(-dt_elapsed / 100.0)
            + (w_slow / tot) * np.exp(-dt_elapsed / 500.0)
        ))
    a_scores = np.array(a_scores)
    b_scores = np.array(b_scores)

    # 高重要性 vs 低重要性
    hi = event_imp >= 0.6
    lo = event_imp < 0.6
    a_hi, a_lo = a_scores[hi].mean(), a_scores[lo].mean()
    b_hi, b_lo = b_scores[hi].mean(), b_scores[lo].mean()
    gain = (b_hi / max(a_hi, 1e-9)) if a_hi > 0 else 0
    print(f"{when:>7}h {a_hi:>12.4f} {a_lo:>10.4f} {b_hi:>10.4f} {b_lo:>10.4f} {gain:>7.2f}×")
    rows.append({
        "when": when,
        "a_hi": a_hi, "a_lo": a_lo, "b_hi": b_hi, "b_lo": b_lo,
        "auc_a": auc(a_scores[hi], a_scores[lo]),
        "auc_b": auc(b_scores[hi], b_scores[lo]),
        "sp_a": spearman(a_scores, event_imp),
        "sp_b": spearman(b_scores, event_imp),
    })

print("\n区分度与排序一致性：")
print(f"{'时刻':>8} {'A_AUC':>8} {'B_AUC':>8} {'A_Spearman':>10} {'B_Spearman':>10}")
for r in rows:
    print(f"{r['when']:>7}h {r['auc_a']:>8.4f} {r['auc_b']:>8.4f} {r['sp_a']:>10.4f} {r['sp_b']:>10.4f}")

# 画图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
mask = t <= 1200
axes[0].plot(t[mask], A[mask], label="基线（单层 τ=100h）", linewidth=1.8)
axes[0].plot(t[mask], B[mask], label="三层（6/100/500h）", linewidth=1.8)
axes[0].set_xlabel("时间（小时）")
axes[0].set_ylabel("总回想强度")
axes[0].set_title("总回忆曲线对比（前 1200h）")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=9)

ws = [r["when"] for r in rows]
axes[1].plot(ws, [r["auc_a"] for r in rows], "o-", label="基线 AUC", linewidth=1.6)
axes[1].plot(ws, [r["auc_b"] for r in rows], "s-", label="三层 AUC", linewidth=1.6)
axes[1].set_xlabel("评估时刻（小时）")
axes[1].set_ylabel("AUC（重要 vs 普通区分度）")
axes[1].set_title("区分度随时间")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-baseline.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-baseline.png')}")
