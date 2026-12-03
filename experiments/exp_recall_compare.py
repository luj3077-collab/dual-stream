# -*- coding: utf-8 -*-
"""完整对照：单层 vs 三层 + recall 重置。

recall 重置 = 每次被想起时，轨迹回到峰值（"记仇"的数学实现，也是记忆巩固）。
这才能产生"选择性保留"：常被想起的事不会忘。

模拟：
- 100 个事件随机触发
- 每 50h 一次"回忆"，按当前强度加权抽 5 个事件（重要的更容易被想起）
- 被抽中的事件：轨迹重置到 imp（衰减归零重来）
- 对比：同样总保留量（50%）下，重要 vs 普通保留率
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
TOTAL_IMP = event_imp.sum()

RECALL_EVERY = 50.0   # 每 50h 回忆一次
RECALL_K = 5          # 每次想起几个
TARGET = 0.5


def run_single(tau):
    """单层，无 recall。"""
    s = np.zeros(NEVT)
    for i in range(NEVT):
        start = int(event_t[i] / DT)
        if start < N:
            elapsed = (N - 1 - start) * DT
            s[i] = event_imp[i] * np.exp(-elapsed / tau)
    return s


def run_three_with_recall(tau_scale, alpha=2.0):
    """三层 + recall 重置。"""
    taus = [6.0 * tau_scale, 100.0 * tau_scale, 500.0 * tau_scale]
    # 记录每个事件最后被"重置"的时间
    last_reset = np.full(NEVT, -1e9)
    # 先模拟回忆过程：每次回忆按当前强度加权抽事件
    recall_times = np.arange(RECALL_EVERY, HOURS, RECALL_EVERY)
    for rt in recall_times:
        # 当前每个事件的强度
        strengths = np.zeros(NEVT)
        for i in range(NEVT):
            if event_t[i] > rt:
                continue
            # 用最近一次重置到 rt 的衰减
            last = max(last_reset[i], event_t[i])
            elapsed = rt - last
            imp = event_imp[i]
            w = [0.2, 0.5, 0.3 + alpha * imp]
            tot = sum(w)
            s = sum((w[k] / tot) * np.exp(-elapsed / taus[k]) for k in range(3))
            strengths[i] = imp * s
        if strengths.sum() <= 0:
            continue
        # 只在已经有强度的事件里按权重抽 k 个
        nonzero = np.where(strengths > 0)[0]
        if len(nonzero) == 0:
            continue
        k = min(RECALL_K, len(nonzero))
        p = strengths[nonzero] / strengths[nonzero].sum()
        chosen = rng.choice(nonzero, size=k, replace=False, p=p)
        last_reset[chosen] = rt

    # 最终状态
    s = np.zeros(NEVT)
    for i in range(NEVT):
        if event_t[i] > HOURS:
            continue
        last = max(last_reset[i], event_t[i])
        elapsed = HOURS - last
        imp = event_imp[i]
        w = [0.2, 0.5, 0.3 + alpha * imp]
        tot = sum(w)
        s[i] = imp * sum((w[k] / tot) * np.exp(-elapsed / taus[k]) for k in range(3))
    return s


def find_tau_single(target):
    lo, hi = 1.0, 20000.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if run_single(mid).sum() / TOTAL_IMP < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def find_scale_three(target):
    lo, hi = 0.001, 100.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if run_three_with_recall(mid).sum() / TOTAL_IMP < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def report(name, s, param):
    hi = s[HI].sum() / event_imp[HI].sum()
    lo = s[LO].sum() / event_imp[LO].sum()
    sel = hi / max(lo, 1e-9)
    print(f"{name:32} {param:>22}  重要 {hi:.3f}  普通 {lo:.3f}  选择性 {sel:.2f}×")
    return hi, lo, sel


print(f"目标：总保留 50%（{NEVT} 事件）\n")
tau1 = find_tau_single(TARGET)
s1 = run_single(tau1)
r1 = report("单层（无 recall）", s1, f"τ={tau1:.0f}h")

sc = find_scale_three(TARGET)
s2 = run_three_with_recall(sc)
r2 = report("三层 + recall 重置", s2, f"τ尺度={sc:.2f}×")

print(f"\n三层+recall 相对单层的选择性优势：{r2[2]/max(r1[2],1e-9):.2f}×")
print(f"重要事件保留：{r2[0]:.3f} vs {r1[0]:.3f}")
