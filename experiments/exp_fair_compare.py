# -*- coding: utf-8 -*-
"""公平对照：同样的总保留量下，谁记住了更多重要的事？

方法：
1. 对每个模型，扫参数使 2000h 时的"总保留量"都等于 50%（即一半记忆还在）
2. 然后比较：重要事件（imp≥0.6）的保留率 vs 普通事件的保留率

如果三层只是"记得更久"，那这个指标下它应该没有优势。
如果三层真的"选择性保留"，那它应该把重要事件的保留率推得更高。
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

TARGET_RETENTION = 0.5  # 目标：一半总保留量


def build_single(tau):
    """单层：每个事件 imp * exp(-dt/tau)。"""
    when = HOURS
    idx = min(int(when / DT), N - 1)
    out = np.zeros(NEVT)
    for i in range(NEVT):
        start = int(event_t[i] / DT)
        if start > idx:
            continue
        out[i] = event_imp[i] * np.exp(-((idx - start) * DT) / tau)
    return out


def build_three(tau_scale, alpha=2.0):
    """三层：快/中/慢叠加，重要事件慢层权重更大。"""
    when = HOURS
    idx = min(int(when / DT), N - 1)
    out = np.zeros(NEVT)
    taus = [6.0 * tau_scale, 100.0 * tau_scale, 500.0 * tau_scale]
    for i in range(NEVT):
        start = int(event_t[i] / DT)
        if start > idx:
            continue
        dt_elapsed = (idx - start) * DT
        imp = event_imp[i]
        w = [0.2, 0.5, 0.3 + alpha * imp]
        tot = sum(w)
        s = sum((w[k] / tot) * np.exp(-dt_elapsed / taus[k]) for k in range(3))
        out[i] = imp * s
    return out


def find_tau(builder, lo, hi, target):
    """二分找使总保留 = target 的参数。"""
    for _ in range(60):
        mid = (lo + hi) / 2
        r = builder(mid).sum() / TOTAL_IMP
        if r < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# 单层：扫 τ
tau_single = find_tau(build_single, 1.0, 5000.0, TARGET_RETENTION)
s_single = build_single(tau_single)

# 三层：扫 τ 尺度
scale_three = find_tau(lambda s: build_three(s), 0.01, 50.0, TARGET_RETENTION)
s_three = build_three(scale_three)


def report(name, scores, tau_label):
    hi_ret = scores[HI].sum() / event_imp[HI].sum()
    lo_ret = scores[LO].sum() / event_imp[LO].sum()
    sel = hi_ret / max(lo_ret, 1e-9)
    print(f"{name:28} {tau_label:>18}  重要保留 {hi_ret:.3f}  普通保留 {lo_ret:.3f}  选择性 {sel:.2f}×")
    return hi_ret, lo_ret, sel


print(f"目标：总保留量 = {TARGET_RETENTION*100:.0f}%（一半记忆还在）\n")
print(f"{'模型':28} {'参数':>18}  {'':>10}   {'':>10}   {'':>8}")
single = report("单层（基线）", s_single, f"τ={tau_single:.0f}h")
three = report("三层（6/100/500 比例）", s_three, f"τ尺度={scale_three:.2f}×")

print(f"\n同样保留 50% 的情况下：")
print(f"  单层：重要保留 {single[0]:.3f} / 普通保留 {single[1]:.3f}（几乎无选择性，{single[2]:.2f}×）")
print(f"  三层：重要保留 {three[0]:.3f} / 普通保留 {three[1]:.3f}（选择性保留，{three[2]:.2f}×）")
print(f"\n三层相对单层的选择性优势：{three[2]/max(single[2],1e-9):.2f}×")
