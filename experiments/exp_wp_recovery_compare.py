# -*- coding: utf-8 -*-
"""W_p 恢复方式对比：固定 vs 局部 DA vs R 直接调制。

三种实现：
  A. 固定：recovery = 0.0013（不读任何东西）
  B. 局部 DA：recovery = 0.0043 × da_hpc（我的改动）
  C. R 直接：recovery = 0.0013 × R（被否的全局方案）

对比场景：
  S1 正常 R=1（看平衡点是否 0.65）
  S2 疲惫 R=0.2（看 W_p 是否合理低，但死锁）
  S3 疲劳切换（R 从 1 降到 0.2，看响应速度）

指标：
  W_p 平衡值、W_p 变化范围、是否死锁（=0）
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngms_core import GlobalBus, layer_0_resource, layer_2_pde  # noqa: E402


def run_wp_recovery(mode, R_fixed=None, n_ticks=500, switch_at=None):
    """跑 W_p 恢复对比。

    mode: 'fixed' | 'local_da' | 'direct_R'
    R_fixed: 固定 R（None 则用 layer_0_resource）
    switch_at: 在第 N tick 切换 R 从 1.0 到 0.2
    """
    bus = GlobalBus()
    snap = bus.snapshot()
    wp = 0.7
    hist = []

    # 缓存化学池状态
    conc = {k: v.copy() for k, v in snap["conc"].items()}

    for t in range(n_ticks):
        # R 计算
        if R_fixed is not None:
            R = R_fixed
        elif switch_at is not None:
            R = 1.0 if t < switch_at else 0.2
        else:
            R = layer_0_resource(snap, t)

        # 化学池推进（每 5 tick 一次刺激）
        spike = {"magnitude": 1.0, "valence": 0.0} if t % 5 == 0 else None
        snap_tmp = {**snap, "conc": conc}
        out = layer_2_pde(spike, snap_tmp, False, R)
        conc = out["conc"]

        # W_p 更新（三种方式）
        da_hpc = float(conc["DA"][1])
        if mode == "fixed":
            recovery = 0.0013
        elif mode == "local_da":
            recovery = 0.0043 * da_hpc
        elif mode == "direct_R":
            recovery = 0.0013 * R
        else:
            raise ValueError(mode)

        wp *= 0.998
        wp = min(1.0, wp + recovery)
        wp = max(0.0, wp)
        hist.append(wp)

    return np.array(hist)


def main():
    print("=" * 70)
    print("W_p 恢复方式对比")
    print("=" * 70)

    modes = [("fixed", "A 固定"), ("local_da", "B 局部 DA"), ("direct_R", "C R 直接")]
    scenarios = [
        ("S1 正常 R=1", dict(R_fixed=1.0)),
        ("S2 疲惫 R=0.2", dict(R_fixed=0.2)),
        ("S3 疲劳切换", dict(switch_at=250)),
    ]

    for sc_name, kwargs in scenarios:
        print(f"\n[{sc_name}]")
        print(f"  {'方式':12} {'终值':>8} {'最小值':>8} {'最大值':>8} {'范围':>8}")
        for mode, label in modes:
            hist = run_wp_recovery(mode, **kwargs)
            print(f"  {label:12} {hist[-1]:>8.3f} {hist.min():>8.3f} {hist.max():>8.3f} {hist.max()-hist.min():>8.3f}")

    # 判断
    print("\n" + "=" * 70)
    print("判断")
    print("=" * 70)

    a_norm = run_wp_recovery("fixed", R_fixed=1.0)[-1]
    a_tired = run_wp_recovery("fixed", R_fixed=0.2)[-1]
    b_norm = run_wp_recovery("local_da", R_fixed=1.0)[-1]
    b_tired = run_wp_recovery("local_da", R_fixed=0.2)[-1]
    c_norm = run_wp_recovery("direct_R", R_fixed=1.0)[-1]
    c_tired = run_wp_recovery("direct_R", R_fixed=0.2)[-1]

    print(f"\nA 固定：    正常 {a_norm:.3f} / 疲惫 {a_tired:.3f}（差异 {abs(a_tired-a_norm):.3f}）")
    print(f"B 局部 DA： 正常 {b_norm:.3f} / 疲惫 {b_tired:.3f}（差异 {abs(b_tired-b_norm):.3f}）")
    print(f"C R 直接：  正常 {c_norm:.3f} / 疲惫 {c_tired:.3f}（差异 {abs(c_tired-c_norm):.3f}）")

    print("\n[解读]")
    print(f"  A 固定：疲惫不影响 W_p——但 W_p 是'改写权限'，疲惫时本该更僵")
    print(f"  B 局部 DA：疲惫时 W_p 变低（{b_norm:.3f}→{b_tired:.3f}）——符合'疲惫时记忆更僵'")
    print(f"  C R 直接：疲惫时 W_p 也变低（{c_norm:.3f}→{c_tired:.3f}）——但你否了它（全局乘数）")

    if b_tired < b_norm and b_tired > 0.05:
        print(f"\n  [结论] B 局部 DA 最符合预期：疲惫时 W_p 降但没死锁")
    else:
        print(f"\n  [结论] B 有问题：疲惫时 {b_tired:.3f}")


if __name__ == "__main__":
    main()
