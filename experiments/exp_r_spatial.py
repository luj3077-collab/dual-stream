# -*- coding: utf-8 -*-
"""验证 R → L2 → 局部浓度 的空间特异性。

预期（老爹方案）：
  疲惫时（R=0.2）：
    - PFC 的 NE 局部浓度低（抽水机变强）→ L1 阈值自动升高 → 理智宕机
    - 海马的 NE 局部浓度高（抽水机变弱）→ L1 阈值自动降低 → 容易被激惹
  正常时（R=1.0）：差别不大。

环境：Python 3.13 / numpy
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ngms_core import layer_2_pde, GlobalBus  # noqa: E402


def run_with_R(R, n_ticks=60):
    bus = GlobalBus()
    snap = bus.snapshot()
    # 每 5 tick 一次刺激
    hist = {"NE": [], "DA": [], "ACh": []}
    for t in range(n_ticks):
        spike = {"magnitude": 1.0, "valence": 0.0} if t % 5 == 0 else None
        out = layer_2_pde(spike, snap, False, R)
        for nt in hist:
            hist[nt].append(out["conc"][nt].copy())
        snap = {**snap, "conc": out["conc"]}
    return {k: np.array(v) for k, v in hist.items()}


def main():
    print("=" * 60)
    print("R → L2 空间特异性验证")
    print("=" * 60)

    normal = run_with_R(1.0)
    tired = run_with_R(0.2)

    nodes = ["LC", "海马", "PFC", "杏仁核"]

    print("\n[NE 峰值对比]")
    print(f"  {'节点':8} {'正常 R=1':>10} {'疲惫 R=0.2':>12} {'变化':>10}")
    for i, name in enumerate(nodes):
        a = normal["NE"][:, i].max()
        b = tired["NE"][:, i].max()
        print(f"  {name:8} {a:>10.3f} {b:>12.3f} {b/a if a > 0 else 0:>9.1%}")

    print("\n[关键验证]")
    # 海马：疲惫时应更高（抽水机变弱）
    hpc_normal = normal["NE"][:, 1].max()
    hpc_tired = tired["NE"][:, 1].max()
    # PFC：疲惫时应更低（抽水机变强）
    pfc_normal = normal["NE"][:, 2].max()
    pfc_tired = tired["NE"][:, 2].max()

    ok1 = hpc_tired > hpc_normal
    ok2 = pfc_tired < pfc_normal
    print(f"  海马疲惫时更高: {hpc_normal:.3f} → {hpc_tired:.3f}  {'PASS' if ok1 else 'FAIL'}")
    print(f"  PFC 疲惫时更低: {pfc_normal:.3f} → {pfc_tired:.3f}  {'PASS' if ok2 else 'FAIL'}")

    if ok1 and ok2:
        print("\n  [结论] 空间特异性成立：同一个 R，海马变敏感、PFC 宕机——这正是老爹方案要的。")
    else:
        print("\n  [结论] 空间特异性没成立，需要检查 uptake 参数。")


if __name__ == "__main__":
    main()
