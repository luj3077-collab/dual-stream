# -*- coding: utf-8 -*-
"""双流型原型：模拟记忆节点的调质状态轨迹，提取形状参数。

不接任何现有系统，纯独立验证：
1. 生成 N 条记忆，每条挂一个 s(t) 轨迹
2. 用指数趋近方程推进（一个 exp 就够）
3. 提取 5 参数（amplitude/rise_time/tau_decay/overshoot/baseline）
4. 看参数能不能区分"重要"和"琐碎"

跑法：python simulate.py [--hours 100] [--n 100]
"""
import argparse
import json
import random

import numpy as np

DIMS = ["valence", "arousal", "salience", "resource"]


def make_memory(i: int, rng: random.Random) -> dict:
    """造一条记忆：来源/子类型/重要性先验。"""
    kinds = ["对话", "工具返回", "抖音复盘", "日记", "系统事件"]
    kind = rng.choice(kinds)
    important = rng.random() < 0.2  # 20% 重要
    return {
        "id": f"m-{i:03d}",
        "kind": kind,
        "important": important,
        # 目标状态：重要的事 salience 高、arousal 高
        "s_target": {
            "valence": rng.uniform(-0.8, 0.8),
            "arousal": rng.uniform(0.5, 1.0) if important else rng.uniform(0.0, 0.4),
            "salience": rng.uniform(0.7, 1.0) if important else rng.uniform(0.0, 0.4),
            "resource": rng.uniform(0.0, 1.0),
        },
        # τ 规则（v0）：重要 → 长 τ（慢回落）；琐碎 → 短 τ
        "tau": {
            "valence": rng.uniform(8, 30) if important else rng.uniform(1, 6),
            "arousal": rng.uniform(5, 20) if important else rng.uniform(0.5, 3),
            "salience": rng.uniform(20, 60) if important else rng.uniform(2, 10),
            "resource": rng.uniform(2, 8),
        },
    }


def simulate(mem: dict, hours: float, dt: float = 0.5) -> dict:
    """推进一条记忆的状态轨迹。"""
    steps = int(hours / dt)
    s = {d: 0.0 for d in DIMS}
    traj = {d: np.zeros(steps) for d in DIMS}
    for k in range(steps):
        for d in DIMS:
            target = mem["s_target"][d]
            s[d] = target + (s[d] - target) * np.exp(-dt / mem["tau"][d])
            traj[d][k] = s[d]
    return traj


def extract_features(traj: np.ndarray, base: float = 0.0) -> dict:
    """从一条轨迹提取 5 参数。"""
    peak_idx = int(np.argmax(np.abs(traj)))
    amp = float(traj[peak_idx])
    rise = float(peak_idx)  # 采样点序号（×dt 才是小时）
    # 衰减时间常数：峰值后到 1/e 的时间
    after = traj[peak_idx:]
    if len(after) > 3 and abs(amp) > 1e-6:
        ratio = np.abs(after) / (abs(amp) + 1e-9)
        below = np.where(ratio < np.exp(-1))[0]
        tau_decay = float(below[0]) if len(below) else float(len(after))
    else:
        tau_decay = 0.0
    overshoot = float(np.max(traj) / (abs(base) + 1e-9)) if abs(base) > 1e-9 else 0.0
    return {
        "amplitude": round(amp, 4),
        "rise_time": rise,
        "tau_decay": tau_decay,
        "overshoot": round(overshoot, 4),
        "baseline": base,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hours", type=float, default=100)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--dt", type=float, default=0.5)
    ap.add_argument("--out", default="out/trajectories.json")
    args = ap.parse_args()

    rng = random.Random(42)
    mems = [make_memory(i, rng) for i in range(args.n)]
    results = []
    for mem in mems:
        traj = simulate(mem, args.hours, args.dt)
        feats = {d: extract_features(traj[d]) for d in DIMS}
        results.append({
            "id": mem["id"],
            "kind": mem["kind"],
            "important": mem["important"],
            "tau": mem["tau"],
            "features": feats,
            # 存整条轨迹（原型的可视化用；生产只存 features）
            "trajectory": {d: [round(float(x), 4) for x in traj[d][::4]] for d in DIMS},
        })

    # 统计：重要 vs 琐碎的 salience 轨迹差异
    imp = [r for r in results if r["important"]]
    nor = [r for r in results if not r["important"]]
    print(f"记忆 {len(results)} 条：重要 {len(imp)} / 普通 {len(nor)}")
    print(f"\n{'维度':10} {'重要-峰值':>10} {'普通-峰值':>10} {'重要-τdecay':>12} {'普通-τdecay':>12}")
    for d in DIMS:
        a = np.mean([r["features"][d]["amplitude"] for r in imp]) if imp else 0
        b = np.mean([r["features"][d]["amplitude"] for r in nor]) if nor else 0
        c = np.mean([r["features"][d]["tau_decay"] for r in imp]) if imp else 0
        e = np.mean([r["features"][d]["tau_decay"] for r in nor]) if nor else 0
        print(f"{d:10} {a:>10.3f} {b:>10.3f} {c:>12.1f} {e:>12.1f}")

    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n写入 {args.out}")


if __name__ == "__main__":
    main()
