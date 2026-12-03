# -*- coding: utf-8 -*-
"""τ 敏感性分析：用模拟数据找"区分度最好"的 τ 区间。

思路：
- 生成混合了"重要"和"琐碎"记忆的模拟数据（事件频率也随机）
- 对每个 τ 倍率跑一遍轨迹
- 用轨迹特征区分 important vs 普通（AUC）
- 输出 AUC 随倍率变化的曲线 → 找最佳区间

注意：模拟数据的"重要性→τ"是人为设定的，所以这里测的是
"在给定规则下，观测窗口多长才能区分出来"，不是真实 τ 的绝对值。
"""
import json
import os
import random

import numpy as np

OUT = r"D:\deepseek Harmes\dsh-pet\lab\dual-stream\out\tau-sensitivity.md"
TAU_BASE = 24.0
MULTIPLIERS = [0.125, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
HOURS = 200
DT = 0.5


def auc(scores_pos, scores_neg):
    """AUC：正样本分数 > 负样本分数的概率。"""
    if not scores_pos or not scores_neg:
        return 0.5
    pos = np.array(scores_pos)
    neg = np.array(scores_neg)
    wins = 0.0
    for p in pos:
        wins += float((p > neg).sum()) + 0.5 * float((p == neg).sum())
    return wins / (len(pos) * len(neg))


def make_memories(n, rng):
    mems = []
    for i in range(n):
        important = rng.random() < 0.25
        mems.append({
            "id": i,
            "important": important,
            "s_target": {
                "valence": rng.uniform(-0.8, 0.8),
                "arousal": rng.uniform(0.5, 1.0) if important else rng.uniform(0.0, 0.4),
                "salience": rng.uniform(0.7, 1.0) if important else rng.uniform(0.0, 0.4),
            },
            "tau": {
                "valence": rng.uniform(8, 30) if important else rng.uniform(1, 6),
                "arousal": rng.uniform(5, 20) if important else rng.uniform(0.5, 3),
                "salience": rng.uniform(20, 60) if important else rng.uniform(2, 10),
            },
        })
    return mems


def run(mem, mult, hours, dt):
    """按倍率跑一条轨迹，返回峰值和衰减参数。"""
    steps = int(hours / dt)
    out = {}
    for d in ["valence", "arousal", "salience"]:
        tau = mem["tau"][d] * mult
        target = mem["s_target"][d]
        s = 0.0
        traj = np.zeros(steps)
        for k in range(steps):
            s = target + (s - target) * np.exp(-dt / tau)
            traj[k] = s
        peak = float(np.max(np.abs(traj)))
        # 峰值出现的时间（采样点）
        rise = int(np.argmax(np.abs(traj)))
        out[d] = {"peak": peak, "rise": rise}
    return out


def main():
    rng = random.Random(7)
    mems = make_memories(200, rng)
    imp = [m for m in mems if m["important"]]
    nor = [m for m in mems if not m["important"]]
    print(f"模拟 {len(mems)} 条：重要 {len(imp)} / 普通 {len(nor)}，观测窗口 {HOURS}h")

    lines = ["# τ 敏感性分析（模拟数据）", "",
             f"- 记忆数：{len(mems)}（重要 {len(imp)} / 普通 {len(nor)}）",
             f"- 观测窗口：{HOURS} 小时，步长 {DT}h",
             "",
             "| 倍率 | τ_base 的倍数 | salience 峰值 AUC | arousal 峰值 AUC | 平均 rise（步） |",
             "|---|---|---|---|---|"]
    best = None
    for mult in MULTIPLIERS:
        pos_sal, neg_sal = [], []
        pos_aro, neg_aro = [], []
        rises = []
        for m in mems:
            f = run(m, mult, HOURS, DT)
            if m["important"]:
                pos_sal.append(f["salience"]["peak"])
                pos_aro.append(f["arousal"]["peak"])
            else:
                neg_sal.append(f["salience"]["peak"])
                neg_aro.append(f["arousal"]["peak"])
            rises.append(f["salience"]["rise"])
        a_sal = auc(pos_sal, neg_sal)
        a_aro = auc(pos_aro, neg_aro)
        avg_rise = float(np.mean(rises))
        lines.append(f"| {mult}× | {TAU_BASE*mult:.0f}h | {a_sal:.4f} | {a_aro:.4f} | {avg_rise:.0f} |")
        score = a_sal + a_aro
        if best is None or score > best[2]:
            best = (mult, score, a_sal, a_aro)
        print(f"  {mult}× τ={TAU_BASE*mult:.0f}h  AUC_sal={a_sal:.3f} AUC_aro={a_aro:.3f}")

    lines += ["", f"**最佳区分倍率：{best[0]}×（τ={TAU_BASE*best[0]:.0f}h，AUC {best[2]:.3f}/{best[3]:.3f}）**",
              "", "> 注意：这是模拟数据的结论（重要性→τ 是人为规则），只能说明"
              "'在 200h 窗口下，哪个 τ 量级能让形状差异最明显'，不是真实 τ 的标定值。"]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(lines))
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    main()
