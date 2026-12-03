# -*- coding: utf-8 -*-
"""τ 倍率扫描：用真实记忆数据找最佳时间常数倍率。

方法：
- 每条记忆从 created 到 now，按 exp(-Δt/τ) 衰减出"预测活跃度"
- 真实活跃度用 hits（被召回次数）
- 扫描 τ 基准 × 倍率，找与 hits 相关性最高的倍率

注意：这是相关性实验，不是因果验证。相关性高只说明"这个倍率下模型更像实际行为"。
"""
import json
import os
from datetime import datetime, timezone

import numpy as np

MEM = r"D:\deepseek Harmes\dsh-pet\home\memory\important.json"
OUT = r"D:\deepseek Harmes\dsh-pet\lab\dual-stream\out\tau-sweep.md"

# τ 基准（小时）：短=快速遗忘，长=长期保留
TAU_BASE = 24.0
MULTIPLIERS = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0]


def parse_dt(s):
    if not s:
        return None
    try:
        s = str(s).replace("Z", "+00:00")
        return datetime.fromisoformat(s)
    except Exception:
        return None


def spearman(x, y):
    """Spearman 秩相关。"""
    rx = np.argsort(np.argsort(x))
    ry = np.argsort(np.argsort(y))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denom = np.sqrt((rx ** 2).sum() * (ry ** 2).sum())
    return float((rx * ry).sum() / denom) if denom > 0 else 0.0


def main():
    data = json.load(open(MEM, encoding="utf-8"))
    entries = [e for e in data["entries"] if not e.get("supersededBy")]
    now = datetime.now(timezone.utc)

    rows = []
    for e in entries:
        created = parse_dt(e.get("created"))
        if not created:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        last = parse_dt(e.get("lastActive")) or created
        if last.tzinfo is None:
            last = last.replace(tzinfo=timezone.utc)
        age_h = max(0.0, (now - created).total_seconds() / 3600)
        idle_h = max(0.0, (now - last).total_seconds() / 3600)
        hits = float(e.get("hits") or 0)
        rows.append({"id": e["id"], "age_h": age_h, "idle_h": idle_h, "hits": hits,
                     "weight": float(e.get("weight") or 5)})

    print(f"可用记忆：{len(rows)} 条")
    print(f"hits 分布：0={sum(1 for r in rows if r['hits']==0)}  "
          f"1-2={sum(1 for r in rows if 0<r['hits']<=2)}  "
          f">2={sum(1 for r in rows if r['hits']>2)}")
    if len(rows) < 5:
        print("样本太少，退出")
        return

    age = np.array([r["age_h"] for r in rows])
    idle = np.array([r["idle_h"] for r in rows])
    hits = np.array([r["hits"] for r in rows])

    lines = ["# τ 倍率扫描（真实记忆）", "",
             f"- 记忆数：{len(rows)}",
             f"- hits 分布：0={int((hits==0).sum())}，1-2={int(((hits>0)&(hits<=2)).sum())}，>2={int((hits>2).sum())}",
             "", "| 倍率 | τ（小时） | 预测·真实相关（Spearman） | 平均预测活跃度 |",
             "|---|---|---|---|"]

    best = None
    for m in MULTIPLIERS:
        tau = TAU_BASE * m
        # 预测活跃度：从 lastActive 起按 idle 衰减（最后一次被激活后至今）
        pred = np.exp(-idle / tau)
        corr = spearman(pred, hits)
        lines.append(f"| {m}× | {tau:.1f} | {corr:+.4f} | {pred.mean():.3f} |")
        if best is None or abs(corr) > abs(best[2]):
            best = (m, tau, corr)

    lines += ["", f"**最佳倍率：{best[0]}×（τ={best[1]:.1f}h，相关性 {best[2]:+.4f}）**",
              "", "> 注意：hits 稀疏（大量为 0），相关性低是正常的。这个结果只能说明方向，不能定死参数。"]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    open(OUT, "w", encoding="utf-8").write("\n".join(lines))
    print("\n".join(lines[-8:]))
    print(f"\n写入 {OUT}")


if __name__ == "__main__":
    main()
