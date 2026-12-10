# -*- coding: utf-8 -*-
"""P0 外部召回流 + 多种子 + 序列当样本。

要解决的问题
------------
旧实验（exp_recall_compare.py）里，"回忆"是按当前记忆强度加权抽样：
    强度 ∝ 重要性 × 衰减
所以重要事件天生被抽中更多 -> 被重置 -> 强度更高 -> 又被抽中更多。
选择性（重要保留 / 普通保留）有一部分是"重要性复利"，不是架构功劳。

本实验改成【检索模型】：
  - 查询流由外部预先生成，完全不读模型状态
  - 一条查询指向某个事件（线索）；只有当该事件当前绝对强度 > 感觉门限，
    才算"想起来了"，才重置
  - 重要事件编码更深 -> 绝对强度更高 -> 更容易越过门限 -> 更常被巩固
  这条通路是合法的（编码深度），且没有循环。

样本单位
--------
一条独立生成的事件序列 = 一个样本。10 个种子 = 10 个样本。
报的是这 10 条的均值 ± 标准差和配对 bootstrap 置信区间，
不是把序列里 100 个事件当成 100 个独立样本。

公平预算
--------
每个 (条件, 种子) 都把参数二分开到"总保留量 = 50%"，
然后比选择性。避免"记得更久"冒充"记得更准"。

条件
----
  1 single_no_recall        单层，无召回（基线）
  2 three_no_recall         三层，无召回
  3 three_ext_uniform       三层 + 外部均匀查询
  4 three_ext_biased        三层 + 外部偏向重要性查询（不读状态）
  5 three_strength_recall   三层 + 按强度抽样（旧版，循环对照）
  6 single_ext_uniform      单层 + 外部均匀查询

环境：Python 3.13 / numpy
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")
OUT_EN = os.path.join(OUT, "en")
os.makedirs(OUT_EN, exist_ok=True)

# ---------------- 实验参数 ----------------
HOURS = 2000.0          # 模拟总时长
N_EVT = 100             # 每条序列的事件数
QUERY_EVERY = 50.0      # 每隔多少小时一批查询
QUERY_K = 5             # 每批几条查询
THETA_ABS = 0.2         # 检索的感觉门限（绝对强度）
HI_THRESHOLD = 0.6      # 重要性 >= 0.6 算"重要事件"
TARGET_RETENTION = 0.5  # 公平预算：总保留量统一调到 50%
TIER_BASE = (6.0, 100.0, 500.0)  # 快/中/慢 三档时间常数（小时）
ALPHA_IMP = 2.0         # 慢层权重对重要性的放大系数
N_SEEDS = 10            # 种子数 = 独立序列数 = 样本数
TAU_SINGLE_RANGE = (1.0, 20000.0)
TAU_SCALE_RANGE = (0.002, 100.0)


# ---------------- 序列生成 ----------------
def gen_sequence(seed):
    """生成一条独立事件序列：时间 + 重要性（真值标签）。"""
    rng = np.random.default_rng(seed)
    event_t = rng.uniform(0.0, HOURS * 0.9, N_EVT)
    imp = rng.uniform(0.05, 1.0, N_EVT)
    return event_t, imp


def query_times():
    return np.arange(QUERY_EVERY, HOURS, QUERY_EVERY)


def gen_external_queries(seed, event_t, imp, mode):
    """预生成外部查询流：只看事件发生时间与真值重要性，不读模型状态。

    mode='uniform' -> 在已发生事件中均匀抽
    mode='biased'  -> 按重要性抽（外部环境"更常问起重要的事"）
    两条流都由固定种子决定，同一序列下各模型共用 -> 配对比较。
    """
    rng = np.random.default_rng(seed * 977 + 13)
    qt = query_times()
    streams = []
    for t_q in qt:
        avail = np.where(event_t < t_q)[0]
        if len(avail) == 0:
            streams.append(np.array([], dtype=int))
            continue
        k = min(QUERY_K, len(avail))
        if mode == "uniform":
            chosen = rng.choice(avail, size=k, replace=False)
        else:  # biased：p ∝ imp^2
            p = imp[avail] ** 2
            p = p / p.sum()
            chosen = rng.choice(avail, size=k, replace=False, p=p)
        streams.append(np.sort(chosen))
    return streams


# ---------------- 衰减内核 ----------------
def decay(model, tau, elapsed, imp):
    """返回每条事件在 elapsed 小时后的保留比例（0~1）。"""
    elapsed = np.clip(elapsed, 0.0, None)
    if model == "single":
        return np.exp(-elapsed / tau)
    taus = np.array(TIER_BASE) * tau
    w = np.stack([np.full_like(imp, 0.2), np.full_like(imp, 0.5),
                  0.3 + ALPHA_IMP * imp], axis=1)
    w = w / w.sum(axis=1, keepdims=True)
    return np.sum(w * np.exp(-elapsed[:, None] / taus[None, :]), axis=1)


# ---------------- 单次模拟 ----------------
def simulate(model, tau, event_t, imp, recall_mode, streams, seed):
    """跑一条序列，返回指标。

    recall_mode: 'none' | 'external' | 'strength'
    streams: 外部查询流（预生成）；'strength' 模式不用
    """
    last = event_t.copy()          # 最后一次写入/重置的时刻
    qt = query_times()
    n_hits = 0
    n_queries = 0
    rng = np.random.default_rng(seed * 7919 + 3)  # 只给 strength 模式用

    for qi, t_q in enumerate(qt):
        active = event_t < t_q
        if not active.any():
            continue
        elapsed = t_q - last
        s = imp * decay(model, tau, elapsed, imp)

        if recall_mode == "none":
            continue
        if recall_mode == "external":
            targets = streams[qi]
        else:  # strength：按当前强度抽样（旧版做法，循环）
            cand = np.where(active & (s > 1e-9))[0]
            if len(cand) == 0:
                continue
            k = min(QUERY_K, len(cand))
            p = s[cand] / s[cand].sum()
            targets = rng.choice(cand, size=k, replace=False, p=p)

        for i in targets:
            n_queries += 1
            if s[i] > THETA_ABS:
                last[i] = t_q
                n_hits += 1

    final_elapsed = HOURS - last
    s_final = imp * decay(model, tau, final_elapsed, imp)

    hi = imp >= HI_THRESHOLD
    lo = ~hi
    hi_ret = s_final[hi].sum() / imp[hi].sum()
    lo_ret = s_final[lo].sum() / imp[lo].sum()
    return {
        "ret_total": s_final.sum() / imp.sum(),
        "hi_ret": hi_ret,
        "lo_ret": lo_ret,
        "selectivity": hi_ret / max(lo_ret, 1e-9),
        "hit_rate": n_hits / max(n_queries, 1),
        "n_queries": n_queries,
    }


def calibrate(model, event_t, imp, recall_mode, streams, seed, target):
    """二分参数，使总保留量 = target。"""
    lo, hi = TAU_SCALE_RANGE if model == "three" else TAU_SINGLE_RANGE
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        r = simulate(model, mid, event_t, imp, recall_mode, streams, seed)
        if r["ret_total"] < target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


# ---------------- 条件表 ----------------
CONDITIONS = [
    ("single_no_recall", "single", "none", "单层，无召回"),
    ("three_no_recall", "three", "none", "三层，无召回"),
    ("three_ext_uniform", "three", "external", "三层 + 外部均匀查询"),
    ("three_ext_biased", "three", "external", "三层 + 外部偏向重要性"),
    ("three_strength_recall", "three", "strength", "三层 + 按强度抽样（旧）"),
    ("single_ext_uniform", "single", "external", "单层 + 外部均匀查询"),
]


def run_all():
    results = {}
    for key, model, recall_mode, label in CONDITIONS:
        rows = []
        taus = []
        for seed in range(N_SEEDS):
            event_t, imp = gen_sequence(seed)
            if recall_mode == "external":
                qmode = "biased" if key == "three_ext_biased" else "uniform"
                streams = gen_external_queries(seed, event_t, imp, qmode)
            else:
                streams = None
            tau = calibrate(model, event_t, imp, recall_mode, streams, seed,
                            TARGET_RETENTION)
            m = simulate(model, tau, event_t, imp, recall_mode, streams, seed)
            rows.append(m)
            taus.append(tau)
        results[key] = {
            "label": label,
            "rows": rows,
            "tau": taus,
            "selectivity": np.array([r["selectivity"] for r in rows]),
            "hi_ret": np.array([r["hi_ret"] for r in rows]),
            "lo_ret": np.array([r["lo_ret"] for r in rows]),
            "ret_total": np.array([r["ret_total"] for r in rows]),
            "hit_rate": np.array([r["hit_rate"] for r in rows]),
        }
    return results


def paired_bootstrap_ci(a, b, n_boot=20000, seed=0):
    """配对 bootstrap：a-b 的均值与 95% CI（同一序列配对）。"""
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def fmt_p(v):
    return f"{v:+.3f}"


def main():
    print("=" * 78)
    print("P0 外部召回流 + 多种子 + 序列当样本")
    print(f"序列数 = {N_SEEDS}（每条 = 1 个样本，不是 100 个事件）")
    print(f"公平预算：每个 (条件, 序列) 校准到总保留量 = {TARGET_RETENTION:.0%}")
    print("=" * 78)

    res = run_all()

    print(f"\n{'条件':30} {'选择性':>16} {'重要保留':>10} {'普通保留':>10} "
          f"{'检索命中':>9} {'总保留':>8}")
    print("-" * 78)
    for key, model, recall_mode, label in CONDITIONS:
        r = res[key]
        sel, sd = r["selectivity"].mean(), r["selectivity"].std(ddof=1)
        print(f"{label:30} {sel:>7.2f} ± {sd:<6.2f} "
              f"{r['hi_ret'].mean():>10.3f} {r['lo_ret'].mean():>10.3f} "
              f"{r['hit_rate'].mean():>9.3f} {r['ret_total'].mean():>8.3f}")

    base = res["three_no_recall"]["selectivity"]
    print(f"\n{'相对「三层，无召回」的选择性差异（配对 bootstrap 95% CI）':}")
    print("-" * 78)
    diffs = {}
    for key, model, recall_mode, label in CONDITIONS:
        if key == "three_no_recall":
            continue
        m, lo, hi = paired_bootstrap_ci(res[key]["selectivity"], base)
        diffs[key] = {"mean": m, "lo": lo, "hi": hi}
        sig = "显著" if (lo > 0 or hi < 0) else "不显著"
        print(f"{label:30} {fmt_p(m):>8}  [{lo:+.3f}, {hi:+.3f}]  {sig}")

    # 判决
    print("\n" + "=" * 78)
    print("判决")
    print("=" * 78)
    s_u = res["three_ext_uniform"]["selectivity"].mean()
    s_b = res["three_strength_recall"]["selectivity"].mean()
    s_n = res["three_no_recall"]["selectivity"].mean()
    s_1 = res["single_ext_uniform"]["selectivity"].mean()
    print(f"无循环的外部查询下，选择性 = {s_u:.2f}x（无召回 {s_n:.2f}x）")
    print(f"旧版按强度抽样，选择性 = {s_b:.2f}x")
    if s_b > s_u + 0.1:
        print(f"  -> 旧版比无循环版高 {s_b - s_u:+.2f}，说明原结果的这部分来自采样偏差")
    else:
        print(f"  -> 旧版与无循环版接近，循环论证的影响没有想象中大")
    print(f"单层 + 外部查询 = {s_1:.2f}x（三层版 {s_u:.2f}x）")
    if abs(s_1 - s_u) < 0.1:
        print("  -> 选择性不依赖三时间尺度：单层加召回也一样")

    # ---------------- 图（中文） ----------------
    keys = [k for k, _, _, _ in CONDITIONS]
    labels = [res[k]["label"] for k in keys]
    colors = ["tab:gray", "tab:blue", "tab:green", "tab:purple", "tab:red", "tab:olive"]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})

    ax = axes[0]
    for i, k in enumerate(keys):
        v = res[k]["selectivity"]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v,
                   color=colors[i], s=42, alpha=0.85, zorder=3)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color="black", capsize=7,
                    linewidth=1.6, zorder=4)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="无选择性 (1.0x)")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([l.replace(" + ", "+\n") for l in labels], fontsize=8.5)
    ax.set_ylabel("选择性（重要保留 / 普通保留）")
    ax.set_title(f"每条散点 = 一条独立序列（n={N_SEEDS}），误差棒 = 均值±标准差")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    diff_keys = [k for k in keys if k != "three_no_recall"]
    for i, k in enumerate(diff_keys):
        d = diffs[k]
        ax.errorbar(i, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]],
                    fmt="o", color=colors[keys.index(k)], capsize=6, markersize=7)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_xticks(range(len(diff_keys)))
    ax.set_xticklabels([res[k]["label"].replace(" + ", "+\n") for k in diff_keys], fontsize=8.5)
    ax.set_ylabel("相对「三层无召回」的选择性差值")
    ax.set_title("配对 bootstrap 95% CI（同序列配对）")
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    p_zh = os.path.join(OUT, "exp-p0-external-recall.png")
    plt.savefig(p_zh, dpi=130)

    # ---------------- 图（英文） ----------------
    en_labels = {
        "single_no_recall": "single, no recall",
        "three_no_recall": "three tiers, no recall",
        "three_ext_uniform": "three tiers + ext. uniform",
        "three_ext_biased": "three tiers + ext. biased",
        "three_strength_recall": "three tiers + strength sampling",
        "single_ext_uniform": "single + ext. uniform",
    }

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.4), gridspec_kw={"width_ratios": [1.35, 1]})
    ax = axes[0]
    for i, k in enumerate(keys):
        v = res[k]["selectivity"]
        ax.scatter(np.full(len(v), i) + np.linspace(-0.12, 0.12, len(v)), v,
                   color=colors[i], s=42, alpha=0.85, zorder=3)
        ax.errorbar(i, v.mean(), yerr=v.std(ddof=1), color="black", capsize=7,
                    linewidth=1.6, zorder=4)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6, label="no selectivity (1.0x)")
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels([en_labels[k].replace(" + ", "+\n") for k in keys], fontsize=8.5)
    ax.set_ylabel("Selectivity (salient retention / ordinary retention)")
    ax.set_title(f"Each dot = one independent sequence (n={N_SEEDS}); bars = mean +/- SD")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, axis="y")

    ax = axes[1]
    for i, k in enumerate(diff_keys):
        d = diffs[k]
        ax.errorbar(i, d["mean"], yerr=[[d["mean"] - d["lo"]], [d["hi"] - d["mean"]]],
                    fmt="o", color=colors[keys.index(k)], capsize=6, markersize=7)
    ax.axhline(0, color="gray", linestyle="--", alpha=0.6)
    ax.set_xticks(range(len(diff_keys)))
    ax.set_xticklabels([en_labels[k].replace(" + ", "+\n") for k in diff_keys], fontsize=8.5)
    ax.set_ylabel("Selectivity difference vs three-tier baseline")
    ax.set_title("Paired bootstrap 95% CI (same sequence)")
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    p_en = os.path.join(OUT_EN, "exp-p0-external-recall-en.png")
    plt.savefig(p_en, dpi=130)

    # ---------------- 落盘 ----------------
    payload = {
        "config": {
            "hours": HOURS, "n_evt": N_EVT, "query_every": QUERY_EVERY,
            "query_k": QUERY_K, "theta_abs": THETA_ABS,
            "hi_threshold": HI_THRESHOLD, "target_retention": TARGET_RETENTION,
            "tier_base": TIER_BASE, "alpha_imp": ALPHA_IMP, "n_seeds": N_SEEDS,
        },
        "conditions": {},
    }
    for key, model, recall_mode, label in CONDITIONS:
        r = res[key]
        payload["conditions"][key] = {
            "label": label, "model": model, "recall_mode": recall_mode,
            "selectivity": {"mean": float(r["selectivity"].mean()),
                            "sd": float(r["selectivity"].std(ddof=1)),
                            "values": [float(x) for x in r["selectivity"]]},
            "hi_ret_mean": float(r["hi_ret"].mean()),
            "lo_ret_mean": float(r["lo_ret"].mean()),
            "hit_rate_mean": float(r["hit_rate"].mean()),
            "tau": [float(x) for x in r["tau"]],
        }
    payload["diffs_vs_three_no_recall"] = diffs
    with open(os.path.join(OUT, "p0_external_recall.json"), "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(f"\n写入 {p_zh}")
    print(f"写入 {p_en}")
    print(f"写入 {os.path.join(OUT, 'p0_external_recall.json')}")
    return res


if __name__ == "__main__":
    main()
