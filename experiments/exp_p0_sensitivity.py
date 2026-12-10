# -*- coding: utf-8 -*-
"""P0 敏感性：检索门限 θ + 样本设计，判决在参数空间里稳不稳。

为什么要这个
------------
exp_p0_external_recall.py 里 θ=0.2 是拍的。θ 直接决定"哪些查询能想起来"，
而"想得起来"才是 reset 发生的条件——θ 一动，选择性就动。
所以必须先回答：**结论是不是只在 θ=0.2 附近成立？**

架构对应（不是拍脑袋）
----------------------
NGMS 里"想不想得起来"对应 L1 的点火阈值：
    ngms_core.py:  threshold = 0.5 / (1 + 2*NE_hpc)
基准值 0.5（NE 高时会被压到 ~0.17）。
所以 θ 的合理取值区间是 0.15 ~ 0.5，0.2 只是区间下沿附近，基准应是 0.5。

扫两组
------
架构侧：θ
样本设计侧：事件数、每批查询数、查询间隔、总时长、重要性分布（含长尾/双峰）

判决指标
--------
Δ = 选择性(三层 + 外部均匀查询) − 选择性(三层,无召回)
Δ 的配对 bootstrap 95% CI 下界 > 0 才叫"这条判决成立"。
每个点用同一个 θ / 样本参数，10 个种子。

回归自检：默认参数下应复现 exp_p0 的 1.20 / 1.44。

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

# ---------------- 基准参数（= exp_p0_external_recall.py） ----------------
BASE = dict(hours=2000.0, n_evt=100, query_every=50.0, query_k=5,
            theta=0.2, imp_dist="uniform", n_seeds=10, target=0.5,
            hi_threshold=0.6, tier_base=(6.0, 100.0, 500.0), alpha_imp=2.0)
TAU_RANGE = {"single": (1.0, 20000.0), "three": (0.002, 100.0)}


# ---------------- 序列 + 查询流 ----------------
def make_importance(rng, n, dist):
    """重要性分布：uniform / 偏中(长尾到低端) / 偏高 / 双峰。"""
    if dist == "uniform":
        u = rng.uniform(0.0, 1.0, n)
    elif dist == "beta_mid":
        u = rng.beta(0.7, 2.0, n)
    elif dist == "beta_hi":
        u = rng.beta(2.0, 0.7, n)
    elif dist == "bimodal":
        half = rng.random(n) < 0.5
        u = np.where(half, rng.uniform(0.0, 0.25, n), rng.uniform(0.75, 1.0, n))
    else:
        raise ValueError(dist)
    return 0.05 + 0.95 * u


def gen_sequence(seed, n_evt, hours, dist):
    rng = np.random.default_rng(seed)
    event_t = rng.uniform(0.0, hours * 0.9, n_evt)
    if dist == "uniform":
        # 必须与 exp_p0_external_recall.py 走同一条 rng 流，否则回归对不上
        imp = rng.uniform(0.05, 1.0, n_evt)
    else:
        imp = make_importance(np.random.default_rng(seed + 5000), n_evt, dist)
    return event_t, imp


def query_times(hours, query_every):
    return np.arange(query_every, hours, query_every)


def gen_queries(seed, event_t, imp, mode, hours, query_every, query_k):
    """预生成外部查询流（不读模型状态）。mode: uniform | biased"""
    rng = np.random.default_rng(seed * 977 + 13)
    streams = []
    for t_q in query_times(hours, query_every):
        avail = np.where(event_t < t_q)[0]
        if len(avail) == 0:
            streams.append(np.array([], dtype=int))
            continue
        k = min(query_k, len(avail))
        if mode == "uniform":
            chosen = rng.choice(avail, size=k, replace=False)
        else:
            p = imp[avail] ** 2
            p = p / p.sum()
            chosen = rng.choice(avail, size=k, replace=False, p=p)
        streams.append(np.sort(chosen))
    return streams


def decay(model, tau, elapsed, imp, tier_base, alpha_imp):
    elapsed = np.clip(elapsed, 0.0, None)
    if model == "single":
        return np.exp(-elapsed / tau)
    taus = np.array(tier_base) * tau
    w = np.stack([np.full_like(imp, 0.2), np.full_like(imp, 0.5),
                  0.3 + alpha_imp * imp], axis=1)
    w = w / w.sum(axis=1, keepdims=True)
    return np.sum(w * np.exp(-elapsed[:, None] / taus[None, :]), axis=1)


def simulate(model, tau, event_t, imp, recall_mode, streams, seed, p):
    """p = 参数字典。"""
    hours, theta = p["hours"], p["theta"]
    last = event_t.copy()
    n_hits = n_queries = 0
    rng = np.random.default_rng(seed * 7919 + 3)
    for qi, t_q in enumerate(query_times(hours, p["query_every"])):
        active = event_t < t_q
        if not active.any():
            continue
        s = imp * decay(model, tau, t_q - last, imp, p["tier_base"], p["alpha_imp"])
        if recall_mode == "none":
            continue
        if recall_mode == "external":
            targets = streams[qi]
        else:
            cand = np.where(active & (s > 1e-9))[0]
            if len(cand) == 0:
                continue
            k = min(p["query_k"], len(cand))
            pr = s[cand] / s[cand].sum()
            targets = rng.choice(cand, size=k, replace=False, p=pr)
        for i in targets:
            n_queries += 1
            if s[i] > theta:
                last[i] = t_q
                n_hits += 1

    s_final = imp * decay(model, tau, hours - last, imp, p["tier_base"], p["alpha_imp"])
    hi = imp >= p["hi_threshold"]
    if hi.sum() < 3 or (~hi).sum() < 3:
        return None
    hi_ret = s_final[hi].sum() / imp[hi].sum()
    lo_ret = s_final[~hi].sum() / imp[~hi].sum()
    return {
        "ret_total": s_final.sum() / imp.sum(),
        "hi_ret": hi_ret, "lo_ret": lo_ret,
        "selectivity": hi_ret / max(lo_ret, 1e-9),
        "hit_rate": n_hits / max(n_queries, 1),
    }


def calibrate(model, event_t, imp, recall_mode, streams, seed, p):
    lo, hi = TAU_RANGE[model]
    for _ in range(50):
        mid = 0.5 * (lo + hi)
        r = simulate(model, mid, event_t, imp, recall_mode, streams, seed, p)
        if r is None or r["ret_total"] < p["target"]:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def run_condition(model, recall_mode, qmode, seeds, p):
    """跑一个条件（多序列），返回 selectivity 数组。"""
    sels = []
    for seed in seeds:
        event_t, imp = gen_sequence(seed, p["n_evt"], p["hours"], p["imp_dist"])
        streams = None
        if recall_mode == "external":
            streams = gen_queries(seed, event_t, imp, qmode,
                                  p["hours"], p["query_every"], p["query_k"])
        tau = calibrate(model, event_t, imp, recall_mode, streams, seed, p)
        m = simulate(model, tau, event_t, imp, recall_mode, streams, seed, p)
        if m is not None:
            sels.append(m["selectivity"])
    return np.array(sels)


def paired_ci(a, b, n_boot=20000, seed=0):
    d = np.asarray(a) - np.asarray(b)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    means = d[idx].mean(axis=1)
    return float(d.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------- 参数覆盖 ----------------
def p_default(**over):
    p = dict(BASE)
    p.update(over)
    return p


def sweep():
    seeds = list(range(BASE["n_seeds"]))
    results = {}

    # 0) 回归自检
    p = p_default()
    base_nr = run_condition("three", "none", None, seeds, p)
    base_ex = run_condition("three", "external", "uniform", seeds, p)
    dm, dlo, dhi = paired_ci(base_ex, base_nr)
    results["_regression"] = {
        "three_no_recall": float(base_nr.mean()),
        "three_ext_uniform": float(base_ex.mean()),
        "delta": dm, "ci": [dlo, dhi],
    }
    print(f"[回归] 无召回 {base_nr.mean():.3f} | 外部均匀 {base_ex.mean():.3f} "
          f"| Δ={dm:+.3f} [{dlo:+.3f},{dhi:+.3f}]")

    dims = [
        ("theta", "检索门限 theta", [0.15, 0.2, 0.3, 0.4, 0.5, 0.6]),
        ("n_evt", "事件数", [30, 50, 100, 200]),
        ("query_k", "每批查询数", [1, 2, 3, 5, 8, 12]),
        ("query_every", "查询间隔(小时)", [10.0, 25.0, 50.0, 100.0, 200.0]),
        ("hours", "模拟总时长(小时)", [1000.0, 2000.0, 4000.0]),
        ("imp_dist", "重要性分布", ["uniform", "beta_mid", "beta_hi", "bimodal"]),
    ]

    for key, name, values in dims:
        print(f"\n[{name}]")
        rows = []
        # 无召回基线随样本参数变化，必须同参数重算
        for v in values:
            p = p_default(**{key: v})
            nr = run_condition("three", "none", None, seeds, p)
            ex = run_condition("three", "external", "uniform", seeds, p)
            dm, dlo, dhi = paired_ci(ex, nr)
            passable = dhi < 0 or dlo > 0
            rows.append({
                "value": v, "no_recall": float(nr.mean()), "external": float(ex.mean()),
                "delta": dm, "lo": dlo, "hi": dhi,
                "passable": bool(passable), "significant": bool(dlo > 0),
            })
            flag = "成立" if dlo > 0 else ("不显著" if passable else "不成立")
            print(f"  {str(v):>10}  无召回 {nr.mean():.2f}  外部 {ex.mean():.2f}  "
                  f"Δ={dm:+.3f} [{dlo:+.3f},{dhi:+.3f}]  {flag}")
        results[key] = {"label": name, "rows": rows}

    return results


def main():
    print("=" * 78)
    print("P0 敏感性：θ + 样本设计")
    print(f"基准：θ={BASE['theta']} · {BASE['n_evt']} 事件 · 每 {BASE['query_k']} 条/批 · "
          f"间隔 {BASE['query_every']}h · {BASE['hours']}h · {BASE['n_seeds']} 序列")
    print("=" * 78)
    res = sweep()

    # ---------------- 汇总判决 ----------------
    print("\n" + "=" * 78)
    print("稳健性汇总：Δ>0 显著 的点 / 总点数")
    print("=" * 78)
    summary = {}
    for key in ["theta", "n_evt", "query_k", "query_every", "hours", "imp_dist"]:
        rows = res[key]["rows"]
        ok = sum(1 for r in rows if r["significant"])
        summary[key] = {"n_ok": ok, "n_total": len(rows),
                        "label": res[key]["label"]}
        print(f"  {res[key]['label']:22} {ok}/{len(rows)}")

    # θ 的绝对数值（论文要写）
    print("\nθ 扫描下的绝对选择性：")
    for r in res["theta"]["rows"]:
        print(f"  θ={r['value']:.2f}  无召回 {r['no_recall']:.2f}  "
              f"外部均匀 {r['external']:.2f}  命中率相关 Δ={r['delta']:+.2f}")

    # ---------------- 图（中文） ----------------
    dims = [("theta", "检索门限 θ"), ("n_evt", "事件数"),
            ("query_k", "每批查询数"), ("query_every", "查询间隔（小时）"),
            ("hours", "模拟总时长（小时）"), ("imp_dist", "重要性分布")]
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    for ax, (key, name) in zip(axes.ravel(), dims):
        rows = res[key]["rows"]
        xs = np.arange(len(rows))
        vals = np.array([r["value"] for r in rows], dtype=object)
        means = np.array([r["delta"] for r in rows])
        los = np.array([r["lo"] for r in rows])
        his = np.array([r["hi"] for r in rows])
        colors = ["tab:green" if r["significant"] else "tab:red" for r in rows]
        ax.errorbar(xs, means, yerr=[means - los, his - means], fmt="o",
                    color="black", capsize=5, markersize=6, zorder=2)
        ax.scatter(xs, means, c=colors, s=40, zorder=3)
        ax.axhline(0, color="gray", linestyle="--", alpha=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in vals], fontsize=8.5)
        ax.set_title(f"{name}（绿=判决成立，红=不成立）", fontsize=10)
        ax.set_ylabel("Δ 选择性（外部查询 − 无召回）", fontsize=8.5)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    p_zh = os.path.join(OUT, "exp-p0-sensitivity.png")
    plt.savefig(p_zh, dpi=130)

    # ---------------- 图（英文） ----------------
    en_titles = {"theta": "Retrieval threshold theta", "n_evt": "# events",
                 "query_k": "Queries per batch", "query_every": "Query interval (h)",
                 "hours": "Simulated duration (h)", "imp_dist": "Importance distribution"}
    fig, axes = plt.subplots(2, 3, figsize=(18, 9.5))
    for ax, (key, name) in zip(axes.ravel(), dims):
        rows = res[key]["rows"]
        xs = np.arange(len(rows))
        vals = np.array([r["value"] for r in rows], dtype=object)
        means = np.array([r["delta"] for r in rows])
        los = np.array([r["lo"] for r in rows])
        his = np.array([r["hi"] for r in rows])
        colors = ["tab:green" if r["significant"] else "tab:red" for r in rows]
        ax.errorbar(xs, means, yerr=[means - los, his - means], fmt="o",
                    color="black", capsize=5, markersize=6, zorder=2)
        ax.scatter(xs, means, c=colors, s=40, zorder=3)
        ax.axhline(0, color="gray", linestyle="--", alpha=0.7)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in vals], fontsize=8.5)
        ax.set_title(f"{en_titles[key]} (green=holds, red=does not)", fontsize=10)
        ax.set_ylabel("Delta selectivity (external - no recall)", fontsize=8.5)
        ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    p_en = os.path.join(OUT_EN, "exp-p0-sensitivity-en.png")
    plt.savefig(p_en, dpi=130)

    with open(os.path.join(OUT, "p0_sensitivity.json"), "w", encoding="utf-8") as f:
        json.dump({"base": BASE, "regression": res["_regression"],
                   "sweeps": {k: res[k] for k in res if k != "_regression"},
                   "summary": summary}, f, ensure_ascii=False, indent=2)

    print(f"\n写入 {p_zh}")
    print(f"写入 {p_en}")
    print(f"写入 {os.path.join(OUT, 'p0_sensitivity.json')}")
    return res


if __name__ == "__main__":
    main()
