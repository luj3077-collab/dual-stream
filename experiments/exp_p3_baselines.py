# -*- coding: utf-8 -*-
"""P3 静态记忆衰减基线对比（**不是**打擂台）。

名字先说清楚
------------
这个实验的名字是「静态记忆衰减基线对比」，不是「NGMS vs FSRS 打擂台」。

因为 SM-2 和 FSRS-4.5 的核心是**主动间隔重复**——它们自己算到期日、
自己安排什么时候复习。本实验给它们一条外部被动查询流，等于把调度权收走。
一只没有动力的钟，只能被动拨动。

所以本实验只回答一个问题：
    **在纯被动衰减、同等总保留预算下，四种记忆表征的选择性差异。**
它不代表调度能力的高低，也不能说"赢了 SM-2 / FSRS"。
真正的擂台（各自动态调度、同等复习次数预算）要等 L4 效应器补完再做。

顺带一件事：FSRS 为什么压不到 50% 以下
--------------------------------------
因为它的稳定性在每次成功复习后按 GrowthFactor 指数增长
（`exp(w10*(1-R))` 在 R 低时非常大），一旦被问过几次，S 就涨到不再衰减。
被动流下它还是能靠"被问到"获得复习收益，只是收益节奏不由它。
这也是"调度权被收走"的一个直接后果。

公平性设定
----------
1. **同一条外部查询流**：四个模型共用 exp_p0 那条预生成流，谁都不能挑对象。
2. **被动作答**：都只能在查询到达时复习到被问到的那条。
3. **统一检索判据**：`编码强度 imp × 可提取性 R > θ(0.2)` 才算想起来。
4. **不强行校准单点**：扫各自的"记忆强度"旋钮，画 总保留 vs 选择性 曲线，
   在相同总保留（50%）处比。

模型
----
  single  单指数衰减，无召回
  ngms    三时间尺度（快 6h / 中 100h / 慢 500h）+ 检索重置
  sm2     SM-2 间隔重复（EF 难度因子）—— 静态模式
  fsrs    FSRS-4.5（DSR：幂律遗忘曲线 + 稳定性更新）—— 静态模式

FSRS-4.5 公式与 17 个默认权重取自
https://github.com/SqueakyRobot/fsrs/blob/HEAD/docs/ALGORITHM.md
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

HOURS = 2000.0
N_EVT = 100
QUERY_EVERY = 50.0
QUERY_K = 5
THETA = 0.2
HI = 0.6
N_SEEDS = 10

TIER_BASE = (6.0, 100.0, 500.0)
ALPHA_IMP = 2.0

# ---------------- FSRS-4.5 ----------------
FSRS_W = [0.4, 0.6, 2.4, 5.8, 4.93, 0.94, 0.86, 0.01, 1.49, 0.14, 0.94,
          2.18, 0.05, 0.34, 1.26, 0.29, 2.61]
FSRS_F = 19.0 / 81.0
FSRS_DECAY = -0.5


def fsrs_r(t_days, S):
    return (1.0 + FSRS_F * np.asarray(t_days) / S) ** FSRS_DECAY


def fsrs_init_D(g=3):
    d = FSRS_W[4] - np.exp(FSRS_W[5] * (g - 1)) + 1.0
    return float(np.clip(d, 1.0, 10.0))


def fsrs_init_S(g=3, scale=1.0):
    return FSRS_W[g - 1] * scale


def fsrs_update_success(S, D, R, g, scale=1.0):
    growth = (np.exp(FSRS_W[8]) * (11.0 - D) * (S ** -FSRS_W[9])
              * (np.exp(FSRS_W[10] * (1.0 - R)) - 1.0))
    if g == 2:
        growth *= FSRS_W[15]
    elif g == 4:
        growth *= FSRS_W[16]
    return S * (1.0 + growth)


def fsrs_update_fail(S, D, R):
    new = (FSRS_W[11] * (D ** -FSRS_W[12])
           * (((S + 1.0) ** FSRS_W[13]) - 1.0)
           * np.exp(FSRS_W[14] * (1.0 - R)))
    return min(S, new)


def fsrs_update_D(D, g):
    d_next = D - FSRS_W[6] * (g - 3)
    d0 = fsrs_init_D(3)
    return float(np.clip(FSRS_W[7] * d0 + (1.0 - FSRS_W[7]) * d_next, 1.0, 10.0))


def grade_from_R(R):
    """Auto-rating：R 高 -> 觉得容易；R 低 -> 觉得难。"""
    if R >= 0.90:
        return 4
    if R >= 0.80:
        return 3
    if R >= 0.70:
        return 2
    return 1


# ---------------- 统一模型接口 ----------------
class SingleModel:
    name = "single"

    def __init__(self, scale):
        self.tau = scale

    def strength(self, elapsed_h, imp):
        return np.exp(-np.clip(elapsed_h, 0, None) / self.tau)

    def on_success(self, i, now):
        pass

    def on_fail(self, i, now):
        pass


class NgmsModel:
    name = "ngms"

    def __init__(self, scale):
        self.taus = np.array(TIER_BASE) * scale

    def strength(self, elapsed_h, imp):
        elapsed_h = np.clip(elapsed_h, 0, None)
        w = np.stack([np.full_like(imp, 0.2), np.full_like(imp, 0.5),
                      0.3 + ALPHA_IMP * imp], axis=1)
        w = w / w.sum(axis=1, keepdims=True)
        return np.sum(w * np.exp(-elapsed_h[:, None] / self.taus[None, :]), axis=1)

    def on_success(self, i, now):
        pass

    def on_fail(self, i, now):
        pass


class SM2Model:
    name = "sm2"

    def __init__(self, scale):
        self.i_scale = scale
        self.EF = None
        self.I = None

    def init(self, n):
        self.EF = np.full(n, 2.5)
        self.I = np.full(n, 1.0 * self.i_scale)   # 天

    def strength(self, elapsed_h, imp):
        t_days = np.clip(elapsed_h, 0, None) / 24.0
        return np.exp(-t_days / self.I)

    def on_success(self, i, now):
        R = None  # 调用方已经算好，这里只更新
        pass

    def on_fail(self, i, now):
        self.I[i] = 1.0 * self.i_scale
        self.EF[i] = max(1.3, self.EF[i] - 0.2)

    def review(self, i, R):
        """按 R 给质量分 q(0~5)。"""
        if R >= 0.9:
            q = 5
        elif R >= 0.75:
            q = 4
        elif R >= 0.6:
            q = 3
        else:
            q = 2
        if q >= 3:
            self.I[i] = self.I[i] * self.EF[i]
            self.EF[i] = max(1.3, self.EF[i] + (0.1 - (5 - q) * (0.08 + (5 - q) * 0.02)))
            return True
        self.on_fail(i, 0)
        return False


class FSRSModel:
    name = "fsrs"

    def __init__(self, scale):
        self.s_scale = scale
        self.S = None
        self.D = None

    def init(self, n):
        self.S = np.full(n, fsrs_init_S(3, self.s_scale))
        self.D = np.full(n, fsrs_init_D(3))

    def strength(self, elapsed_h, imp):
        t_days = np.clip(elapsed_h, 0, None) / 24.0
        return fsrs_r(t_days, self.S)

    def on_fail(self, i, now):
        pass

    def review(self, i, R):
        g = grade_from_R(R)
        if g >= 2:
            self.S[i] = fsrs_update_success(self.S[i], self.D[i], R, g)
        else:
            self.S[i] = fsrs_update_fail(self.S[i], self.D[i], R)
        self.D[i] = fsrs_update_D(self.D[i], g)
        self.S[i] = max(self.S[i], 1e-3)


MODEL_FACTORY = {"single": SingleModel, "ngms": NgmsModel,
                 "sm2": SM2Model, "fsrs": FSRSModel}
MODEL_LABEL = {"single": "单指数衰减", "ngms": "NGMS 三层+检索重置",
               "sm2": "SM-2（静态模式）", "fsrs": "FSRS-4.5（静态模式）"}

SCALES = {
    "single": [200.0, 500.0, 1000.0, 2000.0, 4000.0, 8000.0, 16000.0],
    "ngms": [1.0, 2.0, 3.0, 4.0, 6.0, 10.0, 18.0],
    "sm2": [0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0],
    # FSRS 的稳定性增长很猛，要压到 50% 保留必须往更小扫
    "fsrs": [0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 4.0],
}


def gen_sequence(seed):
    rng = np.random.default_rng(seed)
    event_t = rng.uniform(0.0, HOURS * 0.9, N_EVT)
    imp = rng.uniform(0.05, 1.0, N_EVT)
    return event_t, imp


def query_times():
    return np.arange(QUERY_EVERY, HOURS, QUERY_EVERY)


def gen_queries(seed, event_t):
    rng = np.random.default_rng(seed * 977 + 13)
    streams = []
    for t_q in query_times():
        avail = np.where(event_t < t_q)[0]
        if len(avail) == 0:
            streams.append(np.array([], dtype=int))
            continue
        k = min(QUERY_K, len(avail))
        streams.append(np.sort(rng.choice(avail, size=k, replace=False)))
    return streams


def run_model(kind, scale, event_t, imp, streams, seed):
    model = MODEL_FACTORY[kind](scale)
    if hasattr(model, "init"):
        model.init(N_EVT)
    last = event_t.copy()

    for qi, t_q in enumerate(query_times()):
        R = model.strength(t_q - last, imp)
        strength_abs = imp * R
        for i in streams[qi]:
            if strength_abs[i] <= THETA:
                continue
            if hasattr(model, "review"):
                if kind == "sm2":
                    model.review(i, R[i])
                else:
                    model.review(i, R[i])
            last[i] = t_q

    R_final = model.strength(HOURS - last, imp)
    s_final = imp * R_final
    hi = imp >= HI
    lo = ~hi
    if hi.sum() < 3 or lo.sum() < 3:
        return None
    hi_ret = s_final[hi].sum() / imp[hi].sum()
    lo_ret = s_final[lo].sum() / imp[lo].sum()
    return {
        "ret_total": s_final.sum() / imp.sum(),
        "hi_ret": hi_ret, "lo_ret": lo_ret,
        "selectivity": hi_ret / max(lo_ret, 1e-9),
    }


def curve_for(kind, seeds):
    """扫 scale，返回 (总保留, 选择性) 曲线点。"""
    pts = []
    for scale in SCALES[kind]:
        reals, sels = [], []
        for seed in seeds:
            event_t, imp = gen_sequence(seed)
            streams = gen_queries(seed, event_t)
            m = run_model(kind, scale, event_t, imp, streams, seed)
            if m is not None:
                reals.append(m["ret_total"])
                sels.append(m["selectivity"])
        if reals:
            ret_m = float(np.mean(reals))
            # 总保留 < 3% 的点是幸存者偏差（只有极少数重要事件活下来），
            # 选择性会虚高，不能进插值
            pts.append({"scale": scale,
                        "ret": ret_m,
                        "ret_sd": float(np.std(reals, ddof=1)),
                        "sel": float(np.mean(sels)) if ret_m > 0.03 else float("nan"),
                        "sel_sd": float(np.std(sels, ddof=1)) if ret_m > 0.03 else float("nan")})
    return pts


def interp_at(pts, target):
    """在总保留 = target 处线性插值选择性（跳过幸存者偏差点）。"""
    ok = [p for p in pts if not np.isnan(p["sel"])]
    if len(ok) < 2:
        return None
    xs = np.array([p["ret"] for p in ok])
    ys = np.array([p["sel"] for p in ok])
    order = np.argsort(xs)
    xs, ys = xs[order], ys[order]
    if target < xs[0] or target > xs[-1]:
        return None
    return float(np.interp(target, xs, ys))


def main():
    print("=" * 78)
    print("P3 静态记忆衰减基线对比")
    print("（不是打擂台：SM-2 / FSRS 的调度权在本实验里被收走了）")
    print(f"同一条外部查询流 · 被动作答 · 统一判据 imp*R > {THETA} · {N_SEEDS} 序列")
    print("=" * 78)
    seeds = list(range(N_SEEDS))

    curves = {}
    for kind in ["single", "ngms", "sm2", "fsrs"]:
        curves[kind] = curve_for(kind, seeds)
        print(f"\n[{MODEL_LABEL[kind]}]")
        for p in curves[kind]:
            print(f"  scale={p['scale']:>8}  总保留 {p['ret']:.3f}  选择性 {p['sel']:.2f}")

    # 统一在 总保留 = 0.5 处比
    TARGET = 0.5
    print("\n" + "=" * 78)
    print(f"静态条件下 · 总保留量 = {TARGET:.0%} 处的选择性")
    print("（这四条线各有各的优化目标，不可解读为'谁更厉害'）")
    print("=" * 78)
    at_target = {}
    for kind in ["single", "ngms", "sm2", "fsrs"]:
        v = interp_at(curves[kind], TARGET)
        at_target[kind] = v
        print(f"  {MODEL_LABEL[kind]:26} {v:.2f}x" if v is not None
              else f"  {MODEL_LABEL[kind]:26} 曲线未跨过 50%，需扩扫参数")

    # 判决（措辞必须小心）
    print("\n" + "=" * 78)
    print("静态条件下的差异（不代表调度能力，不构成基线击败）")
    print("=" * 78)
    ng = at_target["ngms"]
    for kind in ["single", "sm2", "fsrs"]:
        b = at_target[kind]
        if ng is None or b is None:
            continue
        d = ng - b
        print(f"  vs {MODEL_LABEL[kind]:26} {d:+.2f}")
    print("\n  说明：SM-2 / FSRS 是主动间隔重复调度器，本实验收走了调度权，")
    print("  所以它们的数字只反映'被动衰减下的记忆表征'，不是算法真实水平。")

    # ---------------- 图（中文） ----------------
    colors = {"single": "tab:gray", "ngms": "tab:blue",
              "sm2": "tab:orange", "fsrs": "tab:green"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})

    ax = axes[0]
    for kind in ["single", "ngms", "sm2", "fsrs"]:
        pts = [p for p in curves[kind] if not np.isnan(p["sel"])]
        ax.plot([p["ret"] for p in pts], [p["sel"] for p in pts], "o-",
                label=MODEL_LABEL[kind], color=colors[kind], markersize=5)
    ax.axvline(TARGET, color="black", linestyle="--", alpha=0.5)
    ax.text(TARGET, ax.get_ylim()[1] * 0.97, " 50% 预算", fontsize=9, va="top")
    ax.set_xlabel("总保留量（归一化强度加权）")
    ax.set_ylabel("选择性（重要保留 / 普通保留）")
    ax.set_title("静态记忆衰减：同等保留预算下的选择性差异")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    kinds = ["single", "ngms", "sm2", "fsrs"]
    vals = [at_target[k] if at_target[k] is not None else 0 for k in kinds]
    bars = ax.bar(range(len(kinds)), vals, color=[colors[k] for k in kinds])
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([MODEL_LABEL[k].replace(" ", "\n") for k in kinds], fontsize=9)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6)
    ax.set_ylabel("选择性 @ 总保留 50%")
    ax.set_title("静态模式下的选择性（不含调度能力）")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}x", ha="center", fontsize=10)
    ax.grid(alpha=0.3, axis="y")

    plt.tight_layout()
    p_zh = os.path.join(OUT, "exp-p3-static-decay.png")
    plt.savefig(p_zh, dpi=130)

    # ---------------- 图（英文） ----------------
    en_label = {"single": "single exponential", "ngms": "NGMS (3 tiers + recall)",
                "sm2": "SM-2 (static)", "fsrs": "FSRS-4.5 (static)"}
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for kind in ["single", "ngms", "sm2", "fsrs"]:
        pts = [p for p in curves[kind] if not np.isnan(p["sel"])]
        ax.plot([p["ret"] for p in pts], [p["sel"] for p in pts], "o-",
                label=en_label[kind], color=colors[kind], markersize=5)
    ax.axvline(TARGET, color="black", linestyle="--", alpha=0.5)
    ax.set_xlabel("Total retention (importance-weighted)")
    ax.set_ylabel("Selectivity (salient / ordinary retention)")
    ax.set_title("Static decay: selectivity under equal retention budget")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)

    ax = axes[1]
    bars = ax.bar(range(len(kinds)), vals, color=[colors[k] for k in kinds])
    ax.set_xticks(range(len(kinds)))
    ax.set_xticklabels([en_label[k].replace(" ", "\n") for k in kinds], fontsize=9)
    ax.axhline(1.0, color="gray", linestyle="--", alpha=0.6)
    ax.set_ylabel("Selectivity at 50% total retention")
    ax.set_title("Static mode only (no scheduling ability)")
    for i, v in enumerate(vals):
        ax.text(i, v + 0.02, f"{v:.2f}x", ha="center", fontsize=10)
    ax.grid(alpha=0.3, axis="y")
    plt.tight_layout()
    p_en = os.path.join(OUT_EN, "exp-p3-static-decay-en.png")
    plt.savefig(p_en, dpi=130)

    with open(os.path.join(OUT, "p3_static_decay.json"), "w", encoding="utf-8") as f:
        json.dump({"config": {"hours": HOURS, "n_evt": N_EVT, "theta": THETA,
                              "n_seeds": N_SEEDS, "target": TARGET,
                              "note": "static mode only; schedulers' scheduling rights removed"},
                   "curves": curves, "at_50pct": at_target,
                   "fsrs_weights": FSRS_W}, f, ensure_ascii=False, indent=2)

    print(f"\n写入 {p_zh}")
    print(f"写入 {p_en}")
    print(f"写入 {os.path.join(OUT, 'p3_static_decay.json')}")


if __name__ == "__main__":
    main()
