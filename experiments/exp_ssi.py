# -*- coding: utf-8 -*-
"""社交氛围检测对比：几何平均 vs 贝叶斯证据累积。

5 个场景：
1. 正常对话（基线）
2. 单特征异常：只是换了话题
3. 双特征异常：换话题 + 句短
4. 三特征异常：+ 回复间隔长
5. 基线脆弱：前几轮全是"嗯/哦"，然后正常长句（测误报）

对比两种方法的输出，看谁更稳。
"""
import math
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


# ---------- 特征（两方法共用） ----------
def features(current_len, prev_lens, time_gap, topic_sim, has_tone, has_question):
    avg_len = max(sum(prev_lens) / len(prev_lens), 5.0) if prev_lens else 20.0

    # 几何平均用的特征（0~1，1=正常）
    f_len = min(1.0, current_len / avg_len)
    if current_len > 15:
        f_len = max(0.8, f_len)
    f_time = math.exp(-max(0, time_gap - 60) / 300)
    f_topic = max(0.5, topic_sim)
    f_tone = 1.0 if has_tone else 0.4

    # 贝叶斯证据（线性累加，越负越异常）
    ev = 0.0
    if current_len < avg_len * 0.4 and current_len < 5:
        ev -= 1.5
    if time_gap > max(60, 60 * 3):
        ev -= 1.0
    if topic_sim < 0.2:
        ev -= 0.5
    if not has_tone:
        ev -= 1.0
    if not has_question:
        ev -= 1.0

    return {"f_len": f_len, "f_time": f_time, "f_topic": f_topic, "f_tone": f_tone, "evidence": ev}


# ---------- 方法 A：几何平均 ----------
def geo_mean(f):
    w = {"f_len": 2.0, "f_time": 1.5, "f_topic": 0.5, "f_tone": 1.0}
    prod = 1.0
    for k, wt in w.items():
        prod *= f[k] ** wt
    return prod ** (1.0 / sum(w.values()))


# ---------- 方法 B：贝叶斯证据 ----------
def bayes(f):
    # 阈值 -2.5 击穿
    ev = f["evidence"]
    return {"evidence": ev, "alarm": ev <= -2.5}


# ---------- 场景构造 ----------
# 每轮：(current_len, time_gap, topic_sim, has_tone, has_question)
NORMAL = (25, 30, 0.9, True, True)

def make_scenario(kind, n=8):
    prev = []
    rows = []
    for i in range(n):
        if kind == "normal":
            cur = NORMAL
        elif kind == "single_topic":
            cur = (25, 30, 0.1, True, True)  # 只换话题
        elif kind == "double":
            cur = (3, 30, 0.1, True, True)  # 换话题 + 句短
        elif kind == "triple":
            cur = (3, 200, 0.1, True, True)  # + 间隔长
        elif kind == "baseline_short":
            # 前 3 轮"嗯/哦"，然后正常长句
            cur = (2, 20, 0.5, False, False) if i < 3 else (25, 20, 0.8, True, True)
        rows.append(cur)
    return rows


def run_scenario(rows):
    prev = []
    geo_out, ev_out, alarm_out = [], [], []
    for (cur_len, gap, topic, tone, quest) in rows:
        f = features(cur_len, prev, gap, topic, tone, quest)
        geo_out.append(geo_mean(f))
        b = bayes(f)
        ev_out.append(b["evidence"])
        alarm_out.append(b["alarm"])
        prev.append(cur_len)
    return np.array(geo_out), np.array(ev_out), np.array(alarm_out)


scenarios = {
    "正常对话": "normal",
    "单特征异常（换话题）": "single_topic",
    "双特征异常（+句短）": "double",
    "三特征异常（+间隔长）": "triple",
    "基线脆弱（前几轮嗯/哦）": "baseline_short",
}

print(f"{'场景':28} {'几何平均(均值)':>16} {'贝叶斯证据(均值)':>18} {'报警轮数':>10}")
results = {}
for name, kind in scenarios.items():
    rows = make_scenario(kind)
    g, e, a = run_scenario(rows)
    results[name] = (g, e, a)
    print(f"{name:28} {g.mean():>16.3f} {e.mean():>18.2f} {int(a.sum()):>10}")

# 画图
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = plt.cm.tab10.colors
for idx, (name, (g, e, a)) in enumerate(results.items()):
    axes[0].plot(g, "o-", label=name, color=colors[idx], markersize=4)
    axes[1].plot(e, "s-", label=name, color=colors[idx], markersize=4)

axes[0].axhline(0.5, color="gray", linestyle="--", alpha=0.5, label="异常参考线")
axes[0].set_xlabel("轮次")
axes[0].set_ylabel("SSI（几何平均，越低越异常）")
axes[0].set_title("几何平均：5 个场景")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=7)

axes[1].axhline(-2.5, color="red", linestyle="--", alpha=0.7, label="报警阈值 -2.5")
axes[1].set_xlabel("轮次")
axes[1].set_ylabel("证据分（线性累加，越负越异常）")
axes[1].set_title("贝叶斯证据累积：5 个场景")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=7)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-ssi.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-ssi.png')}")

# 关键对比：误报率
print("\n关键对比（误报 = 正常场景被判定异常）：")
for name, (g, e, a) in results.items():
    geo_false = (g < 0.5).sum()
    bayes_false = a.sum()
    print(f"  {name:28} 几何误报 {geo_false} 轮 / 贝叶斯误报 {bayes_false} 轮")
