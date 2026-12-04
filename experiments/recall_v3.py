# -*- coding: utf-8 -*-
"""recall v3：改写权限 W_p 的三条验证。

1. W_p 随回忆次数衰减（防篡改锁）
2. W_base 受情绪方差比调制（动荡时大改，平稳时只读）
3. 分区重写（salience/arousal 高可塑，valence 低可塑但非零）

场景：
A. 释怀：负面记忆被温和回忆 30 次，valence 会不会慢慢转正
B. 稳定性对比：同一记忆，情绪平稳 vs 动荡时回忆
C. 化石化：回忆 1/5/20 次后，W_p 衰减多少
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(11)

# 参数
LAMBDA_RECALL = 0.15      # salience 的回忆次数衰减率
LAMBDA_VALENCE = 0.01     # valence 的衰减率（慢 15 倍——释怀需要时间）
W_BASE_DEFAULT = 0.6
BETA_VARIANCE = 0.5       # 方差比的影响
VALENCE_SLOW = 0.05       # valence 改写比 salience 慢的数量级
PEAK = 0.9


class Mem:
    def __init__(self, valence, salience=0.8, arousal=0.6):
        self.valence = valence
        self.salience = salience
        self.arousal = arousal
        self.n_recall = 0


def variance_ratio(current_var, longterm_var):
    """当前情绪方差 / 长期方差，稳定时≈1，动荡时>2。"""
    if longterm_var <= 0:
        return 1.0
    return current_var / longterm_var


def compute_wp(mem, vr, dim="salience"):
    """改写权限：次数衰减 × 情绪动荡放大。valence 用独立的慢衰减率。"""
    base = W_BASE_DEFAULT * (1.0 + BETA_VARIANCE * max(0.0, vr - 1.0))
    base = min(base, 1.0)
    lam = LAMBDA_RECALL if dim != "valence" else LAMBDA_VALENCE
    wp = base * np.exp(-lam * mem.n_recall)
    return wp


def recall(mem, target_valence, vr, strong=True):
    """执行一次 recall，返回本次改写量。"""
    wp_sal = compute_wp(mem, vr, "salience")
    wp_val = compute_wp(mem, vr, "valence")
    # 分区：salience/arousal 用快衰减 W_p，valence 用慢衰减 W_p
    d_sal = wp_sal * (PEAK - mem.salience) * 0.5
    d_aro = wp_sal * 0.3
    d_val = wp_val * VALENCE_SLOW * (target_valence - mem.valence)

    mem.salience += d_sal
    mem.arousal = min(1.0, mem.arousal + d_aro)
    mem.valence += d_val
    mem.n_recall += 1
    return {"wp": wp_sal, "wp_val": wp_val, "d_sal": d_sal, "d_val": d_val}


# ---------- 场景 A：释怀 ----------
def scenario_forgiveness():
    mem = Mem(valence=-0.8)
    traj_val, traj_sal, traj_wp = [], [], []
    target = 0.5  # 释怀目标（正面）
    for i in range(30):
        r = recall(mem, target, vr=1.0)  # 情绪平稳
        traj_val.append(mem.valence)
        traj_sal.append(mem.salience)
        traj_wp.append(r["wp"])
    return np.array(traj_val), np.array(traj_sal), np.array(traj_wp)


# ---------- 场景 B：稳定 vs 动荡 ----------
def scenario_stability():
    results = {}
    for name, vr in [("情绪平稳（方差比=1）", 1.0), ("情绪动荡（方差比=3）", 3.0)]:
        mem = Mem(valence=-0.5)
        vals, wps = [], []
        for i in range(10):
            r = recall(mem, target_valence=0.3, vr=vr)
            vals.append(mem.valence)
            wps.append(r["wp"])
        results[name] = (np.array(vals), np.array(wps))
    return results


# ---------- 场景 C：化石化 ----------
def scenario_fossil():
    mem = Mem(valence=-0.5)
    wps = []
    for i in range(30):
        r = recall(mem, target_valence=0.3, vr=1.0)
        wps.append(r["wp"])
    return np.array(wps)


# 跑
v_a, s_a, wp_a = scenario_forgiveness()
stab = scenario_stability()
wp_c = scenario_fossil()

print("场景 A：释怀（30 次温和回忆，目标 valence=+0.5）")
print(f"  初始 valence: -0.80")
print(f"  10 次后: {v_a[9]:+.3f}")
print(f"  20 次后: {v_a[19]:+.3f}")
print(f"  30 次后: {v_a[-1]:+.3f}")
print(f"  是否释怀（valence 转正）：{'是' if v_a[-1] > 0 else '否'}")

print("\n场景 B：稳定 vs 动荡（10 次回忆后 valence 变化）")
for name, (vals, wps) in stab.items():
    print(f"  {name}: valence {-0.5:+.3f} → {vals[-1]:+.3f}（改 {vals[-1] + 0.5:+.3f}），平均 W_p {wps.mean():.3f}")

print("\n场景 C：化石化（W_p 随回忆次数）")
for n in [1, 5, 10, 20, 30]:
    if n <= len(wp_c):
        print(f"  第 {n:>2} 次回忆: W_p = {wp_c[n-1]:.4f}")

# 画图
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(range(30), v_a, "o-", label="valence", color="tab:red", markersize=4)
axes[0].axhline(0, color="gray", linestyle="--", alpha=0.6, label="中性线")
axes[0].set_xlabel("回忆次数")
axes[0].set_ylabel("valence")
axes[0].set_title("场景A：释怀（valence 缓慢转正）")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

for name, (vals, wps) in stab.items():
    axes[1].plot(range(10), vals, "o-", label=name, markersize=4)
axes[1].axhline(0, color="gray", linestyle="--", alpha=0.6)
axes[1].set_xlabel("回忆次数")
axes[1].set_ylabel("valence")
axes[1].set_title("场景B：情绪平稳 vs 动荡")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

axes[2].plot(range(30), wp_c, "o-", label="W_p", color="tab:green", markersize=4)
axes[2].set_xlabel("回忆次数")
axes[2].set_ylabel("改写权限 W_p")
axes[2].set_title("场景C：化石化（W_p 衰减）")
axes[2].grid(alpha=0.3)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-wp.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-wp.png')}")
