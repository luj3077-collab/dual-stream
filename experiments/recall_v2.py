# -*- coding: utf-8 -*-
"""recall v2：完整机制仿真。

实现老爹设计的 recall：
- 边界1：再巩固不应期 + 动态阈值（防考试周爆炸）
- 边界2：Mood 是 OU 过程 + 防抑郁安全锁
- 边界3：抑制边自然衰减 + 高显著性击穿

三个场景：
1. 创伤反刍：一条负面记忆被反复触发，看抑制边能不能刹住
2. 习惯化：同一条连续 recall，看是否钝化
3. 击穿：习惯化后来一个超高显著性刺激，看是否重新点燃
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

rng = np.random.default_rng(7)

# ---------- 参数 ----------
DT = 0.5
HOURS = 400.0
N = int(HOURS / DT)

# 边界1
REFRACTORY = 6.0          # 再巩固不应期（小时）
BASE_THRESHOLD = 0.55     # 基础触发阈值（arousal）
ALPHA_DYN = 0.15          # 动态阈值上调系数
TAU_RECOVERY = 120.0      # frequent_resets 恢复时间常数

# 边界2
MOOD_BASELINE = 0.0
THETA_MOOD = 0.05         # OU 回归强度（每小时）
SIGMA_MOOD = 0.15
DEPRESSION_TH = -0.8      # 抑郁安全锁阈值
GAMMA0 = 0.5              # 基础重置强度
BETA_CONGRUENCE = 0.4     # 心境一致性权重

# 边界3
HABITUATION_RATE = 0.08
TAU_INH = 48.0            # 抑制边半衰期
BREAKTHROUGH = 0.9        # 击穿阈值

# 记忆节点


class Node:
    def __init__(self, peak, valence, salience):
        self.peak = peak
        self.valence = valence
        self.salience = salience
        self.s = peak  # 初始满
        self.last_reset = -1e9
        self.frequent_resets = 0.0
        self.w_inh = 0.0

    def decay(self, dt):
        # 基础衰减（τ 由 salience 决定：越重要越慢）
        tau = 6.0 + 494.0 * self.salience
        # 抑制边加速衰减
        eff_tau = tau / (1.0 + 3.0 * self.w_inh)
        self.s = max(0.0, self.s - self.s * (1 - np.exp(-dt / eff_tau)))
        # 抑制边自然衰减
        self.w_inh *= np.exp(-dt / TAU_INH)
        # frequent_resets 恢复
        self.frequent_resets *= np.exp(-dt / TAU_RECOVERY)


def recall(node, arousal, mood, now):
    """完整 recall 流程，返回是否真正重置。"""
    # 边界3b：高显著性击穿（先于其他判断）
    if arousal > BREAKTHROUGH:
        node.w_inh = 0.0

    # 边界1a：不应期
    if now - node.last_reset < REFRACTORY:
        return False

    # 边界1b：动态阈值
    thresh = BASE_THRESHOLD * (1.0 + ALPHA_DYN * node.frequent_resets)
    if arousal < thresh:
        return False

    # 边界2：gamma
    if mood < DEPRESSION_TH:
        gamma = GAMMA0 * 0.1  # 安全锁
    else:
        congruence = np.sign(node.valence) * np.sign(mood) if abs(mood) > 0.01 else 0.0
        gamma = GAMMA0 * (1.0 + BETA_CONGRUENCE * congruence * abs(mood))
        gamma = float(np.clip(gamma, 0.0, 1.0))

    # 重置
    node.s = node.s + gamma * (node.peak - node.s)

    # 边界3：习惯化
    if arousal <= BREAKTHROUGH:
        node.w_inh += HABITUATION_RATE

    node.last_reset = now
    node.frequent_resets += 1.0
    return True


# ---------- 场景 1：创伤反刍 ----------
def scenario_rumination():
    """一条负面高显著记忆，每 8h 被触发一次。"""
    node = Node(peak=0.9, valence=-0.9, salience=0.85)
    mood = 0.0
    traj_s, traj_inh, traj_mood, resets = [], [], [], 0
    for k in range(N):
        now = k * DT
        node.decay(DT)
        # OU 过程更新 mood
        mood += THETA_MOOD * (MOOD_BASELINE - mood) * DT + SIGMA_MOOD * rng.normal() * np.sqrt(DT)
        # 每 8h 触发一次 recall（高 arousal）
        if now > 1 and abs(now % 8.0) < DT / 2:
            if recall(node, arousal=0.8, mood=mood, now=now):
                resets += 1
        traj_s.append(node.s)
        traj_inh.append(node.w_inh)
        traj_mood.append(mood)
    return np.array(traj_s), np.array(traj_inh), np.array(traj_mood), resets


# ---------- 场景 2：习惯化 ----------
def scenario_habituation():
    """同一条记忆连续被触发（每 2h，密集），看是否钝化。"""
    node = Node(peak=0.8, valence=-0.3, salience=0.7)
    mood = 0.0
    traj_s, traj_inh, resets = [], [], 0
    for k in range(N):
        now = k * DT
        node.decay(DT)
        mood += THETA_MOOD * (MOOD_BASELINE - mood) * DT + SIGMA_MOOD * rng.normal() * np.sqrt(DT)
        if now > 1 and abs(now % 2.0) < DT / 2:
            if recall(node, arousal=0.7, mood=mood, now=now):
                resets += 1
        traj_s.append(node.s)
        traj_inh.append(node.w_inh)
    return np.array(traj_s), np.array(traj_inh), resets


# ---------- 场景 3：击穿 ----------
def scenario_breakthrough():
    """先密集刺激 100h 形成习惯化，然后一次超高显著性击穿。"""
    node = Node(peak=0.8, valence=-0.5, salience=0.7)
    mood = 0.0
    traj_s, traj_inh = [], []
    for k in range(N):
        now = k * DT
        node.decay(DT)
        mood += THETA_MOOD * (MOOD_BASELINE - mood) * DT + SIGMA_MOOD * rng.normal() * np.sqrt(DT)
        if now > 1 and now < 100 and abs(now % 2.0) < DT / 2:
            recall(node, arousal=0.7, mood=mood, now=now)
        # 100h 时来一次超高显著性
        if abs(now - 100) < DT / 2:
            recall(node, arousal=0.98, mood=mood, now=now)
        traj_s.append(node.s)
        traj_inh.append(node.w_inh)
    return np.array(traj_s), np.array(traj_inh)

t = np.arange(N) * DT

# 跑三个场景
s1, i1, m1, r1 = scenario_rumination()
s2, i2, r2 = scenario_habituation()
s3, i3 = scenario_breakthrough()

print("场景1 创伤反刍（每 8h 触发）：")
print(f"  实际重置次数：{r1} / {int(HOURS/8)} 次触发")
print(f"  最终强度：{s1[-1]:.3f}，最大抑制边：{i1.max():.3f}")
print(f"  → 抑制边是否刹住：{'是' if r1 < HOURS/8*0.8 else '否'}")

print("\n场景2 习惯化（每 2h 触发，密集）：")
print(f"  实际重置次数：{r2} / {int(HOURS/2)} 次触发")
print(f"  最终强度：{s2[-1]:.3f}，最大抑制边：{i2.max():.3f}")

print("\n场景3 击穿（100h 时超高显著性）：")
print(f"  击穿前强度：{s3[int(99/DT)]:.3f}，击穿后：{s3[int(101/DT)]:.3f}")
print(f"  → 是否重新点燃：{'是' if s3[int(101/DT)] > s3[int(99/DT)] * 1.2 else '否'}")

# 画图
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(t, s1, label="记忆强度", color="tab:red", linewidth=1.5)
axes[0].plot(t, i1, label="抑制边", color="tab:gray", linewidth=1.2, linestyle="--")
axes[0].axvline(0, color="gray", alpha=0)
axes[0].set_xlabel("时间（小时）")
axes[0].set_ylabel("强度")
axes[0].set_title(f"场景1 创伤反刍（重置 {r1} 次）")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].plot(t, s2, label="记忆强度", color="tab:blue", linewidth=1.5)
axes[1].plot(t, i2, label="抑制边", color="tab:gray", linewidth=1.2, linestyle="--")
axes[1].set_xlabel("时间（小时）")
axes[1].set_ylabel("强度")
axes[1].set_title(f"场景2 习惯化（重置 {r2} 次）")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

axes[2].plot(t, s3, label="记忆强度", color="tab:green", linewidth=1.5)
axes[2].plot(t, i3, label="抑制边", color="tab:gray", linewidth=1.2, linestyle="--")
axes[2].axvline(100, color="red", linestyle=":", alpha=0.7, label="击穿刺激")
axes[2].set_xlabel("时间（小时）")
axes[2].set_ylabel("强度")
axes[2].set_title("场景3 击穿（100h 高显著）")
axes[2].grid(alpha=0.3)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-recall-v2.png"), dpi=130)
print(f"\n写入 {os.path.join(OUT, 'exp-recall-v2.png')}")
