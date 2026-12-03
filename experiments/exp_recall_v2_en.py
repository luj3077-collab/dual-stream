# -*- coding: utf-8 -*-
"""recall v2 英文版图（论文英文版专用）。"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out", "en")
os.makedirs(OUT, exist_ok=True)

rng = np.random.default_rng(7)

DT = 0.5
HOURS = 400.0
N = int(HOURS / DT)

REFRACTORY = 6.0
BASE_THRESHOLD = 0.55
ALPHA_DYN = 0.15
TAU_RECOVERY = 120.0

MOOD_BASELINE = 0.0
THETA_MOOD = 0.05
SIGMA_MOOD = 0.15
DEPRESSION_TH = -0.8
GAMMA0 = 0.5
BETA_CONGRUENCE = 0.4

HABITUATION_RATE = 0.08
TAU_INH = 48.0
BREAKTHROUGH = 0.9


class Node:
    def __init__(self, peak, valence, salience):
        self.peak = peak
        self.valence = valence
        self.salience = salience
        self.s = peak
        self.last_reset = -1e9
        self.frequent_resets = 0.0
        self.w_inh = 0.0

    def decay(self, dt):
        tau = 6.0 + 494.0 * self.salience
        eff_tau = tau / (1.0 + 3.0 * self.w_inh)
        self.s = max(0.0, self.s - self.s * (1 - np.exp(-dt / eff_tau)))
        self.w_inh *= np.exp(-dt / TAU_INH)
        self.frequent_resets *= np.exp(-dt / TAU_RECOVERY)


def recall(node, arousal, mood, now):
    if arousal > BREAKTHROUGH:
        node.w_inh = 0.0
    if now - node.last_reset < REFRACTORY:
        return False
    thresh = BASE_THRESHOLD * (1.0 + ALPHA_DYN * node.frequent_resets)
    if arousal < thresh:
        return False
    if mood < DEPRESSION_TH:
        gamma = GAMMA0 * 0.1
    else:
        congruence = np.sign(node.valence) * np.sign(mood) if abs(mood) > 0.01 else 0.0
        gamma = GAMMA0 * (1.0 + BETA_CONGRUENCE * congruence * abs(mood))
        gamma = float(np.clip(gamma, 0.0, 1.0))
    node.s = node.s + gamma * (node.peak - node.s)
    if arousal <= BREAKTHROUGH:
        node.w_inh += HABITUATION_RATE
    node.last_reset = now
    node.frequent_resets += 1.0
    return True


def scenario_rumination():
    node = Node(peak=0.9, valence=-0.9, salience=0.85)
    mood = 0.0
    traj_s, traj_inh, resets = [], [], 0
    for k in range(N):
        now = k * DT
        node.decay(DT)
        mood += THETA_MOOD * (MOOD_BASELINE - mood) * DT + SIGMA_MOOD * rng.normal() * np.sqrt(DT)
        if now > 1 and abs(now % 8.0) < DT / 2:
            if recall(node, 0.8, mood, now):
                resets += 1
        traj_s.append(node.s)
        traj_inh.append(node.w_inh)
    return np.array(traj_s), np.array(traj_inh), resets


def scenario_habituation():
    node = Node(peak=0.8, valence=-0.3, salience=0.7)
    mood = 0.0
    traj_s, traj_inh, resets = [], [], 0
    for k in range(N):
        now = k * DT
        node.decay(DT)
        mood += THETA_MOOD * (MOOD_BASELINE - mood) * DT + SIGMA_MOOD * rng.normal() * np.sqrt(DT)
        if now > 1 and abs(now % 2.0) < DT / 2:
            if recall(node, 0.7, mood, now):
                resets += 1
        traj_s.append(node.s)
        traj_inh.append(node.w_inh)
    return np.array(traj_s), np.array(traj_inh), resets


def scenario_breakthrough():
    node = Node(peak=0.8, valence=-0.5, salience=0.7)
    mood = 0.0
    traj_s, traj_inh = [], []
    for k in range(N):
        now = k * DT
        node.decay(DT)
        mood += THETA_MOOD * (MOOD_BASELINE - mood) * DT + SIGMA_MOOD * rng.normal() * np.sqrt(DT)
        if now > 1 and now < 100 and abs(now % 2.0) < DT / 2:
            recall(node, 0.7, mood, now)
        if abs(now - 100) < DT / 2:
            recall(node, 0.98, mood, now)
        traj_s.append(node.s)
        traj_inh.append(node.w_inh)
    return np.array(traj_s), np.array(traj_inh)


t = np.arange(N) * DT
s1, i1, r1 = scenario_rumination()
s2, i2, r2 = scenario_habituation()
s3, i3 = scenario_breakthrough()

print(f"Rumination: {r1} real resets out of {int(HOURS/8)} triggers")
print(f"Habituation: {r2} real resets out of {int(HOURS/2)} triggers")
print(f"Breakthrough: {s3[int(99/DT)]:.3f} -> {s3[int(101/DT)]:.3f}")

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].plot(t, s1, label="Memory strength", color="tab:red", linewidth=1.5)
axes[0].plot(t, i1, label="Inhibitory edge", color="tab:gray", linewidth=1.2, linestyle="--")
axes[0].set_xlabel("Time (hours)")
axes[0].set_ylabel("Intensity")
axes[0].set_title(f"Scenario 1: Rumination ({r1} resets)")
axes[0].grid(alpha=0.3)
axes[0].legend(fontsize=8)

axes[1].plot(t, s2, label="Memory strength", color="tab:blue", linewidth=1.5)
axes[1].plot(t, i2, label="Inhibitory edge", color="tab:gray", linewidth=1.2, linestyle="--")
axes[1].set_xlabel("Time (hours)")
axes[1].set_ylabel("Intensity")
axes[1].set_title(f"Scenario 2: Habituation ({r2} resets)")
axes[1].grid(alpha=0.3)
axes[1].legend(fontsize=8)

axes[2].plot(t, s3, label="Memory strength", color="tab:green", linewidth=1.5)
axes[2].plot(t, i3, label="Inhibitory edge", color="tab:gray", linewidth=1.2, linestyle="--")
axes[2].axvline(100, color="red", linestyle=":", alpha=0.7, label="Breakthrough")
axes[2].set_xlabel("Time (hours)")
axes[2].set_ylabel("Intensity")
axes[2].set_title("Scenario 3: Breakthrough at 100h")
axes[2].grid(alpha=0.3)
axes[2].legend(fontsize=8)

plt.tight_layout()
plt.savefig(os.path.join(OUT, "exp-recall-v2-en.png"), dpi=130)
print("saved exp-recall-v2-en.png")
