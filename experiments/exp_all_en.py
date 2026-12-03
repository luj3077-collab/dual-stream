# -*- coding: utf-8 -*-
"""英文版四张实验图（论文英文版专用）。

输出到 out/en/exp-*.png，与中文图对应：
- exp-multiscale-en.png  多时间尺度
- exp-crossing-en.png    轨迹交叉
- exp-pressure-en.png    持续 vs 冲击
- exp-combined-en.png    联合
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

plt.rcParams["font.sans-serif"] = ["DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

OUT = os.path.join(os.path.dirname(__file__), "out", "en")
os.makedirs(OUT, exist_ok=True)


# ============ Experiment 1: Multi-timescale ============
def exp_multiscale():
    HOURS, DT = 2000.0, 0.5
    t = np.arange(0, HOURS, DT)
    tiers = [("Fast τ=6h (immediate emotion)", 6.0), ("Medium τ=100h (mood)", 100.0), ("Slow τ=500h (disposition)", 500.0)]
    curves = [(label, np.exp(-t / tau)) for label, tau in tiers]
    total = sum(y for _, y in curves)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for label, y in curves:
        axes[0].plot(t + 0.5, y, label=label, linewidth=1.8)
    axes[0].plot(t + 0.5, total, "k--", label="Sum", linewidth=2.2)
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Time (hours, log scale)")
    axes[0].set_ylabel("Remaining intensity")
    axes[0].set_title("Three-tier pulse response (log time)")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].plot(t, total, "k-", label="Sum", linewidth=2)
    for label, y in curves:
        axes[1].plot(t, y, alpha=0.45, linewidth=1.2)
    axes[1].set_xlabel("Time (hours)")
    axes[1].set_ylabel("Remaining intensity")
    axes[1].set_title("Superposed aftertaste curve (linear)")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUT, "exp-multiscale.png")
    plt.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


# ============ Experiment 2: Crossing ============
def exp_crossing():
    HOURS, DT = 600.0, 0.25
    N = int(HOURS / DT)
    t = np.arange(N) * DT
    TAU_A, TAU_B = 100.0, 30.0
    B_TRIGGER = 60.0
    kappas = [0.3, 0.6, 1.0]

    def simulate(kappa):
        a = b = 0.0
        sA = np.zeros(N)
        sB = np.zeros(N)
        for k in range(N):
            if k == 0:
                a = 1.0
            if abs(t[k] - B_TRIGGER) < DT / 2:
                b = 1.0
            da = -a / TAU_A + kappa * b
            db = -b / TAU_B
            a = max(0.0, a + DT * da)
            b = max(0.0, b + DT * db)
            sA[k] = a
            sB[k] = b
        return sA, sB

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for kappa in kappas:
        sA, _ = simulate(kappa)
        axes[0].plot(t, sA, label=f"A (κ={kappa})", linewidth=1.8)
    _, sB = simulate(0.0)
    axes[0].plot(t, sB, "k--", label="B (independent)", linewidth=1.5)
    axes[0].axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.6)
    axes[0].set_xlabel("Time (hours)")
    axes[0].set_ylabel("State intensity")
    axes[0].set_title("A pulled up by B: peak and fall-off")
    axes[0].grid(alpha=0.3)
    axes[0].legend(fontsize=8)

    mask = t <= 300
    for kappa in kappas:
        sA, _ = simulate(kappa)
        axes[1].plot(t[mask], sA[mask], label=f"A (κ={kappa})", linewidth=1.8)
    axes[1].plot(t[mask], sB[mask], "k--", label="B", linewidth=1.5)
    axes[1].set_xlabel("Time (hours)")
    axes[1].set_ylabel("State intensity")
    axes[1].set_title("Zoom: first 300 hours")
    axes[1].grid(alpha=0.3)
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUT, "exp-crossing.png")
    plt.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


# ============ Experiment 3: Sustained vs shock ============
def exp_pressure():
    HOURS, DT = 600.0, 0.25
    N = int(HOURS / DT)
    t = np.arange(N) * DT
    TAU_A = 100.0
    B_TRIGGER = 60.0
    kappas = np.linspace(0.1, 0.6, 10)
    cmap = plt.cm.viridis

    def sustained(kappa):
        a = 0.0
        out = np.zeros(N)
        for k in range(N):
            b = 1.0 if t[k] >= B_TRIGGER else 0.0
            da = -a / TAU_A + (kappa / TAU_A) * b
            a = max(0.0, a + DT * da)
            out[k] = a
        return out

    def impulse(kappa):
        a = 0.0
        out = np.zeros(N)
        fired = False
        for k in range(N):
            da = -a / TAU_A
            a = max(0.0, a + DT * da)
            if not fired and t[k] >= B_TRIGGER:
                a += kappa
                fired = True
            out[k] = a
        return out

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for i, kappa in enumerate(kappas):
        color = cmap(i / (len(kappas) - 1))
        axes[0].plot(t, sustained(kappa), color=color, linewidth=1.6)
        axes[1].plot(t, impulse(kappa), color=color, linewidth=1.6)

    for ax, title in [(axes[0], "Sustained pressure (constant infusion)"), (axes[1], "Abrupt shock (one-shot at t=60)")]:
        ax.axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.5)
        ax.set_xlabel("Time (hours)")
        ax.set_ylabel("State intensity")
        ax.set_title(title)
        ax.grid(alpha=0.3)
        ax.legend([f"κ={k:.2f}" for k in kappas], fontsize=7, loc="upper left", ncol=2)

    plt.tight_layout()
    path = os.path.join(OUT, "exp-pressure.png")
    plt.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


# ============ Experiment 4: Combined ============
def exp_combined():
    HOURS, DT = 2000.0, 0.5
    N = int(HOURS / DT)
    t = np.arange(N) * DT
    TIERS = [("Fast τ=6h", 6.0, "tab:blue"), ("Medium τ=100h", 100.0, "tab:orange"), ("Slow τ=500h", 500.0, "tab:green")]
    KAPPA = 0.5
    B_TRIGGER = 60.0

    def run_impulse():
        trajs = {label: np.zeros(N) for label, _, _ in TIERS}
        states = {label: 0.0 for label, _, _ in TIERS}
        fired = False
        for k in range(N):
            if not fired and t[k] >= B_TRIGGER:
                fired = True
                for label, _, _ in TIERS:
                    states[label] += KAPPA
            for label, tau, _ in TIERS:
                da = -states[label] / tau
                states[label] = max(0.0, states[label] + DT * da)
                trajs[label][k] = states[label]
        return trajs

    def run_sustained():
        trajs = {label: np.zeros(N) for label, _, _ in TIERS}
        states = {label: 0.0 for label, _, _ in TIERS}
        for k in range(N):
            b_val = 1.0 if t[k] >= B_TRIGGER else 0.0
            for label, tau, _ in TIERS:
                da = -states[label] / tau + (KAPPA / tau) * b_val
                states[label] = max(0.0, states[label] + DT * da)
                trajs[label][k] = states[label]
        return trajs

    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for row, (name, trajs) in enumerate([
        ("Abrupt shock", run_impulse()),
        ("Sustained pressure", run_sustained()),
    ]):
        for label, _, color in TIERS:
            axes[row][0].plot(t, trajs[label], label=label, color=color, linewidth=1.6)
        axes[row][0].axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.5)
        axes[row][0].set_xlabel("Time (hours)")
        axes[row][0].set_ylabel("State intensity")
        axes[row][0].set_title(f"{name}: three tiers")
        axes[row][0].grid(alpha=0.3)
        axes[row][0].legend(fontsize=8)

        total = sum(trajs[label] for label, _, _ in TIERS)
        axes[row][1].plot(t, total, "k-", linewidth=2, label="Summed state")
        axes[row][1].axvline(B_TRIGGER, color="gray", linestyle=":", alpha=0.5)
        axes[row][1].set_xlabel("Time (hours)")
        axes[row][1].set_ylabel("State intensity")
        axes[row][1].set_title(f"{name}: aftertaste curve")
        axes[row][1].grid(alpha=0.3)
        axes[row][1].legend(fontsize=8)

    plt.tight_layout()
    path = os.path.join(OUT, "exp-combined.png")
    plt.savefig(path, dpi=130)
    plt.close(fig)
    print("saved", path)


if __name__ == "__main__":
    exp_multiscale()
    exp_crossing()
    exp_pressure()
    exp_combined()
    print("done")
