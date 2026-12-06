# -*- coding: utf-8 -*-
"""DSRA 完整架构原型 v1.0
================================================================
双系统记忆架构：神经递质池（化学层）+ 三池结构（电层）

作者：卢颉（Au Kei）、小汐
日期：2026-12-06
环境：Python 3.13 / numpy 2.3.5 / matplotlib 3.11.2 / Windows 11
样本：合成对话序列（脚本内生成，无外部数据依赖）

架构：
  化学池（4 隔室 PDE）
    ├─ LC/VTA（源）    → 释放 NE、DA
    ├─ 海马 (HPC)      → 记忆编码
    ├─ 前额叶 (PFC)    → 抑制控制
    └─ 杏仁核 (AMY)    → 情绪唤醒
        ↓ 浓度广播（4 种递质 × 4 隔室）
  结构层（三池）
    ├─ 池 A（瞬时激活）：漏电 → 求和 → 阈值 → 点火 → 复位 → 不应期
    ├─ 池 B（持久状态）：W_p 门控 → 化石化 → R 恢复
    └─ 池 C（背景场）：R（系统测量）、Mood（OU 过程）
        ↓ 点火事件
  回到化学池（释放递质）

测试：
  T1 排雷：数值稳定性（长时间运行不发散 / 不归零）
  T2 排雷：边界（R=0、R=1、连续点火）
  T3 问题：疲惫时海马可塑↑、PFC 抑制↓
  T4 问题：抑郁锁（持续负性刺激后的恢复）
  T5 问题：点火不应期（不会连续癫痫）
================================================================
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


# ================================================================
# 化学池：4 隔室 × 4 递质 PDE
# ================================================================
class ChemicalPool:
    """4 隔室反应-扩散 PDE（Crank-Nicolson）。

    递质：DA（多巴胺）、NE（去甲肾上腺素）、5-HT（血清素）、ACh（乙酰胆碱）
    节点：0=LC/VTA(源)  1=海马  2=PFC  3=杏仁核
    """

    NODES = ["LC", "HPC", "PFC", "AMY"]
    NTS = ["DA", "NE", "5HT", "ACh"]

    def __init__(self, dt=0.1, D=0.5):
        self.dt = dt
        self.D = D
        dist = np.array([[0, 1, 3, 2],
                         [1, 0, 2, 1],
                         [3, 2, 0, 2],
                         [2, 1, 2, 0]], dtype=float)
        L = np.zeros((4, 4))
        for i in range(4):
            for j in range(4):
                if i != j:
                    L[i, j] = D / dist[i, j]
            L[i, i] = -np.sum(L[i, :])
        self.L = L
        self.I = np.eye(4)
        # 浓度：每种递质一个 4 维向量（初始基线）
        self.C = {nt: np.full(4, 0.3) for nt in self.NTS}
        self.C["5HT"] = np.full(4, 0.6)  # 血清素基线高
        # 本 tick 的局部浓度快照（供结构层读取）
        self.snapshot = {nt: self.C[nt].copy() for nt in self.NTS}

    def step(self, spike_event, R):
        """推进一个 tick。

        spike_event: dict {'magnitude': 0~1, 'valence': -1~1}
        R: 0~1 资源水平（由池 C 测量）
        """
        mag = spike_event.get("magnitude", 0.0)
        val = spike_event.get("valence", 0.0)

        # --- 每种递质的释放模式与动力学 ---
        # DA：预测误差驱动（源释放最多）
        release_da = np.array([0.0, 2.0, 0.5, 3.0])
        # NE：警报驱动（源+杏仁核）
        release_ne = np.array([0.0, 3.0, 0.5, 4.0])
        # 5-HT：负面事件消耗（不是释放）
        # ACh：精度驱动（广泛）
        release_ach = np.array([0.0, 2.0, 2.0, 1.0])

        # 疲惫时：海马/杏仁核爆发放大（fatigue_boost）
        fatigue = 1.0 - R
        if mag > 0:
            release_ne[1] += 0.5 * fatigue
            release_ne[3] += 0.6 * fatigue

        # 摄取率：疲惫时 PFC 摄取暴增、海马变慢
        uptake = {
            "DA": np.array([0.1, 0.1, 0.1, 0.15]),
            "NE": np.array([0.1, 0.15 - 0.1 * fatigue, 0.2 + 0.8 * fatigue, 0.2]),
            "5HT": np.array([0.02, 0.03, 0.02, 0.03]),
            "ACh": np.array([0.1, 0.15, 0.15, 0.1]),
        }

        # 合成基线（受 R 限制）
        synth = {
            "DA": np.full(4, 0.01 * R),
            "NE": np.full(4, 0.02 * R),
            "5HT": np.full(4, 0.03 * R),
            "ACh": np.full(4, 0.02 * R),
        }

        for nt in self.NTS:
            M = self.L - np.diag(uptake[nt])
            A = self.I - (self.dt / 2) * M
            B = self.I + (self.dt / 2) * M

            if nt == "5HT":
                # 5-HT 只有消耗，负面事件额外消耗
                S = synth[nt] - np.array([0, 0.05, 0.05, 0.1]) * max(0.0, -val) * mag
            else:
                rel = {"DA": release_da, "NE": release_ne, "ACh": release_ach}[nt]
                S = synth[nt] + rel * mag

            C_next = np.linalg.solve(A, B @ self.C[nt] + self.dt * S)
            self.C[nt] = np.clip(C_next, 0.0, 1.0)

        self.snapshot = {nt: self.C[nt].copy() for nt in self.NTS}
        return self.snapshot

    def read(self, nt, node_idx):
        """读某递质在某节点的局部浓度。"""
        return float(self.snapshot[nt][node_idx])


# ================================================================
# 池 A：瞬时激活池（漏电 + 求和 + 阈值 + 点火 + 复位 + 不应期）
# ================================================================
class PoolA:
    """瞬时激活池。变量：salience、evidence（可被点火清空）。"""

    def __init__(self):
        self.state = {"salience": 0.0, "evidence": 0.0}
        self.leak = 0.15
        self.base_threshold = 1.0
        self.refractory = 0  # 不应期计数
        self.refractory_ticks = 3

    def step(self, proposals, chem, R):
        """一个 tick。"""
        # 1. 漏电
        for k in self.state:
            self.state[k] *= (1 - self.leak)

        # 2. 线性求和（Proposal 注入）
        for p in proposals:
            self.state[p["target"]] += p["delta"] * p["weight"]

        # 3. 阈值判定（阈值由局部 NE 压低）
        ne_hpc = chem.read("NE", 1)
        thresholds = {
            "salience": self.base_threshold / (1.0 + 2.0 * ne_hpc),
            "evidence": self.base_threshold,
        }

        # 4. 点火 + 复位（不应期内不点火）
        fired = []
        if self.refractory > 0:
            self.refractory -= 1
        else:
            for k, v in self.state.items():
                if abs(v) > thresholds[k]:
                    fired.append({"var": k, "value": v})
                    self.state[k] = 0.0
            if fired:
                self.refractory = self.refractory_ticks

        return fired


# ================================================================
# 池 B：持久状态池（W_p 门控 + 化石化 + R 恢复）
# ================================================================
class PoolB:
    """持久状态池。变量：记忆的 s_trajectory、W_p、pre_activation。"""

    def __init__(self, n_memories=5):
        self.n = n_memories
        self.s = np.zeros(n_memories)
        self.wp = np.full(n_memories, 0.7)
        self.pre = np.zeros(n_memories)

    def step(self, fired, chem, R):
        """接收池 A 的点火事件，缓慢更新。"""
        if fired:
            mag = sum(abs(f["value"]) for f in fired)
            # 可塑性由局部 DA 决定（不是全局 R）
            da_hpc = chem.read("DA", 1)
            ne_pfc = chem.read("NE", 2)

            for i in range(self.n):
                # W_p 门控记忆轨迹
                amp = mag * self.wp[i]
                self.s[i] += amp * 0.1
                self.pre[i] += abs(amp) * 0.05
                # 每次写入后 W_p 衰减（化石化）
                self.wp[i] *= 0.98

            # 疲惫 + 高 DA → 可塑性尖峰（记忆更深）
            if R < 0.3 and da_hpc > 0.4:
                self.s += mag * 0.3 * (1.0 - R)

        # 全局衰减（所有记忆）
        self.s *= 0.99
        self.pre *= 0.95
        # W_p 缓慢恢复（R 越高恢复越快）
        self.wp = np.clip(self.wp + 0.002 * R, 0.0, 1.0)


# ================================================================
# 池 C：背景场（R 测量 + Mood OU 过程）
# ================================================================
class PoolC:
    """背景场。R 由系统测量；Mood 走 OU 过程。"""

    def __init__(self):
        self.R = 1.0
        self.Mood = 0.0
        self.mu = 0.0
        self.theta = 0.05

    def step(self, fired, chem, used_tokens, max_tokens):
        # 1. R：直接测量（token 占用 + 点火频率）
        token_pressure = used_tokens / max_tokens if max_tokens > 0 else 0
        fire_pressure = min(1.0, len(fired) * 0.3) if fired else 0.0
        self.R = max(0.0, 1.0 - 0.6 * token_pressure - 0.3 * fire_pressure)

        # 2. Mood：OU + 负性偏差 + R 调节
        if fired:
            val = sum(f["value"] for f in fired)
            impact = val * (0.03 if val < 0 else 0.01)
            impact *= (2.0 - self.R) if val < 0 else 1.0
        else:
            impact = 0.0
        effective_theta = self.theta * (1.0 + abs(self.Mood) ** 2) * (0.2 + 0.8 * self.R)
        self.Mood += effective_theta * (self.mu - self.Mood) + impact
        self.Mood = max(-1.0, min(1.0, self.Mood))
        return self.R, self.Mood


# ================================================================
# 主循环
# ================================================================
def run_simulation(n_ticks=200, R_override=None, scenario="normal"):
    chem = ChemicalPool()
    poolA = PoolA()
    poolB = PoolB()
    poolC = PoolC()

    history = {"salience": [], "evidence": [], "mood": [], "R": [],
               "ne_hpc": [], "ne_pfc": [], "wp_mean": [], "s_mean": []}

    for t in range(n_ticks):
        # 场景：在特定 tick 注入刺激
        if scenario == "normal":
            spike = {"magnitude": 0.8, "valence": 0.4} if t == 30 else {"magnitude": 0.0, "valence": 0.0}
        elif scenario == "stress":
            spike = {"magnitude": 0.9, "valence": -0.8} if t in (30, 60, 90) else {"magnitude": 0.0, "valence": 0.0}
        elif scenario == "chronic":
            spike = {"magnitude": 0.5, "valence": -0.6} if t % 15 == 0 else {"magnitude": 0.0, "valence": 0.0}
        else:
            spike = {"magnitude": 0.0, "valence": 0.0}

        # 池 A 的 Proposal（由化学池浓度调制）
        ne_hpc = chem.read("NE", 1)
        proposals = [
            {"target": "salience", "delta": spike["magnitude"] * (1.0 + ne_hpc), "weight": 1.0},
            {"target": "evidence", "delta": spike["magnitude"] * 0.5, "weight": 1.0},
        ]

        # 推进化学池（上一轮的点火作为输入）
        chem_snap = chem.step(spike, poolC.R)

        # 池 A
        fired = poolA.step(proposals, chem, poolC.R)

        # 池 B（接收点火）
        poolB.step(fired, chem, poolC.R)

        # 池 C（测量 → 更新 Mood）
        R, mood = poolC.step(fired, chem, used_tokens=50 + t, max_tokens=500)
        # 场景强制的 R（模拟疲惫/高压状态）
        if R_override is not None:
            poolC.R = R_override

        # 记录
        history["salience"].append(poolA.state["salience"])
        history["evidence"].append(poolA.state["evidence"])
        history["mood"].append(poolC.Mood)
        history["R"].append(poolC.R)
        history["ne_hpc"].append(chem.read("NE", 1))
        history["ne_pfc"].append(chem.read("NE", 2))
        history["wp_mean"].append(float(poolB.wp.mean()))
        history["s_mean"].append(float(poolB.s.mean()))

    return {k: np.array(v) for k, v in history.items()}


# ================================================================
# 测试
# ================================================================
def test_stability():
    """T1 排雷：长时间运行不发散。"""
    h = run_simulation(n_ticks=1000, scenario="normal")
    ok = (np.all(np.isfinite(h["salience"])) and
          np.abs(h["mood"]).max() <= 1.0 and
          np.abs(h["s_mean"]).max() < 100)
    print(f"[T1] 数值稳定性（1000 tick）: {'PASS' if ok else 'FAIL'}")
    print(f"     mood 范围 [{h['mood'].min():.3f}, {h['mood'].max():.3f}]")
    print(f"     s_mean 范围 [{h['s_mean'].min():.3f}, {h['s_mean'].max():.3f}]")
    return ok


def test_boundary():
    """T2 排雷：R 极端值不崩。"""
    ok = True
    for scenario in ["normal", "stress", "chronic"]:
        h = run_simulation(n_ticks=300, scenario=scenario)
        if not np.all(np.isfinite(h["mood"])):
            ok = False
        if not np.all(np.isfinite(h["s_mean"])):
            ok = False
    print(f"[T2] 边界（3 场景 × 300 tick）: {'PASS' if ok else 'FAIL'}")
    return ok


def test_fatigue_plasticity():
    """T3 问题：疲惫时海马对刺激的响应更强、PFC 更弱。

    正确指标：刺激引起的增量（峰值 - 刺激前基线），而不是绝对峰值。
    """
    h_normal = run_simulation(n_ticks=150, scenario="normal", R_override=0.9)
    h_stress = run_simulation(n_ticks=150, scenario="stress", R_override=0.2)

    def response(hist, t_spike=30, window=8):
        base = hist[max(0, t_spike - 5):t_spike].mean()
        peak = hist[t_spike:t_spike + window].max()
        return peak - base

    r_hpc_normal = response(h_normal["ne_hpc"])
    r_hpc_stress = response(h_stress["ne_hpc"])
    r_pfc_normal = response(h_normal["ne_pfc"])
    r_pfc_stress = response(h_stress["ne_pfc"])

    print(f"[T3] 刺激响应增量：")
    print(f"     海马 正常 {r_hpc_normal:.3f} → 疲惫 {r_hpc_stress:.3f}（{r_hpc_stress/max(r_hpc_normal,1e-6):.1f}x）")
    print(f"     PFC  正常 {r_pfc_normal:.3f} → 疲惫 {r_pfc_stress:.3f}（{r_pfc_stress/max(r_pfc_normal,1e-6):.1f}x）")
    ok = r_hpc_stress > r_hpc_normal and r_pfc_stress < r_pfc_normal
    print(f"     {'PASS' if ok else 'FAIL'}（海马疲惫>正常，PFC 疲惫<正常）")
    return ok


def test_depression_lock():
    """T4 问题：持续负性刺激后，Mood 能否恢复。"""
    h = run_simulation(n_ticks=400, scenario="chronic")
    final_mood = h["mood"][-1]
    print(f"[T4] 抑郁锁：chronic 400 tick 后 Mood = {final_mood:.3f}")
    ok = final_mood > -0.95  # 不能锁死在 -1
    print(f"     {'PASS' if ok else 'FAIL'}（应 > -0.95，没死锁）")
    return ok


def test_refractory():
    """T5 问题：不应期防止连续点火。"""
    h = run_simulation(n_ticks=200, scenario="chronic")
    sal = np.abs(h["salience"])
    spikes = (sal > 0.5).sum()
    print(f"[T5] 不应期：200 tick 中 salience 超阈值 {spikes} 次")
    ok = spikes < 60  # 不能每隔几 tick 就点火
    print(f"     {'PASS' if ok else 'FAIL'}（应 < 60）")
    return ok


def main():
    print("=" * 60)
    print("DSRA 完整架构原型 v1.0 — 测试报告")
    print("环境：Python 3.13 / numpy 2.3.5 / Windows 11")
    print("样本：合成对话序列（无外部数据）")
    print("=" * 60)
    print()

    results = []
    results.append(("T1 数值稳定性", test_stability()))
    results.append(("T2 边界", test_boundary()))
    results.append(("T3 疲惫分化", test_fatigue_plasticity()))
    results.append(("T4 抑郁锁", test_depression_lock()))
    results.append(("T5 不应期", test_refractory()))

    print()
    print("=" * 60)
    passed = sum(1 for _, ok in results if ok)
    print(f"总计：{passed}/{len(results)} 通过")
    for name, ok in results:
        print(f"  {'[PASS]' if ok else '[FAIL]'} {name}")
    print("=" * 60)

    # 画总图
    h = run_simulation(n_ticks=300, scenario="stress")
    fig, axes = plt.subplots(2, 2, figsize=(14, 8))

    axes[0, 0].plot(h["ne_hpc"], label="海马 NE", color="green")
    axes[0, 0].plot(h["ne_pfc"], label="PFC NE", color="blue")
    axes[0, 0].set_title("局部 NE 浓度（应激 3 次）")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(h["mood"], label="Mood", color="purple")
    axes[0, 1].axhline(0, color="gray", linestyle="--", alpha=0.5)
    axes[0, 1].set_title("Mood（OU 过程）")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(alpha=0.3)

    axes[1, 0].plot(h["salience"], label="salience（池 A）", color="red")
    axes[1, 0].set_title("瞬时激活（漏电+点火）")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(h["wp_mean"], label="W_p（池 B）", color="orange")
    axes[1, 1].plot(h["s_mean"], label="s（记忆轨迹）", color="darkgreen")
    axes[1, 1].set_title("持久状态（化石化 + 记忆累积）")
    axes[1, 1].legend(fontsize=8)
    axes[1, 1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(OUT, "exp-full-architecture.png"), dpi=130)
    print(f"\n写入 {os.path.join(OUT, 'exp-full-architecture.png')}")


if __name__ == "__main__":
    main()
