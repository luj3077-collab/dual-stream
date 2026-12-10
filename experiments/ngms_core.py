# -*- coding: utf-8 -*-
"""NGMS 核心：神经科学记忆系统在 AI 模型中的实现（六层整合版 v1.0）

把分散在 architecture_v2 / exp_predictive_gating / exp_predictive_axis
里的实现整合成单一可运行核心。

六层（按信号生命周期）：
  L0  源与环境    慢变量：R、外部输入流、时间戳
  L1.5 门控层     双通道：丘脑（语义）+ 岛叶（内感受，只比异常）
  L1  瞬态微环路  漏电 + 求和 + 阈值 + 点火 + 复位 + 不应期
  L2  空间调质场  4 隔室 × 4 递质 PDE（Crank-Nicolson）
  L3  长时程结构  记忆轨迹 s(t)、改写权限 W_p、预测、Mood、波动率
  L4  效应器      偏置竞争 → 说话/沉默

核心：L1.5 与 L3 共享一个预测编码轴（System_Volatility），
同时驱动输入阈值与输出学习率。

环境：Python 3.13 / numpy 2.3.5 / Windows 11
样本：合成输入序列（脚本内生成）
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


# ================================================================
# 三态控制器（Schmitt Trigger + 冷却）
# ================================================================
class TriStateController:
    """双阈值滞回 + 冷却：防止阈值附近抖动。

    state: -1（阻断/现实检验）/ 0（维持）/ +1（促进/探索）
    """

    def __init__(self, threshold=0.5, hysteresis=0.1, cooldown_ticks=3):
        self.threshold = threshold
        self.hysteresis = hysteresis
        self.cooldown_ticks = cooldown_ticks
        self.state = 0
        self.cooldown = 0

    def update(self, activation):
        if self.cooldown > 0:
            self.cooldown -= 1
            return self.state

        upper = self.threshold + self.hysteresis
        lower = -self.threshold - self.hysteresis

        if self.state <= 0 and activation > upper:
            self.state = 1
            self.cooldown = self.cooldown_ticks
        elif self.state >= 0 and activation < lower:
            self.state = -1
            self.cooldown = self.cooldown_ticks
        # 回中带内保持原状态

        return self.state

    def gain(self):
        """三态 → 当前 tick 的计算增益（瞬态，不改持久状态）。"""
        return {1: 1.5, 0: 1.0, -1: 0.0}[self.state]


# ================================================================
# 边权重（NMDA 巧合探测器，乘性饱和）
# ================================================================
class EdgeWeights:
    """图边权重：前级放电 + 后级去极化 → LTP（乘性）；否则 LTD。"""

    def __init__(self, n=8, init=0.1):
        self.w = np.full((n, n), init, dtype=float)
        np.fill_diagonal(self.w, 0.0)
        self.max_w = 1.0
        self.lr = 0.05

    def update(self, pre_fired, post_depolarized):
        """一个 tick 的边更新。

        pre_fired: bool 数组（每个节点是否放电）
        post_depolarized: bool 数组（每个节点是否去极化）
        """
        for i in range(len(pre_fired)):
            for j in range(len(post_depolarized)):
                if i == j:
                    continue
                if pre_fired[i] and post_depolarized[j]:
                    # LTP：乘性饱和（越接近 max，增量越小）
                    self.w[i, j] += self.lr * (self.max_w - self.w[i, j])
                else:
                    # LTD：指数弱化
                    self.w[i, j] *= 0.99

    def path_cost(self, i, j):
        """最适路径的成本：突触阻力（不是几何距离）。"""
        return 1.0 / (self.w[i, j] + 0.01)


# ================================================================
# L3 记忆对象（每条记忆带自己的膜电位状态）
# ================================================================
class Memory:
    """一条长时程记忆。

    它不只是"内容"——它有自己的膜电位、阈值、漏电、地区归属。
    提取不是查表，是给它的膜电位灌电流，够高才点火。

    兼容字典访问（`m["valence"]` / `m.get("W_p")`），
    这样旧实验里传 plain dict 的代码不用改。
    """

    __slots__ = ("embedding", "valence", "W_p", "region", "tier",
                 "salience", "w_ij", "membrane_potential", "threshold",
                 "leak", "last_recall", "n_recall")

    def __init__(self, embedding, valence=0.0, W_p=0.7, region=1,
                 tier=None, salience=0.5, w_ij=0.5, threshold=0.5,
                 leak=0.15, last_recall=0.0):
        self.embedding = np.asarray(embedding, dtype=float)
        self.valence = float(valence)
        self.W_p = float(W_p)
        self.region = int(region)          # 属于 L2 哪个隔室（1=海马）
        self.tier = tier                   # 时间尺度档位
        self.salience = float(salience)
        self.w_ij = float(w_ij)            # 索引强度（海马→皮层边权）
        self.membrane_potential = 0.0
        self.threshold = float(threshold)
        self.leak = float(leak)
        self.last_recall = float(last_recall)
        self.n_recall = 0

    # ---- 兼容字典接口 ----
    def __getitem__(self, key):
        return getattr(self, key)

    def __setitem__(self, key, value):
        setattr(self, key, value)

    def get(self, key, default=None):
        return getattr(self, key, default)

    def __repr__(self):
        return (f"Memory(v={self.valence:+.2f}, W_p={self.W_p:.2f}, "
                f"Vm={self.membrane_potential:.2f}, n_recall={self.n_recall})")


def _cosine(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def recall(query_embedding, snap, tick_index=0, gain_nt="ACh", region=1):
    """检索：线索 → L1 LIF 膜电位积分 → 点火 = 想起来。

    三层各出一份力量，谁都不越界：
      L3  提供索引强度 w_ij（海马到皮层的边）
      L2  提供局部增益（该地区该递质的浓度）
      L1  提供动力学（积分、漏电、击穿阈值、复位）

    返回被点火的记忆列表 [(mem, Vm_peak), ...]。
    """
    if query_embedding is None:
        return []

    memories = snap.get("memories", [])
    ach = snap["conc"].get(gain_nt, np.full(4, 0.3))
    local_gain = float(np.asarray(ach)[region])
    recalled = []

    for mem in memories:
        cos = _cosine(np.asarray(query_embedding, dtype=float),
                      np.asarray(mem["embedding"], dtype=float))
        if cos <= 0.0:
            # 完全不对路的线索不给电流，但膜电位仍漏电
            vm = float(mem.get("membrane_potential", 0.0))
            mem["membrane_potential"] = vm * (1.0 - float(mem.get("leak", 0.15)))
            continue

        w_ij = float(mem.get("w_ij", 0.5))
        leak = float(mem.get("leak", 0.15))
        threshold = float(mem.get("threshold", 0.5))
        vm_prev = float(mem.get("membrane_potential", 0.0))

        # 漏电 + 输入电流（语义相似度 × 局部递质增益 × 索引强度）
        current = cos * local_gain * w_ij
        vm = vm_prev * (1.0 - leak) + current
        mem["membrane_potential"] = vm

        if vm > threshold:
            mem["membrane_potential"] = 0.0          # 点火后复位
            mem["n_recall"] = int(mem.get("n_recall", 0)) + 1
            mem["last_recall"] = float(tick_index)
            # 再巩固：被提取过的记忆进入不稳定期（W_p 变软），salience 抬升
            mem["W_p"] = float(np.clip(float(mem.get("W_p", 0.7)) * 0.97, 0.0, 1.0))
            mem["salience"] = float(np.clip(float(mem.get("salience", 0.5)) + 0.05, 0.0, 1.0))
            recalled.append((mem, vm))

    return recalled


# ================================================================
# L3 持久化（让系统有"昨天"）
# ================================================================
class Brain:
    """记忆图快照：把 L3 的内容 + 总线状态落盘。

    存的是"突触权重与记忆状态"，不是某条记忆的静态档案；
    读回来之后再跑，是在这张拓扑上继续做动态重建。
    """

    VERSION = 1

    def __init__(self, bus=None):
        self.version = self.VERSION
        self.tick = 0
        self.memories = []
        self.edges = None
        self.W_p = 0.7
        self.mood = 0.0
        self.s_traj = 0.0
        self.saved_at = None
        if bus is not None:
            self.capture(bus)

    def capture(self, bus):
        import time
        self.tick = int(bus.tick)
        self.memories = list(bus.state.get("memories", []))
        self.edges = bus.edges.w.copy()
        self.W_p = float(bus.state.get("W_p", 0.7))
        self.mood = float(bus.state.get("mood", 0.0))
        self.s_traj = float(bus.state.get("s_traj", 0.0))
        self.saved_at = time.time()
        return self

    def save(self, path):
        import pickle
        with open(path, "wb") as f:
            pickle.dump(self, f, protocol=pickle.HIGHEST_PROTOCOL)
        return path

    @classmethod
    def load(cls, path):
        import pickle
        with open(path, "rb") as f:
            obj = pickle.load(f)
        if not isinstance(obj, cls):
            raise TypeError(f"不是 Brain 快照：{type(obj)}")
        return obj

    def apply_to(self, bus):
        """把快照装回总线（继续跑）。"""
        bus.state["memories"] = list(self.memories)
        bus.state["W_p"] = self.W_p
        bus.state["mood"] = self.mood
        bus.state["s_traj"] = self.s_traj
        if self.edges is not None and bus.edges.w.shape == self.edges.shape:
            bus.edges.w = self.edges.copy()
        bus.tick = self.tick
        return bus


# ================================================================
# 全局总线（唯一状态持有者 + 共享波动率）
# ================================================================
class GlobalBus:
    def __init__(self):
        self.state = {
            # L0
            "external": 0.0,
            "is_idle": True,
            "R": 1.0,          # 资源水平（0~1）
            # L1.5
            "gated_signal": 0.0,
            "gating_channel_a": 0.0,
            "gating_channel_b": 0.0,
            "attention_focus": np.array([1.0, 0.0, 0.0, 0.0]),
            # L1
            "salience": 0.0,
            "evidence": 0.0,
            "spike": None,
            "refractory": 0,
            # L2
            "conc": {nt: np.full(4, 0.3) for nt in ["DA", "NE", "5HT", "ACh"]},
            "da_tonic": np.full(4, 0.3),   # 紧张性 DA 基线（低通滤波）
            # L3
            "memories": [],
            "W_p": 0.7,
            "s_traj": 0.0,
            "mood": 0.0,
            "prediction_gain": 1.0,
            # L4
            "action": "silent",
            # L4 → L1.5 自我感知回写（说出去的话会变成下一轮输入）
            "self_input": 0.0,
            "last_action": None,
        }
        self.system_volatility = 0.0
        self.volatility_alpha = 0.2
        self.tri_state = TriStateController(threshold=0.1, hysteresis=0.05)
        self.edges = EdgeWeights(n=4)
        self.tick = 0

    def snapshot(self):
        snap = dict(self.state)
        snap["conc"] = {k: v.copy() for k, v in self.state["conc"].items()}
        snap["attention_focus"] = self.state["attention_focus"].copy()
        snap["memories"] = list(self.state["memories"])
        return snap

    def update(self, proposals):
        for key, value in proposals.items():
            if key == "conc":
                for nt, v in value.items():
                    self.state["conc"][nt] = np.clip(v, 0.0, 1.0)
            elif key == "memories":
                self.state["memories"] = value
            else:
                self.state[key] = value
        self.tick += 1

    def update_volatility(self, semantic_pe):
        self.system_volatility = (
            (1 - self.volatility_alpha) * self.system_volatility
            + self.volatility_alpha * semantic_pe
        )

    def update_volatility(self, semantic_pe):
        self.system_volatility = (
            (1 - self.volatility_alpha) * self.system_volatility
            + self.volatility_alpha * semantic_pe
        )


# ================================================================
# L0 源与环境（R 的计算，含 L3 → L0 回写）
# ================================================================
def layer_0_resource(snap, tick_index=0, cycle_ticks=1000, use_memory=True):
    """资源 R = 基础水平 − token 压力 − 负性记忆消耗。

    L3 → L0 回写：持续活跃的负性记忆会消耗资源（焦虑让人更容易累）。
    """
    base = 1.0

    # 1. 昼夜节律（简化：用 tick 模拟一个缓慢周期）
    circadian = 0.9 + 0.1 * np.sin(2 * np.pi * tick_index / cycle_ticks)
    base *= circadian

    # 2. token/上下文压力（v0 用点火密度代理）
    # 3. L3 → L0：负性记忆的持续消耗
    #    R = base − α·Σ(W_p · negativity)
    negativity = 0.0
    if use_memory:
        negativity = sum(
            m.get("W_p", 0.5) * max(0.0, -m.get("valence", 0.0))
            for m in snap.get("memories", [])
        )
    r = base - 0.02 * negativity

    return max(0.0, min(1.0, r))


# ================================================================
# L1.5 门控层（双通道 + L3 预测 + 动态阈值）
# ================================================================
def layer_1_5_gating(inputs, snap, bus, priors=None):
    """双通道门控。

    通道 A（外感受）：语义相似度 + 情绪显著性
    通道 B（内感受）：偏离基线的异常（不看语义）
    动态阈值：0.8 + volatility*0.5 - ACh*0.2
    """
    ach = float(snap["conc"]["ACh"][1])
    gain = 0.5 + ach

    # ---- 通道 A：对话 ----
    passed_a = []
    for item in inputs:
        if item.get("source") != "dialogue":
            continue
        a = np.array(item["embedding"], dtype=float)
        focus = snap["attention_focus"]
        na, nb = np.linalg.norm(a), np.linalg.norm(focus)
        sim = float(np.dot(a, focus) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0
        sim = max(0.0, sim)
        info = min(1.0, item.get("length", 0) / 20.0)
        score = sim * (0.3 + 0.7 * info) * gain
        passed_a.append({"id": item.get("id", "?"), "score": score})

    channel_a = min(1.0, sum(p["score"] for p in passed_a))

    # ---- 通道 B：内感受（异常）----
    baseline = {"log": 0.0, "sensor": 0.0}
    alarms = []
    for item in inputs:
        if item.get("source") == "dialogue":
            continue
        surprise = abs(float(item.get("value", 0.0)) - baseline.get(item.get("source"), 0.0))
        if surprise > 0.2:
            alarms.append({"id": item.get("id", "?"), "surprise": surprise})
    channel_b = min(1.0, sum(a["surprise"] * 1.5 for a in alarms))

    # ---- 预测编码：L3 预测 vs 当前输入 ----
    semantic_pe = 0.0
    valence_pe = 0.0
    if snap["memories"] and passed_a:
        pred_emb = np.mean([m["embedding"] for m in snap["memories"]], axis=0)
        pred_val = np.mean([m["valence"] for m in snap["memories"]])
        cur = None
        for item in inputs:
            if item.get("source") == "dialogue":
                cur = item
                break
        if cur is not None:
            a = np.array(cur["embedding"], dtype=float)
            na, nb = np.linalg.norm(a), np.linalg.norm(pred_emb)
            sim = float(np.dot(a, pred_emb) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0
            semantic_pe = 1.0 - max(-1.0, min(1.0, sim))
            valence_pe = abs(cur.get("valence", 0.0) - pred_val) / 2.0

    # ---- 动态阈值（弹簧）----
    dynamic_threshold = 0.8 + bus.system_volatility * 0.5 - ach * 0.2
    reality_check = semantic_pe > dynamic_threshold
    if reality_check:
        drop = 1.0 / (1.0 + (semantic_pe - dynamic_threshold) * 3.0)
        bus.state["prediction_gain"] *= drop

    # ---- 汇合 ----
    total = min(1.0, channel_a + channel_b)

    # L4 → L1.5：自我感知回写（自己刚说的话也是输入）
    self_echo = float(snap.get("self_input", 0.0))
    if self_echo > 0:
        total = min(1.0, total + self_echo * 0.3)

    if semantic_pe > 0:
        total *= (1.0 + (semantic_pe + valence_pe)) * bus.state["prediction_gain"]

    bus.update_volatility(semantic_pe)

    return {
        "gated_signal": min(1.0, total),
        "channel_a": channel_a,
        "channel_b": channel_b,
        "semantic_pe": semantic_pe,
        "valence_pe": valence_pe,
        "dynamic_threshold": dynamic_threshold,
        "reality_check": reality_check,
        "alarms": alarms,
    }


# ================================================================
# L1 瞬态微环路（点火/不应期 + 三态滞回）
# ================================================================
def layer_1_microcircuit(gating, snap, bus):
    """池 A：漏电 → 求和 → 三态判定 → 点火。

    三态（+1/0/-1）只决定"本 tick 的计算增益"，不改持久状态。
    """
    sal = snap["salience"] * 0.85
    ev = snap["evidence"] * 0.85 + gating["gated_signal"] * 0.8

    ne_hpc = float(snap["conc"]["NE"][1])
    threshold = 0.5 / (1.0 + 2.0 * ne_hpc)

    # 三态判定（滞回 + 冷却）
    activation = ev - threshold
    state = bus.tri_state.update(activation)
    gain = bus.tri_state.gain()

    spike = None
    refractory = snap["refractory"]
    if refractory > 0:
        refractory -= 1
    elif state == 1 and ev > threshold:
        # 只有 +1（促进）状态才点火；gain 是放大倍数
        spike = {"magnitude": min(1.0, ev * gain), "valence": 0.0}
        ev = 0.0
        refractory = 3

    return {"salience": sal, "evidence": ev, "spike": spike,
            "refractory": refractory, "tri_state": state, "gain": gain}


# ================================================================
# L2 空间调质场（PDE）
# ================================================================
def layer_2_pde(spike, snap, is_idle, R=1.0):
    """L2 化学池：R 的唯一入口。

    R 不直接乘各层参数——它只控制：
      1. 合成速率（疲惫时递质恢复慢）
      2. 局部摄取率（疲惫时 PFC 抽水机变强、海马变弱 → 空间特异分化）
    各层读的是局部浓度，不是 R。
    """
    dt, D = 0.1, 0.5
    dist = np.array([[0, 1, 3, 2], [1, 0, 2, 1], [3, 2, 0, 2], [2, 1, 2, 0]], dtype=float)
    L = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            if i != j:
                L[i, j] = D / dist[i, j]
        L[i, i] = -np.sum(L[i, :])

    conc = {k: v.copy() for k, v in snap["conc"].items()}
    I = np.eye(4)
    mag = spike["magnitude"] if spike else 0.0

    # R 调制局部摄取：疲惫时 PFC 抽水机变强、海马变弱
    fatigue = 1.0 - R
    uptake_hpc = max(0.02, 0.15 - fatigue * 0.1)
    uptake_pfc = 0.2 + fatigue * 0.8

    release = {
        "DA": np.array([0.0, 0.8, 0.2, 1.0]),
        "NE": np.array([0.0, 1.2, 0.3, 1.5]),
        "5HT": np.zeros(4),
        "ACh": np.array([0.0, 0.8, 0.8, 0.5]),
    }
    uptake = {
        "DA": np.array([0.1, 0.1, 0.1, 0.15]),
        "NE": np.array([0.1, uptake_hpc, uptake_pfc, 0.2]),
        "5HT": np.array([0.02, 0.03, 0.02, 0.03]),
        "ACh": np.array([0.1, uptake_hpc, uptake_pfc, 0.1]),
    }

    for nt in conc:
        M = L - np.diag(uptake[nt])
        A = I - (dt / 2) * M
        B = I + (dt / 2) * M
        # R 控制合成速率（疲惫时合成慢）
        synth_rate = 0.01 if not is_idle else 0.03
        synth = np.full(4, synth_rate * R)
        # 疲惫时刺激爆发更猛（去抑制）：同一个 spike，海马/杏仁核释放更大
        # 系数 0.35（不是 0.6）：避免疲惫时饱和到 1.0，保留动态范围
        burst_boost = 1.0 + fatigue * 0.35
        S = synth + release[nt] * mag * burst_boost
        conc[nt] = np.clip(np.linalg.solve(A, B @ conc[nt] + dt * S), 0.0, 1.0)

    # 紧张性 DA 基线（低通滤波：只认缓慢变化，无视瞬时突刺）
    # α 由时间步长决定：半衰期 T_HALF，α = 1 − exp(−Δt/T_HALF)
    # 默认 T_HALF=30 分钟（1800s），Δt=1 秒/tick → α≈0.00056
    # 如果 tick 间隔变了，α 自动跟着变——不是拍死的常数
    T_HALF_SECONDS = 1800.0
    TICK_SECONDS = 1.0
    alpha_tonic = 1.0 - np.exp(-TICK_SECONDS / T_HALF_SECONDS)
    da_tonic = snap.get("da_tonic", np.full(4, 0.3)).copy()
    da_tonic = (1.0 - alpha_tonic) * da_tonic + alpha_tonic * conc["DA"]

    return {"conc": conc, "da_tonic": da_tonic}


# ================================================================
# L3 长时程结构（记忆 / W_p / Mood）
# ================================================================
def layer_3_structural(spike, gating, concs, snap):
    wp = snap["W_p"]
    s_traj = snap["s_traj"]
    mood = snap["mood"]
    memories = list(snap["memories"])

    if spike:
        mag = spike["magnitude"]
        amp = mag * wp
        s_traj += amp * 0.1
        # 冻结（化石化）：每次写入后 W_p 额外多衰减一点
        wp *= 0.98

    # W_p 的长期行为：每 tick 都衰减 + 每 tick 都恢复
    # 恢复速率读【紧张性 DA 基线】（不是瞬时突刺，不是 R）
    # 正常 DA_tonic≈0.3 时 recovery≈0.0013 → 平衡点 0.65
    da_tonic = snap.get("da_tonic", np.full(4, 0.3))
    da_tonic_hpc = float(da_tonic[1])
    recovery = 0.0043 * da_tonic_hpc
    wp *= 0.998
    wp = min(1.0, wp + recovery)
    wp = max(0.0, wp)

    impact = 0.0
    if spike:
        val = spike.get("valence", 0.0)
        impact = val * (0.03 if val < 0 else 0.01)
    mood += 0.05 * (0.0 - mood) + impact
    mood = max(-1.0, min(1.0, mood))

    return {"W_p": wp, "s_traj": s_traj, "mood": mood, "memories": memories}


# ================================================================
# L4 效应器
# ================================================================
def layer_4_effector(spike, concs, mood, snap, recalled=None):
    """效应器：决定说不说，以及——想起了什么。"""
    if not spike:
        return {"action": "silent", "content": []}
    mag = spike["magnitude"]
    impulse = float(concs["conc"]["NE"][3])
    control = float(concs["conc"]["ACh"][2])
    content = [m for m, _ in (recalled or [])]
    if mag * (1.0 + impulse) > 0.4 + control and mag > 0.5:
        return {"action": "speak", "intensity": min(1.0, mag), "content": content}
    # 没开口，但内部确实想起了东西
    return {"action": "silent", "content": content}


# ================================================================
# 主循环（全局时钟）
# ================================================================
def tick(bus, inputs, enable_feedback=True):
    snap = bus.snapshot()
    is_idle = len(inputs) == 0

    # L0：资源计算（含 L3 回写）
    R = layer_0_resource(snap, bus.tick, use_memory=enable_feedback)

    gating = layer_1_5_gating(inputs, snap, bus)

    # ---- L3 检索：线索进来 → L1 LIF 膜电位积分 → 点火 = 想起来 ----
    # 用上一 tick 的 L2 浓度做增益（化学场是慢变量，检索读到的是当前背景）
    query = None
    for item in inputs:
        if item.get("source") == "dialogue":
            query = np.asarray(item["embedding"], dtype=float)
            break
    recalled = recall(query, snap, bus.tick) if query is not None else []

    spikes = layer_1_microcircuit(gating, snap, bus)
    concs = layer_2_pde(spikes["spike"], snap, is_idle, R)
    structural = layer_3_structural(spikes["spike"], gating, concs, snap)
    action = layer_4_effector(spikes["spike"], concs, structural["mood"], snap,
                              recalled=recalled)

    # L4 → L1.5 自我感知回写：把输出变成下一轮的输入
    self_input = 0.0
    if enable_feedback and action["action"] == "speak":
        self_input = action.get("intensity", 0.5)

    # 边权重更新（NMDA 巧合，乘性饱和）
    # 注意：v0 的 L1 是全局的（没有节点级），所以"哪个节点放电"是简化映射：
    #   前级 = 触发源（对话输入 → LC/VTA）
    #   后级 = 去极化的脑区（局部 NE 高 → 海马/杏仁核）
    # 这是已知的简化，不是 bug——节点级 L1 是 v0.5 的事
    pre = np.zeros(4, dtype=bool)
    post = np.zeros(4, dtype=bool)
    if spikes["spike"]:
        pre[0] = True
        post[1] = float(snap["conc"]["NE"][1]) > 0.3
        post[3] = float(snap["conc"]["NE"][3]) > 0.3
    bus.edges.update(pre, post)

    bus.update({
        "external": gating["gated_signal"],
        "is_idle": is_idle,
        "R": R,
        "self_input": self_input,
        "last_action": action["action"],
        "gated_signal": gating["gated_signal"],
        "gating_channel_a": gating["channel_a"],
        "gating_channel_b": gating["channel_b"],
        "salience": spikes["salience"],
        "evidence": spikes["evidence"],
        "spike": spikes["spike"],
        "refractory": spikes["refractory"],
        "conc": concs["conc"],
        "da_tonic": concs["da_tonic"],
        "W_p": structural["W_p"],
        "s_traj": structural["s_traj"],
        "mood": structural["mood"],
        "memories": structural["memories"],
        "action": action["action"],
    })
    return {"gating": gating, "spikes": spikes, "concs": concs,
            "structural": structural, "action": action, "R": R,
            "recalled": recalled}


# ================================================================
# 自检
# ================================================================
def self_test():
    bus = GlobalBus()
    bus.state["memories"] = [
        {"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": -0.2, "W_p": 0.85}
    ]

    log = {"action": [], "gated": [], "channel_a": [], "channel_b": [],
           "mood": [], "wp": [], "volatility": [], "R": [], "self_input": []}

    for t in range(80):
        inputs = []
        if t == 20:
            inputs = [{"id": "dialog", "embedding": [1.0, 0.0, 0.0, 0.0],
                       "length": 18, "valence": -0.2, "source": "dialogue"},
                      {"id": "log_ok", "value": 0.02, "source": "log"}]
        elif t == 30:
            # 意外输入：完全不同的语义（触发预测误差 → 波动率）
            inputs = [{"id": "surprise", "embedding": [0.0, 1.0, 0.0, 0.0],
                       "length": 20, "valence": 0.5, "source": "dialogue"}]
        elif t == 40:
            inputs = [{"id": "log_err", "value": 0.9, "source": "log"}]

        out = tick(bus, inputs)
        log["action"].append(out["action"]["action"])
        log["gated"].append(out["gating"]["gated_signal"])
        log["channel_a"].append(out["gating"]["channel_a"])
        log["channel_b"].append(out["gating"]["channel_b"])
        log["mood"].append(bus.state["mood"])
        log["wp"].append(bus.state["W_p"])
        log["volatility"].append(bus.system_volatility)
        log["R"].append(out["R"])
        log["self_input"].append(bus.state["self_input"])

    print("=" * 60)
    print("NGMS 六层核心 — 自检")
    print("=" * 60)
    print(f"tick 20（对话 + 正常日志）: channel_a={log['channel_a'][20]:.3f}, "
          f"channel_b={log['channel_b'][20]:.3f}")
    print(f"tick 40（日志报错）: channel_a={log['channel_a'][40]:.3f}, "
          f"channel_b={log['channel_b'][40]:.3f}")
    print(f"action: {'speak' if 'speak' in log['action'] else 'silent'}")
    print(f"最终 R: {log['R'][-1]:.3f}")
    print(f"最终 volatility: {log['volatility'][-1]:.3f}")
    print(f"最终 W_p: {log['wp'][-1]:.3f}")
    print(f"自我感知回写（speak 后）: {max(log['self_input']):.3f}")

    # ---- 召回：LIF 膜电位累积 → 点火 ----
    bus2 = GlobalBus()
    mem_hit = Memory([1.0, 0.0, 0.0, 0.0], valence=-0.3, w_ij=0.9, threshold=0.35)
    mem_miss = Memory([0.0, 0.0, 0.0, 1.0], valence=0.3, w_ij=0.9, threshold=0.35)
    bus2.state["memories"] = [mem_hit, mem_miss]
    recalled_ids = []
    for _ in range(5):
        out_r = tick(bus2, [{"id": "clue", "embedding": [1.0, 0.0, 0.0, 0.0],
                             "length": 18, "valence": 0.0, "source": "dialogue"}])
        recalled_ids += [id(m) for m, _ in out_r["recalled"]]
    hit_ok = (id(mem_hit) in recalled_ids) and (id(mem_miss) not in recalled_ids)

    # ---- 持久化 round-trip ----
    import tempfile
    tmpdir = tempfile.mkdtemp()
    brain_path = os.path.join(tmpdir, "ngms_brain.pkl")
    Brain(bus2).save(brain_path)
    loaded = Brain.load(brain_path)
    bus3 = GlobalBus()
    loaded.apply_to(bus3)
    persist_ok = (len(bus3.state["memories"]) == len(bus2.state["memories"])
                  and bus3.tick == bus2.tick
                  and abs(bus3.state["W_p"] - bus2.state["W_p"]) < 1e-9
                  and bus3.state["memories"][0].n_recall == mem_hit.n_recall)

    print(f"\n召回：匹配线索点火 {len(recalled_ids)} 次，"
          f"不匹配的 {'未' if id(mem_miss) not in recalled_ids else ''}点火")
    print(f"持久化：{brain_path} "
          f"({os.path.getsize(brain_path)} bytes) → 载回 {len(bus3.state['memories'])} 条记忆")

    checks = [
        ("六层可运行", len(log["action"]) == 80),
        ("门控通道 A 工作", log["channel_a"][20] > 0.1),
        ("门控通道 B 工作", log["channel_b"][40] > 0.1),
        ("内感受正常时静默", log["channel_b"][20] < 0.1),
        ("预测编码轴在动", max(log["volatility"]) > 0),
        ("L0 资源 R 在动", 0.0 < log["R"][-1] < 1.0),
        ("L4→L1.5 自我感知回写", max(log["self_input"]) > 0),
        ("L3 召回：LIF 点火", hit_ok),
        ("L3 持久化 round-trip", persist_ok),
    ]
    print()
    for name, ok in checks:
        print(f"  {'[OK]' if ok else '[FAIL]'} {name}")
    print(f"\n{sum(1 for _, ok in checks if ok)}/{len(checks)} 通过")
    return all(ok for _, ok in checks)


if __name__ == "__main__":
    self_test()
