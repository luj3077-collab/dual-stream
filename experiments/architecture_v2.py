# -*- coding: utf-8 -*-
"""DSRA v2 骨架：数据总线 + 全局时钟（第一步）

设计目标：打破类之间直接调用，每层只做两件事：
  1. 读 bus.get_snapshot()（只读快照）
  2. 返回本层的 Proposal（不直接改状态）
主循环统一写回总线（同步屏障）。

层级：
  L0  源与环境（慢变量，外部输入）
  L1.5 门控（丘脑 TRN + 基底节 WTA）
  L1  瞬态微环路（点火/不应期）
  L2  空间调质场（PDE）
  L3  长时程结构（W_p / Mood 基线）
  L4  效应器（输出动作）

本步只接骨架：各层用最简实现，后续逐步替换。
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


# ================================================================
# 全局总线（唯一的状态持有者）
# ================================================================
class GlobalBus:
    """黑板：所有层读写都经过这里。

    - get_snapshot() 返回只读副本（本 tick 各层看到的是同一份）
    - update() 由主循环在本 tick 结束时统一调用
    """

    def __init__(self):
        self.state = {
            # L0 源与环境
            "external_input": 0.0,   # 本轮输入强度
            "is_idle": True,         # 是否空闲（无输入）
            # L1.5 门控
            "gated_signal": 0.0,     # 通过门控的信号
            # L1 瞬态
            "salience": 0.0,
            "evidence": 0.0,
            "spike": None,           # 本 tick 的点火事件
            "refractory": 0,         # 不应期计数
            # L2 调质场（4 递质 × 4 隔室）
            "conc": {nt: np.full(4, 0.3) for nt in ["DA", "NE", "5HT", "ACh"]},
            # L3 结构
            "W_p": 0.7,
            "s_traj": 0.0,
            "mood": 0.0,
            "mood_baseline": 0.0,
            # L4 效应器
            "action": "silent",
            # 内感受基线（日志/传感器的正常值）
            "interoceptive_baseline": {"log": 0.0, "sensor": 0.0},
        }
        self.tick = 0

    def get_snapshot(self):
        """返回本 tick 的只读快照（深拷贝关键结构）。"""
        snap = dict(self.state)
        snap["conc"] = {k: v.copy() for k, v in self.state["conc"].items()}
        return snap

    def update(self, proposals):
        """统一写回。proposals: {key: value}"""
        for key, value in proposals.items():
            if key == "conc":
                for nt, v in value.items():
                    self.state["conc"][nt] = np.clip(v, 0.0, 1.0)
            else:
                self.state[key] = value
        self.tick += 1


# ================================================================
# L1.5 门控层（双通道：丘脑 + 岛叶）
# ================================================================
def L1_5_thalamus(inputs, snapshot, priors=None):
    """双通道门控：外感受（语义）+ 内感受（异常）。

    通道 A（丘脑）：对话输入，比语义相似度 + 情绪显著性
    通道 B（岛叶）：日志/传感器，**不比语义**，只比偏离基线的异常度
    两通道各自过滤，在总线上汇合竞争。

    输入项：
        对话：{"id","embedding","length","source":"dialogue"}
        内感受：{"id","value","source":"log"|"sensor"}
    """
    if not inputs:
        return {"gated_signal": 0.0, "passed": [], "filtered": [],
                "channel_a": 0.0, "channel_b": 0.0, "interoceptive_alarms": []}

    ach_hpc = snapshot["conc"]["ACh"][1]
    gain = 0.5 + ach_hpc
    prior_boost = (priors or 0.0) * snapshot["W_p"]

    # ---------------- 通道 A：外感受（语义） ----------------
    source_weight = {"dialogue": 1.0, "log": 0.0, "sensor": 0.0}  # 非对话不走 A
    scored_a = []
    for item in inputs:
        src = item.get("source", "dialogue")
        if src not in ("dialogue",):
            continue
        w = source_weight.get(src, 0.0)

        sim = 0.5
        focus = snapshot.get("attention_focus")
        if focus is not None and item.get("embedding"):
            a = np.array(item["embedding"], dtype=float)
            b = np.array(focus, dtype=float)
            na, nb = np.linalg.norm(a), np.linalg.norm(b)
            if na > 1e-6 and nb > 1e-6:
                sim = max(0.0, float(np.dot(a, b) / (na * nb)))

        info = min(1.0, item.get("length", 0) / 20.0)
        score = w * sim * (0.3 + 0.7 * info) * gain * (1.0 + prior_boost)
        scored_a.append((score, item))

    scored_a.sort(key=lambda x: x[0], reverse=True)
    passed = []
    filtered = []
    for score, item in scored_a:
        if score >= 0.15 and len(passed) < 3:
            passed.append({"id": item.get("id", "?"), "score": score})
        else:
            filtered.append({"id": item.get("id", "?"), "score": score})
    channel_a = min(1.0, sum(p["score"] for p in passed))

    # ---------------- 通道 B：内感受（异常） ----------------
    baseline = snapshot.get("interoceptive_baseline", {})
    scored_b = []
    for item in inputs:
        src = item.get("source", "dialogue")
        if src == "dialogue":
            continue
        cur = float(item.get("value", 0.0))
        base = float(baseline.get(src, 0.0))
        surprise = abs(cur - base)
        # 内感受增益：正常时极低，异常时飙升
        if surprise > 0.2:
            score = surprise * 1.5
            scored_b.append({"id": item.get("id", "?"), "score": score, "surprise": surprise})
    channel_b = min(1.0, sum(x["score"] for x in scored_b))

    # ---------------- 汇合竞争 ----------------
    total = min(1.0, channel_a + channel_b)

    return {
        "gated_signal": total,
        "passed": passed,
        "filtered": filtered,
        "channel_a": channel_a,
        "channel_b": channel_b,
        "interoceptive_alarms": scored_b,
    }


# ================================================================
# L1 瞬态微环路（点火/不应期）
# ================================================================
def L1_microcircuit(gating_proposal, snapshot):
    """池 A：漏电 → 求和 → 阈值 → 点火 → 复位 → 不应期。"""
    sal = snapshot["salience"] * 0.85  # 漏电
    ev = snapshot["evidence"] * 0.85
    ev += gating_proposal["gated_signal"] * 1.2

    # 阈值由局部 NE 压低
    ne_hpc = snapshot["conc"]["NE"][1]
    threshold = 0.5 / (1.0 + 2.0 * ne_hpc)

    spike = None
    refractory = snapshot["refractory"]
    if refractory > 0:
        refractory -= 1
    elif ev > threshold:
        spike = {"var": "evidence", "value": ev, "magnitude": min(1.0, ev)}
        ev = 0.0
        refractory = 3

    return {"salience": sal, "evidence": ev, "spike": spike, "refractory": refractory}


# ================================================================
# L2 空间调质场（PDE）
# ================================================================
def L2_PDE(spike_events, snapshot, is_idle):
    """4 隔室 × 4 递质，Crank-Nicolson 推进。"""
    dt = 0.1
    D = 0.5
    dist = np.array([[0, 1, 3, 2], [1, 0, 2, 1], [3, 2, 0, 2], [2, 1, 2, 0]], dtype=float)
    L = np.zeros((4, 4))
    for i in range(4):
        for j in range(4):
            if i != j:
                L[i, j] = D / dist[i, j]
        L[i, i] = -np.sum(L[i, :])

    conc = {k: v.copy() for k, v in snapshot["conc"].items()}
    I = np.eye(4)

    mag = spike_events["spike"]["magnitude"] if spike_events["spike"] else 0.0

    # 释放模式（正常版）
    release = {
        "DA": np.array([0.0, 2.0, 0.5, 3.0]),
        "NE": np.array([0.0, 3.0, 0.5, 4.0]),
        "5HT": np.array([0.0, 0.0, 0.0, 0.0]),
        "ACh": np.array([0.0, 2.0, 2.0, 1.0]),
    }
    uptake = {
        "DA": np.array([0.1, 0.1, 0.1, 0.15]),
        "NE": np.array([0.1, 0.15, 0.2, 0.2]),
        "5HT": np.array([0.02, 0.03, 0.02, 0.03]),
        "ACh": np.array([0.1, 0.15, 0.15, 0.1]),
    }

    for nt in conc:
        M = L - np.diag(uptake[nt])
        A = I - (dt / 2) * M
        B = I + (dt / 2) * M
        # 空闲时：合成基线补一点（防止枯竭）
        synth = np.full(4, 0.01 if not is_idle else 0.03)
        S = synth + release[nt] * mag
        conc[nt] = np.clip(np.linalg.solve(A, B @ conc[nt] + dt * S), 0.0, 1.0)

    return {"conc": conc}


# ================================================================
# L3 长时程结构（W_p / Mood 基线）
# ================================================================
def L3_plasticity(spike_events, concentrations, snapshot):
    """W_p 门控记忆轨迹；Mood 走 OU。"""
    wp = snapshot["W_p"]
    s_traj = snapshot["s_traj"]
    mood = snapshot["mood"]

    if spike_events["spike"]:
        mag = spike_events["spike"]["magnitude"]
        amp = mag * wp
        s_traj += amp * 0.1
        # 每次写入后 W_p 化石化
        wp *= 0.98

    # 慢恢复（R 这里先用 1.0）
    wp = min(1.0, wp + 0.002)

    # Mood：OU + 负性偏差
    impact = 0.0
    if spike_events["spike"]:
        val = spike_events["spike"].get("valence", 0.0)
        impact = val * (0.03 if val < 0 else 0.01)
    theta = 0.05
    mood += theta * (0.0 - mood) + impact
    mood = max(-1.0, min(1.0, mood))

    return {"W_p": wp, "s_traj": s_traj, "mood": mood}


# ================================================================
# L4 效应器（输出动作）
# ================================================================
def L4_effector(spike_events, concentrations, mood, snapshot):
    """偏置竞争：说话 / 沉默。

    输入：点火强度、局部浓度（PFC 理智度 vs 杏仁核冲动度）、Mood
    """
    if not spike_events["spike"]:
        return {"action": "silent"}

    mag = spike_events["spike"]["magnitude"]
    # 冲动：杏仁核 NE；抑制：PFC ACh
    impulse = concentrations["conc"]["NE"][3]
    control = concentrations["conc"]["ACh"][2]

    urge = mag * (1.0 + impulse)
    inhibition = 0.4 + control

    if urge > inhibition and mag > 0.5:
        return {"action": "speak", "intensity": min(1.0, mag)}
    return {"action": "silent"}


# ================================================================
# 主循环（全局时钟）
# ================================================================
def main_tick(bus, inputs, is_idle, priors=0.0):
    """一个 tick：读快照 → 各层计算 → 统一写回。

    inputs: L0 的输入列表（可为空）
    """
    snapshot = bus.get_snapshot()

    # 各层独立计算（都只读 snapshot）
    gating = L1_5_thalamus(inputs, snapshot, priors)
    spikes = L1_microcircuit(gating, snapshot)
    concs = L2_PDE(spikes, snapshot, is_idle)
    structural = L3_plasticity(spikes, concs, snapshot)
    action = L4_effector(spikes, concs, structural["mood"], snapshot)

    # 统一写回（同步屏障）
    proposals = {
        "external_input": gating["gated_signal"],
        "is_idle": is_idle,
        "gated_signal": gating["gated_signal"],
        "salience": spikes["salience"],
        "evidence": spikes["evidence"],
        "spike": spikes["spike"],
        "refractory": spikes["refractory"],
        "conc": concs["conc"],
        "W_p": structural["W_p"],
        "s_traj": structural["s_traj"],
        "mood": structural["mood"],
        "action": action["action"],
    }
    bus.update(proposals)
    return {
        "gating": gating,
        "spikes": spikes,
        "concs": concs,
        "structural": structural,
        "action": action,
    }


# ================================================================
# 测试
# ================================================================
def run(n_ticks=100, scenario="normal"):
    bus = GlobalBus()
    # 注意焦点（L3 反馈，第三步接；这里先给个固定值测门控）
    bus.state["attention_focus"] = [1.0, 0.0, 0.0, 0.0]

    log = {"action": [], "W_p": [], "mood": [], "s_traj": [],
           "ne_hpc": [], "ach_pfc": [], "gated": [], "passed": [], "filtered": [],
           "channel_a": [], "channel_b": [], "interoceptive_alarms": []}

    for t in range(n_ticks):
        inputs = []
        if scenario == "normal" and t == 20:
            # 对话（语义匹配）+ 日志（正常，不该报警）+ 传感器（正常）
            inputs = [
                {"id": "dialog_1", "embedding": [1.0, 0.0, 0.0, 0.0], "length": 18, "source": "dialogue"},
                {"id": "log_ok", "value": 0.05, "source": "log"},
                {"id": "sensor_ok", "value": 0.02, "source": "sensor"},
            ]
        elif scenario == "normal" and t == 50:
            # 日志报错（内感受异常，应该报警）
            inputs = [
                {"id": "log_error", "value": 0.9, "source": "log"},
            ]
        elif scenario == "stress" and t in (20, 40, 60):
            inputs = [
                {"id": "dialog_stress", "embedding": [1.0, 0.0, 0.0, 0.0], "length": 8, "source": "dialogue"},
            ]

        out = main_tick(bus, inputs, is_idle=len(inputs) == 0)
        log["action"].append(out["action"]["action"])
        log["W_p"].append(bus.state["W_p"])
        log["mood"].append(bus.state["mood"])
        log["s_traj"].append(bus.state["s_traj"])
        log["ne_hpc"].append(float(bus.state["conc"]["NE"][1]))
        log["ach_pfc"].append(float(bus.state["conc"]["ACh"][2]))
        log["gated"].append(out["gating"]["gated_signal"])
        log["passed"].append([p["id"] for p in out["gating"]["passed"]])
        log["filtered"].append([p["id"] for p in out["gating"]["filtered"]])
        log["channel_a"].append(out["gating"]["channel_a"])
        log["channel_b"].append(out["gating"]["channel_b"])
        log["interoceptive_alarms"].append(out["gating"]["interoceptive_alarms"])

    return log


def main():
    print("=" * 60)
    print("DSRA v2 骨架 — 数据总线 + 全局时钟")
    print("=" * 60)

    log = run(100, "normal")
    print(f"\n[bus] 10 个 tick 后：")
    print(f"  action 序列: {log['action'][:25]}")
    print(f"  W_p: {log['W_p'][0]:.3f} → {log['W_p'][-1]:.3f}")
    print(f"  s_traj: {log['s_traj'][-1]:.3f}")
    print(f"  mood: {log['mood'][-1]:.3f}")
    print(f"  NE 海马峰值: {max(log['ne_hpc']):.3f}")
    print(f"  ACh PFC 峰值: {max(log['ach_pfc']):.3f}")

    # 门控检查（双通道）
    print(f"\n[门控] tick 20（对话 + 正常日志 + 正常传感器）")
    print(f"  channel_a = {log['channel_a'][20]:.3f}  channel_b = {log['channel_b'][20]:.3f}")
    print(f"  passed = {log['passed'][20]}")
    print(f"  tick 50（日志报错）")
    print(f"  channel_a = {log['channel_a'][50]:.3f}  channel_b = {log['channel_b'][50]:.3f}")
    print(f"  interoceptive_alarms = {[a['id'] for a in log['interoceptive_alarms'][50]]}")

    # 骨架自检
    checks = [
        ("总线状态可读写", len(log["action"]) == 100),
        ("各层产物可观察", max(log["ne_hpc"]) > 0.3),
        ("点火→动作链路", "speak" in log["action"]),
        ("W_p 化石化", log["W_p"][-1] < 1.0),
        ("外感受：对话放行", "dialog_1" in log["passed"][20]),
        ("内感受：正常日志静默", log["channel_b"][20] < 0.1),
        ("内感受：报错日志报警", log["channel_b"][50] > 0.1),
    ]
    print(f"\n[自检]")
    for name, ok in checks:
        print(f"  {'[OK]' if ok else '[FAIL]'} {name}")
    print(f"\n{sum(1 for _, ok in checks if ok)}/{len(checks)} 通过")


if __name__ == "__main__":
    main()
