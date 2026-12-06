# -*- coding: utf-8 -*-
"""DSRA 预测编码门控测试：L3 → L1.5 自上而下预测

四个场景（老爹指定的验证目标）：
1. 习惯化：连续 10 次中性抱怨 → gated_signal 衰减到 ~0.2
2. 惊讶打破习惯：第 11 次高唤醒负面输入 → 击穿阈值
3. 情感偏见：L3 有负面记忆 → 对中性输入过度解读
4. 现实检验：L3 预测生气，实际开心 → semantic_pe 爆表 → 强制衰减预测

环境：Python 3.13 / numpy 2.3.5 / Windows 11
样本：合成输入序列（脚本内构造）
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


# ================================================================
# L3 记忆（简化版：存 embedding + valence + W_p）
# ================================================================
class L3Memory:
    def __init__(self):
        self.memories = []  # 每项 {"embedding": np.array, "valence": float, "W_p": float, "exposure": int}

    def add(self, embedding, valence, wp=0.7, exposure=0):
        self.memories.append({
            "embedding": np.array(embedding, dtype=float),
            "valence": valence,
            "W_p": wp,
            "exposure": exposure,
        })

    def get_active_nodes(self, top_k=3):
        """取 W_p 最高的 top-k 记忆作为"活跃预测源"。"""
        active = sorted(self.memories, key=lambda m: m["W_p"], reverse=True)
        return active[:top_k]

    def aggregate_prediction(self):
        active = self.get_active_nodes()
        if not active:
            return {"embedding": None, "valence": 0.0, "precision": 0.0}
        # 加权平均（按 W_p 加权）
        weights = np.array([m["W_p"] for m in active])
        weights = weights / weights.sum()
        emb = np.zeros_like(active[0]["embedding"])
        val = 0.0
        for w, m in zip(weights, active):
            emb += w * m["embedding"]
            val += w * m["valence"]
        precision = float(np.mean([m["W_p"] for m in active]))
        return {"embedding": emb, "valence": val, "precision": precision}

    def decay_precision(self, factor=0.5):
        """防幻觉：强制衰减所有记忆的预测精度。"""
        for m in self.memories:
            m["W_p"] *= factor


# ================================================================
# L1.5 门控（预测编码版）
# ================================================================
def predictive_gating(raw, l3_memory, ach):
    """按老爹的预测编码逻辑。

    raw: {"id", "embedding", "valence", "base_salience"}
    ach: ACh 浓度（L2）
    """
    pred = l3_memory.aggregate_prediction()

    # --- 冷启动：没有记忆，纯输入驱动 ---
    if pred["embedding"] is None:
        gated = raw["base_salience"] * ach
        return {"id": raw["id"], "gated_signal": gated, "semantic_pe": 0.0,
                "valence_pe": 0.0, "precision": 0.0, "mode": "cold_start"}

    # --- 2. 计算预测误差 ---
    a = np.array(raw["embedding"], dtype=float)
    b = pred["embedding"]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        sim = 0.0
    else:
        sim = float(np.dot(a, b) / (na * nb))
    semantic_pe = 1.0 - max(-1.0, min(1.0, sim))
    valence_pe = abs(raw["valence"] - pred["valence"]) / 2.0

    precision = pred["precision"]

    # --- 3. 动态增益 ---
    if precision > 0.7:
        surprise_multiplier = 1.0 + (semantic_pe + valence_pe) * 2.0
    else:
        surprise_multiplier = 1.0

    gated = raw["base_salience"] * surprise_multiplier * ach

    # --- 4. 习惯化（逐渐衰减，按暴露次数） ---
    mode = "normal"
    if semantic_pe < 0.1 and valence_pe < 0.1:
        # 找到匹配的记忆，累加暴露次数
        for m in l3_memory.memories:
            if m["embedding"] is not None and np.linalg.norm(m["embedding"] - a) < 0.1:
                m["exposure"] += 1
                factor = max(0.2, 1.0 - 0.08 * m["exposure"])
                break
        else:
            factor = 0.2
        gated *= factor
        mode = "habituated"

    # --- 5. 防幻觉 ---
    if semantic_pe > 0.8:
        l3_memory.decay_precision(force=True) if False else l3_memory.decay_precision(0.5)
        gated = raw["base_salience"] * ach
        mode = "reality_check"

    return {"id": raw["id"], "gated_signal": gated, "semantic_pe": semantic_pe,
            "valence_pe": valence_pe, "precision": precision, "mode": mode}


# ================================================================
# 场景测试
# ================================================================
GATING_THRESHOLD = 0.5  # 阈值（用于判断是否"击穿"）


def scenario_1_habituation():
    """连续 10 次中性抱怨 → 习惯化衰减。"""
    l3 = L3Memory()
    # 先建立一条中性记忆（"今天好累"的 embedding）
    l3.add([1.0, 0.0, 0.0], valence=-0.2, wp=0.85)

    results = []
    for i in range(10):
        raw = {"id": f"tired_{i}", "embedding": [1.0, 0.0, 0.0], "valence": -0.2, "base_salience": 1.0}
        r = predictive_gating(raw, l3, ach=1.0)
        results.append(r["gated_signal"])

    print("[场景 1] 习惯化（10 次相同抱怨）")
    print(f"  第 1 次: {results[0]:.3f}")
    print(f"  第 10 次: {results[-1]:.3f}")
    print(f"  期望：从 ~1.0 降到 ~0.2")
    ok = results[-1] < 0.3 and results[0] > 0.8
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok, results


def scenario_2_dishabituation():
    """第 11 次高唤醒负面输入 → 击穿阈值。"""
    l3 = L3Memory()
    l3.add([1.0, 0.0, 0.0], valence=-0.2, wp=0.85)

    # 先 10 次习惯化
    for i in range(10):
        raw = {"id": f"tired_{i}", "embedding": [1.0, 0.0, 0.0], "valence": -0.2, "base_salience": 1.0}
        predictive_gating(raw, l3, ach=1.0)

    # 第 11 次："想辞职"——高唤醒、负面
    raw = {"id": "quit", "embedding": [1.0, 0.0, 0.0], "valence": -0.9, "base_salience": 1.0}
    r = predictive_gating(raw, l3, ach=1.0)

    print("\n[场景 2] 惊讶打破习惯（第 11 次高唤醒）")
    print(f"  semantic_pe = {r['semantic_pe']:.3f}, valence_pe = {r['valence_pe']:.3f}")
    print(f"  gated_signal = {r['gated_signal']:.3f}（阈值 {GATING_THRESHOLD}）")
    ok = r["gated_signal"] > GATING_THRESHOLD
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok, r


def scenario_3_bias():
    """L3 有负面记忆 → 对中性输入过度解读。"""
    l3 = L3Memory()
    # 被虐待/背叛的记忆：负面、高 W_p
    l3.add([1.0, 0.0, 0.0], valence=-0.9, wp=0.95)

    # 用户发"随便你"（中性）
    raw = {"id": "whatever", "embedding": [1.0, 0.0, 0.0], "valence": 0.0, "base_salience": 0.6}
    r = predictive_gating(raw, l3, ach=1.0)

    print("\n[场景 3] 情感偏见（负面记忆 → 中性输入被放大）")
    print(f"  valence_pe = {r['valence_pe']:.3f}（预测负面，实际中性）")
    print(f"  gated_signal = {r['gated_signal']:.3f}")
    ok = r["gated_signal"] > raw["base_salience"]  # 被放大
    print(f"  {'PASS' if ok else 'FAIL'}（应 > 基础信号 {raw['base_salience']}）")
    return ok, r


def scenario_4_reality_check():
    """L3 预测生气，实际开心 → semantic_pe 爆表 → 强制衰减。"""
    l3 = L3Memory()
    # 强烈负面记忆（预测用户是愤怒的）
    l3.add([1.0, 0.0, 0.0], valence=-0.9, wp=0.95)

    # 用户突然发开心表情包（完全不同的语义 + 正面情绪）
    raw = {"id": "happy_emoji", "embedding": [0.0, 1.0, 0.0], "valence": 0.9, "base_salience": 0.8}
    r = predictive_gating(raw, l3, ach=1.0)

    print("\n[场景 4] 现实检验（预测愤怒，实际开心）")
    print(f"  semantic_pe = {r['semantic_pe']:.3f}（>0.8 触发防幻觉）")
    print(f"  mode = {r['mode']}")
    print(f"  gated_signal = {r['gated_signal']:.3f}")
    print(f"  衰减后 W_p = {l3.memories[0]['W_p']:.3f}")
    ok = r["mode"] == "reality_check" and l3.memories[0]["W_p"] < 0.95
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok, r


def main():
    print("=" * 60)
    print("DSRA 预测编码门控 — 四场景测试")
    print("=" * 60)
    print()

    ok1, _ = scenario_1_habituation()
    ok2, _ = scenario_2_dishabituation()
    ok3, _ = scenario_3_bias()
    ok4, _ = scenario_4_reality_check()

    print("\n" + "=" * 60)
    results = [("场景1 习惯化", ok1), ("场景2 惊讶打破", ok2),
               ("场景3 情感偏见", ok3), ("场景4 现实检验", ok4)]
    passed = sum(1 for _, ok in results if ok)
    print(f"总计：{passed}/{len(results)} 通过")
    for name, ok in results:
        print(f"  {'[PASS]' if ok else '[FAIL]'} {name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
