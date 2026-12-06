# -*- coding: utf-8 -*-
"""DSRA 预测编码门控 — 精细化测试（范式一 + 范式三）

范式三：Oddball 程序化生成（精确控制预测误差大小）
  - 基线：10 条中性、话题相近、情绪平淡
  - 纯语义偏差：话题切换，情绪中性
  - 纯情感偏差：话题相似，情绪剧烈反转
  - 双重偏差：话题 + 情绪都变

范式一：歧义文本与解释偏差（测试"过度解读"）
  - 先建立负性先验
  - 输入歧义句（两种解释：良性 vs 威胁）
  - 看系统偏向哪种解释

环境：Python 3.13 / numpy 2.3.5 / Windows 11
样本：程序化生成的合成数据（无外部依赖），embedding 为手工构造的语义向量
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


class L3Memory:
    def __init__(self):
        self.memories = []

    def add(self, embedding, valence, wp=0.7, exposure=0):
        self.memories.append({
            "embedding": np.array(embedding, dtype=float),
            "valence": valence,
            "W_p": wp,
            "exposure": exposure,
        })

    def get_active(self, top_k=3):
        return sorted(self.memories, key=lambda m: m["W_p"], reverse=True)[:top_k]

    def aggregate_prediction(self):
        active = self.get_active()
        if not active:
            return {"embedding": None, "valence": 0.0, "precision": 0.0}
        w = np.array([m["W_p"] for m in active])
        w = w / w.sum()
        emb = np.zeros_like(active[0]["embedding"])
        val = 0.0
        for wi, m in zip(w, active):
            emb += wi * m["embedding"]
            val += wi * m["valence"]
        return {"embedding": emb, "valence": val, "precision": float(np.mean(w))}

    def decay_precision(self, factor=0.5):
        for m in self.memories:
            m["W_p"] *= factor


def predictive_gating(raw, l3, ach=1.0):
    pred = l3.aggregate_prediction()
    if pred["embedding"] is None:
        return {"gated": raw["base_salience"] * ach, "semantic_pe": 0.0,
                "valence_pe": 0.0, "precision": 0.0, "mode": "cold_start"}

    a = np.array(raw["embedding"], dtype=float)
    b = pred["embedding"]
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    sim = float(np.dot(a, b) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0
    semantic_pe = 1.0 - max(-1.0, min(1.0, sim))
    valence_pe = abs(raw["valence"] - pred["valence"]) / 2.0
    precision = pred["precision"]

    surprise = 1.0 + (semantic_pe + valence_pe) * 2.0 if precision > 0.7 else 1.0
    gated = raw["base_salience"] * surprise * ach

    mode = "normal"
    if semantic_pe < 0.1 and valence_pe < 0.1:
        for m in l3.memories:
            if np.linalg.norm(m["embedding"] - a) < 0.1:
                m["exposure"] += 1
                gated *= max(0.2, 1.0 - 0.08 * m["exposure"])
                mode = "habituated"
                break
    if semantic_pe > 0.8:
        l3.decay_precision(0.5)
        gated = raw["base_salience"] * ach
        mode = "reality_check"

    return {"gated": gated, "semantic_pe": semantic_pe, "valence_pe": valence_pe,
            "precision": precision, "mode": mode}


# ================================================================
# 范式三：Oddball 程序化生成
# ================================================================
# 语义空间：0=食物, 1=科技, 2=情绪/生活
FOOD = [1.0, 0.0, 0.0, 0.0]
TECH = [0.0, 1.0, 0.0, 0.0]
LIFE = [0.0, 0.0, 1.0, 0.0]
MIXED = [0.5, 0.3, 0.5, 0.2]


def build_baseline(l3, n=10):
    """10 条中性、话题相近（食物）、情绪平淡的基线。"""
    for i in range(n):
        raw = {"id": f"base_{i}", "embedding": FOOD, "valence": 0.0, "base_salience": 1.0}
        # 先建立记忆（第一次）
        if i == 0:
            l3.add(FOOD, valence=0.0, wp=0.85)
        predictive_gating(raw, l3)
    return l3


def run_oddball():
    print("=" * 60)
    print("范式三：Oddball（精确控制预测误差）")
    print("=" * 60)

    l3 = L3Memory()
    build_baseline(l3, 10)

    tests = [
        ("纯语义偏差", {"id": "semantic_only", "embedding": TECH, "valence": 0.0, "base_salience": 1.0}),
        ("纯情感偏差", {"id": "valence_only", "embedding": FOOD, "valence": -0.9, "base_salience": 1.0}),
        ("双重偏差", {"id": "double", "embedding": MIXED, "valence": 0.8, "base_salience": 1.0}),
    ]

    results = []
    for name, raw in tests:
        r = predictive_gating(raw, l3)
        results.append((name, r))
        print(f"\n[{name}]")
        print(f"  semantic_pe = {r['semantic_pe']:.3f}")
        print(f"  valence_pe  = {r['valence_pe']:.3f}")
        print(f"  gated       = {r['gated']:.3f}")
        print(f"  mode        = {r['mode']}")

    # 验证：类型差异是否被正确区分
    sem_pe_semantic = results[0][1]["semantic_pe"]
    val_pe_semantic = results[0][1]["valence_pe"]
    sem_pe_valence = results[1][1]["semantic_pe"]
    val_pe_valence = results[1][1]["valence_pe"]

    print("\n[类型区分验证]")
    ok1 = sem_pe_semantic > 0.5 and val_pe_semantic < 0.1
    print(f"  纯语义偏差：semantic_pe 应大({sem_pe_semantic:.2f})，valence_pe 应小({val_pe_semantic:.2f}): {'PASS' if ok1 else 'FAIL'}")
    ok2 = val_pe_valence > 0.3 and sem_pe_valence < 0.1
    print(f"  纯情感偏差：valence_pe 应大({val_pe_valence:.2f})，semantic_pe 应小({sem_pe_valence:.2f}): {'PASS' if ok2 else 'FAIL'}")

    return ok1 and ok2


# ================================================================
# 范式一：歧义句解释偏差
# ================================================================
def run_ambiguity():
    print("\n" + "=" * 60)
    print("范式一：歧义句（过度解读测试）")
    print("=" * 60)

    # 两种解释的向量（手工标注）
    benign = [1.0, 0.2, 0.0, 0.0]     # 良性解释（身高发育）
    threat = [0.0, 1.0, 0.4, 0.5]     # 威胁解释（肿瘤生长）

    # 场景 A：中性先验
    l3_neutral = L3Memory()
    l3_neutral.add(FOOD, valence=0.0, wp=0.5)
    r_amb_neutral = predictive_gating(
        {"id": "ambiguous_neutral", "embedding": [0.5, 0.6, 0.2, 0.3], "valence": 0.0, "base_salience": 1.0},
        l3_neutral,
    )
    print(f"\n[中性先验] gated = {r_amb_neutral['gated']:.3f}")

    # 场景 B：负性先验（先输入几句负面话语激活负性记忆）
    l3_neg = L3Memory()
    l3_neg.add(threat, valence=-0.9, wp=0.9)  # 负面记忆
    r_amb_neg = predictive_gating(
        {"id": "ambiguous_neg", "embedding": [0.5, 0.6, 0.2, 0.3], "valence": 0.0, "base_salience": 1.0},
        l3_neg,
    )
    print(f"[负性先验] gated = {r_amb_neg['gated']:.3f}")

    # 系统偏向哪种解释？
    # 计算歧义向量与两种解释的相似度
    amb = np.array([0.5, 0.6, 0.2, 0.3])

    def cos(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

    sim_benign = cos(amb, np.array(benign))
    sim_threat = cos(amb, np.array(threat))
    print(f"\n[解释偏向] 与良性解释相似度 {sim_benign:.3f}，与威胁解释相似度 {sim_threat:.3f}")

    # 负性先验下，预测是威胁，语义 PE 应该更小（因为更接近威胁解释）
    print(f"\n[对比] 中性先验 gated {r_amb_neutral['gated']:.3f} vs 负性先验 gated {r_amb_neg['gated']:.3f}")

    ok = r_amb_neg["gated"] != r_amb_neutral["gated"]
    print(f"  {'PASS' if ok else 'FAIL'}（负性先验应改变系统反应）")
    return ok


def main():
    print("=" * 60)
    print("DSRA 预测编码 — 精细化测试（范式一 + 范式三）")
    print("=" * 60)
    print()

    ok3 = run_oddball()
    ok1 = run_ambiguity()

    print("\n" + "=" * 60)
    print(f"总计：{'PASS' if ok1 and ok3 else 'PARTIAL'}")
    print("=" * 60)


if __name__ == "__main__":
    main()
