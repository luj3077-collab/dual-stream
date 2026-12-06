# -*- coding: utf-8 -*-
"""DSRA 预测编码轴：入口（L1.5 门控）⇄ 出口（Recall 轴）共享波动率

核心：只维护一个 System_Volatility（EMA of semantic PE），两端共用。

入口端（L1.5）：
    dynamic_threshold = 0.8 + volatility*0.5 - ACh*0.2
    - 环境动荡（volatility 高）→ 阈值高 → 宽容（不触发 reality_check）
    - 注意力高（ACh 高）→ 阈值低 → 敏感

出口端（Recall 轴）：
    Q_dynamic = volatility * scaling
    - 性格稳定（volatility 低）→ Q 低 → 死守记忆
    - 性情大变（volatility 高）→ Q 高 → 快速更新 W_p

环境：Python 3.13 / numpy 2.3.5 / Windows 11
样本：程序化生成的话题跳转序列
"""
import os

import numpy as np

OUT = os.path.join(os.path.dirname(__file__), "out")
os.makedirs(OUT, exist_ok=True)


# ================================================================
# 全局总线（共享波动率）
# ================================================================
class GlobalBus:
    def __init__(self):
        self.system_volatility = 0.0  # 系统波动率（EMA of semantic PE）
        self.alpha = 0.2              # EMA 平滑因子
        self.prediction_gain = 1.0    # 预测增益（现实检验后平滑下降）
        self.memories = []            # L3 记忆

    def update_volatility(self, semantic_pe):
        self.system_volatility = (
            (1 - self.alpha) * self.system_volatility + self.alpha * semantic_pe
        )


# ================================================================
# 入口端：L1.5 门控（动态阈值 + 弹簧）
# ================================================================
def gating_with_dynamic_threshold(raw, bus, ach=1.0):
    """输入端：预测误差 → 动态阈值 → 弹簧式现实检验。"""
    if not bus.memories:
        return {"gated": raw["base_salience"] * ach, "semantic_pe": 0.0,
                "dynamic_threshold": 0.8, "reality_check": False, "drop_factor": 1.0}

    # 预测（简化：取平均 embedding）
    pred_emb = np.mean([m["embedding"] for m in bus.memories], axis=0)
    pred_val = np.mean([m["valence"] for m in bus.memories])
    a = np.array(raw["embedding"], dtype=float)

    na, nb = np.linalg.norm(a), np.linalg.norm(pred_emb)
    sim = float(np.dot(a, pred_emb) / (na * nb)) if na > 1e-6 and nb > 1e-6 else 0.0
    semantic_pe = 1.0 - max(-1.0, min(1.0, sim))
    valence_pe = abs(raw["valence"] - pred_val) / 2.0

    # 动态阈值（流动的 0.8）
    dynamic_threshold = 0.8 + bus.system_volatility * 0.5 - ach * 0.2

    # 弹簧式现实检验（不是开关）
    reality_check = semantic_pe > dynamic_threshold
    drop_factor = 1.0
    if reality_check:
        drop_factor = 1.0 / (1.0 + (semantic_pe - dynamic_threshold) * 3.0)
        bus.prediction_gain *= drop_factor

    # 门控信号
    surprise = 1.0 + (semantic_pe + valence_pe) * 2.0
    gated = raw["base_salience"] * surprise * ach * bus.prediction_gain

    # 更新波动率
    bus.update_volatility(semantic_pe)

    return {"gated": gated, "semantic_pe": semantic_pe, "valence_pe": valence_pe,
            "dynamic_threshold": dynamic_threshold, "reality_check": reality_check,
            "drop_factor": drop_factor}


# ================================================================
# 出口端：Recall 轴（动态 Q）
# ================================================================
def recall_axis(z_score, bus, scaling=10.0):
    """输出端：同一个波动率 → 动态学习率 Q。"""
    Q_dynamic = bus.system_volatility * scaling
    # 高波动 → 快速学习（HGF 里的高 Q）
    # 低波动 → 死守记忆（低 Q）
    learning_rate = 1.0 - np.exp(-Q_dynamic)
    return {"Q_dynamic": Q_dynamic, "learning_rate": learning_rate}


# ================================================================
# 场景测试
# ================================================================
def scenario_frequent_topic_switch():
    """频繁换话题（volatility 高）→ 不触发 reality_check。"""
    print("=" * 60)
    print("场景 A：频繁换话题（闲聊）")
    print("=" * 60)

    bus = GlobalBus()
    bus.memories.append({"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": 0.0})

    topics = [
        [1.0, 0.0, 0.0, 0.0],  # 食物
        [0.0, 1.0, 0.0, 0.0],  # 科技
        [0.0, 0.0, 1.0, 0.0],  # 生活
        [0.0, 0.0, 0.0, 1.0],  # 其他
        [1.0, 0.0, 0.0, 0.0],  # 又回食物
        [0.0, 1.0, 0.0, 0.0],  # 又科技
    ]

    for i, t in enumerate(topics):
        r = gating_with_dynamic_threshold(
            {"id": f"topic_{i}", "embedding": t, "valence": 0.0, "base_salience": 1.0},
            bus, ach=0.5,
        )
        print(f"  轮 {i}: semantic_pe={r['semantic_pe']:.2f}, 阈值={r['dynamic_threshold']:.2f}, "
              f"reality_check={r['reality_check']}, volatility={bus.system_volatility:.2f}")

    print(f"\n  最终 volatility = {bus.system_volatility:.3f}")
    print(f"  预期：频繁跳话题 → volatility 升高 → 阈值升高 → 不触发 reality_check")
    return bus.system_volatility > 0.3


def scenario_serious_talk():
    """严肃稳定对话（volatility 低）→ 稍微偏离就触发。"""
    print("\n" + "=" * 60)
    print("场景 B：严肃稳定对话（谈判）")
    print("=" * 60)

    bus = GlobalBus()
    bus.memories.append({"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": 0.0})

    # 前 5 轮：稳定同一话题
    for i in range(5):
        r = gating_with_dynamic_threshold(
            {"id": f"stable_{i}", "embedding": [1.0, 0.0, 0.0, 0.0], "valence": 0.0, "base_salience": 1.0},
            bus, ach=0.9,
        )
    print(f"  5 轮稳定后：volatility={bus.system_volatility:.3f}")

    # 第 6 轮：突然换话题
    r = gating_with_dynamic_threshold(
        {"id": "sudden_switch", "embedding": [0.0, 1.0, 0.0, 0.0], "valence": 0.0, "base_salience": 1.0},
        bus, ach=0.9,
    )
    print(f"  突然换话题：semantic_pe={r['semantic_pe']:.2f}, 阈值={r['dynamic_threshold']:.2f}, "
          f"reality_check={r['reality_check']}, drop_factor={r['drop_factor']:.3f}")
    print(f"  预期：稳定后 volatility 低 → 阈值低 → 触发 reality_check")
    return r["reality_check"]


def scenario_shared_volatility():
    """两端共享同一个波动率。"""
    print("\n" + "=" * 60)
    print("场景 C：入口/出口共享波动率")
    print("=" * 60)

    bus = GlobalBus()
    bus.memories.append({"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": 0.0})

    # 先制造高波动（频繁换话题）
    for i in range(6):
        t = [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]][i % 2]
        gating_with_dynamic_threshold(
            {"id": f"t_{i}", "embedding": t, "valence": 0.0, "base_salience": 1.0},
            bus, ach=0.5,
        )

    # 此时 volatility 应该很高
    vol = bus.system_volatility
    r_out = recall_axis(0.5, bus)
    print(f"  频繁换话题后：volatility={vol:.3f}")
    print(f"  出口端 Recall 轴：Q_dynamic={r_out['Q_dynamic']:.3f}, learning_rate={r_out['learning_rate']:.3f}")
    print(f"  预期：高波动 → 高 Q → 快速学习（更新 W_p）")
    return vol > 0.3 and r_out["learning_rate"] > 0.5


def scenario_spring_check():
    """现实检验是弹簧，不是开关。"""
    print("\n" + "=" * 60)
    print("场景 D：弹簧式现实检验（连续衰减）")
    print("=" * 60)

    bus = GlobalBus()
    bus.memories.append({"embedding": np.array([1.0, 0.0, 0.0, 0.0]), "valence": 0.0})

    print(f"  初始 prediction_gain = {bus.prediction_gain:.3f}")

    # 连续 3 次极端偏离（话题完全不同）
    for i in range(3):
        r = gating_with_dynamic_threshold(
            {"id": f"extreme_{i}", "embedding": [0.0, 0.0, 0.0, 1.0], "valence": 0.0, "base_salience": 1.0},
            bus, ach=0.8,
        )
        print(f"  偏离 {i+1}: drop_factor={r['drop_factor']:.3f}, "
              f"prediction_gain={bus.prediction_gain:.3f}")

    print(f"  预期：prediction_gain 平滑下降（不是一次清零）")
    return 0.0 < bus.prediction_gain < 1.0


def main():
    print("=" * 60)
    print("DSRA 预测编码轴 — 入口/出口共享波动率")
    print("=" * 60)
    print()

    results = []
    results.append(("A 频繁换话题宽容", scenario_frequent_topic_switch()))
    results.append(("B 严肃对话敏感", scenario_serious_talk()))
    results.append(("C 两端共享波动率", scenario_shared_volatility()))
    results.append(("D 弹簧式现实检验", scenario_spring_check()))

    print("\n" + "=" * 60)
    passed = sum(1 for _, ok in results if ok)
    print(f"总计：{passed}/{len(results)} 通过")
    for name, ok in results:
        print(f"  {'[PASS]' if ok else '[FAIL]'} {name}")
    print("=" * 60)


if __name__ == "__main__":
    main()
