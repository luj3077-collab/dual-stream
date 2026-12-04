# Dual-Stream Recall Architecture · 双流型回忆架构（DSRA）

基于再巩固的持续记忆架构：多时间尺度状态轨迹 + 提取即编码的 recall。
*A multi-timescale neuromodulatory memory architecture with reconsolidation-based recall.*

---

## 简介 / Overview

### 中文

当前 AI 记忆系统把记忆建模为静态条目：每条带一组标量属性，关系判定依赖文本相似度，情绪被压成单一标签。这丢掉了信息的时间结构——同一事件在数小时后、数天后、数周后的心理权重完全不同。

**双流型**保留事实结构为图（节点与边决定"谁和谁相关"），但每个节点挂的不是离散标签，而是一条连续状态轨迹 `s(t) ∈ R⁴`（效价、唤醒、显著性、资源压力）。轨迹由一阶动力学 `ds/dt = −(s − s_target)/τ` 驱动，时间常数 `τ` 分快（6h）/ 中（100h）/ 慢（500h）三档。

核心定义：

- **三元态**（−1/0/+1）不是状态值，而是轨迹的导数方向 `sign(ds/dt)`
- **保留性存储**（日常比拟：记仇）= recall 命中时重置轨迹，不是 τ 特别长
- **更改触发**（日常比拟：原谅）= `s_target` 归零，不是衰减加速

### English

Contemporary AI memory systems model memory as static entries: scalar attributes, text-similarity relations, and affect compressed into a single label. This discards the temporal structure of information — the same event carries entirely different psychological weight hours, days, or weeks later.

**Dual-Stream** keeps the factual structure as a graph (nodes and edges determine *who relates to whom*), but each node carries not a discrete label but a continuous state trajectory `s(t) ∈ R⁴` (valence, arousal, salience, resource pressure). Trajectories follow first-order dynamics `ds/dt = −(s − s_target)/τ`, with time constants in three tiers: fast (6h) / medium (100h) / slow (500h).

Core definitions:

- The **tri-state** (−1/0/+1) is not a state value but the trajectory derivative sign `sign(ds/dt)`
- **Retention** (everyday analogy: grudge) = trajectory reset on recall, not an unusually long τ
- **Updating trigger** (everyday analogy: forgiveness) = `s_target` reset to zero, not accelerated decay

---

## 论文 / Papers

| 文件 | 说明 |
|---|---|
| [`paper/dual-stream-zh.md`](paper/dual-stream-zh.md) | 中文论文（Markdown 源） |
| [`paper/dual-stream-zh.docx`](paper/dual-stream-zh.docx) | 中文论文（Word，含图） |
| [`paper/dual-stream-en.md`](paper/dual-stream-en.md) | English paper (Markdown source) |
| [`paper/dual-stream-en.docx`](paper/dual-stream-en.docx) | English paper (Word, with figures) |

---

## 实验 / Experiments

四个模拟实验，代码在 `experiments/`，图在 `experiments/out/`（中文）/ `experiments/out/en/`（英文）。

| 脚本 | 实验 |
|---|---|
| `exp_multiscale.py` | 多时间尺度叠加 |
| `exp_crossing.py` | 轨迹交叉（共振/竞争） |
| `exp_pressure.py` | 持续压力 vs 突发冲击 |
| `exp_combined.py` | 三层 + 两版压力联合 |
| `exp_all_en.py` | 以上四个的英文版（英文图） |
| `simulate.py` | 基础轨迹模拟与形状参数提取 |
| `tau_sweep.py` / `tau_sensitivity.py` | τ 扫描（负结果，供参考） |
| `md2docx.py` | Markdown → Word 转换脚本 |

运行：

```bash
pip install numpy matplotlib
cd experiments

# 一键复现全部（推荐）
python run_all.py

# 或单独跑
python exp_multiscale.py      # 多时间尺度
python exp_crossing.py        # 轨迹交叉
python exp_pressure.py        # 持续 vs 冲击
python exp_combined.py        # 联合
python exp_baseline.py        # 基线对照
python exp_fair_compare.py    # 公平对照
python exp_recall_compare.py  # recall 对照
python exp_ablation.py        # 消融
python exp_all_en.py          # 英文图
```

### 消融结果（摘要）

总保留量统一 50% 时，各变体的选择性（重要保留 / 普通保留）：

| 变体 | 选择性 | 相对完整模型 |
|---|---|---|
| 完整（三层 + recall + affect） | 1.38× | — |
| 去掉三层 | 1.29× | −6% |
| 去掉 recall | 1.06× | **−24%** |
| 去掉 affect | 1.24× | −10% |
| 去掉三层和 recall | 0.88× | −36% |

**结论：recall 重置是选择性的主要来源；三层结构贡献较小（−6%）；四维 affect 比三层更重要（−10% vs −6%）。**

### 公平对照（摘要）

同样的总保留量（50%）下，三层相对单层的选择性优势只有 **1.20×**；加入 recall 重置后达到 **1.38×**（相对单层 1.57×）。

---

## 状态 / Status

⚠️ **工作稿 v0.1。** 所有实验均为模拟数据，真实参数的标定正在进行中（需要每日记忆状态快照，约两周）。

**Work in progress v0.1.** All experiments use simulated data; real-parameter calibration is in progress (requires daily memory-state snapshots, ~2 weeks).

---

## 引用 / Citation

如果这个工作对你有用：

```bibtex
@misc{dualstream2026,
  title  = {Dual-Stream: A Multi-Timescale Neuromodulatory Dynamics Architecture for Continual Memory Systems},
  author = {Lu, Jie and Xiaoxi},
  year   = {2026},
  note   = {Working draft}
}
```

---

## License

MIT（代码） / CC BY 4.0（论文与图）
