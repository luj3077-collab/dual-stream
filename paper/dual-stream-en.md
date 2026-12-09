# A Neuroscience-Grounded Memory System for AI Models

**A Six-Layer Predictive-Coding Architecture: From Sensory Gating to Memory Reconsolidation**

> Working draft v0.4 · 2026-12-06
> Authors: Lu Jie (Au Kei), Xiaoxi
> Note: This is a methodological draft. Experiments are based on simulated data; real-parameter calibration is in progress.

---

## Abstract

Contemporary AI memory systems (Mem0, A-Mem, Letta, etc.) model memory as static entries with scalar attributes (weight, timestamp, embedding), relational judgment via text similarity, and affect compressed into a single label. This modeling discards the temporal structure of information—the same event has entirely different psychological weight hours, days, or weeks later.

We propose a **Neuroscience-Grounded Memory System (NGMS)** with six layers:

1. **L0 Source & Environment**: resource R, external input stream, timestamps—slow variables providing boundary conditions only.
2. **L1.5 Gating Layer** (thalamus + insula): dual-channel gating—exteroceptive (semantic) through thalamic TRN, interoceptive (logs/sensors) through insula-style anomaly detection. **Interoception does not participate in semantic matching; it only compares deviation from baseline.**
3. **L1 Transient Microcircuits**: leak + summation + threshold + spike + reset + refractory—the electrical signal home of event decision.
4. **L2 Spatial Neuromodulatory Field**: 4-compartment × 4-neurotransmitter (DA/NE/5-HT/ACh) PDE reaction-diffusion field. **Spatial concentration gradients are computational variables, not attributes.**
5. **L3 Long-term Structural Plasticity**: memory trajectory s(t) + write privilege W_p + Mood baseline—reads only L2's concentration gradients.
6. **L4 Effector**: biased competition output (speak/silence/intensity).

**Core contribution**: the entrance (L1.5) and exit (Recall axis) share one **predictive coding axis**—the same `System_Volatility` (EMA of prediction error) simultaneously drives the input dynamic threshold and the output learning rate. The boundary between "goldfish memory" and "stubbornness" is no longer a fixed constant, but flows with environmental volatility.

Four foundational experiments + six recall/gating experiments: multi-timescale superposition, trajectory crossing, sustained pressure vs abrupt shock, joint simulation; rumination/habituation/breakthrough, reservoir vs random, SSI comparison, HGF dynamic Q, predictive coding gating four scenarios (habituation/dishabituation/affective bias/reality check), Oddball three deviation types, ambiguity over-interpretation, dynamic threshold and spring-like reality check. Conclusion: **multi-timescale provides temporal texture; selectivity mainly comes from recall reset; the predictive coding axis gives the system the ability to "see the world with expectations."**

**Keywords**: memory systems; neuroscience; predictive coding; neuromodulation; multi-timescale; Liquid Neural Networks

---

## 1 Introduction

### 1.1 Problem

A continuously running AI companion system must decide what to remember, what to forget, and when to recall—three questions that current memory systems reduce to one: **store or not**.

The typical approach assigns each memory a static weight and a decay curve (e.g., Ebbinghaus-style exponential decay), ranking by weight at retrieval. This creates three problems:

1. **Single timescale.** All memories share one decay curve, unable to distinguish "I was furious then" (hours) from "that period was rough" (weeks).
2. **Flattened affect.** Affect is compressed into a scalar (or a few discrete labels), losing the basic fact that the same event feels different depending on when it is recalled.
3. **Static relations.** Relations between memories (duplicate/update/complement) rely on text similarity, which cannot express temporal ordering or dynamic evolution.

### 1.2 Motivation

Our starting point is not AI memory papers but the **diffuse neuromodulatory systems** in neuroscience: locus coeruleus (norepinephrine), VTA (dopamine), raphe nuclei (serotonin), basal forebrain (acetylcholine). These nuclei do not transmit specific content; they broadcast modulation across the brain, determining "encode precisely or process coarsely," "explore or exploit."

A key property of such signals: **endogenous, global, content-free**. Current AI systems keep analogous signals at the engineering layer (external scheduling, cost control) without internalizing them. This paper attempts to "interoceptivize" that layer.

### 1.3 Contributions

1. **A six-layer architecture** organized by signal lifecycle: L0 Source & Environment → L1.5 Dual-Channel Gating → L1 Transient Microcircuits → L2 Spatial Neuromodulatory Field → L3 Long-term Structural → L4 Effector. Each layer exchanges data flow only with adjacent layers.
2. **Dual-channel gating**: exteroceptive (semantic, thalamic TRN) and interoceptive (anomaly, insula) separated—**interoception does not participate in semantic matching, only compares deviation from baseline**. This solves the "logs/sensors competing with dialogue for the same gate" problem.
3. **Predictive coding axis**: entrance (L1.5) and exit (Recall axis) share one `System_Volatility`—the same volatility drives input dynamic threshold and output learning rate. The boundary between "goldfish memory" and "stubbornness" flows with environmental volatility, not a fixed constant.
4. **Spatial neuromodulatory field**: 4-compartment × 4-neurotransmitter (DA/NE/5-HT/ACh) PDE reaction-diffusion field; spatial concentration gradients are computational variables. Under fatigue, PFC uptake surges and hippocampus slows—the same signal automatically produces "deeper memory, weaker inhibition".
5. **Four prediction-error mechanisms emerge spontaneously**: habituation (repeated exposure → attenuation), dishabituation (surprise → breakthrough), affective bias (negative prior → amplification of neutral), reality check (severe deviation → precision decay)—no separate rule for each phenomenon.

---

## 2 Related Work

### 2.1 AI Memory Systems

**Mem0**, **A-Mem**, **Letta (MemGPT)** organize memory as mutable entries merged or updated via embedding similarity or LLM judgment. Their shared limitation: relation determination happens at *runtime*—guessing structure from free text rather than establishing it at *write time*.

**Liquid Neural Networks (LNN)** (Hasani et al., 2021) introduce continuous-time networks with learnable time constants; the `τ` concept is exactly what we use. We borrow the idea but do not implement a full LTC network.

**DualPM** (bipolar memory) distinguishes coverage strategies for success/failure memories, intersecting with our conflict/complement relations but not addressing timescale coupling.

### 2.2 Neuroscience Inspirations

- **Labeled-line principle**: different sensory modalities travel separate pathways until association cortex.
- **Diffuse neuromodulation**: modulators transmit no content, only gain.
- **Core affect** (Russell's circumplex): valence × arousal continuous space; mixed emotions require higher-order integration (vmPFC/ACC).
- **Mood-congruent recall**: encoding-state affects retrieval accessibility.

### 2.3 Relation to Prior Work

We do not propose a new storage structure but a **dynamical model of how memories change over time**. It can attach as an "affect layer" to any existing memory system.

---

## 3 Six-Layer Architecture (by Signal Lifecycle)

| Layer | Name | Timescale | Responsibility | Main Variables |
|---|---|---|---|---|
| L0 | Source & Environment | hours~days | Boundary conditions | R, input stream, timestamp |
| L1.5 | Gating | per input | Dual-channel filtering | gated signal, prediction error |
| L1 | Transient Microcircuits | tick | Event decision | salience, evidence, spike |
| L2 | Spatial Neuromodulatory Field | seconds~minutes | Concentration transport | DA/NE/5-HT/ACh 4-compartment |
| L3 | Long-term Structural | minutes~permanent | Memory consolidation | s(t), W_p, Mood |
| L4 | Effector | per output | Action selection | speak/silence/intensity |

**Design principle: each layer speaks only to adjacent layers, never skips.** The mathematical forms follow (original numbering kept, layer tags in brackets).

### 3.1 [L3] State Trajectory: Four-Dimensional Continuous State

Each memory node carries a state vector:

```text
s(t) = [valence, arousal, salience, resource] ∈ R⁴
```

| Dimension | Meaning | Range |
|---|---|---|
| valence | pleasant/unpleasant | −1 ~ +1 |
| arousal | calm/excited | 0 ~ 1 |
| salience | importance | 0 ~ 1 |
| resource | encoding-time system stress | 0 ~ 1 |

### 3.2 [L3] Dynamics: First-Order Decay

Analytical solution of the first-order linear system (no ODE solver needed):

```text
s(t+Δt) = s_target + (s(t) − s_target) · exp(−Δt/τ)
```

- `s_target`: goal state for the current context (external input)
- `τ`: time constant governing approach speed

**Tri-state**: `sign(ds/dt) ∈ {−1, 0, +1}`—direction of motion, not state value.

### 3.3 [L3] Time-Constant Tiers

`τ` is not a single hyperparameter but three tiers by memory class:

| Tier | τ | Time to 5% | Use |
|---|---|---|---|
| fast | 6h | 18h | immediate emotion, transient states |
| medium | 100h | 300h (12.5 days) | events, moods |
| slow | 500h | 1500h (62.5 days) | long-term dispositions, commitments |

**v0 uses rules** (mapped from importance); **v1 uses LNN-style learning**: `τ = τ_base · σ(w·x)`.

### 3.4 [L3] Trajectory Shape as Information

Instead of storing the whole curve, store five parameters:

| Parameter | Meaning |
|---|---|
| amplitude | peak |
| rise_time | time from trigger to peak |
| tau_decay | decay time constant |
| overshoot | overshoot (>1 indicates oscillation) |
| baseline | resting value |

These five parameters *are* the shape, saving ~99% storage and enabling direct comparison.

### 3.5 [L3] Dual-Stream Coupling

The factual graph determines *who influences whom* (topology `A_ij`); neuromodulatory dynamics determine *how influence propagates*:

```text
ds_i/dt = −(s_i − s_target_i)/τ_i + κ · Σ_j A_ij · (s_j − s_i)
```

- `A_ij`: adjacency matrix (edge weights)
- `κ`: coupling strength

**Normalization**: to put sustained pressure and abrupt shock on the same scale, the sustained infusion is written as `κ/τ`, giving equilibrium `= τ · (κ/τ) = κ`, matching the shock peak.

### 3.6 [L3] Retentive Storage and Change Triggering

> Note: "grudge" and "forgiveness" are everyday analogies for this mechanism pair, not the definitions themselves. Formally they correspond to *retention* and *updating trigger*.

| Property | Mechanism | Not |
|---|---|---|
| retention (analogy: grudge) | trajectory reset on recall (back to peak) | unusually long τ |
| updating trigger (analogy: forgiveness) | `s_target` reset to zero | shortened τ |

**Retention = recall frequency × negative valence × decay not reset.** Rumination is, mathematically, repeated trajectory reset.

### 3.7 [L3] Recall as Encoding

**Key difference from existing systems:** Mem0, A-Mem, etc. treat recall as a **read-only query**—the memory store is unchanged after retrieval. But in biological brains, **retrieval is encoding**: a recalled memory enters a labile state and is rewritten according to the current context and emotional state. This is memory reconsolidation.

**In Dual-Stream, recall is not a query—it is encoding.** This is the source of the recall gain and of selective forgetting.

#### Mechanism 1: Trigger Conditions

Not every recall resets. A trajectory reset fires only when `salience > θs` or `arousal > θa`; casual "just thinking about it" does low-intensity micro-adjustment:

```text
if salience > θs or arousal > θa:
    reset
else:
    s += ε · (peak − s)    # ε < 0.1
```

#### Mechanism 2: Reset Magnitude (Mood-Congruent Recall)

```text
s_new = s + γ · (peak − s)
γ = γ0 · (1 + β · congruence(memory, mood))
congruence = sign(memory.valence) · sign(mood)
```

Under a negative mood, negative memories get a larger γ—mood-congruent recall.

#### Mechanism 3: Inhibitory Interneurons (Habituation)

The graph has not only positive feedback edges (κ > 0) but also negative feedback edges. Over-recall activates the inhibitory edge, lowering `s_target` and accelerating decay.

#### Boundary 1: Refractory Period + Dynamic Threshold

- **Refractory**: at least `REFRACTORY` (6h) between resets; read-only meanwhile—mirrors the reconsolidation window.
- **Dynamic threshold**: `Threshold = BASE · (1 + α·N)`, N = recent trigger count. Frequent triggering makes the system less responsive (neurotransmitter depletion).
- **frequent_resets decays over time**, avoiding permanent bluntness.

#### Boundary 2: Anti-Depression Safety Lock

Mood is a global slow variable following an Ornstein-Uhlenbeck process:

```text
dMood/dt = θ · (μ_baseline − Mood) + σ · dW
```

No matter how strong the stimulus, Mood eventually drifts back to baseline. When `Mood < −0.8`, γ for negative memories is forced to 0.1×—preventing the "negative mood → negative memory reinforcement → more negative" loop.

#### Boundary 3: Dishabituation

- **Inhibitory edge half-life decay**: `w_inh(t) = w_inh(t0) · exp(−(t−t0)/τ_inh)`—stop recalling and the inhibition loosens. Time is the best medicine.
- **High-salience breakthrough**: when `arousal > BREAKTHROUGH`, the inhibitory edge is zeroed—forced dishabituation.

### 3.8 [L4] Expression Reservoir: From Random Sampling to LIF Decision

Whether a background memory gets mentioned cannot be decided by an independent coin flip each turn—that is mechanical and loses the experience of "holding it in until it bursts out."

**Neural basis: Leaky Integrate-and-Fire (LIF).** A neuron does not flip coins: stimulation accumulates membrane potential, leakage drains it, and only when the accumulation crosses threshold does an action potential fire.

```text
E(t+1) = E(t)·(1 − leakage) + Urge(t)
threshold = θ + noise        # dynamic threshold (±0.05)
if E > threshold:
    speak
    E = 0                    # reset (refractory)
```

**Three by-products**:

1. **A "holding it in" intermediate state**: E rises but has not reached threshold—random numbers cannot express this tension.
2. **Post-speech refractory**: after speaking, E resets to zero and the same point is not repeated shortly.
3. **Clustered expression**: speaks continuously during high-stimulation periods, silent during lows—matching natural human rhythm.

**Urge composition**: `Urge = w1·activation + w2·salience + w3·mood_congruence`.

**Inhibition composition** (converted to leak rate): recent mentions (exponential up), high information density, low R value.

### 3.9 [L1.5] Social Tension Detection: Hard Features + Evidence

Whether a background memory is appropriate depends on the "relationship safety signal"—is the current conversation tense? Instead of a tone proxy, we use computable hard features:

| Feature | Computation | Anomaly signal |
|---|---|---|
| Length change | current length / recent baseline | sharp drop (perfunctory) |
| Response gap | current gap / baseline | sharp increase (disengage) |
| Pronoun shift | I/you → formal forms | sudden politeness |
| Turn-taking | semantic similarity to previous topic | low |
| Filler words | frequency of ha/umm/ah | sharp drop |
| Question ratio | questions per turn | sharp drop |

**Bayesian evidence accumulation** (an engineering version of the drift-diffusion model):

```text
evidence = Σ (per-feature scores: −w / 0 / +w)
if evidence < −2.5:
    tense atmosphere → inhibitory force maxed
```

A single feature anomaly deducts only a small score (no alarm); multiple simultaneous anomalies break the threshold—consistent with multimodal evidence integration: linear accumulation, threshold cliff.

**Cold-start protection: social default baseline.** Meeting a stranger, the brain does not apply the highest standard but assumes "normal and friendly." Similarly, the first few turns have insufficient data and should not raise alarms—use prior baselines.

### 3.10 [L1.5⇄L3] Predictive Coding Axis: From Kalman to HGF

The six global variables (R, mood, s(t), W_p, pre_activation, evidence) unify under **hierarchical predictive processing**:

```text
SSI = Σ π_i · ε_i    # precision × prediction error
```

**W_p is the Kalman gain**:

```text
W_p ≡ K = σ²_trait / (σ²_trait + σ²_obs)
```

- `σ²_trait`: uncertainty about "who this person is"
- `σ²_obs`: noise of this observation

Four limits:

| Case | σ²_trait | σ²_obs | W_p | Meaning |
|---|---|---|---|---|
| No experience | huge | — | ≈1 | one observation sets the tone |
| Highly certain | →0 | — | ≈0 | locked, cannot change |
| Noisy observation | — | huge | ≈0 | ignore this observation |
| Precise observation | — | →0 | ≈1 | fully trust it |

**ε must be standardized** (otherwise the dimension is wrong and the threshold meaningless):

```text
Z = |x_obs − μ| / sqrt(σ²_trait + σ²_obs)
```

Threshold 2 means "2 standard deviations away"—about 5% probability under a normal distribution.

**Dynamic process noise (HGF, Mathys et al. 2011)**:

Q cannot be constant—people do not change at a uniform rate. The core of HGF: **volatility itself is learnable**.

```text
volatility ← (1−α)·volatility + α·Z²
Q_current = min(Q_base + 2·volatility, 20)
```

- Consecutive large Z → volatility rises → Q grows → fast learning
- Consecutive small Z → volatility decays → Q shrinks → stable

**Dual cold-start protection**: ① initial σ²_trait large → π low → Z diluted; ② even if Z is large, the warm-up penalty (×0.1) suppresses rewriting.

> **Note: W_p's dual meaning.** In Section 3.7, W_p is "write privilege" (how much reconsolidation can change); in Section 3.10, W_p is "Kalman gain" (prior variance share). They are **two views of the same variable**: as privilege it gates memory trajectory update; as gain it equals `σ²_trait/(σ²_trait+σ²_obs)`. The implementation has one W_p, not two.

### 3.11 [L2] Mathematical Form of the Spatial Neuromodulatory Field

**4 compartments**: 0 = LC/VTA (source, releases NE/DA), 1 = hippocampus (HPC, memory encoding), 2 = prefrontal cortex (PFC, inhibitory control), 3 = amygdala (AMY, emotional arousal).

**Reaction-diffusion equation**:

```text
∂C_nt/∂t = D·∇²C_nt − U_nt·C_nt + S_nt(t)
```

where `C_nt` is the concentration vector of one neurotransmitter across 4 compartments, `D` is the diffusion coefficient, `U_nt` is per-compartment uptake (diagonal), `S_nt` is the release source.

**Discretization**: graph Laplacian `L` (asymmetric distances) replaces `∇²`, advanced with Crank-Nicolson:

```text
(I − Δt/2·M)·C_{t+1} = (I + Δt/2·M)·C_t + Δt·S_t
M = L − U
```

**Stability**: Crank-Nicolson is unconditionally stable (A is symmetric positive definite); no CFL condition. **Boundary**: no-flux (Neumann)—neurotransmitters do not leave the system, only diffuse between compartments.

**Parameters** (v0 estimates, to be calibrated): `D=0.5`, distance matrix `[[0,1,3,2],[1,0,2,1],[3,2,0,2],[2,1,2,0]]`, uptake differs by NT/compartment (e.g., PFC NE uptake rises from 0.2 to 1.0 under fatigue—"pump" overload).

**4-NT → L3 state mapping**:

| NT | Function | Maps to L3 |
|---|---|---|
| DA | Prediction error / reward | W_p (plasticity) |
| NE | Arousal / alertness | s(t).arousal |
| 5-HT | Mood / resilience | Mood baseline μ |
| ACh | Precision / attention | gating gain π |

**R mapping**: `R ≈ f(NE, ACh)`—physiological resource is a readout of the "alertness-precision balance", **not an independent variable**.

**Are 5-HT and Mood redundant?** No: 5-HT is **neurotransmitter concentration** (chemical layer, fast); Mood is an **OU-process slow variable** (state layer, slow). 5-HT drives Mood's reversion rate (θ = k·[5-HT]), but Mood is also affected by memory impact. **Chemical layer drives; state layer integrates.**

**Is a memory node one tier or three tier components?**

It is **one tier + one 4-D state**:
- Each memory is assigned to **one** τ tier by type (fast 6h / medium 100h / slow 500h)
- But its state `s(t)` is **4-D** (valence / arousal / salience / resource)
- **Tier count (3) and dimension count (4) are orthogonal**: τ decides decay speed, the 4 dimensions decide "what decays"

---

## 4 Experiments

Code and data in the appendix. Environment: Python 3.12 + NumPy + Matplotlib.

**Experiment summary** (14 experiments: four foundational + ten recall/gating/predictive-coding):

| # | Experiment | Type | Key result |
|---|---|---|---|
| 4.1 | Multi-timescale superposition | foundational | spike + long tail |
| 4.2 | Trajectory crossing | foundational | resonance/competition |
| 4.3 | Sustained pressure vs abrupt shock | foundational | different shapes |
| 4.4 | Joint simulation | foundational | three tiers × two pressures |
| 4.5 | Does three-tier help? | controlled | 1.38× (three-tier + recall) |
| 4.6 | Ablation | ablation | −recall = −24% |
| 4.7 | Recall three scenarios | recall | 14/50, 10/200, 0.661→0.749 |
| 4.7.1 | Reservoir vs random | decision | 92.3% vs 84.6% |
| 4.7.2 | SSI comparison | social | geometric vs evidence |
| 4.7.3 | HGF dynamic Q | predictive coding | Q 1.0→12.0→2.8 |
| 4.7.4 | Sensitivity | parameters | conclusions do not flip |
| 4.7.5 | Predictive coding gating | gating | four mechanisms emerge |
| 4.7.6 | Oddball three deviations | gating | semantic/affective/double separated |
| 4.7.7 | Predictive coding axis | predictive coding | dynamic threshold + shared volatility |

### 4.1 Experiment 1: Multi-Timescale Superposition

**Setup**: one pulse triggers three tiers (τ=6h/100h/500h); observe decay and superposition.

**Results** (remaining intensity):

| Time | fast | medium | slow | sum |
|---|---|---|---|---|
| 6h | 0.368 | 0.942 | 0.988 | 2.298 |
| 24h | 0.018 | 0.787 | 0.953 | 1.758 |
| 100h | 0.000 | 0.368 | 0.819 | 1.187 |
| 300h | 0.000 | 0.050 | 0.549 | 0.599 |
| 1000h | 0.000 | 0.000 | 0.135 | 0.135 |

**Observations**:
1. At 24h the fast tier is essentially gone (0.018), medium retains 79%, slow 95%.
2. The superposition yields "fast drop + long tail"—matching "furious then, seems fine after a few days, yet still aches when unexpectedly recalled."

**Inferred ranges**: fast 4–12h, medium 72–200h, slow 300–800h.

![Figure 1 Multi-timescale superposition: three-tier pulse responses (log axis left / linear axis right)](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-multiscale.png)

### 4.2 Experiment 2: Trajectory Crossing (Resonance/Competition)

**Setup**: two similar memories A, B; A at t=0, B at t=60h. Coupling κ = 0.3 / 0.6 / 1.0.

**Results** (A's peak):

| κ | peak | peak time |
|---|---|---|
| 0.3 | 5.71 | 110h |
| 0.6 | 11.10 | 110h |
| 1.0 | 18.27 | 111h |

**Observations**:
1. Coupling changes only *how high*, not *how fast up* or *how fast down*—peak time and decay are governed by A's own τ.
2. An earlier bidirectional positive-feedback version produced **self-sustaining loops**: A and B pulled each other to 0.98 and never decayed. This corresponds to rumination—but requires anti-lock mechanisms (sleep-phase edge weakening).

**Issue**: κ=1.0 yields an 18× peak because of the `τ_A × κ` amplification—A acts as an integrator, accumulating B's sustained input over 100 hours.

![Figure 2 Trajectory crossing: A pulled up by B, peak and fall-off](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-crossing.png)

### 4.3 Experiment 3: Sustained Pressure vs. Abrupt Shock

**Setup**: κ from 0.1 to 0.6 in ten steps. Sustained: B constant; shock: B one-shot.

**Results** (after normalization):

| κ | sustained equilibrium | shock peak | shock at 100h |
|---|---|---|---|
| 0.10 | 0.10 | 0.100 | 36.7% |
| 0.21 | 0.21 | 0.211 | 36.7% |
| 0.32 | 0.32 | 0.322 | 36.7% |
| 0.43 | 0.43 | 0.433 | 36.7% |
| 0.54 | 0.54 | 0.544 | 36.7% |
| 0.60 | 0.60 | 0.600 | 36.7% |

**Observations**:
1. After normalization both are on the same scale: sustained equilibrium = κ, shock peak = κ.
2. All shock curves share identical shape, only vertically scaled—all retain 36.7% at 100h (= e^−1, since 100h = τ).
3. Sustained pressure accumulates far more "dose": at κ=0.6, 600h integral ≈ 324 vs. shock ≈ 60.

![Figure 3 Sustained pressure vs. abrupt shock (same scale after normalization)](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-pressure.png)

### 4.4 Experiment 4: Joint (Three Tiers × Two Pressure Forms)

**Setup**: three tiers of A all influenced by B, in both shock and sustained modes.

**Results** (shock, Summed State):

| Time | total |
|---|---|
| 60h | 1.455 |
| 90h | 0.841 |
| 150h | 0.619 |
| 300h | 0.354 |
| 600h | 0.172 |
| 1000h | 0.076 |
| 2000h | 0.010 |

**Observations**:
1. Shock: spike + long tail; sustained: slow climb + plateau.
2. Fast tier lives only in the first 30h (shock) or saturates within 30h (sustained).
3. Slow tier is still climbing at 2000h—"long-term disposition" barely visibly changing, yet always changing.

![Figure 4 Three tiers + two pressure forms: top shock / bottom sustained](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-combined.png)

### 4.5 Controlled Comparison: Does Three-Tier Help?

**Question**: is the three-tier design a real gain over "static weight + single exponential decay", or just prettier curves?

Three comparisons, with 100 events randomly triggered (0–1800h), importance imp ∈ [0.05, 1.0], evaluated at 2000h.

#### 4.5.1 Baseline (same parameters)

Baseline: single τ=100h; three-tier: 6h / 100h / 500h (important events weighted toward slow tier).

| Time | Baseline AUC | Three-tier AUC | Baseline Spearman | Three-tier Spearman |
|---|---|---|---|---|
| 600h | 0.570 | 0.596 | 0.103 | 0.152 |
| 1000h | 0.570 | 0.647 | 0.160 | 0.300 |
| 1500h | 0.509 | 0.694 | 0.091 | 0.463 |
| 2000h | **0.454** | **0.701** | **−0.006** | **0.493** |

**Observation**: the baseline loses discriminability after 1500h (AUC < 0.5, Spearman near zero), while three-tier holds 0.70 / 0.49.

#### 4.5.2 Fair Comparison (same total retention)

**Problem**: three-tier "remembers longer", which creates a fake advantage. Tune both models to **total retention = 50%**, then compare **selectivity** (important retention / ordinary retention).

| Model | Parameter | Important | Ordinary | Selectivity |
|---|---|---|---|---|
| Single layer | τ=1564h | 0.478 | 0.542 | 0.88× |
| Three-tier | τ scale=5.59× | 0.509 | 0.483 | 1.05× |

**Observation**: under fair comparison, the three-tier advantage is only **1.20×** — far smaller than the surface gap in 4.5.1. The earlier advantage came from "remembering longer", not "being smarter".

#### 4.5.3 Full Form: Three-Tier + Recall Reset

Add recall reset (trajectory returns to peak when recalled). Simulation: recall every 50h, sample 5 events weighted by current strength.

| Model | Parameter | Important | Ordinary | Selectivity |
|---|---|---|---|---|
| Single (no recall) | τ=1564h | 0.478 | 0.542 | 0.88× |
| Three-tier (no recall) | τ scale=5.59× | 0.509 | 0.483 | 1.05× |
| **Three-tier + recall** | τ scale=2.51× | **0.549** | **0.398** | **1.38×** |

**Observation**: recall reset raises selectivity from 0.88× to 1.38× (1.57× over baseline). Ordinary retention is actively sacrificed (0.542→0.398) while important retention rises (0.478→0.549).

#### 4.5.4 Conclusion

**Three tiers provide only "temporal texture" (fast/medium/slow response speeds), not selectivity.**

The real selectivity comes from **recall reset** — memories that are frequently recalled do not decay. This is consistent with the retention mechanism in 3.6.

**Limitation**: recall reset strength depends on how "recall frequency" is driven, which in this experiment is artificial (5 events every 50h). In real scenarios recall is driven by salience, which may be stronger or weaker — unverified.

![Figure 5 Baseline vs Three-tier: total recall and discriminability](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-baseline-en.png)

![Figure 6 Fair comparison: selectivity at equal total retention](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-fair-en.png)

![Figure 7 Recall reset keeps important memories alive](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-recall-en.png)

### 4.6 Ablation Study

Starting from the full model (three-tier + recall reset + four-dimensional affect), remove components one at a time, keeping total retention at 50%:

| Variant | Important | Ordinary | Selectivity | vs Full |
|---|---|---|---|---|
| **Full** (tiers + recall + affect) | 0.547 | 0.396 | **1.38×** | — |
| w/o tiers (single layer) | 0.555 | 0.428 | 1.29× | −6% |
| w/o recall | 0.509 | 0.483 | 1.06× | **−24%** |
| w/o affect (salience only) | 0.506 | 0.408 | 1.24× | −10% |
| w/o tiers and recall | 0.478 | 0.542 | 0.88× | −36% |

**Conclusions**:

1. **Recall reset is the main source of selectivity** (−24% when removed).
2. **The three-tier structure contributes little** (−6%) — it provides temporal texture, not selectivity.
3. **Four-dimensional affect matters more than tiers** (−10% vs −6%) — state dimensions beat layer count.
4. Removing everything (pure single-layer decay) gives 0.88× — below 1, meaning important events are recalled *less* (because they may occur earlier).

### 4.7 Recall Mechanism Validation: Three Scenarios

Using the full mechanism from 3.7 (refractory + dynamic threshold + mood-congruent γ + inhibitory edge + breakthrough), simulated over 400h:

| Scenario | Trigger frequency | Actual resets | Result |
|---|---|---|---|
| Rumination | every 8h (50) | **14** | 0.9 → 0.71, not locked |
| Habituation | every 2h (200) | **10** | sawtooth flattens |
| Breakthrough | high-salience at 100h | — | 0.661 → 0.749, inhibition zeroed |

**Conclusions**: all four protective mechanisms work—

1. **Rumination is braked by the inhibitory edge**: only 14 of 50 triggers actually reset.
2. **Habituation blunts over-triggering**: 10 of 200 triggers effective; sawtooth flattens.
3. **Breakthrough releases inhibition**: high-salience stimulus zeroes the inhibitory edge and memory rebounds.
4. **Inhibitory edge peaks at only 0.25** (dynamic equilibrium)—it never crushes memory completely. This is the safety ceiling.

![Figure 8 Recall scenarios: rumination / habituation / breakthrough](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-recall-v2-en.png)

#### 4.7.1 Decision Comparison: Reservoir vs Random Sampling

Same Urge stimulus sequence (120 turns), two mention decision methods:

| Metric | Random sampling | Reservoir | Winner |
|---|---|---|---|
| Output count | 43 | **36** | Reservoir (less chatty) |
| Mean Urge at output | 0.576 | **0.609** | Reservoir (speaks only on strong stimuli) |
| Peak capture (Urge>0.7) | 84.6% | **92.3%** | Reservoir |
| Mean interval | 2.7 turns | 3.3 turns | Reservoir (sparser) |

**Conclusion**: the reservoir stays silent in troughs (energy leaking) and speaks precisely at peaks; outputs are clustered rather than uniformly distributed, closer to natural human rhythm.

![Figure 9 Reservoir vs random sampling: output timing](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-mention-en.png)

#### 4.7.2 Social Tension Detection: Geometric Mean vs Evidence Accumulation

Five scenarios (normal/single/double/triple/fragile baseline), two methods:

| Scenario | Geometric mean | Bayesian evidence |
|---|---|---|
| Normal | 0.99 | 0.0 |
| Single (topic shift) | 0.93 | −0.5 |
| Double (+ short reply) | 0.76 | −0.5 |
| Triple (+ long gap) | 0.66 | **−1.5** (resonance amplified) |
| Fragile baseline (early "mm/oh") | **false alarm** | **false alarm (worse)** |

**Conclusion**: Bayesian evidence accumulation amplifies multi-feature resonance better (−0.5 → −1.5), but its cold-start false alarm is more severe—both need the "social default baseline" protection.

![Figure 10 SSI comparison: geometric mean vs evidence accumulation](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-ssi-en.png)

#### 4.7.3 Predictive Coding Engine: HGF Dynamic Q

Three Q strategies: no Q (rigid), fixed Q=5, HGF dynamic Q.

| Scenario | No Q | Fixed Q=5 | HGF dynamic Q |
|---|---|---|---|
| Stable (final μ) | 24.9 | 25.0 | 25.0 |
| Stable (Q) | 0 | 5 (always high) | **1.0 (low)** |
| Change (final μ) | 29.7 (cannot catch up) | 40.0 | **40.0** |
| Change (Q peak) | 0 | 5 | **12.0 (spike)** |
| After adaptation (Q) | 0 | 5 | **2.8 (falls back)** |

**Conclusion**: HGF dynamic Q achieves three things simultaneously—low Q when stable (no suspicion), high Q on change (fast learning), Q falls back after adaptation (re-stabilize). Fixed Q cannot distinguish "normal fluctuation" from "really changed."

![Figure 11 HGF dynamic Q: tracking / spike / fall-back](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-hgf-en.png)

#### 4.7.4 Sensitivity Analysis

σ²_trait ∈ {50, 100, 200} × σ²_obs ∈ {5, 10, 20} (9 combinations):

| Scenario | Z range | Conclusion |
|---|---|---|
| Cold start | 0.22 ~ 0.38 | all < 2, **no false alarm** |
| User change | 4.18 ~ 6.45 | all > 2, **detected** |

**Conclusions are stable and do not flip with parameters**—this is a structural result, not tuned to specific values.

#### 4.7.5 Predictive Coding Gating: Four Mechanisms Emerge Spontaneously

After L1.5 gating connects to L3 prediction (Section 3.10), the system needs no separate rule for each phenomenon—four mechanisms **emerge simultaneously**:

| Scenario | Input | Result | Mechanism |
|---|---|---|---|
| Habituation | 10 identical complaints | 1st 0.920 → 10th 0.200 | Repeated exposure → precision rises → attenuation |
| Dishabituation | 11th high-arousal negative | valence_pe 0.35 → gated 1.700 | Emotional PE breaks threshold |
| Affective bias | Negative memory + neutral input | valence_pe 0.45 → gated 1.140 | Negative prior amplifies neutral signal |
| Reality check | Predict angry, actual happy | semantic_pe 1.000 → W_p 0.95→0.475 | Severe deviation → force decay precision |

**Key**: no line says "if user repeats 10 times, attenuate"—habituation is the natural result of prediction precision accumulation.

![Figure 12 Predictive coding gating: four scenarios](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-pred-gating-en.png)

#### 4.7.6 Oddball Paradigm: Separating Three PE Types

Programmatically generated Oddball sequences (10 neutral baselines + three deviation types):

| Deviation type | semantic_pe | valence_pe | gated | Behavior |
|---|---|---|---|---|
| Semantic only (topic switch) | **1.000** | 0.000 | 1.000 | reality_check triggered |
| Affective only (emotion reversal) | 0.000 | **0.450** | 1.900 | Normal amplification |
| Double (both change) | 0.370 | 0.400 | **2.540** | Strongest signal |

**Three deviations correctly separated**—but this exposed a problem: pure semantic deviation triggers reality_check (threshold 0.8)—**normal topic switching also triggers it**, turning the system into a "goldfish". This leads to 4.7.7.

#### 4.7.7 Predictive Coding Axis: Dynamic Threshold and Spring-like Reality Check

Fixed threshold 0.8 is a disaster. Solution: **let the threshold flow with environmental volatility**.

```text
dynamic_threshold = 0.8 + volatility × 0.5 − ACh × 0.2
```

`volatility` is EMA of semantic_pe, maintained on the global bus, **driving both input threshold and output learning rate**.

| Scenario | volatility | Dynamic threshold | reality_check |
|---|---|---|---|
| Frequent topic switch (chat) | 0.51 | 0.90 | Not triggered (lenient) |
| 5 stable turns (negotiation) | 0.00 | 0.62 | Triggered (sensitive) |
| Consecutive extreme deviations | rising | rising | drop_factor 0.48→0.56→0.65 (smooth) |

**This is the boundary between "goldfish memory" and "stubbornness"**—not a constant, but following environmental volatility. The same volatility drives the exit: volatility=0.41 → Q_dynamic=4.10, learning rate 0.98—**entrance and exit share one predictive engine**.

![Figure 13 Predictive coding axis: dynamic threshold and shared volatility](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-pred-axis-en.png)

#### 4.8 Dynamical Stability: Tri-State Hysteresis, NMDA Saturation, Phasic/Tonic DA

This section validates three v0.4 mechanisms that solve engineering problems: self-excitation, deadlock, and chatter.

**8.1 Tri-state hysteresis (anti-chatter)**

Tri-state (+1/0/−1) comparing raw thresholds chatters around the boundary. Adding hysteresis (double threshold) + cooldown:

| Scenario | No hysteresis | Hysteresis | Improvement |
|---|---|---|---|
| 300 ticks noise | 104 switches | 35 switches | **−66%** |

![Figure 14 Tri-state hysteresis and NMDA multiplicative saturation](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-tristate-en.png)

**8.2 NMDA multiplicative saturation**

Edge weight update uses `w += lr·(1−w)` (not linear `+0.05`):

- Linear: hits ceiling after 20 repetitions (1.0), no "harder to strengthen as it saturates"
- Multiplicative: reaches 0.995 after 100, increment decreases

**8.3 R only enters L2: spatial specificity**

**R does not multiply layer parameters** (that causes global over-pressure deadlock). R controls only L2 synthesis rate and local uptake; each layer reads local concentration:

| Brain region | Normal R=1 | Tired R=0.2 | Change |
|---|---|---|---|
| Hippocampus | 0.832 | **0.930** | **+12%** (more sensitive) |
| PFC | 0.631 | **0.417** | **−34%** (down) |
| Amygdala | 0.877 | 0.956 | +9% |

**Same R, hippocampus more sensitive, PFC down**—the mathematical form of "tired = emotional but irrational."

![Figure 15 R spatial specificity](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-spatial-en.png)

**8.4 Phasic vs tonic DA**

Dopamine has two modes: phasic (transient burst, learning) and tonic (low-frequency baseline, homeostasis).

W_p recovery must read the **tonic baseline** (low-pass filtered), not the instantaneous value:

```text
da_tonic(t+1) = (1−α)·da_tonic(t) + α·DA(t)
α = 1 − exp(−Δt/T_half)   # T_half = 30 minutes
```

**α is not a constant**: as tick interval changes, α changes (1s → 0.00056; 60s → 0.033).

| State | DA_tonic | W_p equilibrium |
|---|---|---|
| Normal | 0.333 | 0.637 |
| Tired | 0.057 | **0.378** |

**Tired W_p locks at 0.378**—memory more rigid (new stimulus can only rewrite 37.8%), but not deadlocked.

![Figure 16 Phasic/tonic DA](D:/deepseek Harmes/dsh-pet/lab/dual-stream/out/en/exp-tonic-en.png)

**8.5 Two feedback loops**

- **L4 → L1.5** (self-perception): spoken output becomes next-round input. Measured: gated rises 0.03-0.06 in all scenarios, speak count +3 in mixed scenario
- **L3 → L0** (resource modulation): negative memories consume R. Measured: R drops 0.023 with negative memories, no effect without

**These two loops turn the system from an open pipeline into a closed circuit.**

---

## 5 Discussion

### 5.1 Relation to Existing Systems

Dual-Stream does not replace storage but supplies the **temporal dimension**. It can attach to Mem0/A-Mem as an "affect trajectory layer": each entry keeps its embedding and weight, plus five trajectory parameters.

### 5.2 Limitations

1. **Simulated data.** The four foundational experiments are synthetic; real `τ` values remain uncalibrated. Calibration requires daily memory-state snapshots (instrumentation in progress; ~2 weeks).
2. **Incomplete LNN.** `τ` is rule-based, not learned.
3. **No behavioral validation.** Correspondence between trajectory parameters and human subjective experience is unverified.
4. **Stability.** Bidirectional positive feedback produces self-sustaining loops (rumination); anti-lock mechanisms are needed.
5. **Complexity.** Three tiers × four dimensions × per-memory; storage and computation costs need evaluation.
6. **Recall social signals unvalidated on real dialogue.** Hard-feature thresholds (length/gap/filler) come from simulated data; real paralinguistic cues (voice, pauses) are not captured.
7. **Evidence weights hand-set.** The Bayesian evidence weights (−1.5/−1.0/−0.5) are arbitrary and need calibration with real conversations.
8. **Cold-start baseline untuned.** Prior values (20 chars/turn, 60-second gap) have not been tested in real dialogue.
9. **Reservoir leak rate and threshold.** leakage=0.25 and threshold 0.8 have only seen one simulation round; longer sequences are needed.
10. **Recall stream is endogenous (circularity risk).** Recall sampling in 4.5.3 uses current intensity, creating positive feedback: high intensity → more sampling → reset → higher intensity. Proving recall reset works from this has circularity risk; needs external query streams or uniform-sampling control.
11. **No independent validation set.** Single-layer τ=1564h and three-tier scale=5.59× were searched on the same test set; 1.20×/1.38× carry optimistic bias. Cross-validation needed.
12. **Missing spaced-repetition baselines.** FSRS, SM-2, ACT-R base-level activation are conceptually close to recall reset (stability/difficulty); v0 does not compare them—must be added.
13. **Incomplete ablations.** Only tiers/recall/affect ablated; w_inh decay, breakthrough, habituation, mood safety lock, graph coupling are not—yet these are v1's core mechanisms.
14. **Statistical significance.** 100 events, single run; need multiple seeds + confidence intervals + effect sizes.
15. **Missing behavioral validation.** Selectivity is a simulation metric, not "users feel AI remembers naturally." Subjective continuity, naturalness of recall timing, emotional safety, trust, long-term retention—and ethical review for AI companion scenarios.

### 5.3 Open Problems (self-audit + reviewer perspective)

**1. s_target not implemented.** Section 3.1 defines "forgiveness" as `s_target` reset to zero, but the code has no `s_target` variable—current implementation only has w_inh decay and breakthrough. This mechanism exists only conceptually.

**2. Habituation conflicts with "grudge".** Repeated recall increases frequent_resets → raises threshold → harder to reset; meanwhile `w_inh += HABITUATION_RATE` → even harder. But the document says "grudge = repeated reactivation maintains trajectory reset". **Negative memories become harder to reset with more recall—that is desensitization, not grudge.** The valence sign must enter the mechanism: negative high-arousal memories should be reinforced by reconsolidation, not suppressed by habituation; or distinguish "intrusive recall" (automatic, habituated) from "active rumination" (volitional, not habituated).

**3. Does L4 expression trigger reconsolidation?** If "speaking" counts as a retrieval, L4 output would reverse-trigger L3 reconsolidation. Currently `last_recall` and `last_express` are not separated—the same node could be repeatedly reset by expression.

**4. Dual-stream graph coupling not implemented.** Section 3.5 says "factual graph + neuromodulatory dynamics" are separated but coupled, but v0 is single-node event-based; `A_ij` coupling is not in the pseudocode. "Dual" degenerates to single-node in the recall pseudocode.

**5. L1.5⇄L3 vs "adjacent only".** The six-layer principle is "each layer exchanges **data flow** only with adjacent layers", but the predictive coding axis is a **cross-layer modulatory signal** (not data flow). Analogy: neurotransmitters can diffuse over distance without step-by-step relay—modulation is not bound by adjacency, only data is.

**6. Tri-state derivative not implemented.** The document says tri-state is `sign(ds/dt)`, but recall pseudocode is event-based reset without continuous derivative. How five-parameter/tri-state update online is unwritten.

### 5.4 Next Steps

1. Calibrate `τ` with real memory data (pending instrumentation).
2. Implement rumination-loop interruption (sleep-phase edge weakening).
3. A/B comparison against existing memory systems (retrieval relevance, recall latency distribution).
4. Implement s_target reset (forgiveness) and separate L4 expression from recall.

---

## 6 Conclusion

We propose a neuroscience-grounded six-layer memory architecture (NGMS): L0 Source & Environment, L1.5 Dual-Channel Gating, L1 Transient Microcircuits, L2 Spatial Neuromodulatory Field, L3 Long-term Structural, L4 Effector. The core contribution is formalizing "how memory changes over time" as continuous state trajectories, and demonstrating: **multi-timescale provides temporal texture only; selectivity mainly comes from recall reset; the predictive coding axis gives the system the ability to "see the world with expectations."**

The architecture's value is not replacing existing memory systems but supplying their missing **temporal dimension** and **spatial neuromodulatory dimension**. Real-parameter calibration, residual fixes (see 5.3), and alignment with human experience are the next steps.

---

## Appendix: Code and Data

| File | Content |
|---|---|
| `simulate.py` | Base trajectory simulation and shape-parameter extraction |
| `tau_sweep.py` | τ multiplier sweep (real data; result: insufficient data) |
| `tau_sensitivity.py` | τ sensitivity analysis (method defect noted) |
| `exp_multiscale.py` | Exp. 1: multi-timescale superposition |
| `exp_crossing.py` | Exp. 2: trajectory crossing |
| `exp_pressure.py` | Exp. 3: sustained vs. shock |
| `exp_combined.py` | Exp. 4: joint experiment |
| `out/*.png` | Four experiment figures |
| `out/*.md` | Raw results per experiment |

---

## References

(Note: only works that actually exist are listed; none were fully read. Verify before citing.)

1. R. Hasani, et al. "Liquid Time-constant Networks." AAAI, 2021.
2. J. A. Russell. "A circumplex model of affect." Journal of Personality and Social Psychology, 1980.
3. D. Kahneman, et al. "Norm theory: Comparing reality to its alternatives." Psychological Review, 1986.
4. E. Kandel, et al. "Principles of Neural Science." McGraw-Hill.
5. Specific citations for Mem0 / A-Mem / Letta to be added (not fully read; mentioned only as system context).

---

## TODO

- [ ] Real-data calibration results (after instrumentation)
- [ ] Comparison with Mem0/A-Mem
- [ ] Figure numbering and cross-references
- [ ] Chinese version (done, `dual-stream-zh.md`)
