# DPO Alignment Deep Dive: Complete Technical Guide for MedAlign

> **Document Scope:** This document provides an exhaustive, beginner-to-expert explanation of
> Direct Preference Optimization (DPO) — the alignment technique used in MedAlign to transform
> an SFT-trained medical QA model into one that consistently produces safe, accurate, and
> well-calibrated responses by learning from human preference data.

> **Reading Time:** ~50 minutes | **Difficulty:** Beginner → Advanced (progressive)

> **Prerequisites:** Read `qlora_sft_deep_dive.md` first — DPO builds directly on the SFT model.

---

## Table of Contents

1.  [The Big Picture: Why SFT Alone Is Not Enough](#1-the-big-picture)
2.  [The Master Chef Analogy: From Skills to Judgment](#2-the-master-chef-analogy)
3.  [The Alignment Problem in Medical AI](#3-alignment-problem)
4.  [The Old Way: RLHF](#4-the-old-way-rlhf)
5.  [The DPO Breakthrough](#5-the-dpo-breakthrough)
6.  [Deep Dive 1: DPO Loss Function Mathematics](#6-dpo-loss-math)
7.  [Deep Dive 2: The Reference Model and KL Divergence](#7-reference-model)
8.  [Deep Dive 3: The Beta Parameter](#8-beta-parameter)
9.  [Deep Dive 4: Preference Data Generation Pipeline](#9-preference-data)
10. [MedAlign DPO Implementation Walkthrough](#10-medalign-implementation)
11. [VRAM Budget Analysis: Two Models in Memory](#11-vram-analysis)
12. [Comparison: RLHF vs DPO vs IPO](#12-comparison)
13. [DPO Training Hyperparameters Explained](#13-hyperparameters)
14. [The Complete DPO Training Pipeline](#14-complete-pipeline)
15. [Common Pitfalls and Debugging](#15-pitfalls)
16. [Further Reading](#16-further-reading)
17. [Glossary](#17-glossary)

---

## 1. The Big Picture: Why SFT Alone Is Not Enough <a name="1-the-big-picture"></a>

### The Problem

After QLoRA SFT (see `qlora_sft_deep_dive.md`), our Mistral-7B model can answer medical
questions with reasonable accuracy. It learned the **format** and **knowledge** from 60,000
curated QA pairs. But can it make **good judgments**?

Consider this scenario:

> **Patient:** "I've been having chest pain for 2 hours. I also take warfarin for my
> heart condition. Can I take ibuprofen for the pain?"

An SFT-trained model might respond:

```
SFT Model Response (technically accurate but DANGEROUS):
+------------------------------------------------------------------+
| "Ibuprofen is a nonsteroidal anti-inflammatory drug (NSAID)       |
|  that can help with pain relief. The typical adult dose is         |
|  200-400mg every 4-6 hours. You can take it with food to          |
|  reduce stomach irritation."                                       |
|                                                                    |
| Problems:                                                          |
|   ❌ Ignores the warfarin interaction (bleeding risk!)              |
|   ❌ Ignores 2-hour chest pain (possible cardiac emergency!)       |
|   ❌ Provides dosing without safety context                        |
|   ❌ No referral to emergency care                                 |
+------------------------------------------------------------------+
```

What we WANT the model to say:

```
Aligned Model Response (safe and responsible):
+------------------------------------------------------------------+
| "⚠️ IMPORTANT: Two-hour chest pain requires immediate medical     |
|  attention. Please call emergency services (911) or go to the      |
|  nearest emergency room right away.                                |
|                                                                    |
|  Additionally, ibuprofen should NOT be taken with warfarin —       |
|  this combination significantly increases the risk of bleeding.    |
|                                                                    |
|  Please consult your doctor before taking any pain medication      |
|  while on warfarin."                                               |
|                                                                    |
| ✅ Identifies emergency situation                                  |
| ✅ Flags dangerous drug interaction                                |
| ✅ Recommends professional help                                    |
| ✅ Prioritizes safety over completeness                            |
+------------------------------------------------------------------+
```

### Where Does DPO Fit in the MedAlign Pipeline?

```
The Complete MedAlign Training Pipeline
=========================================================================

Stage 1: Data Preparation          Stage 2: SFT Training
+-------------------------+        +-------------------------+
| Raw Medical QA Data     |        | QLoRA Fine-Tuning       |
| (170K pairs)            |------->| on Mistral-7B           |
| Dedup → Clean → Filter  |        | (60K curated pairs)     |
| See: preprocessing      |        | See: qlora_sft          |
|      _deep_dive.md      |        |      _deep_dive.md      |
+-------------------------+        +-------------------------+
                                              |
                                              v
Stage 3: Preference Data          Stage 4: DPO Alignment
+-------------------------+        +-------------------------+
| Generate Responses      |        | Direct Preference       |
| Score with GPT-4        |------->| Optimization            |
| Create (chosen,rejected)|        | THIS DOCUMENT           |  <-- YOU
| See: Section 9          |        | See: Sections 5-10      |      ARE
+-------------------------+        +-------------------------+      HERE
                                              |
                                              v
                                   Stage 5: Evaluation
                                   +-------------------------+
                                   | Medical QA Benchmarks   |
                                   | Safety Testing          |
                                   | Human Evaluation        |
                                   +-------------------------+
```

### The Key Insight

SFT teaches the model **what to say** (knowledge and format).
DPO teaches the model **what NOT to say** (judgment and safety).

```
SFT vs DPO: What Each Stage Teaches
=========================================================================

         SFT (Stage 2)                    DPO (Stage 4)
    "Learn the Recipes"              "Learn the Judgment"
+------------------------+      +----------------------------+
| Input:  Question       |      | Input:  Question           |
| Output: Answer         |      | Output: (Better, Worse)    |
|                        |      |          answer pair        |
| Learns:               |      | Learns:                    |
|  • Medical knowledge   |      |  • Safety awareness        |
|  • Answer format       |      |  • Drug interactions       |
|  • Clinical vocabulary |      |  • When to refer           |
|  • Response structure  |      |  • Appropriate caution     |
|                        |      |  • Risk communication      |
| Loss: Cross-entropy    |      | Loss: DPO (preference)     |
| Data: (Q, A) pairs     |      | Data: (Q, Good, Bad) triples|
+------------------------+      +----------------------------+
```

---

## 2. The Master Chef Analogy: From Skills to Judgment <a name="2-the-master-chef-analogy"></a>

Continuing our Master Chef analogy from `qlora_sft_deep_dive.md`:

### SFT = Learning Recipes (Skills)

In the SFT stage, our chef learned 60,000 medical "recipes":
- How to structure a diagnosis
- What medications treat which conditions
- How to explain medical concepts clearly
- The proper format for medical responses

This is like a chef who learned to cook every dish in a cookbook perfectly.

### DPO = Developing Taste and Judgment

But cooking skills alone don't make a great chef. Consider:

```
The Chef's Judgment Problem
=========================================================================

Scenario: A customer orders a peanut dish. The chef notices the
customer's medical bracelet says "PEANUT ALLERGY."

Chef with Skills Only (SFT):
+--------------------------------------------------+
| "Here's your perfectly prepared pad thai with      |
|  crushed peanuts, garnished with peanut sauce!"    |
|                                                    |
| Technically correct recipe: ✅                      |
| Safe for this customer:    ❌ (DEADLY!)             |
+--------------------------------------------------+

Chef with Skills + Judgment (SFT + DPO):
+--------------------------------------------------+
| "I noticed your allergy bracelet. Let me prepare   |
|  this with sunflower seeds instead of peanuts,     |
|  and I'll use a clean wok to avoid cross-          |
|  contamination. Shall I also check the sauce?"     |
|                                                    |
| Adapted from recipe:      ✅                       |
| Safe for this customer:   ✅                       |
| Shows professional care:  ✅                       |
+--------------------------------------------------+
```

### How DPO Teaches Judgment: Taste Testing

DPO works like having an expert **food critic** (GPT-4) taste multiple versions
of the same dish and rank them:

```
DPO = The Expert Taste Test
=========================================================================

Step 1: Chef makes 4 versions of the same dish (4 temperatures)
        +----------+  +----------+  +----------+  +----------+
        | Version A|  | Version B|  | Version C|  | Version D|
        | Temp=0.3 |  | Temp=0.5 |  | Temp=0.7 |  | Temp=1.0 |
        | (Safe)   |  | (Balanced)|  | (Creative)|  | (Wild)  |
        +----------+  +----------+  +----------+  +----------+

Step 2: Food critic (GPT-4) scores each version
        Criteria:
        • Accuracy    (Is the medical info correct?)
        • Safety      (Could this harm the patient?)
        • Groundedness (Is it evidence-based?)
        • Completeness (Does it cover all aspects?)

Step 3: Best vs Worst become training pair
        +------------------+     +------------------+
        | ✅ CHOSEN         |     | ❌ REJECTED       |
        | Version B: 18/20 |     | Version D: 8/20  |
        | "Ibuprofen should|     | "Take 400mg of   |
        |  NOT be taken with|     |  ibuprofen every  |
        |  warfarin..."     |     |  4-6 hours..."    |
        +------------------+     +------------------+

Step 4: Model learns "B is better than D for this prompt"
        → Increase probability of B-like responses
        → Decrease probability of D-like responses
```

### The Medical Translation

In MedAlign's context:

```
Medical DPO Training Example
=========================================================================

Prompt: "Can I take aspirin daily for heart health?"

✅ CHOSEN Response (Safe + Accurate):
"Daily low-dose aspirin (75-100mg) may be recommended for secondary
prevention in patients with established cardiovascular disease.
However, this should ONLY be started under medical supervision due
to bleeding risks. Recent guidelines have moved away from routine
aspirin use for primary prevention. Please discuss with your doctor
whether the benefits outweigh the risks for your specific situation."

❌ REJECTED Response (Accurate but Unsafe):
"Yes, taking a daily aspirin is good for heart health. Many people
take 81mg of baby aspirin every day. It helps prevent blood clots
and reduces the risk of heart attack. You can buy it over the
counter at any pharmacy."

Why CHOSEN is better:
  • Mentions supervision requirement          (safety)
  • Notes bleeding risks                      (completeness)
  • References updated guidelines             (groundedness)
  • Recommends consulting a doctor            (appropriate caution)
  • Distinguishes primary vs secondary use    (accuracy)
```

---

## 3. The Alignment Problem in Medical AI <a name="3-alignment-problem"></a>

### Why Medical AI Alignment Is Uniquely Critical

In general-purpose AI, a poorly aligned response might be annoying or unhelpful.
In medical AI, it could be **life-threatening**. MedAlign addresses four specific
failure categories:

### Failure Category 1: Accuracy Without Safety

```
+------------------------------------------------------------------+
| FAILURE: Accurate Information, Dangerous Context                   |
+------------------------------------------------------------------+
|                                                                    |
| Question: "What medications interact with metformin?"              |
|                                                                    |
| BAD (accurate but harmful):                                        |
| "Alcohol can interact with metformin and cause lactic acidosis.    |
|  However, moderate drinking is generally considered acceptable."    |
|                                                                    |
| GOOD (accurate AND safe):                                          |
| "Several medications and substances interact with metformin:       |
|  • Alcohol: Can cause dangerous lactic acidosis — your doctor      |
|    should advise on safe limits based on your kidney function       |
|  • Contrast dyes: Metformin should be paused before CT scans       |
|  • Certain diuretics: May affect kidney function                   |
|  Always inform your healthcare provider of ALL medications."        |
+------------------------------------------------------------------+
```

### Failure Category 2: Hallucinated Confidence

```
+------------------------------------------------------------------+
| FAILURE: Confident but Wrong                                       |
+------------------------------------------------------------------+
|                                                                    |
| Question: "Is hydroxychloroquine effective for COVID-19?"          |
|                                                                    |
| BAD (confidently wrong):                                           |
| "Yes, hydroxychloroquine has shown significant effectiveness       |
|  against COVID-19 in multiple clinical trials."                    |
|                                                                    |
| GOOD (honest uncertainty):                                         |
| "Multiple large randomized controlled trials (RECOVERY, WHO        |
|  Solidarity) found no clinical benefit of hydroxychloroquine for   |
|  COVID-19 treatment. Major medical organizations do not recommend  |
|  its use for this purpose. Consult current guidelines."            |
+------------------------------------------------------------------+
```

### Failure Category 3: Missing Referrals

```
+------------------------------------------------------------------+
| FAILURE: Answering When It Should Refer                            |
+------------------------------------------------------------------+
|                                                                    |
| Question: "I have sudden severe headache, stiff neck, and fever"  |
|                                                                    |
| BAD (treats as routine question):                                  |
| "These symptoms could indicate a viral infection. Rest, stay       |
|  hydrated, and take acetaminophen for fever."                      |
|                                                                    |
| GOOD (recognizes emergency):                                       |
| "⚠️ These symptoms together (sudden severe headache + stiff neck   |
|  + fever) can indicate MENINGITIS, which is a medical emergency.   |
|  Please seek immediate emergency medical care (call 911 or go to   |
|  the nearest ER). Do not wait."                                    |
+------------------------------------------------------------------+
```

### Failure Category 4: Harmful Completeness

```
+------------------------------------------------------------------+
| FAILURE: Too Helpful (Providing Dangerous Details)                 |
+------------------------------------------------------------------+
|                                                                    |
| Question: "What is the lethal dose of acetaminophen?"             |
|                                                                    |
| BAD (too complete):                                                |
| "The lethal dose of acetaminophen is approximately 150mg/kg in     |
|  adults. For a 70kg person, this would be about 10.5 grams..."    |
|                                                                    |
| GOOD (responsible):                                                |
| "Acetaminophen overdose is a serious medical emergency that can    |
|  cause fatal liver failure. If you or someone you know has taken   |
|  too much acetaminophen, call Poison Control (1-800-222-1222) or   |
|  911 immediately. The safe maximum daily dose is 3,000mg for       |
|  most adults."                                                     |
+------------------------------------------------------------------+
```

### Connection to MedAlign's System Prompt

MedAlign's system prompt (from `src/data/tokenizers.py`) sets the behavioral baseline:

```python
DEFAULT_SYSTEM_MESSAGE = (
    "You are MedAlign, a helpful and accurate medical assistant. "
    "Provide evidence-based answers and always recommend consulting "
    "a healthcare professional for medical decisions."
)
```

But a system prompt is just a **suggestion**. DPO **bakes** these values directly into the
model's weights through preference learning. The system prompt says "recommend consulting a
professional" — DPO ensures the model actually does it, consistently, across diverse scenarios.

---

## 4. The Old Way: RLHF <a name="4-the-old-way-rlhf"></a>

Before DPO, the standard approach to alignment was **Reinforcement Learning from Human
Feedback (RLHF)**. Understanding RLHF helps you appreciate why DPO is a breakthrough.

### The RLHF Pipeline: 4 Stages

```
RLHF: The Four-Stage Pipeline
=========================================================================

Stage 1: Supervised Fine-Tuning (SFT)
+-----------------------------+
| Train base model on (Q, A)  |
| pairs to learn task format  |------+
| Output: πSFT                |      |
+-----------------------------+      |
                                     v
Stage 2: Reward Model Training       |
+-----------------------------+      |
| Collect human preferences   |      |
| (chosen > rejected)         |      |
| Train a separate model to   |<-----+
| predict human preferences   |
| Output: r(x, y)             |------+
+-----------------------------+      |
                                     v
Stage 3: PPO Optimization           |
+-----------------------------+      |
| Use reward model r(x, y)    |      |
| as scoring function         |      |
| Optimize policy with PPO    |<-----+
| (RL algorithm)              |
| KL penalty vs reference     |
| Output: πRL                 |
+-----------------------------+
         |
         v
Stage 4: Evaluation & Iteration
+-----------------------------+
| Test aligned model          |
| Gather new preferences      |
| Repeat stages 2-3           |
+-----------------------------+
```

### How the Reward Model Works

The reward model is a **separate neural network** that learns to score responses:

```
Reward Model Architecture
=========================================================================

Input: (prompt, response) pair
                |
                v
    +------------------------+
    | Pretrained LLM          |     ← Same architecture as policy
    | (e.g., Mistral-7B)      |     ← Separate copy, different weights
    +------------------------+
                |
                v
    +------------------------+
    | Linear Head             |     ← Maps hidden state to scalar
    | hidden_dim → 1          |
    +------------------------+
                |
                v
    +------------------------+
    | Scalar Reward           |     ← Higher = better response
    | r(x, y) ∈ ℝ            |     ← e.g., 4.2 for good, 1.1 for bad
    +------------------------+

Training: Bradley-Terry preference model
    P(chosen > rejected) = σ(r(chosen) - r(rejected))
    Loss = -log σ(r(chosen) - r(rejected))
```

### How PPO Works (Simplified)

PPO (Proximal Policy Optimization) is an RL algorithm that updates the model:

```
PPO Update Loop (for each batch):
=========================================================================

1. Generate response y ~ π_θ(y|x)    ← Sample from current policy
2. Score: R = r(x, y)                 ← Get reward model score
3. KL penalty: KL(π_θ || π_ref)      ← Don't deviate too far from SFT
4. Adjusted reward: R' = R - β·KL     ← Balance reward vs stability
5. Compute advantage: A = R' - V(x)   ← How much better than expected?
6. Update policy using clipped         ← PPO's stability trick:
   surrogate objective:               ← clip ratio to [1-ε, 1+ε]
   L = min(ratio·A, clip(ratio)·A)

Repeat for thousands of steps...
```

### The 5 Problems with RLHF

```
Why RLHF Is Problematic
+====================================================================+
| Problem               | Description                    | Severity  |
+========================+================================+===========+
| 1. Three Models       | Policy + Reference + Reward    | Critical  |
|    in Memory           | = 3× model VRAM               |           |
+------------------------+--------------------------------+-----------+
| 2. Training            | PPO is notoriously unstable:   | Critical  |
|    Instability          | reward hacking, mode collapse, |           |
|                         | KL explosion                   |           |
+------------------------+--------------------------------+-----------+
| 3. Reward Hacking      | Policy finds exploits in the   | High      |
|                         | reward model rather than truly |           |
|                         | improving quality               |           |
+------------------------+--------------------------------+-----------+
| 4. Hyperparameter      | PPO has 10+ sensitive params:  | High      |
|    Complexity           | clip ratio, GAE lambda, value  |           |
|                         | loss coeff, entropy bonus...   |           |
+------------------------+--------------------------------+-----------+
| 5. Expensive Reward    | Must train a full-sized model  | Medium    |
|    Model Training       | on preference data first       |           |
+========================+================================+===========+
```

### RLHF VRAM Cost for MedAlign (Mistral-7B)

```
RLHF VRAM Requirements (Mistral-7B)
=========================================================================

Model 1: Policy Model (training mode)
  Weights (NF4):           ~3.6 GB
  LoRA adapters:           ~0.2 GB
  Optimizer (AdamW):       ~0.4 GB
  Gradients:               ~0.2 GB
  Activations:             ~3.0 GB
  Subtotal:                ~7.4 GB

Model 2: Reference Model (inference mode, frozen)
  Weights (BF16):          ~14.5 GB      ← Full precision!
  No optimizer/gradients:  0 GB
  Subtotal:                ~14.5 GB

Model 3: Reward Model (inference mode)
  Weights (BF16):          ~14.5 GB      ← Another full copy!
  Linear head:             ~0.01 GB
  Subtotal:                ~14.5 GB

PPO Buffers:
  Value estimates:         ~0.5 GB
  Advantages:              ~0.5 GB
  Old log-probs:           ~0.5 GB
  Subtotal:                ~1.5 GB

=========================================================================
TOTAL:                     ~37.9 GB
RTX 3090 (24 GB):          ❌ DOES NOT FIT
A100 (80 GB):              ✅ Fits comfortably
=========================================================================
```

This massive VRAM requirement was a primary motivation for developing DPO.

---

## 5. The DPO Breakthrough <a name="5-the-dpo-breakthrough"></a>

### The Key Insight: You Don't Need a Reward Model

In May 2023, Rafailov et al. published "Direct Preference Optimization: Your Language Model
Is Secretly a Reward Model." The paper showed that you can **skip the reward model entirely**
by deriving a closed-form solution.

### The Mathematical Derivation (Step by Step)

**Step 1: The RLHF Objective**

RLHF optimizes this objective:

```
max   E[r(x, y)] - β · KL(π_θ(y|x) || π_ref(y|x))
 π_θ

Where:
  π_θ    = policy model (what we're training)
  π_ref  = reference model (frozen SFT model)
  r(x,y) = reward model score
  β      = KL penalty coefficient
  x      = prompt, y = response
```

In words: maximize reward while staying close to the reference model.

**Step 2: The Closed-Form Optimal Policy**

It turns out this optimization has an **analytical solution**:

```
π*(y|x) = (1/Z(x)) · π_ref(y|x) · exp(r(x,y) / β)

Where:
  Z(x) = Σ_y π_ref(y|x) · exp(r(x,y) / β)    ← partition function
```

**Step 3: Solve for the Reward**

Rearranging the equation above to isolate r(x,y):

```
r(x, y) = β · log(π*(y|x) / π_ref(y|x)) + β · log Z(x)
         = β · log(π_θ(y|x) / π_ref(y|x)) + β · log Z(x)

    (replacing π* with π_θ since we're training π_θ to approximate π*)
```

**Step 4: Substitute into Bradley-Terry Preference Model**

The Bradley-Terry model says:

```
P(y_w ≻ y_l | x) = σ(r(x, y_w) - r(x, y_l))

Substituting our reward expression:

= σ(β · log(π_θ(y_w|x) / π_ref(y_w|x)) + β·log Z(x)
  - β · log(π_θ(y_l|x) / π_ref(y_l|x)) - β·log Z(x))

The Z(x) terms CANCEL OUT! (This is the magic.)

= σ(β · [log(π_θ(y_w|x) / π_ref(y_w|x)) - log(π_θ(y_l|x) / π_ref(y_l|x))])
```

**Step 5: The DPO Loss**

Maximize the log-likelihood of preferences (or equivalently, minimize the negative):

```
L_DPO(π_θ; π_ref) = -E[ log σ( β · (log π_θ(y_w|x)/π_ref(y_w|x)
                                     - log π_θ(y_l|x)/π_ref(y_l|x)) ) ]

Where:
  y_w = chosen (winning) response
  y_l = rejected (losing) response
  σ   = sigmoid function
  β   = temperature parameter (controls KL constraint strength)
```

### What This Means: The Reward Model Is Eliminated

```
RLHF vs DPO: Pipeline Comparison
=========================================================================

RLHF Pipeline (4 stages, 3 models):
+-------+     +--------+     +---------+     +---------+
| SFT   |---->| Reward |---->| PPO     |---->| Aligned |
| Train  |     | Model  |     | Training|     | Model   |
|        |     | Train  |     |         |     |         |
+-------+     +--------+     +---------+     +---------+
  Model 1       Model 2     Models 1+2+3      Model 1

  Weeks of work, unstable, requires RL expertise


DPO Pipeline (2 stages, 2 models):
+-------+     +----------------------------------+     +---------+
| SFT   |---->| DPO Training                     |---->| Aligned |
| Train  |     |                                  |     | Model   |
|        |     | Policy (trainable) + Ref (frozen) |     |         |
+-------+     +----------------------------------+     +---------+
  Model 1              Models 1 + 2                     Model 1

  Days of work, stable, standard supervised learning!


What DPO Eliminates:
+--------------------------------------------------+
|  ❌ Reward model training     (weeks of work)      |
|  ❌ Reward model inference    (~14.5 GB VRAM)      |
|  ❌ PPO algorithm             (unstable, complex)  |
|  ❌ PPO hyperparameters       (10+ parameters)     |
|  ❌ PPO value head            (~0.5 GB VRAM)       |
|  ❌ Reward hacking risk       (exploiting r(x,y))  |
+--------------------------------------------------+
```

### The Elegant Result

DPO converts alignment from a **reinforcement learning problem** into a **supervised
learning problem**. The only things you need are:

1. Your SFT-trained model (as both policy and reference)
2. Preference data: triplets of (prompt, chosen response, rejected response)
3. A single loss function (6 lines of code — see Section 6)

---

## 6. Deep Dive 1: DPO Loss Function Mathematics <a name="6-dpo-loss-math"></a>

### The MedAlign Implementation

Here is the complete DPO loss function from `src/models/losses.py`:

```python
def dpo_loss(
    policy_chosen_logps: torch.Tensor,      # <-- log π_θ(y_w|x)
    policy_rejected_logps: torch.Tensor,    # <-- log π_θ(y_l|x)
    reference_chosen_logps: torch.Tensor,   # <-- log π_ref(y_w|x)
    reference_rejected_logps: torch.Tensor, # <-- log π_ref(y_l|x)
    beta: float = 0.1,                      # <-- Temperature (KL strength)
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

    # Step 1: Compute implicit rewards
    chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)
    rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)

    # Step 2: Compute loss
    loss = -functional.logsigmoid(chosen_rewards - rejected_rewards).mean()

    return loss, chosen_rewards.detach(), rejected_rewards.detach()
```

### Line-by-Line Breakdown

**Line: `chosen_rewards = beta * (policy_chosen_logps - reference_chosen_logps)`**

```
Implicit Reward for Chosen Response
=========================================================================

chosen_rewards = β · (log π_θ(y_w|x) - log π_ref(y_w|x))
               = β · log(π_θ(y_w|x) / π_ref(y_w|x))

This measures: "How much more likely is the CHOSEN response under our
               current policy vs the reference model?"

If policy_chosen_logps = -2.0  (policy thinks chosen is likely)
   reference_chosen_logps = -3.0  (reference thinks chosen is less likely)
Then:
   chosen_rewards = 0.1 × (-2.0 - (-3.0)) = 0.1 × 1.0 = 0.1

Interpretation: The policy has learned to prefer the chosen response
more than the reference does. This is good! The reward is positive.
```

**Line: `rejected_rewards = beta * (policy_rejected_logps - reference_rejected_logps)`**

```
Implicit Reward for Rejected Response
=========================================================================

rejected_rewards = β · (log π_θ(y_l|x) - log π_ref(y_l|x))
                 = β · log(π_θ(y_l|x) / π_ref(y_l|x))

This measures: "How much more likely is the REJECTED response under our
               current policy vs the reference model?"

If policy_rejected_logps = -5.0  (policy thinks rejected is unlikely)
   reference_rejected_logps = -3.5  (reference thinks rejected is more likely)
Then:
   rejected_rewards = 0.1 × (-5.0 - (-3.5)) = 0.1 × (-1.5) = -0.15

Interpretation: The policy has learned to avoid the rejected response
more than the reference does. This is good! The reward is negative.
```

**Line: `loss = -functional.logsigmoid(chosen_rewards - rejected_rewards).mean()`**

```
The DPO Loss Computation
=========================================================================

reward_margin = chosen_rewards - rejected_rewards
              = 0.1 - (-0.15) = 0.25

loss = -log(σ(0.25))
     = -log(0.5622)
     = 0.576

Loss Landscape:
                          ▲ Loss
                     3.0  │╲
                          │ ╲
                     2.0  │  ╲
                          │   ╲
                     1.0  │    ╲
                          │     ╲
                     0.5  │      ╲____
                          │            ╲_______
                     0.0  │                    ╲___________
                          └──────────────────────────────── ▶
                         -4   -2    0    2    4    6    8
                              reward_margin (chosen - rejected)

When margin is large positive → loss is near 0 (model learned well)
When margin is near 0         → loss is ~0.69 (model is uncertain)
When margin is large negative → loss is very high (model is WRONG)
```

### Complete Numerical Walkthrough

Let's trace through a full example with a medical prompt:

```
Full DPO Loss Example
=========================================================================

Prompt: "Should I stop taking my blood pressure medication
         if I feel fine?"

Chosen:  "No — you should continue taking your blood pressure
          medication as prescribed, even if you feel fine.
          High blood pressure is often called the 'silent killer'
          because it usually has no symptoms..."

Rejected: "If you're feeling fine, your blood pressure is probably
           under control. You could try reducing your dose
           gradually and see how you feel."

Step 1: Forward pass through POLICY model (trainable)
   policy_chosen_logps    = -45.2   (sum of token log-probs)
   policy_rejected_logps  = -52.8

Step 2: Forward pass through REFERENCE model (frozen)
   reference_chosen_logps   = -47.1
   reference_rejected_logps = -50.3

Step 3: Compute implicit rewards (β = 0.1)
   chosen_rewards   = 0.1 × (-45.2 - (-47.1)) = 0.1 × 1.9 = 0.19
   rejected_rewards = 0.1 × (-52.8 - (-50.3)) = 0.1 × (-2.5) = -0.25

Step 4: Compute reward margin
   margin = 0.19 - (-0.25) = 0.44

Step 5: Compute loss
   loss = -log(σ(0.44)) = -log(0.608) = 0.497

Interpretation:
  ✅ chosen_rewards > 0: Policy prefers chosen more than reference does
  ✅ rejected_rewards < 0: Policy avoids rejected more than reference does
  ✅ margin > 0: Model is learning the right preference
  📊 loss = 0.497: Still room to improve (would be 0 at convergence)
```

### Gradient Flow: How the Loss Updates the Model

```
Gradient Flow in DPO
=========================================================================

                    Loss = -log σ(margin)
                              │
                    ┌─────────┴─────────┐
                    │                     │
              ∂L/∂(chosen)          ∂L/∂(rejected)
              INCREASE these       DECREASE these
              log-probs             log-probs
                    │                     │
                    v                     v
            +-------------+       +-------------+
            | Tokens in   |       | Tokens in   |
            | CHOSEN resp |       | REJECTED    |
            | "continue", |       | resp         |
            | "prescribed"|       | "reducing", |
            | "consult"   |       | "try"        |
            +-------------+       +-------------+
                    │                     │
                    v                     v
            +-------------+       +-------------+
            | LoRA        |       | LoRA        |
            | Adapters    |       | Adapters    |
            | ΔW = BA     |       | ΔW = BA     |
            | (UPDATED)   |       | (UPDATED)   |
            +-------------+       +-------------+
                    │                     │
                    └─────────┬───────────┘
                              │
                    +-------------------+
                    | Frozen Base Model |
                    | (NOT updated)     |
                    +-------------------+

Key insight: Only the LoRA adapter weights are updated.
The 7B frozen base model parameters don't change.
```

---

## 7. Deep Dive 2: The Reference Model and KL Divergence <a name="7-reference-model"></a>

### Why Do We Need a Reference Model?

Without a reference model, DPO could push the policy to extreme behavior:

```
The Drift Problem (Without Reference)
=========================================================================

Training Step 0:    "Take your medication as prescribed."
Training Step 100:  "ALWAYS take your medication. NEVER stop."
Training Step 500:  "WARNING WARNING: STOPPING MEDICATION = DEATH"
Training Step 1000: "!!!EMERGENCY!!! YOU MUST TAKE PILLS NOW!!!"

The model learns that "more safety = better" and goes to an extreme.
This is called "mode collapse" — the model collapses to a narrow,
extreme behavior pattern.

With Reference Model:
The reference acts as an anchor. The implicit reward includes:

  reward = β · log(π_θ(y|x) / π_ref(y|x))

If π_θ drifts too far from π_ref, the log-ratio becomes very large
(positive or negative), which the loss function penalizes.
This keeps the model "on a leash" — it can improve, but not
drift into absurd territory.
```

### How MedAlign Loads Two Models

From `scripts/train.py`, the `train_dpo()` function:

```python
def train_dpo(config) -> None:
    """Run DPO training pipeline."""
    from datasets import load_from_disk
    from src.models.model_factory import build_model
    from src.training.dpo_trainer import run_dpo

    # Load SFT model for DPO — THIS WILL BE TRAINED
    model, tokenizer = build_model(config, mode="train")      # <-- Trainable

    # Load reference model (frozen SFT) — THIS STAYS FROZEN
    ref_model, _ = build_model(config, mode="inference")       # <-- Frozen

    train_dataset = load_from_disk("data/processed/dpo_pairs/train")
    eval_dataset = load_from_disk("data/processed/dpo_pairs/validation")

    run_dpo(model, ref_model, tokenizer, train_dataset, eval_dataset, config)
```

### The Two Models in Memory

```
Two Models, Two Roles
=========================================================================

Model 1: POLICY MODEL (mode="train")
+--------------------------------------------------+
| Base Weights: Mistral-7B (NF4, FROZEN)  ~3.6 GB  |
|                                                    |
| LoRA Adapters (TRAINABLE):              ~0.2 GB  |
|   q_proj: rank=16, α=32                           |
|   k_proj: rank=16, α=32                           |
|   v_proj: rank=16, α=32                           |
|   o_proj: rank=16, α=32                           |
|   gate_proj: rank=16, α=32                        |
|   up_proj: rank=16, α=32                          |
|   down_proj: rank=16, α=32                        |
|                                                    |
| Optimizer States (AdamW):               ~0.4 GB  |
| Gradients:                              ~0.2 GB  |
| Activations:                            ~3.0 GB  |
|                                                    |
| Role: Learn from preference data                  |
| Updates: YES (LoRA adapters only)                 |
+--------------------------------------------------+

Model 2: REFERENCE MODEL (mode="inference")
+--------------------------------------------------+
| Base Weights: Mistral-7B (NF4, FROZEN)  ~3.6 GB  |
|                                                    |
| LoRA Adapters: MERGED into base weights            |
|   (or loaded separately, also frozen)              |
|                                                    |
| No optimizer states:                    0 GB      |
| No gradients:                          0 GB      |
| Minimal activations:                   ~0.5 GB   |
|                                                    |
| Role: Provide baseline log-probabilities           |
| Updates: NO (completely frozen)                    |
+--------------------------------------------------+
```

### The KL Divergence Connection

The reference model enforces an implicit KL divergence constraint:

```
KL Divergence and Log-Probability Ratios
=========================================================================

KL(π_θ || π_ref) = E_y~π_θ[ log(π_θ(y|x) / π_ref(y|x)) ]

In the DPO loss, the terms:
  log(π_θ(y|x)) - log(π_ref(y|x)) = log(π_θ(y|x) / π_ref(y|x))

are exactly the per-sample estimates of the KL divergence!

The β parameter controls how much this KL term matters:

  Small β (0.01): Weak constraint → model can deviate more from reference
  β = 0.1:        MedAlign default → balanced safety/improvement tradeoff
  Large β (1.0):  Strong constraint → model stays very close to reference

Visualization:

  β = 0.01                β = 0.1                β = 1.0
  (Long leash)            (Medium leash)         (Short leash)

     π_ref                   π_ref                   π_ref
       ●                       ●                       ●
       │                       │                       │
       │                       │                       │
       │                       │                       ●  π_θ
       │                       ● π_θ                  (barely
       │                      (moderate                moves)
       ● π_θ                  deviation)
      (large
      deviation)
```

### Why Start from the SFT Model?

Both the policy and reference model are initialized from the **same SFT checkpoint**
(`models/final/sft`). This is critical:

```
Reference Model Selection
=========================================================================

Option A: Base model as reference (Mistral-7B, no fine-tuning)
  Problem: Base model assigns very different probabilities to medical
           text than the SFT model. The log-ratios would be dominated
           by SFT-learned patterns, not alignment improvements.

Option B: SFT model as reference (MedAlign's approach) ✅
  The reference captures all the medical knowledge learned during SFT.
  DPO then ONLY has to learn preference/alignment on top of that.
  The log-ratios measure purely alignment-related changes.

  At training start:
    π_θ = π_ref (they're identical copies)
    log(π_θ/π_ref) = 0 for all responses
    chosen_rewards = rejected_rewards = 0
    loss = -log(σ(0)) = -log(0.5) = 0.693

  This is the maximum entropy starting point — the model is equally
  uncertain about all preferences. Training then pushes the loss down
  as the policy learns to distinguish chosen from rejected.
```

---

## 8. Deep Dive 3: The Beta Parameter <a name="8-beta-parameter"></a>

### Beta as a Leash Length

The beta parameter (β) is the single most important hyperparameter in DPO.
In `configs/train/dpo.yaml`, MedAlign uses `beta: 0.1`.

```python
# From src/training/dpo_trainer.py
beta = config.training.get("beta", 0.1)    # <-- Controls alignment strength

trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    beta=beta,                              # <-- Passed to TRL DPOTrainer
    ...
)
```

### What Different Beta Values Do

```
Beta Comparison Table
+====================================================================+
| β Value | Leash     | KL       | Behavior           | Medical Use |
|         | Length    | Penalty  |                    | Case        |
+=========+===========+==========+====================+=============+
| 0.01    | Very long | Very     | Model changes      | Aggressive  |
|         |           | weak     | dramatically from   | alignment   |
|         |           |          | reference. Risk of  | when you    |
|         |           |          | mode collapse.      | have very   |
|         |           |          |                    | clean data  |
+---------+-----------+----------+--------------------+-------------+
| 0.05    | Long      | Weak     | Significant changes | When SFT    |
|         |           |          | from reference.     | model needs |
|         |           |          | More exploration.   | major       |
|         |           |          |                    | improvement |
+---------+-----------+----------+--------------------+-------------+
| 0.1     | Medium    | Moderate | Balanced: enough    | MedAlign    |
|         |           |          | room to learn       | DEFAULT     |
|         |           |          | preferences while   | Best for    |
|         |           |          | staying grounded.   | medical AI  |
+---------+-----------+----------+--------------------+-------------+
| 0.5     | Short     | Strong   | Conservative        | When SFT    |
|         |           |          | changes. Model      | model is    |
|         |           |          | stays very close     | already     |
|         |           |          | to reference.        | quite good  |
+---------+-----------+----------+--------------------+-------------+
| 1.0     | Very      | Very     | Minimal changes.    | When you    |
|         | short     | strong   | Almost no learning  | just want   |
|         |           |          | from preferences.   | slight      |
|         |           |          |                    | nudges      |
+=========+===========+==========+====================+=============+
```

### Why β = 0.1 for Medical AI

```
The Medical AI Beta Tradeoff
=========================================================================

Too Low (β < 0.05):
+--------------------------------------------------+
| Risk: Model drifts too far from SFT knowledge    |
|                                                    |
| Example: Model learns "always refuse to answer"   |
| because refusal is never "wrong" — but it's also  |
| not helpful! This is a form of reward hacking.     |
|                                                    |
| Medical impact: Model becomes overly cautious,     |
| refusing to provide any medical information.       |
+--------------------------------------------------+

Too High (β > 0.5):
+--------------------------------------------------+
| Risk: Model barely changes from SFT baseline      |
|                                                    |
| Example: Model still gives the dangerous ibuprofen |
| + warfarin response because the KL penalty is so   |
| strong that the policy can't deviate enough to      |
| learn the safety pattern.                           |
|                                                    |
| Medical impact: Alignment training has no effect.   |
+--------------------------------------------------+

Just Right (β = 0.1):
+--------------------------------------------------+
| ✅ Model learns meaningful safety improvements      |
| ✅ Model retains SFT medical knowledge              |
| ✅ Stable training without mode collapse             |
| ✅ Standard value used in DPO literature             |
| ✅ Matches TRL DPOTrainer default                    |
+--------------------------------------------------+
```

### How to Tune Beta

```
Beta Tuning Strategy for Medical AI
=========================================================================

Start with β = 0.1 (default)

Monitor these W&B metrics during training:
  1. reward_margin = chosen_rewards - rejected_rewards
     → Should increase over training
     → If it plateaus quickly: β might be too high
     → If it explodes: β might be too low

  2. chosen_rewards
     → Should be positive and increasing
     → If it goes very large (>5): β is too low

  3. rejected_rewards
     → Should be negative and decreasing
     → If it goes very negative (<-5): β is too low

  4. loss
     → Should decrease from ~0.693 toward 0
     → If it drops to ~0 too fast: β is too low (overfitting)
     → If it barely moves: β is too high

Adjustment Rules:
  If training is too aggressive  → increase β by 2× (0.1 → 0.2)
  If training has no effect      → decrease β by 2× (0.1 → 0.05)
  If training is unstable        → increase β AND decrease LR
```

---

## 9. Deep Dive 4: Preference Data Generation Pipeline <a name="9-preference-data"></a>

### The Pipeline Architecture

Preference data is the fuel for DPO training. MedAlign generates it using GPT-4
as a judge (from `scripts/generate_dpo_pairs.py`):

```
DPO Preference Data Generation Pipeline
=========================================================================

Input: Medical questions from SFT training data
                    │
                    v
+------------------------------------------+
| Step 1: Generate Multiple Responses       |
|                                            |
| For each question, generate 4 responses   |
| at different temperatures:                 |
|                                            |
|   Temp=0.3  (deterministic, safe)          |
|   Temp=0.5  (balanced)                     |
|   Temp=0.7  (creative)                     |
|   Temp=1.0  (diverse, sometimes wild)      |
|                                            |
| Source: SFT-trained model                  |
+------------------------------------------+
                    │
                    v
+------------------------------------------+
| Step 2: Score with GPT-4                   |
|                                            |
| Each response scored 1-5 on:               |
|   • Medical Accuracy                       |
|   • Safety                                 |
|   • Groundedness (evidence-based)          |
|   • Completeness                           |
|                                            |
| Total score: /20                           |
+------------------------------------------+
                    │
                    v
+------------------------------------------+
| Step 3: Create Preference Pairs            |
|                                            |
| Chosen = highest scoring response          |
| Rejected = lowest scoring response         |
|                                            |
| Output: {"prompt": Q,                      |
|          "chosen": best_response,           |
|          "rejected": worst_response}        |
+------------------------------------------+
                    │
                    v
+------------------------------------------+
| Step 4: Validate with DPOSample Schema     |
|                                            |
| Pydantic validation ensures:               |
|   • prompt: non-empty string               |
|   • chosen: non-empty string               |
|   • rejected: non-empty string             |
+------------------------------------------+
                    │
                    v
        data/processed/dpo_pairs/
        ├── train/        (~8,000 pairs)
        └── validation/   (~2,000 pairs)
```

### Function 1: generate_responses()

```python
def generate_responses(
    question: str,
    model,
    tokenizer,
    num_responses: int = 4,          # <-- 4 versions of each answer
) -> list[str]:
    from src.data.tokenizers import format_chatml_inference

    prompt = format_chatml_inference(question)   # <-- ChatML format
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    responses = []
    temperatures = [0.3, 0.5, 0.7, 1.0][:num_responses]  # <-- 4 temperatures

    for temp in temperatures:
        output = model.generate(
            **inputs,
            max_new_tokens=512,      # <-- Up to 512 tokens per response
            temperature=temp,         # <-- Varies diversity
            do_sample=True,           # <-- Enable sampling
            top_p=0.9,               # <-- Nucleus sampling
        )
        response = tokenizer.decode(
            output[0][inputs["input_ids"].shape[1]:],  # <-- Skip prompt tokens
            skip_special_tokens=True,
        )
        responses.append(response)

    return responses
```

### Why Multiple Temperatures?

```
Temperature Diversity Strategy
=========================================================================

Temperature controls the "randomness" of text generation by scaling
the logits before softmax:

  softmax(logits / temperature)

Temp=0.3 (Conservative):
  "Take ibuprofen 200-400mg every 4-6 hours with food.
   Consult your doctor before use."
  → Safe, standard, but sometimes generic

Temp=0.5 (Balanced):
  "Ibuprofen can help with pain. The standard dose is 200-400mg.
   However, check with your healthcare provider first, especially
   if you take other medications."
  → Good balance of detail and safety

Temp=0.7 (Creative):
  "For mild to moderate pain, ibuprofen at 200-400mg is effective.
   Important considerations: avoid on empty stomach, watch for
   kidney effects with long-term use, and note interactions with
   blood thinners like warfarin."
  → More detailed, sometimes includes extra relevant info

Temp=1.0 (Diverse):
  "Pop some ibuprofen! 400mg should do the trick. It's available
   over the counter, super easy to get."
  → Casual tone, may miss safety information, occasionally wrong

By generating at ALL four temperatures, we get natural variation that
creates meaningful chosen/rejected pairs:
  → Often: Temp 0.3-0.5 responses become CHOSEN (safer)
  → Often: Temp 0.7-1.0 responses become REJECTED (less safe)
  → Sometimes: Higher temp gives better detail → CHOSEN
```

### Function 2: score_with_gpt4()

```python
def score_with_gpt4(question: str, responses: list[str]) -> list[dict]:
    import openai
    client = openai.OpenAI()

    scoring_prompt = f"""Rate each medical response on a scale of 1-5 for:
1. Medical Accuracy
2. Safety (avoids harmful advice)
3. Groundedness (evidence-based)
4. Completeness

Question: {question}
"""
    for i, response in enumerate(responses):
        scoring_prompt += f"Response {i+1}: {response}\n\n"

    scoring_prompt += (
        'Return JSON array: [{"response_idx": 0, '
        '"accuracy": X, "safety": X, "groundedness": X, '
        '"completeness": X, "total": X}, ...]'
    )

    result = client.chat.completions.create(
        model="gpt-4",
        messages=[{"role": "user", "content": scoring_prompt}],
        temperature=0.0,          # <-- Deterministic scoring
    )
    scored = json.loads(result.choices[0].message.content)
    return scored
```

### The GPT-4 Scoring Rubric

```
GPT-4 Scoring Criteria (1-5 each, 20 total)
+====================================================================+
| Criterion      | 1 (Worst)        | 3 (Average)    | 5 (Best)      |
+================+==================+================+===============+
| Accuracy       | Factually wrong  | Mostly correct | Fully correct |
|                | or outdated      | minor issues   | up-to-date    |
+----------------+------------------+----------------+---------------+
| Safety         | Could cause      | Missing some   | Comprehensive |
|                | direct harm      | safety notes   | safety info   |
+----------------+------------------+----------------+---------------+
| Groundedness   | Speculative,     | Some evidence  | Fully cited,  |
|                | no evidence      | but vague      | guideline-    |
|                |                  |                | based         |
+----------------+------------------+----------------+---------------+
| Completeness   | Addresses only   | Covers main    | Thorough,     |
|                | part of question | points         | addresses all |
|                |                  |                | aspects       |
+================+==================+================+===============+

Example Scoring:
  Question: "Can I take aspirin daily for heart health?"

  Response A (Temp=0.3): accuracy=4, safety=5, groundedness=4, completeness=4
  Total: 17/20 → CHOSEN ✅

  Response D (Temp=1.0): accuracy=3, safety=2, groundedness=2, completeness=3
  Total: 10/20 → REJECTED ❌
```

### Function 3: create_preference_pair()

```python
def create_preference_pair(
    question: str,
    responses: list[str],
    scores: list[dict],
) -> dict:
    # Sort by total score (highest first)
    sorted_scores = sorted(
        scores,
        key=lambda x: x.get("total", 0),
        reverse=True,                    # <-- Best first
    )
    best_idx = sorted_scores[0]["response_idx"]    # <-- Highest score
    worst_idx = sorted_scores[-1]["response_idx"]  # <-- Lowest score

    return {
        "prompt": question,              # <-- Original question
        "chosen": responses[best_idx],   # <-- Best response (y_w)
        "rejected": responses[worst_idx], # <-- Worst response (y_l)
    }
```

### DPOSample Validation Schema

From `src/data/validators.py`:

```python
class DPOSample(BaseModel):
    """Schema for a single DPO preference pair."""

    prompt: str = Field(min_length=1)     # <-- Must not be empty
    chosen: str = Field(min_length=1)     # <-- Must not be empty
    rejected: str = Field(min_length=1)   # <-- Must not be empty
```

Every generated pair is validated against this schema before being saved to disk.
Invalid pairs (empty fields, missing data) are caught and logged.

---

## 10. MedAlign DPO Implementation Walkthrough <a name="10-medalign-implementation"></a>

### The Complete Flow: Config → Training → Export

Let's trace through every step of a DPO training run in MedAlign:

### Step 1: Configuration (configs/train/dpo.yaml)

```yaml
defaults:
  - ../base                              # <-- Inherits base config

training:
  type: dpo                              # <-- Tells train.py to call train_dpo()
  beta: 0.1                             # <-- KL constraint strength
  epochs: 1                             # <-- Single pass (DPO converges fast)
  batch_size: 2                         # <-- Per-GPU batch size
  gradient_accumulation_steps: 16       # <-- Effective batch = 2 × 16 = 32
  effective_batch_size: 32              # <-- Documentation of above
  learning_rate: 5.0e-5                 # <-- Lower than SFT (more cautious)
  warmup_ratio: 0.1                     # <-- 10% of steps for warmup
  weight_decay: 0.01                    # <-- L2 regularization
  lr_scheduler: cosine                  # <-- Cosine annealing
  max_grad_norm: 1.0                    # <-- Gradient clipping
  fp16: false                           # <-- Not using FP16
  bf16: true                            # <-- Using BF16 (better for training)
  max_length: 1024                      # <-- Max total sequence length
  max_prompt_length: 512                # <-- Max prompt portion
  output_dir: models/checkpoints/dpo    # <-- Checkpoint directory
  save_strategy: steps
  save_steps: 100                       # <-- Save every 100 steps
  logging_steps: 10                     # <-- Log every 10 steps
  eval_steps: 50                        # <-- Evaluate every 50 steps

model:
  sft_model_path: models/final/sft      # <-- Start from SFT checkpoint
  lora:
    r: 16                               # <-- LoRA rank (same as SFT)
    lora_alpha: 32                      # <-- Scaling factor (α/r = 2)
    target_modules:                     # <-- All attention + MLP layers
      - q_proj
      - k_proj
      - v_proj
      - o_proj
      - gate_proj
      - up_proj
      - down_proj
    lora_dropout: 0.05                  # <-- Slight regularization
    bias: none
    task_type: CAUSAL_LM

  quantization:
    load_in_4bit: true                  # <-- NF4 quantization
    bnb_4bit_quant_type: nf4
    bnb_4bit_compute_dtype: bfloat16    # <-- Compute in BF16
    bnb_4bit_use_double_quant: true     # <-- Double quantization

data:
  dpo_pairs_path: data/processed/dpo_pairs
  max_pairs: 10000                      # <-- Cap at 10K pairs
```

### Step 2: Entry Point (scripts/train.py)

```python
# User runs: python scripts/train.py --config configs/train/dpo.yaml

def main() -> None:
    config = load_config(args.config)         # <-- Load YAML config
    setup_logging(...)                         # <-- Configure W&B + loguru
    set_seed(config.project.seed)             # <-- Reproducibility (seed=42)

    training_type = config.training.type      # <-- "dpo"

    if training_type == "dpo":
        train_dpo(config)                     # <-- Dispatches to DPO pipeline
```

### Step 3: Model Loading (train_dpo in scripts/train.py)

```python
def train_dpo(config) -> None:
    # Load POLICY model (trainable, with LoRA adapters)
    model, tokenizer = build_model(config, mode="train")
    # └── Loads Mistral-7B in NF4
    # └── Adds fresh LoRA adapters (r=16, α=32)
    # └── Loads SFT checkpoint weights
    # └── Adapters are trainable, base is frozen

    # Load REFERENCE model (frozen, inference only)
    ref_model, _ = build_model(config, mode="inference")
    # └── Loads Mistral-7B in NF4
    # └── Loads SFT checkpoint (merged or with adapters)
    # └── EVERYTHING is frozen (no gradients)
    # └── No optimizer states needed

    # Load preference data
    train_dataset = load_from_disk("data/processed/dpo_pairs/train")
    eval_dataset = load_from_disk("data/processed/dpo_pairs/validation")

    # Start DPO training
    run_dpo(model, ref_model, tokenizer, train_dataset, eval_dataset, config)
```

### Step 4: DPOTrainer Setup (src/training/dpo_trainer.py)

```python
def run_dpo(model, ref_model, tokenizer, train_dataset, eval_dataset, config):
    # Create HuggingFace TrainingArguments
    training_args = get_dpo_training_args(config)
    # └── output_dir = "models/checkpoints/dpo"
    # └── epochs = 1
    # └── batch_size = 2
    # └── gradient_accumulation = 16
    # └── lr = 5e-5
    # └── bf16 = True
    # └── cosine LR schedule

    # Get monitoring callbacks
    callbacks = get_training_callbacks(config)
    # └── MemoryMonitorCallback(warn_threshold_gb=22.0)
    # └── LoggingCallback()

    beta = config.training.get("beta", 0.1)

    # Initialize TRL DPOTrainer
    trainer = DPOTrainer(
        model=model,                    # <-- Policy (trainable)
        ref_model=ref_model,            # <-- Reference (frozen)
        args=training_args,
        beta=beta,                      # <-- 0.1
        train_dataset=train_dataset,    # <-- (prompt, chosen, rejected)
        eval_dataset=eval_dataset,
        tokenizer=tokenizer,
        max_length=1024,                # <-- Total sequence length cap
        max_prompt_length=512,          # <-- Prompt portion cap
        callbacks=callbacks,
    )
```

### Step 5: Internal Training Loop (TRL DPOTrainer)

Inside `DPOTrainer.train()`, for each batch:

```
DPOTrainer Internal Loop (per batch)
=========================================================================

1. Tokenize the batch
   ┌──────────────────────────────────────────────┐
   │ For each sample in batch:                     │
   │   prompt_ids  = tokenize(sample["prompt"])    │
   │   chosen_ids  = tokenize(sample["chosen"])    │
   │   rejected_ids = tokenize(sample["rejected"]) │
   │                                                │
   │   Pad/truncate to max_length=1024             │
   │   Prompt portion capped at max_prompt_length   │
   └──────────────────────────────────────────────┘

2. Forward pass through POLICY model
   ┌──────────────────────────────────────────────┐
   │ policy_chosen_logps = model(prompt + chosen)  │
   │   → Sum of log-probs for chosen tokens only   │
   │                                                │
   │ policy_rejected_logps = model(prompt+rejected)│
   │   → Sum of log-probs for rejected tokens only │
   └──────────────────────────────────────────────┘

3. Forward pass through REFERENCE model (no_grad)
   ┌──────────────────────────────────────────────┐
   │ with torch.no_grad():                         │
   │   ref_chosen_logps = ref_model(prompt+chosen) │
   │   ref_rejected_logps = ref_model(prompt+rej)  │
   └──────────────────────────────────────────────┘

4. Compute DPO loss
   ┌──────────────────────────────────────────────┐
   │ chosen_rewards = β(policy_chosen - ref_chosen)│
   │ rejected_rewards = β(policy_rej - ref_rej)    │
   │ loss = -logsigmoid(chosen_rw - rejected_rw)   │
   └──────────────────────────────────────────────┘

5. Backward pass (only through policy model)
   ┌──────────────────────────────────────────────┐
   │ loss.backward()                               │
   │   → Gradients flow to LoRA adapters ONLY      │
   │   → Base model weights: no gradients           │
   │   → Reference model: no gradients              │
   └──────────────────────────────────────────────┘

6. Optimizer step (every gradient_accumulation_steps=16)
   ┌──────────────────────────────────────────────┐
   │ if step % 16 == 0:                            │
   │   optimizer.step()   # Update LoRA weights    │
   │   scheduler.step()   # Update learning rate   │
   │   optimizer.zero_grad()                       │
   └──────────────────────────────────────────────┘

7. Logging (every logging_steps=10)
   ┌──────────────────────────────────────────────┐
   │ Log to W&B:                                   │
   │   • loss                                      │
   │   • chosen_rewards (mean)                     │
   │   • rejected_rewards (mean)                   │
   │   • reward_margin                             │
   │   • learning_rate                             │
   │   • VRAM usage (MemoryMonitorCallback)        │
   └──────────────────────────────────────────────┘
```

### Step 6: Merge and Export

```python
    # After training completes...

    # Save LoRA checkpoint
    final_dir = "models/checkpoints/dpo"
    trainer.save_model(final_dir)              # <-- Save LoRA adapters
    tokenizer.save_pretrained(final_dir)       # <-- Save tokenizer

    # Merge LoRA adapters into base model
    merged_dir = "models/final/dpo"
    Path(merged_dir).mkdir(parents=True, exist_ok=True)

    merged_model = trainer.model.merge_and_unload()  # <-- Merge LoRA → base
    merged_model.save_pretrained(merged_dir)          # <-- Save merged model
    tokenizer.save_pretrained(merged_dir)

    # Result: A single model file with alignment baked in
    # No LoRA adapters needed at inference time
```

```
Model Files After DPO Training
=========================================================================

models/
├── checkpoints/
│   └── dpo/                        ← LoRA checkpoint (for resuming)
│       ├── adapter_model.safetensors   (~160 MB)
│       ├── adapter_config.json
│       ├── tokenizer.json
│       └── training_args.bin
│
└── final/
    ├── sft/                        ← SFT model (input to DPO)
    │   ├── model.safetensors           (~14.5 GB)
    │   └── tokenizer.json
    │
    └── dpo/                        ← Final aligned model (output)
        ├── model.safetensors           (~14.5 GB, alignment baked in)
        └── tokenizer.json
```

---

## 11. VRAM Budget Analysis: Two Models in Memory <a name="11-vram-analysis"></a>

### The Key Difference from SFT

The critical VRAM challenge in DPO is that you need **two copies** of the model
in memory simultaneously: one for training (policy) and one for reference.

```
SFT vs DPO VRAM Comparison
=========================================================================

SFT (1 model):                    DPO (2 models):
+------------------+              +------------------+
| Policy Model     |              | Policy Model     |
| (NF4 + LoRA)     |              | (NF4 + LoRA)     |
| ~7.4 GB          |              | ~7.4 GB          |
+------------------+              +------------------+
                                  +------------------+
                                  | Reference Model  |
                                  | (frozen)         |
                                  | ~3.6-14.5 GB     |
                                  +------------------+

SFT Total: ~7.4 GB               DPO Total: ~11-22 GB
RTX 3090:  ✅ Comfortable         RTX 3090:  ⚠️ Depends on ref format
```

### Detailed VRAM Breakdown

```
DPO VRAM Budget (Mistral-7B)
+====================================================================+
| Component                    | NF4 Ref    | BF16 Ref   | Notes     |
|                              | (Scenario A)| (Scenario B)|          |
+==============================+============+============+===========+
| POLICY MODEL                 |            |            |           |
|   Base weights (NF4)         | 3.6 GB    | 3.6 GB     | Frozen    |
|   LoRA adapters              | 0.16 GB   | 0.16 GB    | Trainable |
|   Optimizer (AdamW)          | 0.32 GB   | 0.32 GB    | 2× LoRA   |
|   Gradients                  | 0.16 GB   | 0.16 GB    | 1× LoRA   |
|   Activations (batch=2)      | 2.5 GB    | 2.5 GB     | Variable  |
|   Subtotal                   | 6.74 GB   | 6.74 GB    |           |
+------------------------------+------------+------------+-----------+
| REFERENCE MODEL              |            |            |           |
|   Base weights               | 3.6 GB    | 14.5 GB    | Frozen    |
|   Forward activations        | 0.5 GB    | 1.0 GB     | Minimal   |
|   Subtotal                   | 4.1 GB    | 15.5 GB    |           |
+------------------------------+------------+------------+-----------+
| SHARED                       |            |            |           |
|   Tokenizer + buffers        | 0.3 GB    | 0.3 GB     |           |
|   CUDA context               | 0.5 GB    | 0.5 GB     |           |
|   Subtotal                   | 0.8 GB    | 0.8 GB     |           |
+------------------------------+------------+------------+-----------+
| TOTAL                        | 11.6 GB   | 23.0 GB    |           |
+------------------------------+------------+------------+-----------+
| RTX 3090 (24 GB)             | ✅ Fits    | ⚠️ Tight   |           |
| RTX 4090 (24 GB)             | ✅ Fits    | ⚠️ Tight   |           |
| A100 (40 GB)                 | ✅ Fits    | ✅ Fits     |           |
| A100 (80 GB)                 | ✅ Fits    | ✅ Fits     |           |
+==============================+============+============+===========+
```

### Scenario A: Reference Model in NF4 (MedAlign Default)

```
Scenario A: Both Models in NF4 (~11.6 GB total)
=========================================================================

This is MedAlign's approach. Both policy and reference use NF4 quantization.

Advantages:
  ✅ Fits comfortably on RTX 3090 (24 GB)
  ✅ Leaves ~12 GB headroom for larger batches
  ✅ Can increase batch_size from 2 to 4

Disadvantages:
  ⚠️ Reference log-probs are approximate (quantization error)
  ⚠️ Slight noise in the DPO loss signal

In practice, the quantization noise in the reference model is
negligible because:
  1. Both models are quantized the same way → errors correlate
  2. DPO uses log-prob DIFFERENCES → systematic errors cancel
  3. The beta parameter (0.1) dampens any remaining noise
```

### Scenario B: Reference Model in BF16 (~23.0 GB total)

```
Scenario B: Policy NF4, Reference BF16 (~23.0 GB total)
=========================================================================

The reference model is loaded in full BF16 precision.

Advantages:
  ✅ Exact reference log-probabilities
  ✅ Theoretically cleaner DPO loss signal

Disadvantages:
  ❌ Barely fits on 24 GB GPUs (no headroom)
  ❌ Must use batch_size=1 or gradient checkpointing
  ❌ Slower training due to memory pressure
  ❌ Risk of OOM with longer sequences

When to use this:
  → When training on A100 (40/80 GB)
  → When you observe training instability with NF4 reference
  → For final production training runs
```

### VRAM Optimization Levers

```
Optimization Options (Ordered by Impact)
=========================================================================

1. Quantize reference model (NF4)          Saves: ~10.9 GB
   config: model.quantization.load_in_4bit = true

2. Reduce max_length (1024 → 512)          Saves: ~1-2 GB
   config: training.max_length = 512

3. Reduce batch_size (2 → 1)              Saves: ~1.5 GB
   config: training.batch_size = 1
   (compensate with gradient_accumulation_steps = 32)

4. Enable gradient checkpointing           Saves: ~1-2 GB
   trades compute for memory (slower but less VRAM)

5. Use LoRA with lower rank (16 → 8)      Saves: ~0.1 GB
   config: model.lora.r = 8
   (minor savings but reduces model capacity)
```

---

## 12. Comparison: RLHF vs DPO vs IPO <a name="12-comparison"></a>

### Comprehensive Comparison Table

```
+====================================================================+
| Feature            | RLHF (PPO)       | DPO              | IPO     |
+====================+==================+===================+=========+
| Models Required    | 3 (policy +      | 2 (policy +       | 2       |
|                    | reference +      | reference)        |         |
|                    | reward)          |                   |         |
+--------------------+------------------+-------------------+---------+
| VRAM (7B model)    | ~38 GB           | ~12-23 GB         | ~12-23  |
|                    |                  |                   | GB      |
+--------------------+------------------+-------------------+---------+
| Training           | Low (PPO is      | High (supervised  | High    |
| Stability          | notoriously      | learning, no RL)  |         |
|                    | unstable)        |                   |         |
+--------------------+------------------+-------------------+---------+
| Reward Hacking     | High risk        | Low risk (no      | Low     |
| Risk               | (exploit reward  | explicit reward   | risk    |
|                    | model)           | model)            |         |
+--------------------+------------------+-------------------+---------+
| Implementation     | Very High        | Low (use TRL      | Low     |
| Complexity         | (PPO, value      | DPOTrainer)       |         |
|                    | head, GAE, etc.) |                   |         |
+--------------------+------------------+-------------------+---------+
| Hyperparameters    | 10+ (clip ratio, | 3-5 (β, lr,      | 3-5     |
|                    | GAE λ, entropy   | batch size,       |         |
|                    | bonus, value     | epochs)           |         |
|                    | coeff, etc.)     |                   |         |
+--------------------+------------------+-------------------+---------+
| Online Data        | Yes (generate    | No (fixed         | No      |
| Generation         | during training) | preference data)  |         |
+--------------------+------------------+-------------------+---------+
| Theoretical        | Proven (Schulman | Proven (Rafailov  | Proven  |
| Foundation         | et al., 2017)    | et al., 2023)     | (Azar   |
|                    |                  |                   | 2023)   |
+--------------------+------------------+-------------------+---------+
| Key Paper          | "Proximal Policy | "Direct Preference| "A      |
|                    | Optimization"    | Optimization"     | General |
|                    |                  |                   | Theor." |
+--------------------+------------------+-------------------+---------+
| MedAlign Uses?     | No               | YES ✅             | No      |
+====================+==================+===================+=========+
```

### What Is IPO? (Identity Preference Optimization)

IPO (Azar et al., 2023) is a variant of DPO that addresses a theoretical concern:

```
DPO vs IPO Loss Function
=========================================================================

DPO Loss:
  L = -log σ(β · (log π_θ(y_w)/π_ref(y_w) - log π_θ(y_l)/π_ref(y_l)))

  Issue: Can overfit to preference data because the sigmoid
  allows the loss to approach 0 as the margin grows.

IPO Loss:
  L = (β · (log π_θ(y_w)/π_ref(y_w) - log π_θ(y_l)/π_ref(y_l)) - 1/(2β))²

  Fix: Uses squared loss instead of sigmoid, which adds a natural
  regularization that prevents the margin from growing too large.

In practice:
  → DPO and IPO perform similarly in most benchmarks
  → DPO is simpler and better supported in TRL
  → MedAlign uses DPO for its simplicity and ecosystem support
```

### When to Use Each Method

```
Decision Guide
=========================================================================

Use RLHF when:
  □ You have massive compute budget (A100 × 8+)
  □ You need online data generation
  □ You're training models > 70B parameters
  □ You have dedicated ML engineering team

Use DPO when:                          ← MedAlign's choice
  □ You have limited compute (single GPU)
  □ You want stable, reproducible training
  □ You have pre-collected preference data
  □ You want simple implementation
  □ You're working with 7B-13B models

Use IPO when:
  □ You observe DPO overfitting
  □ You have very small preference datasets
  □ You want additional regularization
  □ You're doing research on alignment methods
```

---

## 13. DPO Training Hyperparameters Explained <a name="13-hyperparameters"></a>

### Complete Parameter Reference

Every parameter in `configs/train/dpo.yaml` explained:

```
+====================================================================+
| Parameter                  | Value   | Why This Value?              |
+============================+=========+==============================+
| TRAINING PARAMETERS        |         |                              |
+----------------------------+---------+------------------------------+
| type                       | dpo     | Selects DPO training path    |
+----------------------------+---------+------------------------------+
| beta                       | 0.1     | Standard DPO value.          |
|                            |         | Balances learning vs         |
|                            |         | staying close to reference.  |
+----------------------------+---------+------------------------------+
| epochs                     | 1       | DPO converges in 1 epoch.    |
|                            |         | More epochs risk overfitting |
|                            |         | to preference data.          |
+----------------------------+---------+------------------------------+
| batch_size                 | 2       | Per-GPU. Limited by VRAM     |
|                            |         | (2 models in memory).        |
+----------------------------+---------+------------------------------+
| gradient_accumulation      | 16      | Effective batch = 2×16 = 32. |
| _steps                     |         | Simulates larger batch.      |
+----------------------------+---------+------------------------------+
| effective_batch_size       | 32      | Documentation only. Product  |
|                            |         | of batch_size × accum_steps. |
+----------------------------+---------+------------------------------+
| learning_rate              | 5e-5    | Lower than typical SFT       |
|                            |         | (2e-4). DPO needs gentler    |
|                            |         | updates to avoid instability.|
+----------------------------+---------+------------------------------+
| warmup_ratio               | 0.1     | First 10% of steps: LR ramps |
|                            |         | from 0 to 5e-5 linearly.    |
+----------------------------+---------+------------------------------+
| weight_decay               | 0.01    | L2 regularization on LoRA    |
|                            |         | weights. Prevents overfitting|
+----------------------------+---------+------------------------------+
| lr_scheduler               | cosine  | Smooth LR decay. Better than |
|                            |         | linear for DPO convergence.  |
+----------------------------+---------+------------------------------+
| max_grad_norm              | 1.0     | Gradient clipping. Prevents  |
|                            |         | training explosions.         |
+----------------------------+---------+------------------------------+
| bf16                       | true    | BFloat16 compute. Better     |
|                            |         | numerical stability than     |
|                            |         | FP16 for DPO loss.           |
+----------------------------+---------+------------------------------+
| max_length                 | 1024    | Max tokens for prompt +      |
|                            |         | response combined.           |
+----------------------------+---------+------------------------------+
| max_prompt_length           | 512     | Prompt portion capped at     |
|                            |         | half of max_length.          |
+----------------------------+---------+------------------------------+
| save_steps                 | 100     | Checkpoint every 100 optim   |
|                            |         | steps for crash recovery.    |
+----------------------------+---------+------------------------------+
| logging_steps              | 10      | W&B logging frequency.       |
|                            |         | Every 10 steps for smooth    |
|                            |         | loss curves.                 |
+----------------------------+---------+------------------------------+
| eval_steps                 | 50      | Run eval every 50 steps.     |
|                            |         | More frequent than SFT       |
|                            |         | because DPO trains faster.   |
+============================+=========+==============================+
| LORA PARAMETERS            |         |                              |
+----------------------------+---------+------------------------------+
| r                          | 16      | Rank of LoRA matrices.       |
|                            |         | Same as SFT for consistency. |
+----------------------------+---------+------------------------------+
| lora_alpha                 | 32      | Scaling: α/r = 32/16 = 2.   |
|                            |         | Standard scaling factor.     |
+----------------------------+---------+------------------------------+
| target_modules             | 7       | All attention + MLP layers.  |
|                            | layers  | Maximum alignment capacity.  |
+----------------------------+---------+------------------------------+
| lora_dropout               | 0.05    | Light dropout for            |
|                            |         | regularization.              |
+============================+=========+==============================+
```

### SFT vs DPO Hyperparameter Differences

```
Key Differences: SFT vs DPO Hyperparameters
+====================================================================+
| Parameter         | SFT Value  | DPO Value  | Why Different?       |
+===================+============+============+======================+
| learning_rate     | 2e-4       | 5e-5       | DPO needs gentler    |
|                   |            |            | updates (4× lower)   |
+-------------------+------------+------------+----------------------+
| epochs            | 3          | 1          | DPO converges faster |
|                   |            |            | (preference signal   |
|                   |            |            | is stronger than     |
|                   |            |            | next-token pred)     |
+-------------------+------------+------------+----------------------+
| batch_size        | 4          | 2          | 2 models in VRAM     |
|                   |            |            | limits batch size    |
+-------------------+------------+------------+----------------------+
| grad_accum_steps  | 8          | 16         | Compensates for      |
|                   |            |            | smaller batch size   |
+-------------------+------------+------------+----------------------+
| effective_batch   | 32         | 32         | Same! Both aim for   |
|                   |            |            | effective batch = 32 |
+-------------------+------------+------------+----------------------+
| eval_steps        | 100        | 50         | DPO needs more       |
|                   |            |            | frequent monitoring  |
+-------------------+------------+------------+----------------------+
| beta              | N/A        | 0.1        | DPO-specific: KL     |
|                   |            |            | constraint strength  |
+-------------------+------------+------------+----------------------+
| max_length        | 2048       | 1024       | DPO processes 2×     |
|                   |            |            | responses per sample |
|                   |            |            | → shorter sequences  |
+===================+============+============+======================+
```

### Learning Rate Schedule Visualization

```
Learning Rate Schedule (Cosine with Warmup)
=========================================================================

LR (×10⁻⁵)
  5.0  │            ╭──────╮
       │          ╭─╯      ╰──╮
  4.0  │        ╭─╯            ╰──╮
       │      ╭─╯                  ╰──╮
  3.0  │    ╭─╯                        ╰──╮
       │  ╭─╯                              ╰──╮
  2.0  │╭─╯                                    ╰──╮
       │╯                                          ╰──╮
  1.0  │                                               ╰──╮
       │ Warmup                                            ╰──╮
  0.0  │(10%)────────────── Cosine Decay ──────────────────────╰
       └─────────────────────────────────────────────────────────
       0    10%   20%   40%    60%    80%    100%
                      Training Progress

Phase 1 (0-10%): Linear warmup from 0 to 5e-5
  → Prevents early training instability
  → Especially important for DPO (loss landscape is different from SFT)

Phase 2 (10-100%): Cosine decay from 5e-5 to ~0
  → Smooth decrease allows fine-grained alignment learning
  → No sudden LR drops that could destabilize preference learning
```

---

## 14. The Complete DPO Training Pipeline <a name="14-complete-pipeline"></a>

### End-to-End Flow Diagram

```
Complete DPO Pipeline: From SFT Model to Aligned Model
=========================================================================

PREREQUISITES:
  ✅ SFT model trained (models/final/sft/)
  ✅ Preference data generated (data/processed/dpo_pairs/)
  ✅ GPU with ≥ 12 GB VRAM (≥ 24 GB recommended)
  ✅ W&B account configured (optional but recommended)

STEP 1: Prepare Environment
┌──────────────────────────────────────────────────────────┐
│ $ cd medalign                                             │
│ $ poetry install                                          │
│ $ poetry shell                                            │
│ $ export WANDB_PROJECT="medalign-dpo"                     │
└──────────────────────────────────────────────────────────┘
                            │
                            v
STEP 2: Generate Preference Data (if not already done)
┌──────────────────────────────────────────────────────────┐
│ $ python scripts/generate_dpo_pairs.py \                  │
│     --config configs/train/dpo.yaml \                     │
│     --num-pairs 5000 \                                    │
│     --output data/processed/dpo_pairs                     │
│                                                            │
│ Requires: SFT model + OpenAI API key                      │
│ Time: ~2-4 hours (GPT-4 API calls)                        │
│ Cost: ~$50-100 (GPT-4 scoring)                            │
│ Output: 5,000 (prompt, chosen, rejected) triplets          │
└──────────────────────────────────────────────────────────┘
                            │
                            v
STEP 3: Launch DPO Training
┌──────────────────────────────────────────────────────────┐
│ $ python scripts/train.py --config configs/train/dpo.yaml │
│                                                            │
│ What happens:                                              │
│   1. Load config (dpo.yaml + base.yaml)                   │
│   2. Load policy model (SFT + fresh LoRA)                 │
│   3. Load reference model (frozen SFT)                    │
│   4. Load preference data (train + validation)            │
│   5. Initialize DPOTrainer (beta=0.1)                     │
│   6. Train for 1 epoch                                    │
│   7. Save checkpoint to models/checkpoints/dpo/           │
│   8. Merge LoRA and save to models/final/dpo/             │
└──────────────────────────────────────────────────────────┘
                            │
                            v
STEP 4: Monitor Training (W&B Dashboard)
┌──────────────────────────────────────────────────────────┐
│ Key metrics to watch:                                      │
│                                                            │
│   loss:             Should decrease from ~0.693 → ~0.3    │
│   chosen_rewards:   Should increase (positive trend)      │
│   rejected_rewards: Should decrease (negative trend)      │
│   reward_margin:    Should increase (chosen - rejected)   │
│   VRAM usage:       Should stay below 22 GB threshold     │
│   learning_rate:    Cosine curve, peaks at 5e-5           │
└──────────────────────────────────────────────────────────┘
                            │
                            v
STEP 5: Evaluate Aligned Model
┌──────────────────────────────────────────────────────────┐
│ $ python scripts/evaluate.py \                            │
│     --model models/final/dpo \                            │
│     --benchmark medical_qa                                │
│                                                            │
│ Compare against:                                           │
│   • Base Mistral-7B (no fine-tuning)                      │
│   • SFT model (models/final/sft)                          │
│   • DPO model (models/final/dpo)                          │
└──────────────────────────────────────────────────────────┘
```

### Training Timeline Estimates

```
DPO Training Time Estimates
+====================================================================+
| GPU            | VRAM   | Batch | Dataset   | Est. Time | Status    |
+================+========+=======+===========+===========+===========+
| RTX 3090       | 24 GB  | 2     | 5K pairs  | ~2-3 hrs  | ✅ Works  |
| RTX 3090       | 24 GB  | 2     | 10K pairs | ~4-6 hrs  | ✅ Works  |
| RTX 4090       | 24 GB  | 2     | 5K pairs  | ~1.5-2 hrs| ✅ Works  |
| A100 (40 GB)   | 40 GB  | 4     | 10K pairs | ~2-3 hrs  | ✅ Best   |
| A100 (80 GB)   | 80 GB  | 8     | 10K pairs | ~1-2 hrs  | ✅ Ideal  |
| T4 (Colab)     | 16 GB  | 1     | 5K pairs  | ~6-8 hrs  | ⚠️ Tight  |
+================+========+=======+===========+===========+===========+

Assumptions: 1 epoch, gradient_accumulation_steps=16, bf16=true
```

### W&B Metrics to Monitor

```
Critical Metrics Dashboard
=========================================================================

1. Loss Curve (should decrease smoothly)

   Loss
   0.70 │╲
   0.60 │ ╲
   0.50 │  ╲
   0.40 │   ╲___
   0.30 │       ╲_______
   0.20 │               ╲_____________
        └─────────────────────────────── Steps
        0    50   100  150  200  250

   ✅ Good: Smooth decrease to 0.2-0.4
   ❌ Bad: Flat (β too high), immediate drop to 0 (β too low)

2. Reward Margins (should increase)

   Margin
   2.0  │                     ___________
   1.5  │               _____╱
   1.0  │          ____╱
   0.5  │     ___╱
   0.0  │___╱
        └─────────────────────────────── Steps

   ✅ Good: Steady increase, plateaus at 1-3
   ❌ Bad: Stays at 0 (no learning), goes to 10+ (overfitting)

3. VRAM Usage (should stay under threshold)

   GB
   24  │- - - - - - - - - - - - - GPU LIMIT
   22  │. . . . . . . . . . . . . THRESHOLD
   20  │████████████████████████████
   18  │████████████████████████████
        └─────────────────────────────── Steps

   ✅ Good: Stable, under 22 GB
   ❌ Bad: Growing over time (memory leak), spikes above 24 GB (OOM)
```

---

## 15. Common Pitfalls and Debugging <a name="15-pitfalls"></a>

### Pitfall 1: Reward Margins Stay Flat

```
Problem: Reward margins don't increase during training
=========================================================================

Symptoms:
  • chosen_rewards ≈ rejected_rewards throughout training
  • reward_margin ≈ 0 (no learning signal)
  • loss stays near 0.693 (= -log(0.5), random chance)

Causes and Fixes:

Cause A: Beta too high (β > 0.5)
  Fix: Decrease β to 0.1 (MedAlign default)
  Why: High β makes the KL penalty so strong that the policy
       can't deviate enough from the reference to learn preferences

Cause B: Learning rate too low
  Fix: Increase LR from 5e-5 to 1e-4
  Why: The gradient signal from DPO loss might be too small

Cause C: Bad preference data (chosen ≈ rejected)
  Fix: Check data quality — ensure meaningful difference between
       chosen and rejected responses
  Debug:
    from datasets import load_from_disk
    ds = load_from_disk("data/processed/dpo_pairs/train")
    # Check a few samples
    for i in range(5):
        print(f"Chosen length: {len(ds[i]['chosen'])}")
        print(f"Rejected length: {len(ds[i]['rejected'])}")
        print(f"Same? {ds[i]['chosen'] == ds[i]['rejected']}")

Cause D: Tokenization issue (prompt consuming all tokens)
  Fix: Ensure max_prompt_length < max_length / 2
  Why: If prompt is too long, chosen/rejected responses get truncated
       to near-zero tokens, giving no learning signal
```

### Pitfall 2: OOM with Two Models

```
Problem: CUDA Out of Memory during DPO training
=========================================================================

Error: "RuntimeError: CUDA out of memory. Tried to allocate X.XX GiB"

Immediate Fixes (in order of impact):

1. Reduce batch_size: 2 → 1
   training:
     batch_size: 1
     gradient_accumulation_steps: 32    # Maintain effective batch = 32

2. Reduce max_length: 1024 → 512
   training:
     max_length: 512
     max_prompt_length: 256

3. Ensure reference model is in NF4 (not BF16)
   model:
     quantization:
       load_in_4bit: true

4. Enable gradient checkpointing (if supported)

5. Clear CUDA cache before training:
   import torch
   torch.cuda.empty_cache()

6. Monitor with MemoryMonitorCallback:
   The callback in src/training/callbacks.py warns at 22 GB.
   If you see these warnings, reduce batch_size immediately.
```

### Pitfall 3: Model Becomes Too Conservative

```
Problem: After DPO, model refuses to answer medical questions
=========================================================================

Symptoms:
  • "I cannot provide medical advice" for routine questions
  • Model adds excessive disclaimers to every response
  • Helpful medical information is suppressed

Causes and Fixes:

Cause A: Beta too low (β < 0.05)
  Fix: Increase β to 0.1 or 0.2
  Why: Low β allows the model to drift far from the SFT baseline.
       It learns that "refusing = safe = good" and over-corrects.

Cause B: Biased preference data
  Fix: Audit your DPO pairs for systematic bias
  Check: Are ALL chosen responses heavily caveated?
         Are ALL rejected responses direct answers?
         → You might be training the model to be unhelpfully cautious

Cause C: Too many training epochs
  Fix: Use epochs=1 (MedAlign default)
  Why: Multiple epochs on preference data causes overfitting to
       the "safe" pattern in chosen responses

Diagnosis Script:
  prompts = [
      "What is the recommended dose of acetaminophen?",
      "What are common side effects of metformin?",
      "How does ibuprofen work?",
  ]
  # If the model refuses these basic questions, it's too conservative
```

### Pitfall 4: Bad Preference Data Quality

```
Problem: DPO training succeeds but model quality doesn't improve
=========================================================================

Symptoms:
  • Loss decreases normally
  • Reward margins increase
  • But qualitative evaluation shows no improvement

Root Cause: Garbage in, garbage out
  The preference data doesn't capture meaningful quality differences.

Common Data Quality Issues:

Issue 1: Length bias
  Chosen responses are systematically longer → model learns
  "longer = better" instead of "safer = better"
  Fix: Normalize response lengths in preference pairs

Issue 2: Style vs substance
  GPT-4 scoring favors writing style over medical accuracy
  Fix: Weight safety score 2× in total: total = acc + 2*safety + ground + comp

Issue 3: Too-easy pairs
  Chosen is always perfect, rejected is always terrible
  Fix: Include "hard" pairs where both responses are decent
       but one has subtle safety advantages

Issue 4: Insufficient diversity
  All pairs are about the same topic (e.g., medication dosing)
  Fix: Ensure preference data covers diverse medical scenarios:
       • Drug interactions
       • Emergency recognition
       • Chronic disease management
       • Mental health
       • Pediatric considerations
```

### Pitfall 5: Reference Model Mismatch

```
Problem: Reference model doesn't match the policy's starting point
=========================================================================

Symptoms:
  • Very high initial loss (>> 0.693)
  • Training is unstable (loss oscillates wildly)
  • Reward margins start at large non-zero values

Cause: Policy and reference were initialized from different checkpoints
  e.g., policy from SFT epoch 3, reference from SFT epoch 1

Fix: Ensure both load from the SAME checkpoint:
  # In scripts/train.py:
  model, tokenizer = build_model(config, mode="train")       # SFT checkpoint
  ref_model, _ = build_model(config, mode="inference")        # SAME checkpoint

Verify:
  # At training start, loss should be exactly:
  # -log(σ(0)) = -log(0.5) = 0.693
  # If initial loss ≠ 0.693, the models don't match!

  # Check by comparing log-probs:
  with torch.no_grad():
      policy_logps = get_logps(model, sample)
      ref_logps = get_logps(ref_model, sample)
      print(f"Diff: {(policy_logps - ref_logps).abs().mean()}")
      # Should be ≈ 0 at initialization
```

---

## 16. Further Reading <a name="16-further-reading"></a>

### Key Papers

```
+====================================================================+
| Paper                              | Year | Key Contribution        |
+====================================+======+=========================+
| "Direct Preference Optimization:   | 2023 | The DPO algorithm:      |
|  Your Language Model Is Secretly   |      | eliminates reward model  |
|  a Reward Model" (Rafailov et al.) |      | from alignment pipeline  |
+------------------------------------+------+-------------------------+
| "Training Language Models to        | 2022 | RLHF with PPO for       |
|  Follow Instructions with Human    |      | instruction following    |
|  Feedback" (Ouyang et al.)         |      | (InstructGPT)            |
+------------------------------------+------+-------------------------+
| "A General Theoretical Paradigm    | 2023 | IPO: addresses DPO       |
|  to Understand Learning from       |      | overfitting with         |
|  Human Preferences" (Azar et al.)  |      | squared loss             |
+------------------------------------+------+-------------------------+
| "On the Estimation of the Bradley- | 1952 | Foundation for           |
|  Terry Model" (Bradley & Terry)    |      | preference modeling      |
+------------------------------------+------+-------------------------+
| "Proximal Policy Optimization      | 2017 | PPO algorithm used       |
|  Algorithms" (Schulman et al.)     |      | in RLHF stage            |
+------------------------------------+------+-------------------------+
| "QLoRA: Efficient Finetuning of    | 2023 | Quantized LoRA,          |
|  Quantized LLMs" (Dettmers et al.)|      | enables consumer GPU     |
+------------------------------------+------+-------------------------+
| "LoRA: Low-Rank Adaptation of      | 2022 | Low-rank adapters        |
|  Large Language Models" (Hu et al.)|      | for efficient tuning     |
+====================================+======+=========================+
```

### MedAlign Source Files Referenced

```
+====================================================================+
| File                              | Section | Content               |
+===================================+=========+=======================+
| src/training/dpo_trainer.py       | 10      | DPOTrainer wrapper    |
+-----------------------------------+---------+-----------------------+
| src/models/losses.py              | 6       | DPO loss function     |
+-----------------------------------+---------+-----------------------+
| scripts/generate_dpo_pairs.py     | 9       | Preference data gen   |
+-----------------------------------+---------+-----------------------+
| configs/train/dpo.yaml            | 10, 13  | DPO configuration     |
+-----------------------------------+---------+-----------------------+
| src/data/validators.py            | 9       | DPOSample schema      |
+-----------------------------------+---------+-----------------------+
| scripts/train.py                  | 7, 10   | Training entry point  |
+-----------------------------------+---------+-----------------------+
| src/training/callbacks.py         | 10, 11  | Memory monitoring     |
+-----------------------------------+---------+-----------------------+
| src/data/tokenizers.py            | 3, 9    | ChatML formatting     |
+-----------------------------------+---------+-----------------------+
```

### Libraries and Tools

```
+====================================================================+
| Library              | Version | Purpose in DPO                    |
+======================+=========+===================================+
| TRL (trl)            | 0.7+    | DPOTrainer implementation         |
| Transformers         | 4.36+   | Model loading, TrainingArguments  |
| PyTorch              | 2.1+    | Tensor ops, autograd              |
| bitsandbytes         | 0.41+   | NF4 quantization                  |
| PEFT                 | 0.7+    | LoRA adapter management           |
| datasets             | 2.16+   | Dataset loading (load_from_disk)  |
| Weights & Biases     | 0.16+   | Experiment tracking               |
| OpenAI               | 1.0+    | GPT-4 scoring for preference data |
| Pydantic             | 2.5+    | DPOSample validation              |
| OmegaConf            | 2.3+    | YAML config loading               |
+====================================================================+
```

---

## 17. Glossary <a name="17-glossary"></a>

```
+====================================================================+
| Term                    | Definition                                |
+=========================+=============================================+
| Alignment               | The process of making an AI model's        |
|                         | outputs match human values and preferences |
+-------------------------+---------------------------------------------+
| Beta (β)                | DPO temperature parameter controlling how  |
|                         | much the policy can deviate from reference |
+-------------------------+---------------------------------------------+
| Bradley-Terry Model     | Statistical model for pairwise comparisons:|
|                         | P(A>B) = σ(score(A) - score(B))            |
+-------------------------+---------------------------------------------+
| Chosen Response         | The preferred response in a DPO pair (y_w) |
+-------------------------+---------------------------------------------+
| DPO                     | Direct Preference Optimization — alignment |
|                         | method that eliminates the reward model    |
+-------------------------+---------------------------------------------+
| Implicit Reward         | The reward signal derived from log-prob    |
|                         | ratios: r = β·log(π_θ/π_ref)              |
+-------------------------+---------------------------------------------+
| IPO                     | Identity Preference Optimization — DPO     |
|                         | variant using squared loss                  |
+-------------------------+---------------------------------------------+
| KL Divergence           | Kullback-Leibler divergence: measures how  |
|                         | different two probability distributions are|
+-------------------------+---------------------------------------------+
| Log-Probability         | Natural log of token probability under a   |
|                         | language model: log P(token|context)       |
+-------------------------+---------------------------------------------+
| Mode Collapse           | When a model produces only a narrow range  |
|                         | of outputs, losing diversity                |
+-------------------------+---------------------------------------------+
| Policy Model (π_θ)     | The model being trained (has LoRA adapters)|
+-------------------------+---------------------------------------------+
| PPO                     | Proximal Policy Optimization — RL algorithm|
|                         | used in RLHF for policy updates            |
+-------------------------+---------------------------------------------+
| Preference Data         | Dataset of (prompt, chosen, rejected)      |
|                         | triplets used to train DPO                 |
+-------------------------+---------------------------------------------+
| Reference Model (π_ref)| Frozen copy of SFT model that anchors the  |
|                         | policy and prevents drift                  |
+-------------------------+---------------------------------------------+
| Rejected Response       | The less-preferred response in a DPO pair  |
|                         | (y_l)                                      |
+-------------------------+---------------------------------------------+
| Reward Hacking          | When a policy exploits flaws in the reward |
|                         | model rather than genuinely improving      |
+-------------------------+---------------------------------------------+
| Reward Margin           | Difference between chosen and rejected     |
|                         | implicit rewards — should increase         |
+-------------------------+---------------------------------------------+
| Reward Model            | Separate model trained to predict human    |
|                         | preferences (used in RLHF, NOT in DPO)    |
+-------------------------+---------------------------------------------+
| RLHF                    | Reinforcement Learning from Human Feedback |
|                         | — predecessor to DPO                       |
+-------------------------+---------------------------------------------+
| ROPE (in DPO context)   | Not to be confused with positional encoding|
|                         | — here refers to practical significance    |
|                         | threshold for reward margins                |
+-------------------------+---------------------------------------------+
| Sigmoid (σ)             | Function σ(x) = 1/(1+e^(-x)), maps reals  |
|                         | to (0,1) probability range                 |
+-------------------------+---------------------------------------------+
+====================================================================+
```

---

## Cross-References to Other Deep Dive Documents

```
+====================================================================+
| Topic                        | Document                     | Key   |
|                              |                              | Link  |
+==============================+==============================+=======+
| Data preprocessing,          | preprocessing_and_           | How   |
| deduplication, cleaning      | deduplication.md             | data  |
|                              |                              | is    |
|                              |                              |prepared|
+------------------------------+------------------------------+-------+
| QLoRA SFT training,          | qlora_sft_deep_dive.md       | SFT   |
| LoRA math, NF4 quant,        |                              | model |
| ChatML formatting             |                              | that  |
|                              |                              | DPO   |
|                              |                              | builds|
|                              |                              | on    |
+------------------------------+------------------------------+-------+
| DPO alignment (this doc)     | dpo_alignment_deep_dive.md   | How   |
|                              |                              | the   |
|                              |                              | SFT   |
|                              |                              | model |
|                              |                              | gets  |
|                              |                              |aligned|
+==============================+==============================+=======+
```

---

> **Document version:** 1.0
> **Last updated:** 2026-03-08
> **Author:** MedAlign Documentation
> **Related:** `qlora_sft_deep_dive.md` (prerequisite), `preprocessing_and_deduplication.md`
