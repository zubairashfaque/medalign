# QLoRA SFT Deep Dive: Complete Technical Guide for MedAlign

> **Document Scope:** This document provides an exhaustive, beginner-to-expert explanation of
> Quantized Low-Rank Adaptation Supervised Fine-Tuning (QLoRA SFT) — the core training technique
> used in MedAlign to transform Mistral-7B into a domain-specific medical QA model.

> **Reading Time:** ~45 minutes | **Difficulty:** Beginner → Advanced (progressive)

---

## Table of Contents

1.  [The Big Picture: What Are We Actually Doing?](#1-the-big-picture)
2.  [The Master Chef Analogy](#2-the-master-chef-analogy)
3.  [Part 1: Supervised Fine-Tuning (SFT)](#3-supervised-fine-tuning)
4.  [Part 2: LoRA — Low-Rank Adaptation](#4-lora)
5.  [Part 3: Quantization — The "Q" in QLoRA](#5-quantization)
6.  [Part 4: QLoRA = Quantization + LoRA + SFT Combined](#6-qlora-combined)
7.  [Deep Dive 1: LoRA Matrix Mathematics](#7-lora-math)
8.  [Deep Dive 2: NF4 Quantization Internals](#8-nf4-internals)
9.  [Deep Dive 3: The Training Loop Trick](#9-training-loop-trick)
10. [Deep Dive 4: Double Quantization](#10-double-quantization)
11. [MedAlign Implementation Walkthrough](#11-medalign-implementation)
12. [VRAM Budget Analysis for RTX 3090/4090](#12-vram-analysis)
13. [Comparison: Standard SFT vs LoRA SFT vs QLoRA SFT](#13-comparison)
14. [ChatML Formatting in MedAlign](#14-chatml)
15. [Training Hyperparameters Explained](#15-hyperparameters)
16. [The Complete Training Pipeline](#16-complete-pipeline)
17. [Common Pitfalls and Debugging](#17-pitfalls)
18. [Further Reading](#18-further-reading)

---

## 1. The Big Picture: What Are We Actually Doing? <a name="1-the-big-picture"></a>

### The Problem

Mistral-7B is a powerful general-purpose language model. It can write poetry, summarize articles,
and answer general knowledge questions. But when you ask it a specific medical question like:

> "What is the first-line treatment for community-acquired pneumonia in an outpatient adult?"

It might give a vague or incorrect answer because it wasn't specifically trained on structured
medical QA data.

### The Solution

We want to **teach** Mistral-7B to be a medical expert, using 60,000 curated medical
question-answer pairs. This process is called **Supervised Fine-Tuning (SFT)**.

### The Challenge

Mistral-7B has **7.24 billion parameters**. Fine-tuning all of them requires:

```
Standard Fine-Tuning Requirements:
+--------------------------------------------------+
| Model weights (FP16):        ~14.5 GB             |
| Optimizer states (AdamW):    ~29.0 GB             |
| Gradients:                   ~14.5 GB             |
| Activations (batch=4):       ~8-12 GB             |
|                                                    |
| TOTAL:                       ~66-70 GB VRAM       |
|                                                    |
| Your GPU (RTX 3090):         24 GB VRAM           |
|                                                    |
| Deficit:                     ~46 GB !!!            |
+--------------------------------------------------+
```

This is **physically impossible** on a single consumer GPU. We need a smarter approach.

### The QLoRA Solution

QLoRA solves this with three innovations stacked together:

```
QLoRA = Three Innovations Combined
====================================

Innovation 1: LoRA (Low-Rank Adaptation)
    "Don't update all 7B params — add tiny trainable matrices instead"
    Result: 7,241,728,000 params --> 41,943,040 trainable (0.58%)

Innovation 2: 4-bit Quantization (NF4)
    "Store the frozen model in 4-bit instead of 16-bit"
    Result: 14.5 GB --> ~3.6 GB for model weights

Innovation 3: Double Quantization
    "Quantize the quantization constants too"
    Result: Save another ~0.4 GB

Combined: 66-70 GB --> ~16-18 GB  (fits on RTX 3090!)
```

---

## 2. The Master Chef Analogy <a name="2-the-master-chef-analogy"></a>

Imagine training a chef to specialize in a new cuisine:

### Standard Fine-Tuning = Complete Retraining

```
                    +------------------------------+
                    |       CULINARY SCHOOL         |
                    |     (Full Retraining)          |
                    +------------------------------+
                    |                                |
                    | "Forget everything you know    |
                    |  about French cuisine and      |
                    |  learn Japanese from scratch"   |
                    |                                |
                    | Cost: $200,000                  |
                    | Time: 4 years                   |
                    | Risk: Might forget French!      |
                    +------------------------------+
```

### LoRA Fine-Tuning = Recipe Notebook

```
                    +------------------------------+
                    |     RECIPE NOTEBOOK            |
                    |     (LoRA Adapters)             |
                    +------------------------------+
                    |                                |
                    | "Keep all your French skills.   |
                    |  Here's a small notebook of     |
                    |  Japanese adaptations."          |
                    |                                |
                    | Cost: $5,000                    |
                    | Time: 3 months                  |
                    | Risk: None — French intact!     |
                    +------------------------------+

    The chef's brain (7B params) = FROZEN (read-only)
    The notebook (41M params)    = TRAINABLE (read-write)
```

### QLoRA = Recipe Notebook + Compressed Brain

```
                    +------------------------------+
                    |     COMPRESSED + NOTEBOOK      |
                    |     (QLoRA)                     |
                    +------------------------------+
                    |                                |
                    | "We also compressed your        |
                    |  French knowledge into a tiny   |
                    |  pocket encyclopedia, so you    |
                    |  carry less weight around."      |
                    |                                |
                    | Original brain:  14.5 GB        |
                    | Compressed brain: 3.6 GB        |
                    | Notebook:         0.16 GB       |
                    | Total:            ~3.8 GB       |
                    +------------------------------+
```

### What Happens During a Medical Question

```
Question: "What is the first-line treatment for CAP?"

Step 1: Chef reads from compressed encyclopedia (4-bit frozen weights)
        --> General language understanding, some medical knowledge

Step 2: Chef checks the Japanese notebook (LoRA adapters)
        --> Specialized medical QA adaptations

Step 3: Combined answer emerges:
        "For immunocompetent outpatient adults with community-acquired
         pneumonia (CAP), the first-line treatment is amoxicillin or
         doxycycline, per ATS/IDSA 2019 guidelines."

        Before QLoRA SFT: "Pneumonia is treated with antibiotics."
        After QLoRA SFT:  Specific, evidence-based, guideline-citing response
```

---

## 3. Part 1: Supervised Fine-Tuning (SFT) <a name="3-supervised-fine-tuning"></a>

### What is SFT?

Supervised Fine-Tuning is the process of taking a pre-trained model and teaching it to follow
a specific input-output pattern using labeled examples.

```
Pre-trained Model (Mistral-7B):
    Knows: Language, grammar, general knowledge, some science
    Doesn't know: How to answer medical questions in a structured way

                            +--- SFT ---+
                            |           |
                            v           |
             60,000 medical QA pairs    |
             (instruction, response)    |
                            |           |
                            v           |
Fine-tuned Model (MedAlign):           |
    Knows: Everything above +          |
    - Structured medical QA format     |
    - Evidence-based responses         |
    - Medical terminology accuracy     |
    - Safety disclaimers               |
```

### Our Training Data

MedAlign uses three medical datasets combined:

```
+------------------------------------------------------------------+
|                    MedAlign SFT Training Data                      |
+------------------------------------------------------------------+
|                                                                    |
|  1. Medical Flashcards (AnkiMed)          30,000 samples          |
|     Format: Q&A pairs from medical education                      |
|     Example: "What are the symptoms of MI?"                       |
|              --> "Chest pain, diaphoresis, dyspnea..."            |
|                                                                    |
|  2. WikiDoc Medical Articles               10,000 samples          |
|     Format: Medical encyclopedia entries                           |
|     Example: "Explain the pathophysiology of diabetes"            |
|              --> "Type 2 diabetes involves insulin resistance..."  |
|                                                                    |
|  3. ChatDoctor Conversations               20,000 samples          |
|     Format: Patient-doctor dialogue pairs                          |
|     Example: "I have a headache and fever for 3 days"             |
|              --> "Based on your symptoms, this could be..."       |
|                                                                    |
+------------------------------------------------------------------+
|  Total after dedup:  ~50,000-55,000 clean samples                  |
|  Split: 80% train / 10% validation / 10% test                     |
+------------------------------------------------------------------+
```

### ChatML Formatting

Every training example is formatted in ChatML before being fed to the model:

```
<|im_start|>system
You are MedAlign, a helpful and accurate medical assistant.
Provide evidence-based answers and always recommend consulting
a healthcare professional for medical decisions.<|im_end|>
<|im_start|>user
What are the symptoms of type 2 diabetes?<|im_end|>
<|im_start|>assistant
The common symptoms of type 2 diabetes include:
1. Increased thirst (polydipsia)
2. Frequent urination (polyuria)
3. Unexplained weight loss
4. Fatigue and weakness
5. Blurred vision
6. Slow-healing wounds
7. Tingling in hands/feet (neuropathy)

Note: Many patients are asymptomatic in early stages.
Regular screening is recommended for at-risk populations.
Please consult a healthcare provider for proper diagnosis.<|im_end|>
```

This is implemented in `src/data/tokenizers.py`:

```python
# From src/data/tokenizers.py

CHATML_TEMPLATE = (
    "<|im_start|>system\n{system}<|im_end|>\n"
    "<|im_start|>user\n{instruction}<|im_end|>\n"
    "<|im_start|>assistant\n{output}<|im_end|>"
)

DEFAULT_SYSTEM_MESSAGE = (
    "You are MedAlign, a helpful and accurate medical assistant. "
    "Provide evidence-based answers and always recommend consulting "
    "a healthcare professional for medical decisions."
)

def format_chatml(instruction, output="", system_message=None):
    system = system_message or DEFAULT_SYSTEM_MESSAGE
    return CHATML_TEMPLATE.format(
        system=system, instruction=instruction, output=output
    )
```

### How SFT Training Works (Conceptually)

```
Training Loop (simplified):

For each batch of medical QA pairs:

    1. TOKENIZE:  "What is diabetes?" --> [1423, 318, 15389, 30]

    2. FORWARD:   Tokens --> Model --> Predicted next tokens
                  The model predicts what comes next at each position

    3. LOSS:      Compare predictions to actual answer tokens
                  Loss = CrossEntropy(predicted, actual)

                  Example:
                  Predicted: [0.1, 0.8, 0.05, 0.05]  (probabilities over vocab)
                  Actual:    [0,   1,   0,    0   ]   ("diabetes" token)
                  Loss:      -log(0.8) = 0.223

    4. BACKWARD:  Compute gradients: how to adjust weights to reduce loss

    5. UPDATE:    Adjust LoRA adapter weights (NOT the frozen base model!)
                  LoRA_A -= lr * gradient_A
                  LoRA_B -= lr * gradient_B
```

### What Changes vs What Stays the Same

```
+----------------------------------+----------------------------------+
|         FROZEN (Unchanged)        |       TRAINABLE (Updated)         |
+----------------------------------+----------------------------------+
|                                  |                                    |
| Base Mistral-7B weights          | LoRA adapter matrices A and B     |
| (7.24 billion parameters)        | (41.9 million parameters)          |
|                                  |                                    |
| Stored in 4-bit NF4              | Stored in BFloat16                 |
| ~3.6 GB VRAM                     | ~0.16 GB VRAM                      |
|                                  |                                    |
| Provides:                        | Provides:                          |
| - Language understanding          | - Medical QA specialization        |
| - Grammar and fluency            | - Structured answer format         |
| - General knowledge              | - Domain-specific accuracy         |
| - Reasoning capability           | - Safety awareness                 |
|                                  |                                    |
+----------------------------------+----------------------------------+
```

---

## 4. Part 2: LoRA — Low-Rank Adaptation <a name="4-lora"></a>

### The Core Insight

In a standard neural network, each layer has a weight matrix **W** of shape `(d_out x d_in)`.
During fine-tuning, we normally compute an update **deltaW** (same size as W) and add it:

```
W_new = W + deltaW
```

**LoRA's key insight:** The weight update deltaW has a low intrinsic rank. This means we can
decompose it into two much smaller matrices:

```
Instead of:     deltaW    (d_out x d_in)       = HUGE matrix
We use:         B x A     (d_out x r) x (r x d_in)  = TWO SMALL matrices

Where r << d_out and r << d_in
```

### Sticky Notepad Analogy

Think of LoRA like adding sticky notes to a textbook:

```
+----------------------------------------------+
|                                                |
|    TEXTBOOK (Frozen Weight Matrix W)           |
|    ========================================    |
|    4096 x 4096 = 16,777,216 values             |
|    This is Mistral's original knowledge        |
|    YOU CANNOT WRITE IN THE TEXTBOOK            |
|                                                |
|    +-----------------------------------+       |
|    |        STICKY NOTE                 |       |
|    |        (LoRA Adapter)              |       |
|    |                                    |       |
|    |   Matrix A: 16 x 4096 = 65,536    |       |
|    |   Matrix B: 4096 x 16 = 65,536    |       |
|    |   Total: 131,072 values            |       |
|    |                                    |       |
|    |   Compression: 128x smaller!       |       |
|    +-----------------------------------+       |
|                                                |
+----------------------------------------------+
```

### LoRA in MedAlign: Exact Numbers

MedAlign's LoRA configuration (from `configs/train/sft.yaml`):

```yaml
model:
  lora:
    r: 16                  # Rank of the decomposition
    lora_alpha: 32         # Scaling factor
    target_modules:        # Which layers get LoRA adapters
      - q_proj             # Query projection (attention)
      - k_proj             # Key projection (attention)
      - v_proj             # Value projection (attention)
      - o_proj             # Output projection (attention)
      - gate_proj          # Gate projection (MLP/FFN)
      - up_proj            # Up projection (MLP/FFN)
      - down_proj          # Down projection (MLP/FFN)
    lora_dropout: 0.05     # Regularization
    bias: none             # Don't train bias terms
    task_type: CAUSAL_LM   # Autoregressive language modeling
```

### Why These 7 Target Modules?

Mistral-7B's transformer has 32 layers. Each layer contains:

```
One Transformer Layer in Mistral-7B:
============================================================

ATTENTION BLOCK:
+------------------+     +------------------+
| q_proj           |     | k_proj           |
| (4096 x 4096)    |     | (4096 x 1024)    |    GQA: 32 query heads,
+------------------+     +------------------+    8 key/value heads
         |                        |
+------------------+     +------------------+
| v_proj           |     | o_proj           |
| (4096 x 1024)    |     | (4096 x 4096)    |
+------------------+     +------------------+

MLP / FEED-FORWARD BLOCK:
+------------------+     +------------------+     +------------------+
| gate_proj        |     | up_proj          |     | down_proj        |
| (4096 x 14336)   |     | (4096 x 14336)   |     | (14336 x 4096)   |
+------------------+     +------------------+     +------------------+

All 7 modules get LoRA adapters = MAXIMUM coverage with MINIMUM parameters
```

### LoRA Parameter Count Calculation

Let's calculate exactly how many trainable parameters MedAlign adds:

```
Per Layer (32 layers total):
============================

Attention modules:
  q_proj: A(16 x 4096) + B(4096 x 16) = 65,536 + 65,536 = 131,072
  k_proj: A(16 x 1024) + B(1024 x 16) = 16,384 + 16,384 =  32,768
  v_proj: A(16 x 1024) + B(1024 x 16) = 16,384 + 16,384 =  32,768
  o_proj: A(16 x 4096) + B(4096 x 16) = 65,536 + 65,536 = 131,072

MLP modules:
  gate_proj: A(16 x 4096)  + B(14336 x 16) = 65,536 + 229,376 = 294,912
  up_proj:   A(16 x 4096)  + B(14336 x 16) = 65,536 + 229,376 = 294,912
  down_proj: A(16 x 14336) + B(4096 x 16)  = 229,376 + 65,536 = 294,912

Per layer total: 131,072 + 32,768 + 32,768 + 131,072
               + 294,912 + 294,912 + 294,912
               = 1,212,416 parameters

All 32 layers: 1,212,416 x 32 = 38,797,312 parameters

+ Embedding/head adapters (if any): ~3,145,728

TOTAL TRAINABLE: ~41,943,040 parameters
TOTAL MODEL:     ~7,241,728,000 parameters
PERCENTAGE:      0.58% trainable

That's like modifying 58 words out of every 10,000 — incredibly efficient!
```

### The Scaling Factor (alpha/r)

LoRA uses a scaling factor to control how much the adapters influence the output:

```
scaling = lora_alpha / r = 32 / 16 = 2.0

Final output = W @ x + (scaling) * (B @ A @ x)
             = Original   +  2.0 * LoRA contribution

Why alpha=32, r=16?
- Higher alpha/r ratio = stronger LoRA influence
- alpha=2*r is the standard "full strength" setting
- If you increase r (more capacity), increase alpha proportionally
```

```
Visualization of scaling effect:

alpha/r = 0.5 (too weak):
Original: ████████████████████████████████████
LoRA:     ██
Output:   Barely different from base model

alpha/r = 2.0 (MedAlign's setting):
Original: ████████████████████████████████████
LoRA:     ████████████████████
Output:   Good balance of base knowledge + medical specialization

alpha/r = 8.0 (too strong):
Original: ████████████████████████████████████
LoRA:     ████████████████████████████████████████████████████████████████
Output:   Might overpower base model, causing instability
```

---

## 5. Part 3: Quantization — The "Q" in QLoRA <a name="5-quantization"></a>

### What is Quantization?

Quantization means representing numbers with fewer bits:

```
Number: 3.141592653589793

FP32 (32 bits):  3.141592653589793   (full precision)
FP16 (16 bits):  3.14159             (good precision)
BF16 (16 bits):  3.14062             (wider range, less precision)
INT8 (8 bits):   3                   (very rough)
NF4  (4 bits):   3.2                 (optimized for neural nets)
```

### The Encyclopedia Analogy

```
Full Encyclopedia (FP16 - 16 bits per weight):
+--------------------------------------------------+
|  Encyclopedia Britannica                           |
|  32 volumes, 32,640 pages                          |
|  Every article has full detail with references,    |
|  footnotes, and bibliography                        |
|                                                    |
|  Size: 14.5 GB                                     |
|  Detail: Maximum                                   |
|  Speed: Slow to carry around                       |
+--------------------------------------------------+

Compressed Encyclopedia (NF4 - 4 bits per weight):
+--------------------------------------------------+
|  Pocket Encyclopedia                               |
|  4 volumes, 4,080 pages                            |
|  Key facts only, compressed notation,              |
|  lookup tables for common terms                     |
|                                                    |
|  Size: 3.6 GB                                      |
|  Detail: Surprisingly good (optimized compression) |
|  Speed: Fast to carry, slower to read (decompress) |
+--------------------------------------------------+
```

### Why NF4 Specifically?

Neural network weights follow a **normal (Gaussian) distribution**. NF4 exploits this:

```
Weight Distribution in a Typical Neural Network Layer:
======================================================

Count  |
  |    |          ****
  |    |        **    **
  |    |      **        **
  |    |    **            **
  |    |  **                **
  |    |**                    **
  |    *                        *
  |   *                          *
  +----+-----+-----+-----+-----+------> Weight Value
      -3    -2    -1     0     1     2     3

Most weights cluster near 0 (the peak of the bell curve).
Very few weights are at the extremes (-3, +3).

Standard INT4: Evenly spaced quantization levels
  -8, -6, -4, -2, 0, 2, 4, 6, 8
  --> Wastes levels on the sparse tails
  --> Doesn't have enough resolution near 0

NF4: Quantization levels optimized for normal distribution
  -1.0, -0.69, -0.52, -0.39, -0.28, -0.18, -0.09, 0.0,
   0.08,  0.17,  0.27,  0.38,  0.51,  0.68,  0.99, (scaled)
  --> More levels packed near 0 where most weights live
  --> Fewer levels in the sparse tails
  --> Much better accuracy per bit!
```

### The 16 NF4 Quantization Levels

NF4 uses exactly 16 levels (4 bits = 2^4 = 16) derived from the quantiles of a standard
normal distribution:

```
NF4 Quantization Levels (normalized to [-1, 1]):
=================================================

Code | Value    | Region      | Description
-----+----------+-------------+---------------------------
0000 | -1.0000  | Far left    | Extreme negative weights
0001 | -0.6962  | Left tail   |
0010 | -0.5251  | Left body   |
0011 | -0.3949  |             |
0100 | -0.2844  |             | More levels packed here
0101 | -0.1848  |             | because most weights
0110 | -0.0911  | Near zero   | fall in this region
0111 |  0.0000  | Center      | <-- The mode
1000 |  0.0796  | Near zero   |
1001 |  0.1609  |             |
1010 |  0.2461  |             | More levels packed here
1011 |  0.3379  |             | for better resolution
1100 |  0.4407  |             |
1101 |  0.5626  | Right body  |
1110 |  0.7230  | Right tail  |
1111 |  0.9999  | Far right   | Extreme positive weights

Notice: 8 levels between -0.28 and +0.34 (where 68% of weights live)
        vs. only 8 levels for the remaining 32% in the tails
```

### Quantization + Dequantization Process

```
QUANTIZATION (done once, at model load time):
=============================================

Original FP16 weight: 0.2134

Step 1: Normalize to [-1, 1] using block statistics
        Block of 64 weights: [0.21, -0.05, 0.87, ...]
        absmax = 0.87
        normalized = 0.2134 / 0.87 = 0.2452

Step 2: Find nearest NF4 level
        0.2452 is closest to 0.2461 (code 1010)

Step 3: Store the 4-bit code: 1010
        Store the block scale: 0.87

Memory: 4 bits (was 16 bits) = 4x compression!


DEQUANTIZATION (done on-the-fly during forward pass):
=====================================================

Step 1: Read 4-bit code: 1010
Step 2: Look up NF4 table: 1010 --> 0.2461
Step 3: Multiply by block scale: 0.2461 * 0.87 = 0.2141

Reconstructed: 0.2141
Original:      0.2134
Error:         0.0007 (0.33% relative error — negligible!)
```

---

## 6. Part 4: QLoRA = Quantization + LoRA + SFT Combined <a name="6-qlora-combined"></a>

Now we put all three pieces together. This is the actual technique MedAlign uses:

```
THE COMPLETE QLoRA PICTURE
============================

                    FROZEN (4-bit NF4)                    TRAINABLE (BF16)
              +---------------------------+          +-------------------+
              |                           |          |                   |
  Input x --> | W (4096 x 4096)           |          | A (16 x 4096)     |
  (BF16)      | Stored as 4-bit NF4       |          | B (4096 x 16)     |
              | Dequantized to BF16       |          | Both in BFloat16  |
              | on-the-fly for compute    |          |                   |
              |                           |          |                   |
              | h1 = dequant(W) @ x       |          | h2 = B @ (A @ x)  |
              |                           |          |      * (alpha/r)   |
              +---------------------------+          +-------------------+
                          |                                    |
                          |                                    |
                          +----------------+-------------------+
                                           |
                                           v
                                    h = h1 + h2
                                    (combined output)
                                           |
                                           v
                                     Next Layer...

Key Properties:
- W is NEVER modified (frozen, 4-bit storage)
- A and B are the ONLY things that change during training
- Gradients flow through B, A (and through dequant(W) for context)
- The dequantization happens in the forward pass computation
- Backprop computes gradients for A and B only
```

### Step-by-Step: What Happens for One Training Example

```
STEP-BY-STEP WALKTHROUGH
===========================

Input: "What is the first-line treatment for hypertension?"

[1] TOKENIZE
    Input tokens: [1, 1824, 318, 262, 717, 12, 1370, 3513, ...]
    Label tokens: [... "ACE inhibitors or ARBs are recommended..." ...]

[2] FORWARD PASS (through all 32 Mistral layers)

    For EACH of the 7 target modules in EACH of the 32 layers:

    Layer 12, q_proj example:
    ┌──────────────────────────────────────────────────────────┐
    │ x = hidden_state       (shape: [batch, seq_len, 4096])   │
    │                                                          │
    │ -- Main path (frozen) --                                 │
    │ W_q = dequantize_nf4(W_q_4bit)    4-bit -> BF16         │
    │ h1 = W_q @ x                      matmul in BF16        │
    │                                                          │
    │ -- LoRA path (trainable) --                              │
    │ h_down = A_q @ x                  (16 x 4096) @ x       │
    │ h_up   = B_q @ h_down             (4096 x 16) @ h_down  │
    │ h2 = h_up * (32/16)               scale by alpha/r      │
    │                                                          │
    │ -- Combine --                                            │
    │ output = h1 + h2                                         │
    └──────────────────────────────────────────────────────────┘

    This happens for ALL 7 modules x 32 layers = 224 LoRA adapters!

[3] COMPUTE LOSS
    predictions = model_output.logits    (shape: [batch, seq_len, 32000])
    loss = CrossEntropyLoss(predictions, label_tokens)

    loss = -sum(log(P(correct_token))) / num_tokens

[4] BACKWARD PASS
    Compute gradients for A and B matrices ONLY:
    grad_B = d(loss)/d(B)    for all 224 B matrices
    grad_A = d(loss)/d(A)    for all 224 A matrices

    NOTE: Gradients for W are computed for the chain rule
          but NOT stored or used (W is frozen)

[5] OPTIMIZER UPDATE (AdamW)
    For each LoRA parameter theta in {A, B}:
        m = beta1 * m + (1-beta1) * grad          # momentum
        v = beta2 * v + (1-beta2) * grad^2        # variance
        theta -= lr * m / (sqrt(v) + eps) + wd * theta

[6] REPEAT for next batch...
```

---

## 7. Deep Dive 1: LoRA Matrix Mathematics <a name="7-lora-math"></a>

### The Mathematical Foundation

In a standard transformer, a linear layer computes:

```
h = Wx + b

where:
  W ∈ R^(d_out x d_in)    weight matrix
  x ∈ R^(d_in)            input vector
  b ∈ R^(d_out)           bias vector
  h ∈ R^(d_out)           output vector
```

LoRA modifies this to:

```
h = Wx + (alpha/r) * BAx + b

where:
  W ∈ R^(d_out x d_in)    FROZEN original weights
  A ∈ R^(r x d_in)        LoRA down-projection (trainable)
  B ∈ R^(d_out x r)       LoRA up-projection (trainable)
  alpha = 32               scaling hyperparameter
  r = 16                   rank (bottleneck dimension)
```

### Why This Works: The Low-Rank Hypothesis

Research has shown that the weight updates during fine-tuning have a low intrinsic
dimensionality. In other words, deltaW can be well-approximated by a low-rank matrix:

```
Full deltaW:                          Low-Rank Approximation:

+---+---+---+---+---+---+            +---+     +---+---+---+---+---+---+
| . | . | . | . | . | . |            | . |     | . | . | . | . | . | . |
+---+---+---+---+---+---+            | . |  x  +---+---+---+---+---+---+
| . | . | . | . | . | . |            | . |     Matrix A (r x d_in)
+---+---+---+---+---+---+            | . |     r=16 rows
| . | . | . | . | . | . |            +---+
+---+---+---+---+---+---+            Matrix B
| . | . | . | . | . | . |            (d_out x r)
+---+---+---+---+---+---+            r=16 cols
| . | . | . | . | . | . |
+---+---+---+---+---+---+
| . | . | . | . | . | . |
+---+---+---+---+---+---+

d_out x d_in parameters              (d_out x r) + (r x d_in) parameters
= 4096 x 4096                        = 4096 x 16 + 16 x 4096
= 16,777,216                         = 65,536 + 65,536
                                      = 131,072

Compression ratio: 16,777,216 / 131,072 = 128x !!!
```

### Matrix Decomposition Visualization

For MedAlign's `q_proj` layer (4096 x 4096, rank=16):

```
ORIGINAL WEIGHT UPDATE (if we did standard fine-tuning):

deltaW ∈ R^(4096 x 4096) = 16,777,216 parameters

    4096 columns
    <------------------------------------>
    +----+----+----+----+----+----+---...+   ^
    |    |    |    |    |    |    |       |   |
    +----+----+----+----+----+----+---...+   |
    |    |    |    |    |    |    |       |   |
    +----+----+----+----+----+----+---...+   | 4096
    |    |    |    |    |    |    |       |   | rows
    +----+----+----+----+----+----+---...+   |
    :    :    :    :    :    :    :       :   |
    +----+----+----+----+----+----+---...+   v

LoRA DECOMPOSITION:

B ∈ R^(4096 x 16)              A ∈ R^(16 x 4096)
    16 columns                    4096 columns
    <-------->                    <------------------------------------>
    +--+--+--+  ^                 +----+----+----+----+----+----+---...+  ^
    |  |  |  |  |                 |    |    |    |    |    |    |       |  | 16
    +--+--+--+  |                 +----+----+----+----+----+----+---...+  | rows
    |  |  |  |  |                 :    :    :    :    :    :    :       :  |
    +--+--+--+  | 4096            +----+----+----+----+----+----+---...+  v
    |  |  |  |  | rows
    +--+--+--+  |
    :  :  :  :  |
    +--+--+--+  v

B @ A = deltaW_approx ∈ R^(4096 x 4096)

The product B @ A can represent any rank-16 matrix.
This captures the 16 most important "directions" of change.
```

### Initialization Strategy

```
INITIALIZATION (critical for training stability):

Matrix A: Initialized with small random values (Kaiming uniform)
    A ~ Uniform(-1/sqrt(d_in), 1/sqrt(d_in))
    This ensures reasonable gradient magnitudes from the start.

Matrix B: Initialized to ALL ZEROS
    B = 0

WHY zeros for B?
    At the start of training:
    B @ A @ x = 0 @ A @ x = 0

    So the LoRA contribution starts at ZERO.
    The model begins as the EXACT original Mistral-7B.
    Adaptations emerge gradually as B is trained away from zero.

    This is crucial for stability — you don't want the model to
    suddenly behave differently just because you attached LoRA!

    +----+----+----+                +----+----+----+
    | 0  | 0  | 0  |   B @ A   =   | 0  | 0  | 0  |
    | 0  | 0  | 0  |   starts      | 0  | 0  | 0  |
    | 0  | 0  | 0  |   as          | 0  | 0  | 0  |
    +----+----+----+                +----+----+----+
         (zeros)                        (zeros)
```

### The Information Bottleneck

The rank r=16 creates an information bottleneck:

```
Input x                        Output
(4096-dim)                     (4096-dim)
    |                              ^
    |                              |
    v                              |
+--------+    +--------+    +--------+
| A proj |    | r=16   |    | B proj |
| 4096   | -> | dims   | -> | 4096   |
| -> 16  |    | bottle |    | -> out |
+--------+    | neck   |    +--------+
              +--------+

The input (4096 dims) is compressed to 16 dims, then expanded back.
Only the 16 most important "directions" of adaptation can pass through.

This acts as a powerful regularizer:
- Prevents overfitting to small medical datasets
- Forces the model to learn the most important patterns
- Similar to how PCA keeps only the top-k components

Why r=16 for MedAlign?
- r=4:   Too restrictive, misses medical nuances
- r=8:   Works for simple tasks, might miss complex reasoning
- r=16:  Good balance for medical QA (our choice)
- r=32:  More capacity, 2x params, diminishing returns
- r=64:  Approaching full fine-tuning territory
```

---

## 8. Deep Dive 2: NF4 Quantization Internals <a name="8-nf4-internals"></a>

### How BitsAndBytes NF4 Works Under the Hood

The NF4 quantization in `bitsandbytes` works on blocks of 64 weights:

```
NF4 QUANTIZATION PIPELINE (BitsAndBytes)
==========================================

Step 1: BLOCK DIVISION
   The weight tensor is divided into blocks of 64 contiguous elements.

   Full weight tensor: [w0, w1, w2, ..., w_7241727999]
                        |<-- block 0 -->|<-- block 1 -->| ...
                        |  64 weights   |  64 weights   |

   Mistral-7B has 7.24B / 64 = ~113 million blocks

Step 2: PER-BLOCK NORMALIZATION
   For each block of 64 weights:

   Block k: [w0, w1, ..., w63]

   absmax_k = max(|w0|, |w1|, ..., |w63|)

   normalized_i = w_i / absmax_k    (maps to [-1, 1])

Step 3: NF4 QUANTIZATION
   For each normalized weight:

   Find the nearest NF4 quantile level (see table in Section 5)

   normalized: 0.2452  -->  nearest NF4: 0.2461  -->  code: 1010

Step 4: STORAGE
   Pack two 4-bit codes into one byte:

   +--------+--------+
   | w_even | w_odd  |   = 1 byte stores 2 weights
   | 4 bits | 4 bits |
   +--------+--------+

   Plus store absmax_k as FP32 (4 bytes per block of 64)

   Effective bits per weight: 4 + (32/64) = 4.5 bits
   (without double quantization)
```

### The NF4 Quantile Derivation

The NF4 levels are derived from the quantiles of a standard normal distribution N(0,1):

```
HOW NF4 LEVELS ARE COMPUTED
==============================

Standard Normal Distribution N(0,1):
         ____
       /      \
     /          \
   /              \
  /                \
_/                  \_
|     |     |     |     |
-3    -1.5   0    1.5    3

Step 1: Divide probability mass into 16 equal regions (each = 1/16 = 6.25%)

Step 2: Find the midpoint (expected value) of each region

Step 3: These midpoints become the 16 NF4 levels:

Region  | Prob Range      | Midpoint (NF4 level)
--------+-----------------+---------------------
   0    | [0.000, 0.0625) | -1.0000 (clipped)
   1    | [0.0625, 0.125) | -0.6962
   2    | [0.125, 0.1875) | -0.5251
   3    | [0.1875, 0.250) | -0.3949
   4    | [0.250, 0.3125) | -0.2844
   5    | [0.3125, 0.375) | -0.1848
   6    | [0.375, 0.4375) | -0.0911
   7    | [0.4375, 0.500) |  0.0000 (asymmetric around 0)
   8    | [0.500, 0.5625) |  0.0796
   9    | [0.5625, 0.625) |  0.1609
  10    | [0.625, 0.6875) |  0.2461
  11    | [0.6875, 0.750) |  0.3379
  12    | [0.750, 0.8125) |  0.4407
  13    | [0.8125, 0.875) |  0.5626
  14    | [0.875, 0.9375) |  0.7230
  15    | [0.9375, 1.000] |  0.9999

This means NF4 places more quantization levels in the dense center
of the distribution, achieving near-optimal quantization error.
```

### NF4 vs Other 4-bit Formats

```
COMPARISON: INT4 vs FP4 vs NF4
================================

Weight distribution:     ****
                       **    **
                     **        **
                   **            **
                  *                *
                _*                  *_
               |     |     |     |     |
              -1   -0.5    0    0.5    1

INT4 levels (uniform):
  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |  |
 -8 -7 -6 -5 -4 -3 -2 -1  0  1  2  3  4  5  6  7
  Problem: Equal spacing wastes bits on sparse tails

FP4 levels (logarithmic):
  |    |  | ||||| |  |    |
  Clustered near 0, but sub-optimal spacing

NF4 levels (normal-quantile):
  |   |  | | | |||| | | |  |   |
  Spacing matches the weight distribution!

Quantization Error (lower is better):
  INT4:  0.0566
  FP4:   0.0510
  NF4:   0.0398   <-- 30% better than INT4!

For Mistral-7B, this translates to:
  INT4: Noticeable quality degradation
  FP4:  Slight quality loss
  NF4:  Nearly imperceptible quality difference from FP16
```

---

## 9. Deep Dive 3: The Training Loop Trick <a name="9-training-loop-trick"></a>

The genius of QLoRA is how it handles the frozen quantized weights during training:

### The On-the-Fly Dequantization Trick

```
THE TRAINING LOOP TRICK
=========================

Problem: You can't do matrix multiplication in 4-bit!
         Modern GPUs work with FP16/BF16/FP32.

Solution: Dequantize W on-the-fly, just for the computation.

FORWARD PASS:

     4-bit storage                BF16 computation
    +------------+              +------------------+
    | W (NF4)    |  dequant()   | W' (BF16)        |
    | 3.6 GB     | ----------> | ~14.5 GB worth   |
    | on disk/   |  on-the-fly  | but only in      |
    | GPU mem    |              | GPU registers    |
    +------------+              +------------------+
                                        |
                                        v
                                  h1 = W' @ x
                                  (BF16 matmul)
                                        |
                                        v
                                  discard W' immediately!
                                  (never stored in memory)

The dequantized W' exists only in GPU registers/cache during
the actual matrix multiplication. It's never stored in VRAM!

This is why the memory stays at ~3.6 GB for model weights,
not 14.5 GB.
```

### Memory Flow During One Training Step

```
MEMORY TIMELINE DURING ONE TRAINING STEP
==========================================

                      GPU VRAM Usage
                      |
24 GB ................|........................................ RTX 3090 limit
                      |
22 GB ................|.....MemoryMonitorCallback threshold....
                      |
20 GB                 |
                      |
18 GB                 |           ***
                      |         **   **
16 GB                 |       **       **
                      |     **           *
14 GB                 |   **              **
                      |  *                  **
12 GB                 | *                     **
                      |*                        *
10 GB                *|                          *
                    * |                           *
 8 GB             *   |                            *
                *     |                             *
 6 GB         *       |                              ****
            *         |
 4 GB     * __________|____________________________________
        *   |         |
 2 GB *     | Model   |
      |     | weights |
 0 GB +-----+---------+--+--+--+--+--+--+--+--+--+--+---->
      Load   Fwd      Bwd   Grad   Optim  Fwd
      Model  Pass     Pass  Accum  Step   Pass
                                          (next)

Breakdown:
+------------------------------+--------+
| Component                    | VRAM   |
+------------------------------+--------+
| Model weights (4-bit NF4)    | 3.6 GB |
| LoRA adapters (BF16)         | 0.16 GB|
| Optimizer states (AdamW)     | 0.32 GB|  (only for LoRA params)
| Gradients                    | 0.16 GB|  (only for LoRA params)
| Activations (batch=4, grad   | 8-12 GB|  (this varies most)
|   accumulation=8, seq=2048)  |        |
| CUDA overhead                | 1-2 GB |
+------------------------------+--------+
| TOTAL PEAK                   |~16-18GB|
+------------------------------+--------+
| Headroom on RTX 3090 (24GB)  | 6-8 GB |
+------------------------------+--------+
```

### Gradient Flow with Quantized Weights

```
GRADIENT FLOW IN QLoRA
========================

Forward pass computes:
    h = dequant(W) @ x + (alpha/r) * B @ A @ x

Backward pass needs:
    dL/dB = dL/dh * (alpha/r) * (A @ x)^T
    dL/dA = (alpha/r) * B^T * dL/dh * x^T
    dL/dW = ???  <-- We DON'T compute this!

Key insight: We NEED the gradient to flow through dequant(W)
for computing dL/dx (to pass gradients to earlier layers),
but we DON'T need to store dL/dW because W is frozen.

    Loss
      |
      v (dL/dh)
    +---+     +---+     +---+
    | h | <-- | + | <-- | W'|  (dequantized, used for dL/dx)
    +---+     +---+     +---+
                |
                |-----> +---+     +---+
                        | B | <-- | A |  (gradients stored!)
                        +---+     +---+
                        dL/dB     dL/dA

The gradient through the frozen path is computed on-the-fly
(like the forward pass dequantization) but only used to
propagate gradients to earlier layers, NOT to update W.
```

---

## 10. Deep Dive 4: Double Quantization <a name="10-double-quantization"></a>

### What is Double Quantization?

Remember that NF4 stores an `absmax` scale factor (FP32, 4 bytes) for every block of 64 weights.
Double quantization quantizes these scale factors too:

```
WITHOUT Double Quantization:
==============================

Block of 64 weights:
[w0, w1, ..., w63] --> 64 x 4 bits = 32 bytes for weights
absmax (scale):     --> 1 x 32 bits = 4 bytes for scale

Total per block: 32 + 4 = 36 bytes for 64 weights
Bits per weight: (36 * 8) / 64 = 4.5 bits per weight

For Mistral-7B (7.24B params):
Memory = 7.24B * 4.5 / 8 = ~4.07 GB


WITH Double Quantization (MedAlign's setting):
=================================================

Block of 64 weights:
[w0, w1, ..., w63] --> 64 x 4 bits = 32 bytes for weights

First-level scale (absmax):
    Stored as FP32 = 4 bytes per block

Second-level quantization of the scales:
    Group 256 first-level scales together
    Quantize them to FP8 (1 byte each)
    Store ONE FP32 "scale of scales" per 256 group

    Per block:
    - FP8 quantized scale: 1 byte
    - Share of FP32 super-scale: 4/256 = 0.015625 bytes

Total per block: 32 + 1 + 0.015625 = 33.016 bytes for 64 weights
Bits per weight: (33.016 * 8) / 64 = 4.127 bits per weight

For Mistral-7B:
Memory = 7.24B * 4.127 / 8 = ~3.73 GB

Savings: 4.07 - 3.73 = ~0.34 GB saved!
```

### MedAlign's Double Quantization Config

```python
# From src/models/backbones/language.py

def get_bnb_config(config):
    return BitsAndBytesConfig(
        load_in_4bit=True,                    # Use 4-bit quantization
        bnb_4bit_quant_type="nf4",            # Normal Float 4-bit
        bnb_4bit_compute_dtype=torch.bfloat16, # Compute in BF16
        bnb_4bit_use_double_quant=True,        # Double quantization ON
    )
```

```yaml
# From configs/train/sft.yaml

model:
  quantization:
    load_in_4bit: true
    bnb_4bit_quant_type: nf4
    bnb_4bit_compute_dtype: bfloat16
    bnb_4bit_use_double_quant: true     # <-- Saves ~0.34 GB
```

---

## 11. MedAlign Implementation Walkthrough <a name="11-medalign-implementation"></a>

Let's trace through the actual MedAlign code, file by file:

### Step 1: Configuration Loading

```python
# scripts/train.py calls:
config = load_config("configs/train/sft.yaml")

# This merges sft.yaml with configs/base.yaml (via defaults)
# Result: complete config with project, training, model sections
```

The merged config looks like:

```yaml
project:
  name: medalign
  seed: 42
  precision: bf16-mixed
  tracking:
    tool: wandb
    project: medalign

training:
  type: sft
  epochs: 3
  batch_size: 4
  gradient_accumulation_steps: 8
  effective_batch_size: 32
  learning_rate: 2.0e-4
  warmup_ratio: 0.03
  lr_scheduler: cosine
  bf16: true
  max_seq_length: 2048

model:
  base_model: mistralai/Mistral-7B-v0.1
  lora:
    r: 16
    lora_alpha: 32
    target_modules: [q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]
    lora_dropout: 0.05
    bias: none
    task_type: CAUSAL_LM
  quantization:
    load_in_4bit: true
    bnb_4bit_quant_type: nf4
    bnb_4bit_compute_dtype: bfloat16
    bnb_4bit_use_double_quant: true
```

### Step 2: Model Loading (`src/models/backbones/language.py`)

```python
def load_base_model(config):
    model_name = config.model.base_model  # "mistralai/Mistral-7B-v0.1"

    # STEP A: Create 4-bit quantization config
    bnb_config = get_bnb_config(config)
    # BitsAndBytesConfig(
    #     load_in_4bit=True,
    #     bnb_4bit_quant_type="nf4",
    #     bnb_4bit_compute_dtype=torch.bfloat16,
    #     bnb_4bit_use_double_quant=True
    # )

    # STEP B: Load model with 4-bit quantization
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,   # NF4 quantization applied here
        device_map="auto",                 # Automatic GPU placement
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,        # Compute dtype
    )
    # At this point: model weights are in 4-bit NF4 (~3.6 GB VRAM)

    # STEP C: Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)
    # This does:
    #   - Enables gradient computation through quantized layers
    #   - Casts LayerNorm to FP32 for stability
    #   - Freezes all base model parameters

    # STEP D: Apply LoRA adapters
    lora_config = get_lora_config(config)
    # LoraConfig(
    #     r=16, lora_alpha=32,
    #     target_modules=["q_proj","k_proj","v_proj","o_proj",
    #                     "gate_proj","up_proj","down_proj"],
    #     lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"
    # )

    model = get_peft_model(model, lora_config)
    # At this point:
    #   - 224 LoRA adapter pairs (A,B) have been attached
    #   - Total trainable params: ~41.9M (0.58%)
    #   - Total params: ~7.24B

    # STEP E: Setup tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.pad_token = tokenizer.eos_token  # Mistral has no pad token
    tokenizer.padding_side = "right"           # Right-padding for causal LM

    return model, tokenizer
```

### Step 3: Training (`src/training/sft_trainer.py`)

```python
def run_sft(model, tokenizer, train_dataset, eval_dataset, config):
    # Create HuggingFace TrainingArguments
    training_args = TrainingArguments(
        output_dir="models/checkpoints/sft",
        num_train_epochs=3,
        per_device_train_batch_size=4,
        gradient_accumulation_steps=8,       # effective batch = 4*8 = 32
        learning_rate=2e-4,
        warmup_ratio=0.03,                   # 3% of steps for warmup
        lr_scheduler_type="cosine",          # cosine decay
        bf16=True,                           # BFloat16 mixed precision
        save_strategy="steps",
        save_steps=200,
        logging_steps=10,
        report_to="wandb",                   # Log to Weights & Biases
    )

    # Get monitoring callbacks
    callbacks = [
        LoggingCallback(),                   # Enhanced logging
        MemoryMonitorCallback(22.0),         # Alert if VRAM > 22 GB
    ]

    # Create TRL SFTTrainer
    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        formatting_func=formatting_func,     # ChatML formatter
        max_seq_length=2048,
        tokenizer=tokenizer,
        packing=False,                       # No sequence packing
        callbacks=callbacks,
    )

    # TRAIN!
    trainer.train()

    # Save adapter weights
    trainer.save_model("models/checkpoints/sft")

    # Merge LoRA into base model and save
    merged_model = trainer.model.merge_and_unload()
    merged_model.save_pretrained("models/final/sft")
```

### Step 4: What `formatting_func` Does

```python
# Each training example goes through this:

def formatting_func(example):
    return format_chatml(example["instruction"], example["output"])

# Input example:
{
    "instruction": "What are the risk factors for stroke?",
    "output": "Major risk factors for stroke include:\n1. Hypertension..."
}

# Output (ChatML formatted string):
"""
<|im_start|>system
You are MedAlign, a helpful and accurate medical assistant.
Provide evidence-based answers and always recommend consulting
a healthcare professional for medical decisions.<|im_end|>
<|im_start|>user
What are the risk factors for stroke?<|im_end|>
<|im_start|>assistant
Major risk factors for stroke include:
1. Hypertension (the single most important modifiable risk factor)
2. Atrial fibrillation
3. Diabetes mellitus
4. Hyperlipidemia
5. Smoking
...<|im_end|>
"""
```

### Step 5: Merge and Export

After training, MedAlign merges the LoRA weights back into the base model:

```
MERGE OPERATION (model.merge_and_unload())
============================================

Before merge:
    W (frozen, 4-bit) + B @ A (trainable, BF16) = separate

During merge:
    W_new = dequantize(W) + (alpha/r) * B @ A
    W_new is now FP16/BF16 (full precision merged weights)

After merge:
    Single model with no LoRA adapters
    All medical knowledge baked into the weights
    Can be further quantized to GGUF for deployment

    models/
    ├── checkpoints/sft/          # LoRA adapter only (~160 MB)
    │   ├── adapter_config.json
    │   └── adapter_model.safetensors
    └── final/sft/                # Merged full model (~14.5 GB)
        ├── config.json
        ├── model-00001-of-00003.safetensors
        ├── model-00002-of-00003.safetensors
        └── model-00003-of-00003.safetensors
```

---

## 12. VRAM Budget Analysis for RTX 3090/4090 <a name="12-vram-analysis"></a>

### Detailed VRAM Breakdown

```
VRAM BUDGET: MedAlign QLoRA SFT on RTX 3090 (24 GB)
=====================================================

STATIC ALLOCATIONS (constant during training):
+----------------------------------------------+--------+
| Component                                    | VRAM   |
+----------------------------------------------+--------+
| Base model weights (NF4 + double quant)       | 3.73 GB|
| LoRA adapter weights (BF16)                   | 0.16 GB|
|   A matrices: 32 layers x 7 modules x         |        |
|     (r x d_in) x 2 bytes                     |        |
|   B matrices: 32 layers x 7 modules x         |        |
|     (d_out x r) x 2 bytes                    |        |
| AdamW optimizer states for LoRA               | 0.32 GB|
|   (2x LoRA size: m and v per param)           |        |
| LoRA gradients                                | 0.16 GB|
| LayerNorm weights (FP32)                      | 0.01 GB|
| Embedding layer                               | 0.25 GB|
| CUDA context + kernels                        | 1.00 GB|
+----------------------------------------------+--------+
| Subtotal (static)                            | 5.63 GB|
+----------------------------------------------+--------+

DYNAMIC ALLOCATIONS (vary with batch/sequence):
+----------------------------------------------+--------+
| Activations (batch=4, seq=2048, 32 layers)    | 8-12 GB|
|   Per layer: batch * seq * hidden * 2 bytes   |        |
|   = 4 * 2048 * 4096 * 2 = 67 MB per layer    |        |
|   x 32 layers = ~2.1 GB (without checkpointing)|       |
|   + attention scores, MLP intermediates       |        |
|   + gradient checkpointing overhead           |        |
| Temporary buffers (matmul, softmax)           | 1-2 GB |
+----------------------------------------------+--------+
| Subtotal (dynamic)                           |9-14 GB |
+----------------------------------------------+--------+

TOTAL PEAK USAGE:                              14.6-19.6 GB
RTX 3090 CAPACITY:                                  24 GB
HEADROOM:                                       4.4-9.4 GB
```

### What If VRAM is Tight?

```
VRAM OPTIMIZATION LEVERS (if exceeding 22 GB threshold):
==========================================================

Lever 1: Reduce batch_size (currently 4)
    batch=4: ~16-18 GB  (default)
    batch=2: ~12-14 GB  (increase grad_accum to 16)
    batch=1: ~10-12 GB  (increase grad_accum to 32)
    Effective batch size stays at 32 in all cases!

Lever 2: Reduce max_seq_length (currently 2048)
    2048: ~16-18 GB  (default)
    1024: ~12-14 GB  (may truncate long answers)
    512:  ~10-12 GB  (aggressive, not recommended)

Lever 3: Enable gradient checkpointing
    Trades compute for memory. Recomputes activations
    during backward pass instead of storing them.
    Saves ~30-40% activation memory at ~25% speed cost.

Lever 4: Reduce LoRA rank (currently r=16)
    r=16: 0.16 GB  (default)
    r=8:  0.08 GB  (minimal savings, but helps optimizer states)
    r=4:  0.04 GB  (may lose medical accuracy)

Lever 5: Use packing=True
    Packs multiple short sequences into one 2048-length sequence.
    More efficient GPU utilization without increasing batch size.
```

### RTX 3090 vs RTX 4090 Comparison

```
+---------------------+------------+------------+
| Metric              | RTX 3090   | RTX 4090   |
+---------------------+------------+------------+
| VRAM                | 24 GB      | 24 GB      |
| Memory Bandwidth    | 936 GB/s   | 1,008 GB/s |
| CUDA Cores          | 10,496     | 16,384     |
| Tensor Cores        | 328        | 512        |
| BF16 Performance    | 71 TFLOPS  | 165 TFLOPS |
+---------------------+------------+------------+
| Est. Training Time  | 4-6 hours  | 2-3 hours  |
| (MedAlign SFT,      |            |            |
|  50K samples,       |            |            |
|  3 epochs)          |            |            |
+---------------------+------------+------------+

Both GPUs have identical VRAM, so memory configs are the same.
The RTX 4090 is roughly 2x faster due to more tensor cores.
```

---

## 13. Comparison: Standard SFT vs LoRA SFT vs QLoRA SFT <a name="13-comparison"></a>

### Side-by-Side Comparison

```
+------------------------+------------------+------------------+------------------+
| Aspect                 | Standard SFT     | LoRA SFT         | QLoRA SFT        |
+========================+==================+==================+==================+
| Base model precision   | FP16 (16-bit)    | FP16 (16-bit)    | NF4 (4-bit)      |
| Base model trainable?  | YES (all params) | NO (frozen)      | NO (frozen)      |
| Adapter added?         | No               | Yes (BF16)       | Yes (BF16)       |
| Trainable params       | 7.24B (100%)     | 41.9M (0.58%)    | 41.9M (0.58%)    |
+------------------------+------------------+------------------+------------------+
| Model weight VRAM      | 14.5 GB          | 14.5 GB          | 3.6 GB           |
| Optimizer VRAM         | 29.0 GB          | 0.32 GB          | 0.32 GB          |
| Gradient VRAM          | 14.5 GB          | 0.16 GB          | 0.16 GB          |
| Activation VRAM        | 8-12 GB          | 8-12 GB          | 8-12 GB          |
+------------------------+------------------+------------------+------------------+
| TOTAL VRAM             | ~66-70 GB        | ~23-27 GB        | ~16-18 GB        |
| Min GPU needed         | 4x A100 (80GB)   | 1x A100 (40GB)   | 1x RTX 3090 (24) |
| Fits on RTX 3090?      | NO               | BARELY           | YES (comfortably)|
+------------------------+------------------+------------------+------------------+
| Training speed         | Fastest per step | ~Same            | ~10% slower      |
| Quality (PubMedQA)     | ~55% (baseline)  | ~53%             | ~52%             |
| Quality loss vs full   | 0%               | ~2%              | ~3%              |
| Catastrophic forgetting| HIGH risk        | ZERO risk        | ZERO risk        |
+------------------------+------------------+------------------+------------------+
| Checkpoint size        | 14.5 GB          | ~160 MB          | ~160 MB          |
| Multiple tasks?        | Need full copy   | Swap adapters    | Swap adapters    |
| Merging required?      | No               | Yes (for deploy) | Yes (for deploy) |
+------------------------+------------------+------------------+------------------+
```

### The Workflow Comparison

```
STANDARD FINE-TUNING WORKFLOW:
==============================

[Load FP16 Model]           14.5 GB
        |
[Load All Optimizer States] +29.0 GB  = 43.5 GB (already too much!)
        |
[Forward Pass]              +8 GB     = 51.5 GB
        |
[Backward Pass]             +14.5 GB  = 66 GB
        |
[Update ALL 7.24B params]
        |
[Save 14.5 GB checkpoint]


LoRA SFT WORKFLOW:
==================

[Load FP16 Model]           14.5 GB
        |
[Freeze All Params]         (still 14.5 GB)
        |
[Attach LoRA Adapters]      +0.16 GB = 14.66 GB
        |
[Load LoRA Optimizer]       +0.32 GB = 14.98 GB
        |
[Forward Pass]              +8 GB    = 22.98 GB
        |
[Backward (LoRA only)]     +0.16 GB = 23.14 GB  (tight on 24 GB!)
        |
[Update 41.9M LoRA params]
        |
[Save 160 MB adapter]


QLoRA SFT WORKFLOW (MedAlign):
===============================

[Load NF4 Model]            3.6 GB    <-- The magic!
        |
[Freeze All Params]         (still 3.6 GB)
        |
[Attach LoRA Adapters]      +0.16 GB = 3.76 GB
        |
[Load LoRA Optimizer]       +0.32 GB = 4.08 GB
        |
[Forward Pass]              +8 GB    = 12.08 GB
   (dequant W on-the-fly)
        |
[Backward (LoRA only)]     +0.16 GB = 12.24 GB
   (dequant W on-the-fly)
        |
[Update 41.9M LoRA params]
        |
[Save 160 MB adapter]                 Total peak: ~16-18 GB
                                       Fits RTX 3090!
```

---

## 14. ChatML Formatting in MedAlign <a name="14-chatml"></a>

### Why ChatML?

ChatML (Chat Markup Language) is a structured format that teaches the model to:
1. Understand its role (system message)
2. Distinguish user questions from assistant responses
3. Know when to stop generating (end tokens)

### ChatML Token Structure

```
TOKEN-LEVEL VIEW OF A TRAINING EXAMPLE:
=========================================

<|im_start|>system\n                              <-- Special token (ID: 32001)
You are MedAlign, a helpful...\n                  <-- System content
<|im_end|>\n                                      <-- Special token (ID: 32002)
<|im_start|>user\n                                <-- Special token
What is hypertension?\n                           <-- User query
<|im_end|>\n                                      <-- Special token
<|im_start|>assistant\n                           <-- Special token
Hypertension, or high blood pressure, is a        <-- Model learns to generate
chronic condition where the force of blood         <-- THIS part
against artery walls is consistently too high...   <--
<|im_end|>                                        <-- Model learns to stop here

DURING TRAINING:
    Loss is computed on ALL tokens (system + user + assistant)
    The model learns the full pattern, including when to stop.

DURING INFERENCE:
    We provide: system + user + "<|im_start|>assistant\n"
    Model generates until it produces <|im_end|>
```

### Training Data Processing Pipeline

```
RAW DATA                    PROCESSED                   TOKENIZED
+-----------+               +------------+              +------------+
| question  |   format_     | ChatML     |   tokenize   | input_ids  |
| answer    | --> chatml --> | formatted  | -----------> | attention_ |
| (JSON)    |               | string     |              | mask       |
+-----------+               +------------+              | labels     |
                                                        +------------+

Example numbers for MedAlign:
- Raw samples: ~60,000
- After dedup: ~50,000-55,000
- Train split: ~44,000
- Val split:   ~5,500
- Test split:  ~5,500
- Avg tokens per sample: ~300-500
- Max sequence length: 2048
```

---

## 15. Training Hyperparameters Explained <a name="15-hyperparameters"></a>

### Complete Hyperparameter Table

```
+-----------------------------------+----------+----------------------------------+
| Hyperparameter                    | Value    | Why This Value?                  |
+===================================+==========+==================================+
| TRAINING                          |          |                                  |
+-----------------------------------+----------+----------------------------------+
| epochs                            | 3        | Standard for SFT. More risks     |
|                                   |          | overfitting on 50K samples.      |
+-----------------------------------+----------+----------------------------------+
| batch_size                        | 4        | Max that fits in VRAM with       |
|                                   |          | seq_len=2048 on 24GB GPU.        |
+-----------------------------------+----------+----------------------------------+
| gradient_accumulation_steps       | 8        | effective_batch = 4*8 = 32.      |
|                                   |          | 32 is the sweet spot for LLM SFT.|
+-----------------------------------+----------+----------------------------------+
| learning_rate                     | 2e-4     | Standard for QLoRA SFT. Higher   |
|                                   |          | than full fine-tuning (1e-5)     |
|                                   |          | because only adapters update.    |
+-----------------------------------+----------+----------------------------------+
| warmup_ratio                      | 0.03     | 3% of steps. Prevents early      |
|                                   |          | instability with large LR.       |
+-----------------------------------+----------+----------------------------------+
| weight_decay                      | 0.01     | Light regularization. Prevents   |
|                                   |          | LoRA weights from growing large. |
+-----------------------------------+----------+----------------------------------+
| lr_scheduler                      | cosine   | Smooth decay to near-zero LR.    |
|                                   |          | Better than linear for LLMs.     |
+-----------------------------------+----------+----------------------------------+
| max_grad_norm                     | 1.0      | Gradient clipping. Prevents      |
|                                   |          | exploding gradients.             |
+-----------------------------------+----------+----------------------------------+
| max_seq_length                    | 2048     | Covers 99%+ of medical QA pairs. |
|                                   |          | Longer = more VRAM.              |
+-----------------------------------+----------+----------------------------------+
| bf16                              | true     | BFloat16 mixed precision. Wider  |
|                                   |          | range than FP16, prevents NaN.   |
+-----------------------------------+----------+----------------------------------+
| packing                           | false    | Disabled: each sample has its    |
|                                   |          | own attention mask. Enable for   |
|                                   |          | speed with short sequences.      |
+-----------------------------------+----------+----------------------------------+
| MODEL / LoRA                      |          |                                  |
+-----------------------------------+----------+----------------------------------+
| r (rank)                          | 16       | Good capacity for medical QA.    |
|                                   |          | r=8 works for simpler tasks.     |
+-----------------------------------+----------+----------------------------------+
| lora_alpha                        | 32       | alpha/r = 2.0. Standard "full    |
|                                   |          | strength" LoRA scaling.          |
+-----------------------------------+----------+----------------------------------+
| target_modules                    | 7 modules| All attention + MLP projections. |
|                                   |          | Maximum coverage, best quality.  |
+-----------------------------------+----------+----------------------------------+
| lora_dropout                      | 0.05     | Light dropout on LoRA outputs.   |
|                                   |          | Extra regularization.            |
+-----------------------------------+----------+----------------------------------+
| bias                              | none     | Don't train biases. Saves params |
|                                   |          | with negligible quality impact.  |
+-----------------------------------+----------+----------------------------------+
| QUANTIZATION                      |          |                                  |
+-----------------------------------+----------+----------------------------------+
| load_in_4bit                      | true     | 4-bit = 4x compression vs FP16. |
+-----------------------------------+----------+----------------------------------+
| bnb_4bit_quant_type               | nf4      | Normal Float 4-bit. Best 4-bit  |
|                                   |          | format for neural net weights.   |
+-----------------------------------+----------+----------------------------------+
| bnb_4bit_compute_dtype            | bfloat16 | Dequantize to BF16 for compute. |
|                                   |          | Better numerical stability.      |
+-----------------------------------+----------+----------------------------------+
| bnb_4bit_use_double_quant         | true     | Saves ~0.34 GB extra memory.    |
+-----------------------------------+----------+----------------------------------+
```

### Learning Rate Schedule Visualization

```
COSINE LEARNING RATE SCHEDULE (MedAlign SFT)
=============================================

LR
2e-4 |        *****
     |      **     ***
     |    **          **
     |   *              **
     |  *                 **
     |  *                   **
     | *                      **
     |*                         ***
     |                             ****
     |                                 ********
0    +---+------+------+------+------+------+---> Steps
     0  warmup  1000   2000   3000   4000   5000
     (3%)

Total steps = (44,000 / 32) * 3 epochs = ~4,125 steps
Warmup steps = 4,125 * 0.03 = ~124 steps

Phase 1 (steps 0-124):   Linear warmup from 0 to 2e-4
Phase 2 (steps 124-4125): Cosine decay from 2e-4 to ~0

Why cosine?
- Smooth, gradual reduction
- No sudden learning rate changes that cause instability
- Approaches zero slowly, allowing fine refinement at end
- Empirically better than linear for LLM fine-tuning
```

### Gradient Accumulation Explained

```
GRADIENT ACCUMULATION: How batch=4, accum=8 gives effective_batch=32
=====================================================================

Without gradient accumulation:
    Process 32 samples at once --> 32 x 2048 tokens in GPU = OUT OF MEMORY!

With gradient accumulation (accum=8):

    Step 1: Process batch of 4 samples, compute gradients, ACCUMULATE
    Step 2: Process batch of 4 samples, compute gradients, ADD to accumulated
    Step 3: Process batch of 4 samples, compute gradients, ADD to accumulated
    Step 4: Process batch of 4 samples, compute gradients, ADD to accumulated
    Step 5: Process batch of 4 samples, compute gradients, ADD to accumulated
    Step 6: Process batch of 4 samples, compute gradients, ADD to accumulated
    Step 7: Process batch of 4 samples, compute gradients, ADD to accumulated
    Step 8: Process batch of 4 samples, compute gradients, ADD to accumulated
    ----> NOW: Average the accumulated gradients and UPDATE weights

    Total samples before update: 4 x 8 = 32 (effective batch size)

    Memory: Only ever 4 samples in GPU at once
    Math:   Equivalent to batch_size=32 (same gradient direction)

    +------+------+------+------+------+------+------+------+
    | B=4  | B=4  | B=4  | B=4  | B=4  | B=4  | B=4  | B=4  |
    | grad | grad | grad | grad | grad | grad | grad | grad |
    +------+------+------+------+------+------+------+------+
                                                              |
                                                    Accumulate all
                                                    Average gradients
                                                    UPDATE weights
                                                    Zero gradients
                                                              |
    +------+------+------+------+------+------+------+------+
    | B=4  | B=4  | B=4  | B=4  | B=4  | B=4  | B=4  | B=4  |
    | grad | grad | grad | grad | grad | grad | grad | grad |
    +------+------+------+------+------+------+------+------+
```

---

## 16. The Complete Training Pipeline <a name="16-complete-pipeline"></a>

### End-to-End Pipeline Diagram

```
THE COMPLETE MedAlign QLoRA SFT PIPELINE
==========================================

    +-----------------------+
    | HuggingFace Datasets  |
    | - medical_flashcards  |
    | - wikidoc             |
    | - chatdoctor          |
    +----------+------------+
               |
               v
    +----------+------------+
    | scripts/ingest_data.py |
    | Load & Standardize     |
    +----------+------------+
               |
               v
    +----------+------------+
    | src/data/preprocessing |
    | - clean_text()         |
    | - deduplicate_minhash()|
    | - filter_by_length()   |
    +----------+------------+
               |
               v
    +----------+------------+
    | src/data/splitters.py  |
    | 80% train / 10% val   |
    | / 10% test             |
    +----------+------------+
               |
               v
    +----------+------------+
    | src/data/tokenizers.py |
    | format_chatml()        |
    | Tokenize to input_ids  |
    +----------+------------+
               |
               v
    +---+------+------+---+
    |   |              |   |
    v   |              |   v
+-------+--+     +-----+------+
| Mistral  |     | LoRA Config |
| 7B (NF4) |     | r=16, a=32  |
| 3.6 GB   |     | 7 modules   |
+-------+--+     +-----+------+
    |   |              |
    |   v              v
    | prepare_model    get_peft_model
    | for_kbit_        (attach 224
    | training()       adapter pairs)
    |        |         |
    |        +----+----+
    |             |
    v             v
    +-------------+--------+
    | PEFT Model            |
    | Frozen NF4 base +     |
    | Trainable BF16 LoRA   |
    +----------+------------+
               |
               v
    +----------+------------+
    | TRL SFTTrainer         |
    | - Cosine LR schedule   |
    | - BF16 mixed precision |
    | - Grad accum (8 steps) |
    | - W&B logging          |
    | - VRAM monitoring      |
    +----------+------------+
               |
    +----------+--+--+------+
    |             |  |       |
    v             v  v       v
  Epoch 1     Epoch 2  Epoch 3  Checkpoints
  (loss ~2.5) (loss ~1.8) (loss ~1.5) (every 200 steps)
               |
               v
    +----------+------------+
    | merge_and_unload()     |
    | LoRA weights merged    |
    | back into base model   |
    +----------+------------+
               |
          +----+----+
          |         |
          v         v
    +-----+---+ +---+--------+
    | Adapter | | Merged      |
    | Only    | | Full Model  |
    | ~160 MB | | ~14.5 GB    |
    +---------+ +------+------+
                       |
                       v
              +--------+--------+
              | Next Steps:      |
              | - DPO Alignment  |
              | - GGUF Export    |
              | - Benchmarks     |
              +------------------+
```

### Training Timeline (Estimated)

```
TRAINING TIMELINE ON RTX 3090 (MedAlign SFT)
=============================================

Config: 44K train samples, batch=4, accum=8, 3 epochs
Steps per epoch: 44,000 / 32 = 1,375 steps
Total steps: 1,375 x 3 = 4,125 steps
Time per step: ~3-5 seconds (RTX 3090)

Total time estimate: 4,125 x 4s = ~4.6 hours

Hour 0     Hour 1     Hour 2     Hour 3     Hour 4     Hour 4.6
|----------|----------|----------|----------|----------|
|<-- Epoch 1 -------->|<-- Epoch 2 -------->|<- E3 -->|
|                      |                     |          |
| loss: 2.5 -> 1.8    | loss: 1.8 -> 1.5   | 1.5->1.3|
|                      |                     |          |
| Checkpoint at        | Checkpoint at       | Final    |
| step 200, 400,       | step 1600, 1800,   | save     |
| 600, 800, 1000,     | 2000, 2200, 2400,  |          |
| 1200, 1375          | 2600, 2750         |          |

W&B Dashboard shows:
- Training loss curve (should decrease smoothly)
- Eval loss curve (should follow training, watch for divergence)
- Learning rate curve (cosine shape)
- VRAM usage (should stay under 22 GB)
- GPU utilization (should stay above 90%)
```

---

## 17. Common Pitfalls and Debugging <a name="17-pitfalls"></a>

### Pitfall 1: Loss Explodes or Goes to NaN

```
SYMPTOM: loss = NaN at step 50-100

CAUSES & FIXES:
+---------------------+-------------------------------------------+
| Cause               | Fix                                       |
+---------------------+-------------------------------------------+
| Learning rate       | Reduce from 2e-4 to 1e-4 or 5e-5         |
| too high            |                                           |
+---------------------+-------------------------------------------+
| FP16 overflow       | Switch to bf16=True (MedAlign default)    |
| (FP16 max: 65,504)  | BF16 max: 3.39e+38                        |
+---------------------+-------------------------------------------+
| Bad training data   | Check for empty strings, special chars     |
| (empty/corrupt)     | Run validators.py before training          |
+---------------------+-------------------------------------------+
| Gradient explosion   | Enable max_grad_norm=1.0 (MedAlign default)|
+---------------------+-------------------------------------------+
```

### Pitfall 2: VRAM Out of Memory (OOM)

```
SYMPTOM: CUDA out of memory

QUICK FIXES (in order of preference):
1. Reduce batch_size: 4 -> 2 (increase grad_accum to 16)
2. Reduce max_seq_length: 2048 -> 1024
3. Enable gradient checkpointing in TrainingArguments
4. Reduce LoRA rank: r=16 -> r=8
5. Reduce target_modules: remove gate/up/down_proj (keep attention only)

MedAlign's MemoryMonitorCallback will warn at 22 GB:
    [Step 142] VRAM usage: 22.34GB (threshold: 22.0GB)
    --> Consider reducing batch_size before OOM occurs
```

### Pitfall 3: Model Outputs Garbage After Training

```
SYMPTOM: Model outputs repetitive or nonsensical text

CAUSES & FIXES:
+---------------------+-------------------------------------------+
| Cause               | Fix                                       |
+---------------------+-------------------------------------------+
| Tokenizer mismatch  | Ensure pad_token = eos_token              |
|                     | Ensure padding_side = "right"             |
+---------------------+-------------------------------------------+
| ChatML template     | Verify <|im_start|> and <|im_end|> tokens |
| formatting error    | are correctly placed in training data      |
+---------------------+-------------------------------------------+
| Too many epochs     | Reduce from 3 to 2, check val loss for    |
| (overfitting)       | divergence after epoch 2                   |
+---------------------+-------------------------------------------+
| LoRA alpha too high | Reduce alpha/r ratio. Try alpha=16, r=16  |
|                     | (scaling = 1.0 instead of 2.0)            |
+---------------------+-------------------------------------------+
```

### Pitfall 4: Training is Too Slow

```
SYMPTOM: Steps take 10+ seconds (expected: 3-5s on RTX 3090)

CHECKLIST:
[ ] Is BF16 enabled? (bf16: true in config)
[ ] Is the model on GPU? (device_map: auto)
[ ] Is packing disabled? (packing: false -- try enabling for speed)
[ ] Are you using the right CUDA version? (12.1+ recommended)
[ ] Is bitsandbytes compiled with CUDA? (pip install bitsandbytes --upgrade)
[ ] Is another process using GPU? (nvidia-smi to check)
```

### Pitfall 5: Merge Fails After Training

```
SYMPTOM: Error during model.merge_and_unload()

COMMON FIX:
    The merge requires dequantizing the full model to FP16/BF16.
    This briefly needs ~14.5 GB VRAM (the full model size).

    If you're already at 18 GB during training:
    1. Clear the trainer and training data from memory first
    2. Call torch.cuda.empty_cache()
    3. Then call merge_and_unload()

    Or: save the adapter only, then merge on a machine with more RAM:
    # On training machine:
    trainer.save_model("models/checkpoints/sft")  # ~160 MB adapter

    # On merge machine (or with more RAM):
    model = load_model_for_inference(
        model_path="models/checkpoints/sft",
        base_model="mistralai/Mistral-7B-v0.1"
    )
    # This loads base in FP16, applies adapter, merges, returns full model
```

---

## 18. Further Reading <a name="18-further-reading"></a>

### Original Papers

| Paper | Authors | Year | Key Contribution |
|-------|---------|------|------------------|
| LoRA: Low-Rank Adaptation of Large Language Models | Hu et al. | 2021 | LoRA technique |
| QLoRA: Efficient Finetuning of Quantized LLMs | Dettmers et al. | 2023 | NF4 + double quant + paged optimizers |
| LLM.int8(): 8-bit Matrix Multiplication | Dettmers et al. | 2022 | Mixed-precision decomposition |
| GPTQ: Accurate Post-Training Quantization | Frantar et al. | 2022 | Alternative quantization method |

### MedAlign-Specific References

| File | Purpose |
|------|---------|
| `src/models/backbones/language.py` | QLoRA model loading implementation |
| `src/training/sft_trainer.py` | SFT training loop with TRL |
| `src/training/callbacks.py` | VRAM monitoring (22 GB threshold) |
| `src/data/tokenizers.py` | ChatML formatting |
| `configs/train/sft.yaml` | All SFT hyperparameters |
| `configs/model/backbone.yaml` | Mistral-7B architecture details |

### Key Libraries

| Library | Version | Role in MedAlign |
|---------|---------|------------------|
| `transformers` | 4.36+ | Model loading, TrainingArguments |
| `peft` | 0.7+ | LoRA config, get_peft_model, merge_and_unload |
| `bitsandbytes` | 0.41+ | NF4 quantization, BitsAndBytesConfig |
| `trl` | 0.7+ | SFTTrainer wrapper |
| `accelerate` | 0.25+ | Device mapping, mixed precision |

---

## Glossary

| Term | Definition |
|------|------------|
| **SFT** | Supervised Fine-Tuning: training on (input, output) pairs |
| **LoRA** | Low-Rank Adaptation: trainable rank decomposition of weight updates |
| **QLoRA** | Quantized LoRA: LoRA with 4-bit quantized base model |
| **NF4** | Normal Float 4-bit: quantization format optimized for normal distributions |
| **BF16** | BFloat16: 16-bit floating point with 8-bit exponent (wider range than FP16) |
| **PEFT** | Parameter-Efficient Fine-Tuning: umbrella term for LoRA-like methods |
| **Adapter** | Small trainable module added to a frozen model |
| **Rank (r)** | Bottleneck dimension of LoRA decomposition |
| **Alpha** | LoRA scaling factor, controls adapter influence |
| **ChatML** | Chat Markup Language: structured format for conversation training |
| **Gradient Accumulation** | Accumulating gradients over multiple micro-batches |
| **Mixed Precision** | Using lower precision (BF16) for compute while keeping FP32 for critical ops |
| **Double Quantization** | Quantizing the quantization scale factors for extra memory savings |
| **Merge and Unload** | Combining LoRA weights back into the base model |
| **VRAM** | Video RAM: GPU memory used for model weights, activations, and gradients |

---

*This document is part of the MedAlign project documentation.*
*See also: [Preprocessing & Deduplication Deep Dive](preprocessing_and_deduplication.md)*
*Last updated: 2026-03-08*
