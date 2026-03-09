# Data Preprocessing & Deduplication in MedAlign

## A Complete Guide to MinHash Deduplication, Text Cleaning, and Data Quality

---

## Table of Contents

1. [Why Preprocessing Matters](#1-why-preprocessing-matters)
2. [The Problem We Are Solving](#2-the-problem-we-are-solving)
3. [Text Cleaning -- Deep Dive](#3-text-cleaning----deep-dive)
4. [Understanding Deduplication](#4-understanding-deduplication)
5. [MinHash -- The Full Picture](#5-minhash----the-full-picture)
6. [All Deduplication Methods Compared](#6-all-deduplication-methods-compared)
7. [Why MinHash Was Selected for MedAlign](#7-why-minhash-was-selected-for-medalign)
8. [Length Filtering](#8-length-filtering)
9. [Schema Validation](#9-schema-validation)
10. [The Complete Pipeline](#10-the-complete-pipeline)
11. [End-to-End Walkthrough with Real Examples](#11-end-to-end-walkthrough-with-real-examples)
12. [Impact on Model Training](#12-impact-on-model-training)
13. [Configuration Reference](#13-configuration-reference)
14. [Code Reference](#14-code-reference)
15. [Further Reading](#15-further-reading)

---

## 1. Why Preprocessing Matters

### The Core Truth

> **The quality of your training data is the single biggest determinant of your model's quality.**
> A smaller, clean dataset will always outperform a larger, noisy one.

Every major LLM training effort -- GPT-4, Llama 3, Mistral, Gemma -- spends more engineering time on **data preprocessing** than on model architecture. Data quality is not a nice-to-have; it is the foundation.

### What Happens Without Preprocessing

```
                    WITHOUT Preprocessing
                    =====================

    Raw Data (60K samples)
         │
         ▼
    ┌──────────────────────────────────────────┐
    │  Problems lurking in the data:            │
    │                                           │
    │  - 8,000 exact duplicates                 │
    │  - 4,000 near-duplicates (rephrased)      │
    │  - 1,500 entries with HTML junk           │
    │  - 800 entries that are too short ("Ok")  │
    │  - 300 entries that are too long (chapters)│
    │  - 200 entries with broken encoding       │
    └──────────────────────────────────────────┘
         │
         ▼
    Model trains on 60K samples
    but 14,800 are noise (24.7%)
         │
         ▼
    ┌──────────────────────────────────────────┐
    │  Consequences:                            │
    │                                           │
    │  - Memorizes duplicates instead of        │
    │    learning diverse knowledge             │
    │  - Generates HTML tags in responses       │
    │  - Gives one-word medical answers         │
    │  - Biased toward over-represented topics  │
    │  - Wasted GPU hours on garbage data       │
    └──────────────────────────────────────────┘
```

```
                    WITH Preprocessing
                    ==================

    Raw Data (60K samples)
         │
         ▼
    ┌──────────────────────────────────────────┐
    │  Preprocessing Pipeline:                  │
    │                                           │
    │  Step 1: Clean text (fix encoding, HTML)  │
    │  Step 2: Deduplicate (MinHash)            │
    │  Step 3: Filter by length                 │
    │  Step 4: Validate schema                  │
    └──────────────────────────────────────────┘
         │
         ▼
    Clean Data (~48-54K samples)
    100% unique, properly formatted
         │
         ▼
    ┌──────────────────────────────────────────┐
    │  Benefits:                                │
    │                                           │
    │  - Every sample teaches something new     │
    │  - Clean, well-formatted responses        │
    │  - Balanced topic coverage                │
    │  - Faster training (fewer samples)        │
    │  - Better benchmark scores                │
    └──────────────────────────────────────────┘
```

### Analogy: Cooking a Meal

Think of training a model like cooking a gourmet meal:

| Cooking | ML Training |
|---------|-------------|
| Washing vegetables | Text cleaning |
| Removing duplicates (you don't need 5 onions for a recipe that calls for 1) | Deduplication |
| Discarding rotten produce | Length/quality filtering |
| Checking you have all ingredients | Schema validation |
| The recipe | Training config |
| The final dish | Trained model |

**No chef would skip washing vegetables and throw rotten produce into the pot.** Yet many ML projects skip preprocessing and wonder why their model tastes bad.

---

## 2. The Problem We Are Solving

### MedAlign's Data Sources

MedAlign combines **60,000 medical QA pairs** from three separate HuggingFace datasets:

```
    ┌─────────────────────────────────────────────────┐
    │                                                  │
    │    Dataset 1: Medical Flashcards (30,000)        │
    │    Source: medalpaca/medical_meadow_flashcards    │
    │    Content: Clinical knowledge Q&A               │
    │                                                  │
    │    Dataset 2: WikiDoc (10,000)                   │
    │    Source: medalpaca/medical_meadow_wikidoc       │
    │    Content: Medical encyclopedia entries          │
    │                                                  │
    │    Dataset 3: ChatDoctor (20,000)                │
    │    Source: lavita/ChatDoctor-HealthCareMagic      │
    │    Content: Patient-doctor conversations          │
    │                                                  │
    └─────────────────┬───────────────────────────────┘
                      │
                      ▼
              Combined: 60,000 samples
              But how many are unique?
              How many are clean?
```

### Why Overlap Exists

These datasets were created independently, but they draw from similar medical knowledge:

```
   Dataset 1 (Flashcards)        Dataset 2 (WikiDoc)        Dataset 3 (ChatDoctor)
   ┌──────────────────┐          ┌──────────────────┐       ┌──────────────────┐
   │                  │          │                  │       │                  │
   │  "What is the    │          │  "Describe the   │       │  "Doctor, what   │
   │   treatment for  │          │   treatments     │       │   are treatments │
   │   type 2         │          │   available for  │       │   for my type 2  │
   │   diabetes?"     │          │   type 2         │       │   diabetes?"     │
   │                  │          │   diabetes       │       │                  │
   │                  │          │   mellitus."     │       │                  │
   └──────────────────┘          └──────────────────┘       └──────────────────┘
            │                           │                          │
            └───────────────────────────┼──────────────────────────┘
                                        │
                                        ▼
                            Same information,
                            three different phrasings.
                            We only need ONE.
```

### The Three Types of Duplicates

```
    ┌──────────────────────────────────────────────────────┐
    │                                                       │
    │  TYPE 1: EXACT DUPLICATES                            │
    │  "What is hypertension?" == "What is hypertension?"  │
    │  Difficulty to detect: EASY                          │
    │  Method: Simple string comparison                    │
    │                                                       │
    ├──────────────────────────────────────────────────────┤
    │                                                       │
    │  TYPE 2: NEAR-DUPLICATES                             │
    │  "What is hypertension?"                             │
    │  vs.                                                 │
    │  "What is high blood pressure (hypertension)?"       │
    │  Difficulty to detect: MEDIUM                        │
    │  Method: MinHash / SimHash / Fuzzy matching          │
    │                                                       │
    ├──────────────────────────────────────────────────────┤
    │                                                       │
    │  TYPE 3: SEMANTIC DUPLICATES                         │
    │  "What is hypertension?"                             │
    │  vs.                                                 │
    │  "Explain elevated blood pressure conditions."       │
    │  Difficulty to detect: HARD                          │
    │  Method: Embedding similarity / LLM-as-judge        │
    │                                                       │
    └──────────────────────────────────────────────────────┘
```

**MedAlign targets Type 1 and Type 2** using MinHash. Type 3 would require embedding models (expensive and overkill for our use case).

---

## 3. Text Cleaning -- Deep Dive

### What Text Cleaning Does

Text cleaning is the **first step** in the preprocessing pipeline. It normalizes raw text into a consistent format without changing the meaning.

### The Four Cleaning Operations

```
    ┌─────────────────────────────────────────────────────────────┐
    │                                                              │
    │  OPERATION 1: Unicode Normalization (NFKC)                  │
    │                                                              │
    │  Before: "The patient has ﬁbrillation and naïve T cells"    │
    │  After:  "The patient has fibrillation and naïve T cells"   │
    │                                                              │
    │  What it does:                                               │
    │  - Converts compatibility characters to their standard form  │
    │  - "ﬁ" (single ligature character) → "fi" (two characters) │
    │  - "½" → "1/2"                                              │
    │  - Fullwidth letters → normal letters                       │
    │                                                              │
    │  Why NFKC specifically:                                      │
    │  - NFC: Only canonical decomposition (minimal)              │
    │  - NFD: Decomposes everything (too aggressive)              │
    │  - NFKC: Compatibility + composition (just right)           │
    │  - NFKD: Compatibility + decomposition (too aggressive)     │
    │                                                              │
    │  Python: unicodedata.normalize("NFKC", text)                │
    │                                                              │
    ├─────────────────────────────────────────────────────────────┤
    │                                                              │
    │  OPERATION 2: HTML Tag Removal                              │
    │                                                              │
    │  Before: "Patient has <b>severe</b> <i>pneumonia</i>"       │
    │  After:  "Patient has severe pneumonia"                     │
    │                                                              │
    │  What it does:                                               │
    │  - Strips all HTML/XML tags using regex: <[^>]+>            │
    │  - Preserves the text content between tags                  │
    │  - Handles nested tags, self-closing tags, attributes       │
    │                                                              │
    │  Why needed:                                                 │
    │  - WikiDoc dataset often contains HTML formatting           │
    │  - Model should learn medical knowledge, not HTML syntax    │
    │                                                              │
    │  Regex: re.sub(r"<[^>]+>", "", text)                        │
    │                                                              │
    ├─────────────────────────────────────────────────────────────┤
    │                                                              │
    │  OPERATION 3: URL Removal                                   │
    │                                                              │
    │  Before: "See https://pubmed.ncbi.nlm.nih.gov/12345 for    │
    │           more details on treatment."                       │
    │  After:  "See  for more details on treatment."              │
    │                                                              │
    │  What it does:                                               │
    │  - Removes http:// and https:// URLs                        │
    │  - Removes www. URLs                                        │
    │  - Matches until the next whitespace                        │
    │                                                              │
    │  Why needed:                                                 │
    │  - URLs are not medical knowledge                           │
    │  - They become outdated and broken over time                │
    │  - Model might hallucinate URLs if trained on them          │
    │                                                              │
    │  Regex: re.sub(r"https?://\S+|www\.\S+", "", text)          │
    │                                                              │
    ├─────────────────────────────────────────────────────────────┤
    │                                                              │
    │  OPERATION 4: Whitespace Normalization                      │
    │                                                              │
    │  Before: "Patient   has\n\n\ttachycardia   and   fever  "  │
    │  After:  "Patient has tachycardia and fever"                │
    │                                                              │
    │  What it does:                                               │
    │  - Collapses multiple spaces into one                       │
    │  - Replaces tabs and newlines with spaces                   │
    │  - Strips leading and trailing whitespace                   │
    │                                                              │
    │  Why needed:                                                 │
    │  - Consistent tokenization (extra spaces = extra tokens)    │
    │  - Better deduplication (spaces don't affect meaning)       │
    │                                                              │
    │  Regex: re.sub(r"\s+", " ", text).strip()                    │
    │                                                              │
    └─────────────────────────────────────────────────────────────┘
```

### Order of Cleaning Operations Matters

```
    Raw Text
      │
      ▼
    Unicode Normalization     Why first? Ensures consistent characters
      │                       before pattern matching.
      ▼
    HTML Tag Removal          Why second? Must happen before whitespace
      │                       normalization (tags leave gaps).
      ▼
    URL Removal               Why third? URLs are identified by patterns
      │                       that need intact whitespace boundaries.
      ▼
    Whitespace Normalization  Why last? Cleans up gaps left by previous
      │                       operations.
      ▼
    Clean Text
```

If you reversed the order (normalize whitespace first, then remove HTML), you might accidentally merge `</b>text` into one token and fail to match the HTML pattern.

### Analogy: Cleaning a Whiteboard

```
    ┌────────────────────────────────────────────────┐
    │                                                 │
    │  Cleaning text is like cleaning a whiteboard    │
    │  before writing new notes:                      │
    │                                                 │
    │  1. Fix the broken markers (Unicode normalize)  │
    │     → Make sure all markers work the same way   │
    │                                                 │
    │  2. Erase the old sticky notes (Remove HTML)    │
    │     → Remove formatting artifacts, keep content │
    │                                                 │
    │  3. Remove the "see website" notes (Remove URLs)│
    │     → External references aren't board content  │
    │                                                 │
    │  4. Neaten the spacing (Normalize whitespace)   │
    │     → Make everything evenly spaced and tidy    │
    │                                                 │
    │  Now the whiteboard is ready for use!           │
    │                                                 │
    └────────────────────────────────────────────────┘
```

---

## 4. Understanding Deduplication

### What Is Deduplication?

Deduplication is the process of **finding and removing copies** (exact or near-exact) from a dataset. It answers the question:

> "Have I already seen something very similar to this?"

### Why It Matters for LLM Training

```
    ┌──────────────────────────────────────────────────────────┐
    │                                                           │
    │  WITHOUT DEDUP: Training on 60K samples                  │
    │                                                           │
    │  Topic Distribution:                                      │
    │                                                           │
    │  Diabetes     ████████████████████████████  (8,000 = 13%) │
    │  Hypertension ██████████████████████        (6,000 = 10%) │
    │  Pneumonia    ████████████                  (3,000 = 5%)  │
    │  Rare Disease █                             (200 = 0.3%)  │
    │                                                           │
    │  Problem: 8,000 diabetes entries, but 5,000 are dupes!   │
    │  The model thinks diabetes is 4x more important than it  │
    │  actually should be.                                      │
    │                                                           │
    ├──────────────────────────────────────────────────────────┤
    │                                                           │
    │  WITH DEDUP: Training on 48K unique samples              │
    │                                                           │
    │  Topic Distribution:                                      │
    │                                                           │
    │  Diabetes     ████████████                  (3,000 = 6%)  │
    │  Hypertension ██████████                    (2,500 = 5%)  │
    │  Pneumonia    ████████████                  (3,000 = 6%)  │
    │  Rare Disease █                             (200 = 0.4%)  │
    │                                                           │
    │  Better: Topics are more balanced. Model learns broader   │
    │  medical knowledge instead of memorizing diabetes Q&As.   │
    │                                                           │
    └──────────────────────────────────────────────────────────┘
```

### The Deduplication Spectrum

```
    Strictness Level:

    MOST STRICT                                          LEAST STRICT
    (catches fewer)                                      (catches more)
         │                                                      │
         ▼                                                      ▼
    ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐
    │  Exact   │  │  Hash    │  │  MinHash │  │  SimHash │  │ Embedding│
    │  String  │  │  Based   │  │  LSH     │  │          │  │  Based   │
    │  Match   │  │  Dedup   │  │          │  │          │  │          │
    └──────────┘  └──────────┘  └──────────┘  └──────────┘  └──────────┘
    "A" == "A"    hash(A) ==    Jaccard      Hamming       cosine(
    only          hash(A)       similarity   distance      embed(A),
                  (after        of shingle   of binary     embed(B))
                  normalize)    sets         signatures    > threshold

    Speed:  ████████████████████████████████████████████░░░░░░░░░░░░
    Fastest ───────────────────────────────────────────────── Slowest

    Coverage: ░░░░░░░░░░░░░░████████████████████████████████████████
    Least ──────────────────────────────────────────────────── Most
```

---

## 5. MinHash -- The Full Picture

### The Grand Analogy: Library Book Deduplication

Imagine you run a **medical library** with 60,000 books. Some publishers copied from each other, so you need to find duplicate books. But you have **one day** to do it.

```
    ┌──────────────────────────────────────────────────────┐
    │                                                       │
    │  APPROACH 1: Read Every Book (Brute Force)           │
    │                                                       │
    │  Compare every book against every other book.         │
    │  60,000 x 60,000 = 3.6 BILLION comparisons          │
    │  Each comparison = read both books fully              │
    │  Time: ~100 years                                    │
    │  Verdict: IMPOSSIBLE                                 │
    │                                                       │
    ├──────────────────────────────────────────────────────┤
    │                                                       │
    │  APPROACH 2: Compare Titles Only (Exact Match)       │
    │                                                       │
    │  If two books have the same title, they're dupes.    │
    │  Time: ~1 minute                                     │
    │  Problem: Different editions have different titles!   │
    │  "Cardiology 101" vs "Introduction to Cardiology"    │
    │  Verdict: TOO SIMPLE, misses too many                │
    │                                                       │
    ├──────────────────────────────────────────────────────┤
    │                                                       │
    │  APPROACH 3: The MinHash Method (Fingerprinting)     │
    │                                                       │
    │  1. Open each book to 128 random pages               │
    │  2. Write down the first sentence of each page       │
    │  3. This 128-sentence "fingerprint" represents       │
    │     the book                                         │
    │  4. Compare fingerprints (128 sentences, not         │
    │     the whole book)                                   │
    │  5. If 85%+ of sentences match, it's a duplicate     │
    │                                                       │
    │  Time: ~30 minutes                                   │
    │  Accuracy: ~95%+                                     │
    │  Verdict: FAST AND ACCURATE                          │
    │                                                       │
    └──────────────────────────────────────────────────────┘
```

### Step-by-Step: How MinHash Actually Works

Let's trace through two real medical texts:

```
    Text A: "What is the treatment for type 2 diabetes mellitus"
    Text B: "What are the treatments for type 2 diabetes"
```

#### Step 1: Shingling (Creating Word Groups)

A "shingle" is a contiguous group of words (typically 3 words). We slide a window across the text:

```
    Text A: "What is the treatment for type 2 diabetes mellitus"

    Window slides:
    ┌───────────────┐
    │What is the    │────────────────────────────────────────  Shingle 1
    └───────────────┘
         ┌───────────────┐
         │is the treatment│───────────────────────────────── Shingle 2
         └───────────────┘
              ┌───────────────────┐
              │the treatment for  │──────────────────────── Shingle 3
              └───────────────────┘
                   ┌───────────────────┐
                   │treatment for type │─────────────────── Shingle 4
                   └───────────────────┘
                        ┌──────────────┐
                        │for type 2    │────────────────── Shingle 5
                        └──────────────┘
                             ┌──────────────────┐
                             │type 2 diabetes    │─────── Shingle 6
                             └──────────────────┘
                                  ┌───────────────────────┐
                                  │2 diabetes mellitus     │── Shingle 7
                                  └───────────────────────┘

    Shingle Set A = {
        "what is the",
        "is the treatment",
        "the treatment for",
        "treatment for type",
        "for type 2",
        "type 2 diabetes",
        "2 diabetes mellitus"
    }

    ─────────────────────────────────────────────────────────

    Text B: "What are the treatments for type 2 diabetes"

    Shingle Set B = {
        "what are the",
        "are the treatments",
        "the treatments for",
        "treatments for type",
        "for type 2",
        "type 2 diabetes"
    }
```

#### Step 2: Computing Jaccard Similarity (What MinHash Estimates)

```
    Jaccard Similarity = |A INTERSECT B| / |A UNION B|

    Intersection (shingles in BOTH sets):
    ┌─────────────────────────────┐
    │  "for type 2"               │
    │  "type 2 diabetes"          │
    └─────────────────────────────┘
    |A INTERSECT B| = 2

    Union (ALL unique shingles):
    ┌─────────────────────────────┐
    │  "what is the"              │  (only A)
    │  "is the treatment"         │  (only A)
    │  "the treatment for"        │  (only A)
    │  "treatment for type"       │  (only A)
    │  "2 diabetes mellitus"      │  (only A)
    │  "what are the"             │  (only B)
    │  "are the treatments"       │  (only B)
    │  "the treatments for"       │  (only B)
    │  "treatments for type"      │  (only B)
    │  "for type 2"               │  (BOTH)
    │  "type 2 diabetes"          │  (BOTH)
    └─────────────────────────────┘
    |A UNION B| = 11

    Jaccard = 2 / 11 = 0.18 (18% similar)

    With our threshold of 0.85 (85%), these would NOT be
    flagged as duplicates.

    BUT with longer, more similar texts, the overlap would
    be much higher -- and those WOULD be caught.
```

#### Step 3: The MinHash Trick (Making It Fast)

Computing exact Jaccard is expensive for large sets. MinHash **estimates** it using hash functions:

```
    ┌──────────────────────────────────────────────────────┐
    │                                                       │
    │  For EACH of 128 hash functions:                     │
    │                                                       │
    │  1. Hash every shingle in the set                    │
    │  2. Keep only the MINIMUM hash value                 │
    │  3. That minimum IS the signature for this hash      │
    │                                                       │
    │  Example with Hash Function #1:                      │
    │                                                       │
    │  Shingles of Text A:                                 │
    │    "what is the"       → hash → 7293847              │
    │    "is the treatment"  → hash → 1847362   ← MINIMUM │
    │    "the treatment for" → hash → 9283746              │
    │    "treatment for type"→ hash → 4827361              │
    │    "for type 2"        → hash → 3748291              │
    │    "type 2 diabetes"   → hash → 6182937              │
    │    "2 diabetes melli.."→ hash → 8472913              │
    │                                                       │
    │  MinHash signature #1 for Text A = 1847362           │
    │                                                       │
    │  Shingles of Text B:                                 │
    │    "what are the"      → hash → 5829374              │
    │    "are the treatments"→ hash → 2938471              │
    │    "the treatments for"→ hash → 8374629              │
    │    "treatments for type"→hash → 1293847              │
    │    "for type 2"        → hash → 3748291   ← MINIMUM │
    │    "type 2 diabetes"   → hash → 6182937              │
    │                                                       │
    │  MinHash signature #1 for Text B = 1293847           │  (Different!)
    │                                                       │
    │  Repeat for all 128 hash functions...                │
    │                                                       │
    └──────────────────────────────────────────────────────┘

    Final Signatures:

    Text A: [1847362, 0847193, 2938471, 5839274, ..., 3847291]  (128 numbers)
    Text B: [1293847, 0847193, 7482913, 5839274, ..., 4928371]  (128 numbers)
                        ✓ match              ✓ match

    Matching positions: count how many of the 128 values are equal.
    Estimated Jaccard = (matching positions) / 128
```

### The Key Mathematical Guarantee

```
    ┌──────────────────────────────────────────────────────────┐
    │                                                           │
    │  THEOREM (MinHash Property):                             │
    │                                                           │
    │  P(MinHash_h(A) == MinHash_h(B)) = Jaccard(A, B)        │
    │                                                           │
    │  In plain English:                                        │
    │  "The probability that two MinHash values are equal       │
    │   is EXACTLY the Jaccard similarity of the original       │
    │   sets."                                                  │
    │                                                           │
    │  This means:                                              │
    │  - With 128 hash functions, we get a 128-sample          │
    │    estimate of the Jaccard similarity                     │
    │  - Standard error ≈ 1/sqrt(128) ≈ 8.8%                  │
    │  - So our estimate is accurate to within ~9%             │
    │  - More hash functions = more accuracy but more time     │
    │                                                           │
    │  Why 128 permutations in MedAlign:                       │
    │  - 64:  ~12.5% error (too inaccurate)                    │
    │  - 128: ~8.8% error  (good balance)   ← Our choice      │
    │  - 256: ~6.2% error  (diminishing returns, 2x slower)    │
    │  - 512: ~4.4% error  (overkill for 60K docs)            │
    │                                                           │
    └──────────────────────────────────────────────────────────┘
```

### Locality-Sensitive Hashing (LSH) -- The Speed Boost

Even with MinHash signatures, comparing all pairs is still O(n^2). **LSH** solves this:

```
    WITHOUT LSH:                        WITH LSH:
    ┌────────────────────────┐          ┌────────────────────────┐
    │                        │          │                        │
    │  Compare every pair:   │          │  Band the signature:   │
    │  60K x 60K = 3.6B     │          │  Split 128 values into │
    │  comparisons           │          │  bands of size b       │
    │                        │          │                        │
    │  Even with signatures, │          │  128 / 4 = 32 bands    │
    │  this is too slow.     │          │  of 4 values each      │
    │                        │          │                        │
    └────────────────────────┘          │  Two docs go into the  │
                                        │  SAME bucket only if   │
                                        │  they match on ALL 4   │
                                        │  values in ANY band.   │
                                        │                        │
                                        │  Only compare docs in  │
                                        │  the same bucket!      │
                                        │                        │
                                        │  Result: ~99% fewer    │
                                        │  comparisons needed    │
                                        └────────────────────────┘
```

```
    How LSH Banding Works:

    Signature of Doc A: [19, 08, 29, 37 | 55, 12, 48, 71 | 33, 90, ... ]
    Signature of Doc B: [19, 08, 29, 37 | 55, 44, 48, 71 | 33, 90, ... ]
                         └────Band 1────┘ └────Band 2────┘ └──Band 3──┘

    Band 1: [19,08,29,37] == [19,08,29,37]  ✅ MATCH!
    → These two docs land in the same bucket
    → Now do a full comparison only for these two
    → Avoids comparing them against the other 59,998 docs
```

---

## 6. All Deduplication Methods Compared

### Method 1: Exact String Matching

```
    How it works:         if text_a == text_b: duplicate!
    Time complexity:      O(n^2) pairs, O(L) per comparison
    What it catches:      Only identical strings
    What it misses:       Any rephrasing, extra spaces, case differences

    Example:
      "What is diabetes?"  vs  "What is diabetes?"    → DUPLICATE ✅
      "What is diabetes?"  vs  "what is diabetes?"    → NOT CAUGHT ❌
      "What is diabetes?"  vs  "What is diabetes ?"   → NOT CAUGHT ❌
```

### Method 2: Hash-Based Dedup (What MedAlign Uses as Baseline)

```
    How it works:         Normalize text → compute hash → compare hashes
    Time complexity:      O(n) single pass with a hash set
    What it catches:      Exact duplicates after normalization (lowercase, strip)
    What it misses:       Rephrased text, different word order

    Our implementation:
      text_hash = hash(text.lower().strip())
      if text_hash in seen_hashes:
          skip it  (duplicate)
      else:
          keep it  (new)

    Example:
      "What is Diabetes?"  vs  "what is diabetes?"    → DUPLICATE ✅ (same after lower)
      "What is diabetes?"  vs  "What is diabetes ?"   → DUPLICATE ✅ (same after strip)
      "What is diabetes?"  vs  "Describe diabetes."   → NOT CAUGHT ❌
```

### Method 3: MinHash LSH (What MedAlign Is Designed For)

```
    How it works:         Shingle → hash → min signature → LSH band → compare
    Time complexity:      O(n) to build signatures, ~O(n) with LSH
    What it catches:      Near-duplicates (>85% word overlap)
    What it misses:       Semantic duplicates (completely different words, same meaning)
    Library:              datasketch (Python)

    Example:
      "What is the treatment for diabetes mellitus type 2?"
      vs.
      "What are the treatments for type 2 diabetes mellitus?"
      Jaccard similarity ≈ 0.72 (below 0.85 threshold, depends on shingle size)

      "The management of hypertension includes ACE inhibitors, ARBs, and..."
      vs.
      "The management of hypertension includes ACE inhibitors, ARBs, and..."
      (with minor word changes)
      Jaccard similarity ≈ 0.92 (above 0.85, CAUGHT as duplicate ✅)
```

### Method 4: SimHash

```
    How it works:         Creates a single binary hash that preserves similarity.
                          Each bit is determined by the weighted sum of feature hashes.
    Time complexity:      O(n) to build, O(n) to compare (Hamming distance)
    What it catches:      Near-duplicates (few bit flips = high similarity)
    Tradeoff:             Less accurate than MinHash, but single hash per document
    Used by:              Google (web page dedup)

    How it differs from MinHash:
    ┌──────────────────────────────────────────────────────┐
    │  MinHash: 128 numbers per document (more accurate)   │
    │  SimHash: 1 number (64-bit hash) per document        │
    │           (faster, but less precise)                  │
    └──────────────────────────────────────────────────────┘
```

### Method 5: TF-IDF + Cosine Similarity

```
    How it works:         Vectorize each document using term frequency,
                          compute cosine similarity between all pairs.
    Time complexity:      O(n^2) pairwise comparisons
    What it catches:      Documents with similar word distributions
    Tradeoff:             Very accurate but O(n^2) makes it slow for large datasets

    Example:
      Doc A vector: [0.3, 0.0, 0.8, 0.1, 0.5]  (diabetes, flu, treatment, surgery, medication)
      Doc B vector: [0.3, 0.0, 0.7, 0.2, 0.5]
      Cosine similarity = 0.98 → DUPLICATE

    Why not for MedAlign:
      60K docs → 1.8 billion cosine computations
      Each vector is high-dimensional (vocabulary size)
      Way too slow without approximate methods
```

### Method 6: Embedding-Based Dedup

```
    How it works:         Compute dense embeddings (e.g., BGE, all-MiniLM),
                          cluster or compare by cosine similarity.
    Time complexity:      O(n) embedding + O(n log n) approximate nearest neighbor
    What it catches:      SEMANTIC duplicates (same meaning, different words)
    Tradeoff:             Requires GPU for embedding, risk of false positives

    Example:
      "What is elevated blood pressure?"   → embedding → [0.12, 0.89, ...]
      "Explain hypertension conditions."   → embedding → [0.11, 0.88, ...]
      Cosine similarity = 0.96 → SEMANTIC DUPLICATE ✅

    Why not for MedAlign:
      - We already use GPU for model training; don't want to burn GPU time on data prep
      - Risk of removing genuinely different questions that happen to be semantically close
      - MinHash catches 90%+ of our duplicates without any GPU cost
```

### Method 7: Suffix Array Based Dedup

```
    How it works:         Build a suffix array over all texts concatenated.
                          Find longest common substrings shared between documents.
    Time complexity:      O(n log n) to build, efficient for substring matching
    What it catches:      Documents sharing long verbatim passages
    Used by:              Deduplicating code, detecting plagiarism

    Why not for MedAlign:
      - Designed for substring-level overlap, not document-level similarity
      - More complex to implement
      - Overkill for our use case (we need document-level dedup, not passage-level)
```

### Side-by-Side Comparison Table

```
    ┌───────────────┬────────────┬──────────┬──────────┬──────────┬──────────┐
    │ Method        │ Catches    │ Speed    │ Accuracy │ GPU?     │ Library  │
    │               │            │ (60K)    │          │          │          │
    ├───────────────┼────────────┼──────────┼──────────┼──────────┼──────────┤
    │ Exact String  │ Identical  │ <1s      │ Low      │ No       │ Built-in │
    │ Hash-Based    │ Normalized │ <1s      │ Medium   │ No       │ Built-in │
    │ MinHash LSH   │ Near-dups  │ ~10s     │ High     │ No       │ datasketch│
    │ SimHash       │ Near-dups  │ ~5s      │ Medium   │ No       │ simhash  │
    │ TF-IDF+Cosine │ Similar    │ ~30min   │ High     │ No       │ sklearn  │
    │ Embedding     │ Semantic   │ ~5min    │ Highest  │ Yes      │ sentence-│
    │               │            │ (+GPU)   │          │          │ transf.  │
    │ Suffix Array  │ Substrings │ ~2min    │ High     │ No       │ Custom   │
    └───────────────┴────────────┴──────────┴──────────┴──────────┴──────────┘
```

---

## 7. Why MinHash Was Selected for MedAlign

```
    ┌──────────────────────────────────────────────────────────────┐
    │                                                               │
    │  DECISION MATRIX                                             │
    │                                                               │
    │  Requirements for MedAlign preprocessing:                    │
    │                                                               │
    │  1. Handle 60K documents             → Rules out O(n^2)      │
    │  2. Catch near-duplicates            → Rules out exact match │
    │  3. No GPU requirement               → Rules out embedding   │
    │  4. Tunable similarity threshold     → MinHash has this      │
    │  5. Industry-proven at scale         → MinHash used by       │
    │                                        The Pile, RedPajama,  │
    │                                        C4, Dolma, FineWeb    │
    │  6. Simple to implement              → datasketch library    │
    │  7. Memory efficient                 → 128 numbers/doc      │
    │                                        vs. full text         │
    │                                                               │
    │  Winner: MinHash LSH                                         │
    │                                                               │
    │  Runner-up: SimHash (slightly less accurate, but fine for    │
    │  web-scale. MinHash is better at our scale of 60K.)         │
    │                                                               │
    └──────────────────────────────────────────────────────────────┘
```

### How Industry Uses MinHash

```
    ┌────────────────────┬───────────────────────────────────────┐
    │ Project            │ How They Use MinHash                  │
    ├────────────────────┼───────────────────────────────────────┤
    │ The Pile           │ MinHash dedup across 800GB of text    │
    │ (EleutherAI)       │ Removed ~30% duplicates               │
    ├────────────────────┼───────────────────────────────────────┤
    │ RedPajama          │ MinHash on 30T tokens                 │
    │ (Together AI)      │ Fuzzy dedup with 5-gram shingles      │
    ├────────────────────┼───────────────────────────────────────┤
    │ C4 Dataset         │ MinHash to clean Common Crawl         │
    │ (Google)           │ Signature-based near-dedup            │
    ├────────────────────┼───────────────────────────────────────┤
    │ Dolma              │ Paragraph-level MinHash               │
    │ (AI2/OLMo)         │ With Bloom filter for scaling         │
    ├────────────────────┼───────────────────────────────────────┤
    │ FineWeb            │ MinHash + URL dedup                   │
    │ (HuggingFace)      │ Removed ~90% of Common Crawl          │
    ├────────────────────┼───────────────────────────────────────┤
    │ MedAlign           │ MinHash on 60K medical QA pairs       │
    │ (This project)     │ 128 permutations, 0.85 threshold      │
    └────────────────────┴───────────────────────────────────────┘
```

---

## 8. Length Filtering

### Why Filter by Length?

```
    TOO SHORT (< 50 characters):
    ┌──────────────────────────────────────────┐
    │ Q: "Is it bad?"                          │
    │ A: "Yes."                                │
    │                                           │
    │ Problem: No useful medical information.   │
    │ The model learns to give one-word answers.│
    └──────────────────────────────────────────┘

    JUST RIGHT (50-4,096 characters):
    ┌──────────────────────────────────────────┐
    │ Q: "What are the symptoms of pneumonia?" │
    │ A: "Common symptoms include fever, cough,│
    │     chest pain, shortness of breath, and │
    │     fatigue. In severe cases..."         │
    │                                           │
    │ Perfect: Informative, focused, trainable. │
    └──────────────────────────────────────────┘

    TOO LONG (> 4,096 characters):
    ┌──────────────────────────────────────────┐
    │ Q: "Explain the cardiovascular system."  │
    │ A: [Entire textbook chapter, 15 pages]   │
    │                                           │
    │ Problem: Exceeds model context window.    │
    │ Gets truncated during tokenization.       │
    │ Wastes training compute on cut-off text.  │
    └──────────────────────────────────────────┘
```

### The Length Distribution

```
    Expected distribution after filtering:

    Character Count
         │
    4096 ┤ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  MAX CUTOFF
         │
    3000 ┤                 ░
         │                ░░░
    2000 ┤              ░░░░░░
         │            ░░░░░░░░░
    1000 ┤          ░░░░░░░░░░░░░
         │        ░░░░░░░░░░░░░░░░
     500 ┤      ░░░░░░░░░░░░░░░░░░░
         │    ░░░░░░░░░░░░░░░░░░░░░░░
      50 ┤ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─ ─  MIN CUTOFF
         │
       0 ┼────────────────────────────────────── Number of Samples
              ░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░░

    ← Removed (too short)  │  KEPT  │  Removed (too long) →
```

### Why 50 and 4,096 Specifically?

| Threshold | Rationale |
|-----------|-----------|
| **Min: 50 chars** | A meaningful medical Q&A pair needs at least ~10 words. "What is X?" (13 chars) + "X is Y and Z." (14 chars) = 27 chars is not useful. 50 ensures both Q and A have substance. |
| **Max: 4,096 chars** | Our tokenizer's max length is 2,048 tokens. At ~4 chars per token, 4,096 characters ≈ 1,024 tokens, leaving room for the ChatML template overhead (~100 tokens for system/user/assistant tags). |

---

## 9. Schema Validation

### What Schema Validation Does

After cleaning, dedup, and filtering, we run a **structural check** to make sure every sample has the right shape.

```
    ┌──────────────────────────────────────────────────────┐
    │                                                       │
    │  Pydantic Schema: SFTSample                          │
    │                                                       │
    │  class SFTSample(BaseModel):                         │
    │      instruction: str  (min_length=1, not whitespace)│
    │      output: str       (min_length=1, not whitespace)│
    │                                                       │
    │  Valid:                                                │
    │    {"instruction": "What is X?", "output": "X is Y"} │
    │                                                       │
    │  Invalid:                                             │
    │    {"instruction": "", "output": "X is Y"}   ← Empty │
    │    {"instruction": "  ", "output": "X is Y"} ← Space │
    │    {"output": "X is Y"}  ← Missing instruction       │
    │    {"instruction": "Q?"}  ← Missing output           │
    │                                                       │
    └──────────────────────────────────────────────────────┘
```

### Why Validation Comes After Cleaning

```
    Cleaning first:     "  <b></b>  "  →  ""  →  Caught by validation (empty)
    Validation first:   "  <b></b>  "  →  Passes validation (not empty!)
                        Then after cleaning → "" → Bad sample in training!

    ORDER MATTERS: Clean first, then validate.
```

---

## 10. The Complete Pipeline

### Visual Flow Diagram

```
    ═══════════════════════════════════════════════════════════
                  MedAlign Preprocessing Pipeline
    ═══════════════════════════════════════════════════════════

    ┌─────────────────────────────────────────────────────────┐
    │  INPUT: Raw Data from 3 HuggingFace Datasets           │
    │  Total: ~60,000 medical QA pairs                       │
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
    ┌─────────────────────────────────────────────────────────┐
    │  STAGE 1: TEXT CLEANING                                 │
    │  ────────────────────                                   │
    │                                                          │
    │  For each sample:                                        │
    │    1. Unicode normalize (NFKC)                           │
    │    2. Remove HTML tags                                   │
    │    3. Remove URLs                                        │
    │    4. Normalize whitespace                               │
    │                                                          │
    │  Input:  60,000 samples                                  │
    │  Output: 60,000 samples (same count, cleaner text)      │
    │  Time:   ~5 seconds                                      │
    │                                                          │
    │  Code: src/data/preprocessing.py :: clean_dataset()      │
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
    ┌─────────────────────────────────────────────────────────┐
    │  STAGE 2: DEDUPLICATION (MinHash)                       │
    │  ──────────────────────────────                         │
    │                                                          │
    │  Algorithm:                                              │
    │    1. For each sample, combine instruction + output      │
    │    2. Lowercase and strip whitespace                     │
    │    3. Compute hash (or MinHash signature)                │
    │    4. If hash seen before → remove (duplicate)           │
    │    5. If hash is new → keep (unique)                     │
    │                                                          │
    │  Settings:                                               │
    │    - Method: MinHash LSH                                 │
    │    - Threshold: 0.85 (85% Jaccard similarity)            │
    │    - Permutations: 128                                   │
    │                                                          │
    │  Input:  60,000 samples                                  │
    │  Output: ~51,000-57,000 samples (5-15% removed)         │
    │  Time:   ~10-30 seconds                                  │
    │                                                          │
    │  Code: src/data/preprocessing.py :: deduplicate_minhash()│
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
    ┌─────────────────────────────────────────────────────────┐
    │  STAGE 3: LENGTH FILTERING                              │
    │  ─────────────────────                                  │
    │                                                          │
    │  Rule:                                                   │
    │    combined_length = len(instruction) + len(output)      │
    │    if combined_length < 50:   REMOVE (too short)         │
    │    if combined_length > 4096: REMOVE (too long)          │
    │    else: KEEP                                            │
    │                                                          │
    │  Input:  ~51,000-57,000 samples                          │
    │  Output: ~48,000-54,000 samples (2-5% removed)          │
    │  Time:   ~2 seconds                                      │
    │                                                          │
    │  Code: src/data/preprocessing.py :: filter_by_length()   │
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
    ┌─────────────────────────────────────────────────────────┐
    │  STAGE 4: SCHEMA VALIDATION                             │
    │  ──────────────────────                                 │
    │                                                          │
    │  Check:                                                  │
    │    - 'instruction' column exists and is non-empty        │
    │    - 'output' column exists and is non-empty             │
    │    - Neither field is whitespace-only                    │
    │                                                          │
    │  Input:  ~48,000-54,000 samples                          │
    │  Output: ~48,000-54,000 samples (very few removed)      │
    │  Time:   ~1 second                                       │
    │                                                          │
    │  Code: src/data/validators.py :: validate_sft_dataset()  │
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
    ┌─────────────────────────────────────────────────────────┐
    │  STAGE 5: TRAIN/VAL/TEST SPLIT                          │
    │  ─────────────────────────                              │
    │                                                          │
    │  Ratios: 80% / 10% / 10%                                │
    │  Seed: 42 (reproducible)                                 │
    │                                                          │
    │  Example with 50,000 samples:                            │
    │    Train:      40,000 samples                            │
    │    Validation:  5,000 samples                            │
    │    Test:        5,000 samples                            │
    │                                                          │
    │  Code: src/data/splitters.py :: train_val_test_split()   │
    └────────────────────────┬────────────────────────────────┘
                             │
                             ▼
    ┌─────────────────────────────────────────────────────────┐
    │  OUTPUT: Clean, Unique, Split Dataset                   │
    │                                                          │
    │  Saved to:                                               │
    │    data/processed/train/                                  │
    │    data/processed/validation/                             │
    │    data/processed/test/                                   │
    │                                                          │
    │  Tracked by: DVC (not Git)                               │
    └─────────────────────────────────────────────────────────┘

    ═══════════════════════════════════════════════════════════
     Total pipeline time: ~20-40 seconds on CPU
     Data reduction: ~10-20% removed as duplicates/noise
    ═══════════════════════════════════════════════════════════
```

### Data Flow Summary

```
    60,000 ──┐
             │  Stage 1: Clean Text
    60,000 ──┤  (same count, cleaner text)
             │
             │  Stage 2: Deduplicate
    ~54,000 ─┤  (removed ~6,000 duplicates, 10%)
             │
             │  Stage 3: Length Filter
    ~51,000 ─┤  (removed ~3,000 too-short/too-long, 5%)
             │
             │  Stage 4: Validate
    ~51,000 ─┤  (removed ~100 invalid entries, <1%)
             │
             │  Stage 5: Split (80/10/10)
             │
             ├── Train:      ~40,800
             ├── Validation:  ~5,100
             └── Test:        ~5,100
```

---

## 11. End-to-End Walkthrough with Real Examples

### Starting with 8 Raw Samples

```
    SAMPLE 1:
    Q: "What is <b>hypertension</b>? See https://webmd.com/hypertension for details."
    A: "Hypertension is a condition where blood pressure is consistently
        elevated above 130/80 mmHg."

    SAMPLE 2:
    Q: "What is hypertension?"
    A: "Hypertension is a condition where blood pressure is consistently
        elevated above 130/80 mmHg."

    SAMPLE 3:
    Q: "Describe high blood pressure (hypertension) and its definition."
    A: "Hypertension, or high blood pressure, is defined as a sustained
        blood pressure reading above 130/80 mmHg."

    SAMPLE 4:
    Q: "Hi"
    A: "Hello"

    SAMPLE 5:
    Q: ""
    A: "This is an answer without a question."

    SAMPLE 6:
    Q: "What causes anemia?"
    A: "Anemia is caused by insufficient red blood cells or hemoglobin,
        often due to iron deficiency, vitamin B12 deficiency, or chronic disease."

    SAMPLE 7:
    Q: "Explain the entire history of medicine from ancient Egypt to modern day."
    A: [5,000-word essay covering 3,000 years of medical history...]

    SAMPLE 8:
    Q: "How does aspirin work?"
    A: "Aspirin (acetylsalicylic acid) works by irreversibly inhibiting
        cyclooxygenase (COX) enzymes, specifically COX-1 and COX-2,
        which reduces the production of prostaglandins and thromboxane A2."
```

### Stage 1: Text Cleaning

```
    Sample 1 BEFORE:
    Q: "What is <b>hypertension</b>? See https://webmd.com/hypertension for details."
                 ^^^             ^^^^     ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
                 HTML tags               URL

    Sample 1 AFTER:
    Q: "What is hypertension? See for details."
    (HTML removed, URL removed, whitespace normalized)

    All other samples: minor whitespace normalization, no major changes.
```

### Stage 2: Deduplication

```
    Sample 1: hash("what is hypertension? see for details. hypertension is...") = 4829173
              → NEW, keep it. seen_hashes = {4829173}

    Sample 2: hash("what is hypertension? hypertension is a condition...") = 7382914
              → NEW, keep it. seen_hashes = {4829173, 7382914}

    Wait -- Samples 1 and 2 have DIFFERENT hashes because the cleaned
    text is different (Sample 1 has "See for details." leftover).

    With full MinHash (using shingles):
      Sample 1 vs Sample 2: Jaccard ≈ 0.78 → Below 0.85 → BOTH KEPT
      Sample 2 vs Sample 3: Jaccard ≈ 0.65 → Below 0.85 → BOTH KEPT

    With our hash-based baseline:
      All 3 have different hashes → All kept.

    Note: This is why full MinHash (with datasketch) is recommended
    for production -- it would catch Sample 2 ≈ Sample 1 at lower thresholds.

    Samples 4-8: All unique → All kept.
    Result: 8 samples (no exact duplicates in this small example).
```

### Stage 3: Length Filtering (min=50 characters)

```
    Sample 1: "What is hypertension? See for details." (39) +
              "Hypertension is a condition..." (80) = 119 chars
              → KEPT ✅ (119 >= 50)

    Sample 2: Similar length → KEPT ✅

    Sample 3: Similar length → KEPT ✅

    Sample 4: "Hi" (2) + "Hello" (5) = 7 chars
              → REMOVED ❌ (7 < 50, too short!)

    Sample 5: "" (0) + "This is an answer..." (39) = 39 chars
              → REMOVED ❌ (39 < 50, too short!)

    Sample 6: "What causes anemia?" (19) + "Anemia is caused..." (120) = 139 chars
              → KEPT ✅

    Sample 7: Question (65) + Answer (5,000) = 5,065 chars
              → REMOVED ❌ (5,065 > 4,096, too long!)

    Sample 8: "How does aspirin work?" (22) + "Aspirin works..." (200) = 222 chars
              → KEPT ✅

    Result: 5 samples remaining (removed 3).
```

### Stage 4: Schema Validation

```
    Sample 1: instruction="What is hypertension?..." ✅, output="Hypertension is..." ✅ → VALID
    Sample 2: instruction="What is hypertension?" ✅, output="Hypertension is..." ✅ → VALID
    Sample 3: instruction="Describe high blood..." ✅, output="Hypertension, or..." ✅ → VALID
    Sample 6: instruction="What causes anemia?" ✅, output="Anemia is caused..." ✅ → VALID
    Sample 8: instruction="How does aspirin work?" ✅, output="Aspirin works by..." ✅ → VALID

    Result: 5 samples remaining (all valid).
```

### Stage 5: Split (80/10/10)

```
    With 5 samples and seed=42:
      Train:      4 samples (Samples 1, 3, 6, 8)
      Validation: 1 sample  (Sample 2)
      Test:       0 samples (too few to split further)

    In reality with ~50,000 samples:
      Train:      ~40,000
      Validation:  ~5,000
      Test:        ~5,000
```

### Final Result

```
    ┌──────────────────────────────────────────────────────────┐
    │                                                           │
    │  Started with: 8 raw samples                             │
    │                                                           │
    │  After cleaning:      8  (no samples removed, text fixed)│
    │  After dedup:         8  (no exact dupes in this example)│
    │  After length filter: 5  (removed: "Hi/Hello", empty Q,  │
    │                           and the 5,000-word essay)      │
    │  After validation:    5  (all structurally valid)         │
    │  After split:         4 train + 1 val + 0 test           │
    │                                                           │
    │  Reduction: 37.5% (3 out of 8 removed)                   │
    │                                                           │
    └──────────────────────────────────────────────────────────┘
```

---

## 12. Impact on Model Training

### Duplicates Cause Overfitting

```
    ┌──────────────────────────────────────────────────────────┐
    │                                                           │
    │  WITH DUPLICATES:                                        │
    │                                                           │
    │  Training Data:                                           │
    │    "What is diabetes?" → "Diabetes is..."  (x15 copies)  │
    │    "What is anemia?"   → "Anemia is..."    (x2 copies)   │
    │    "What is stroke?"   → "Stroke is..."    (x1 copy)     │
    │                                                           │
    │  Model sees diabetes 15x more than stroke.               │
    │  Result: Model is great at diabetes, terrible at stroke. │
    │                                                           │
    │  Benchmark: 55% on diabetes questions, 20% on others.    │
    │                                                           │
    ├──────────────────────────────────────────────────────────┤
    │                                                           │
    │  WITHOUT DUPLICATES:                                     │
    │                                                           │
    │  Training Data:                                           │
    │    "What is diabetes?" → "Diabetes is..."  (x1 copy)     │
    │    "What is anemia?"   → "Anemia is..."    (x1 copy)     │
    │    "What is stroke?"   → "Stroke is..."    (x1 copy)     │
    │                                                           │
    │  Model sees each topic equally.                          │
    │  Result: Balanced knowledge across all conditions.        │
    │                                                           │
    │  Benchmark: 48% across all topics (more balanced).        │
    │                                                           │
    └──────────────────────────────────────────────────────────┘
```

### Short Samples Teach Bad Habits

```
    Training on:  Q: "Is it bad?"  A: "Yes."

    Model learns: Short, vague answers are acceptable for
                  medical questions.

    At inference:
      User: "Should I take aspirin with blood thinners?"
      Model: "No."

    That's a DANGEROUS one-word answer for a question that
    requires nuance about drug interactions.
```

### Training Efficiency

```
    ┌──────────────────────────────────────────────────────────┐
    │                                                           │
    │  WITH preprocessing:                                     │
    │    48,000 unique, quality samples                        │
    │    Training time: ~4 hours                               │
    │    Every gradient update teaches something NEW            │
    │                                                           │
    │  WITHOUT preprocessing:                                  │
    │    60,000 samples (12K duplicates + noise)               │
    │    Training time: ~5 hours (25% more)                    │
    │    25% of compute is WASTED on duplicates                │
    │    Model scores WORSE on benchmarks                      │
    │                                                           │
    │  Preprocessing saves ~1 hour of RTX 3090 time            │
    │  AND produces a better model.                            │
    │                                                           │
    └──────────────────────────────────────────────────────────┘
```

---

## 13. Configuration Reference

All preprocessing settings are in `configs/data/preprocessing.yaml`:

```yaml
preprocessing:
  deduplication:
    method: minhash        # Algorithm: minhash | simhash | exact
    threshold: 0.85        # Jaccard similarity threshold (0.0-1.0)
                           #   0.7 = aggressive (catches more, risks false positives)
                           #   0.85 = balanced (our choice)
                           #   0.95 = conservative (catches fewer, safer)
    num_perm: 128          # Number of hash permutations
                           #   64 = faster, less accurate
                           #   128 = good balance (our choice)
                           #   256 = slower, more accurate

  filtering:
    min_length: 50         # Minimum combined Q+A character length
    max_length: 4096       # Maximum combined Q+A character length
    remove_urls: true      # Strip http/https URLs
    remove_html: true      # Strip HTML/XML tags

  cleaning:
    lowercase: false       # Do NOT lowercase (preserves medical abbreviations like "ACE", "BP")
    strip_whitespace: true # Remove leading/trailing whitespace
    normalize_unicode: true # NFKC normalization
```

### Why `lowercase: false`?

```
    Medical text contains critical abbreviations:
      "ACE inhibitors" (Angiotensin-Converting Enzyme)
      "BP 130/80"      (Blood Pressure)
      "HIV/AIDS"       (Human Immunodeficiency Virus)
      "DNA"            (Deoxyribonucleic Acid)

    If we lowercase: "ace inhibitors" → model might confuse with "ace" (noun)
    Keep original case → model learns proper medical terminology.
```

---

## 14. Code Reference

### Entry Point

```bash
# Run the full preprocessing pipeline
python scripts/ingest_data.py --type sft --config configs/data/datasets.yaml
```

### Key Source Files

| File | Purpose |
|------|---------|
| `src/data/preprocessing.py` | `clean_text()`, `deduplicate_minhash()`, `filter_by_length()`, `preprocess_pipeline()` |
| `src/data/validators.py` | `SFTSample` Pydantic model, `validate_sft_dataset()` |
| `src/data/splitters.py` | `train_val_test_split()` |
| `src/data/loaders.py` | `load_sft_dataset()` from HuggingFace |
| `scripts/ingest_data.py` | CLI entry point orchestrating the full pipeline |
| `configs/data/preprocessing.yaml` | All preprocessing hyperparameters |
| `tests/unit/test_preprocessing.py` | 9 unit tests for preprocessing functions |

### Function Call Chain

```
    scripts/ingest_data.py :: ingest_sft()
        │
        ├── src/data/loaders.py :: load_sft_dataset(config)
        │       → Downloads from HuggingFace, standardizes columns
        │
        ├── src/data/preprocessing.py :: preprocess_pipeline(dataset)
        │       │
        │       ├── clean_dataset(dataset)
        │       │       └── clean_text(text)  [for each sample]
        │       │
        │       ├── deduplicate_minhash(dataset, threshold=0.85)
        │       │
        │       └── filter_by_length(dataset, min=50, max=4096)
        │
        ├── src/data/validators.py :: validate_sft_dataset(dataset)
        │
        ├── src/data/splitters.py :: train_val_test_split(dataset)
        │
        └── Save to data/processed/{train,validation,test}/
```

---

## 15. Further Reading

### Papers

| Paper | Year | Relevance |
|-------|------|-----------|
| [Broder, "On the resemblance and containment of documents"](https://www.cs.princeton.edu/courses/archive/spring04/cos598B/bib/BroderCFM-minwise.pdf) | 1997 | Original MinHash paper |
| [Indyk & Motwani, "Approximate Nearest Neighbors"](https://www.cs.princeton.edu/courses/archive/spring13/cos598C/Gionis.pdf) | 1998 | LSH foundations |
| [Lee et al., "Deduplicating Training Data Makes Language Models Better"](https://arxiv.org/abs/2107.06499) | 2021 | Impact of dedup on LLM quality |
| [Penedo et al., "The FineWeb Datasets"](https://arxiv.org/abs/2406.17557) | 2024 | MinHash at web scale |
| [Soldaini et al., "Dolma: an Open Corpus of 3T Tokens"](https://arxiv.org/abs/2402.00159) | 2024 | Paragraph-level MinHash |

### Libraries

| Library | Purpose | Install |
|---------|---------|---------|
| [datasketch](https://ekzhu.com/datasketch/) | MinHash, LSH, HyperLogLog | `pip install datasketch` |
| [simhash-py](https://github.com/seomoz/simhash-py) | SimHash implementation | `pip install simhash` |
| [deduplicate-text-datasets](https://github.com/google-research/deduplicate-text-datasets) | Google's suffix array dedup | GitHub clone |

### Blog Posts

- [Pinecone: "MinHash for Beginners"](https://www.pinecone.io/learn/series/faiss/locality-sensitive-hashing/)
- [HuggingFace: "The FineWeb Recipe"](https://huggingface.co/spaces/HuggingFaceFW/blogpost-fineweb-v1)

---

*This document is part of the [MedAlign](../README.md) project documentation. See also: [Architecture](architecture.md) | [Data Dictionary](data_dictionary.md)*
