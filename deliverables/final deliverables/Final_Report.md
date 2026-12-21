# Squeezing the KV cache: from simulation to an FPGA

**IE 421 · Final project · Fall 2026**

## Project team

*University of Illinois Urbana-Champaign*

| Name | Degree and major | Email | Biography |
|---|---|---|---|
| Tian Sun (Sam) | Ph.D. in Industrial Engineering | [tiansun2@illinois.edu](mailto:tiansun2@illinois.edu) | [View bio](#tian-sun) |
| Ray Yang | Undergraduate in Electrical and Computer Engineering | [rayy2@illinois.edu](mailto:rayy2@illinois.edu) | [View bio](#ray-yang) |
| Gauresh Maheshwary | Undergraduate in Computer Engineering | [gauresh2@illinois.edu](mailto:gauresh2@illinois.edu) | [View bio](#gauresh-maheshwary) |
| Aditya Saxena | Undergraduate in Electrical and Computer Engineering | [saxena11@illinois.edu](mailto:saxena11@illinois.edu) | [View bio](#aditya-saxena) |

<!-- Each teammate can replace the two dashes in their row and complete their profile in Section 12. Keep the section headings unchanged so the links work. -->

---


> **In one paragraph.** A language model stores a *key* and a *value* vector for every token it has read. That store is the KV cache, and it grows with every token and every user. We tested 27 ways to compress it on Qwen2.5-0.5B and turned the best ideas into nine algorithms (A1–A9). We then wrote a real pretrained LLM (SimpleStories-V2-1.25M) in SystemVerilog, merged the nine algorithms into it and ran them on an AMD Alveo U55C FPGA. **8-bit keys with 4-bit values (A5/A8) shrank the cache by 60% in simulation and 54.5% on the board.** It ran in exactly the same FPGA cycles as uncompressed INT16, at about 1–2% loss. 4-bit keys break exact number recall. Head-dimension reduction (PCA) failed on both platforms. A single CPU thread was still faster than our 100 MHz FPGA, so the result we can claim is memory, not speed.

| | Simulation (Qwen2.5-0.5B) | Board (SimpleStories-1.25M on U55C) |
|---|---|---|
| Recommended format | K8 V4, asymmetric, power-of-2 scales (A8) | Mode M2 (A5 = A8) |
| Cache saved | 60.0% | 54.54% mean live KV bytes |
| Cost | ≤ 2.22% worst loss on unseen data | +2.35% perplexity, −0.44 pt top-1 |
| Speed | 1.00× multiplies per step | 1.00× core cycles vs INT16 |
| Correctness | 27 configs, all tests pass | 480 / 480 board calls match the reference |

Slides: the project deck (with speaker notes) is linked from the team's submission.

---

## Contents

1. [What a KV cache is](#1-what-a-kv-cache-is)
2. [The nine algorithms](#2-the-nine-algorithms)
3. [Design choices and why](#3-design-choices-and-why)
4. [Simulation results on Qwen2.5-0.5B](#4-simulation-results-on-qwen25-05b)
5. [The LLM in hardware: SimpleStories in SystemVerilog](#5-the-llm-in-hardware-simplestories-in-systemverilog)
6. [Integration: V2 → V5 on the U55C](#6-integration-v2--v5-on-the-u55c)
7. [Board results](#7-board-results)
8. [Where this matters: uses by sector](#8-where-this-matters-uses-by-sector)
9. [Limitations and next steps](#9-limitations-and-next-steps)
10. [Reproduce everything](#10-reproduce-everything)
11. [Repository map](#11-repository-map)
12. [Team biographies](#12-team-biographies)

---

## 1. What a KV cache is

An LLM writes one token at a time. To choose each new token it looks back at every token so far. Without memory, writing 1,000 tokens means re-reading 1 + 2 + … + 1,000 = **500,500** tokens.

The fix is a notebook. Each token leaves two vectors behind:

- **Key (K):** what this token is about, used for matching.
- **Value (V):** what this token contributes once it matches.

The new token's **query (Q)** is compared with every stored key. The best matches decide how much of each value to mix in. The old tokens are never recomputed, so 500,500 token passes become 1,000.

The catch is that the notebook never stops growing:

```
Qwen2.5-0.5B, per token at INT16:
24 layers × 2 (K and V) × 2 KV heads × 64 numbers × 2 bytes = 12 KB
4k tokens → 48 MB      32k tokens → 384 MB      per conversation
```

Qwen uses **grouped-query attention**: 14 query heads share 2 KV heads. That already makes the cache 7× smaller, but it also means every stored error is read by 7 heads. A 16 GB budget holds 336 4k-token conversations at INT16, 840 with K8 V4 (2.5×) and 1,213 with K4 V4.

---

## 2. The nine algorithms

All compression is simulated as *quantize then immediately dequantize*, so attention sees exactly what a real compressed cache would return. Memory and compute savings are computed analytically ([master spec](../../KV%20Cache%20Compression%20Master%20Spec.pdf) §6–7).

**Toy example of quantization.** Six key values, a 4-bit symmetric ruler from −7 to +7, one scale per group:

| Original | 4-bit code | Rebuilt | Error |
|---:|---:|---:|---:|
| 0.82 | +6 | 0.797 | 0.023 |
| −0.41 | −3 | −0.399 | 0.011 |
| 0.07 | +1 | 0.133 | 0.063 |
| 0.55 | +4 | 0.531 | 0.019 |
| −0.93 | −7 | −0.930 | 0.000 |
| 0.30 | +2 | 0.266 | 0.034 |

`s = max|x| / 7 = 0.93 / 7 = 0.133`. That gives six 4-bit codes plus one scale, 4× smaller than 16 bits per number.

| # | Algorithm | Idea | Configs | File |
|---|---|---|---|---|
| A1 | INT16 reference | No compression. Every loss is measured against it. | `fp`, `int16` | [alg1](../../algorithms/alg1_int16_reference.py) |
| A2 | Uniform symmetric | Ruler centred on zero, one scale per group | `k8v8_sym_exact`, `k4v4_sym_exact` | [alg2](../../algorithms/alg2_uniform_symmetric.py) |
| A3 | Uniform asymmetric | Ruler fitted to each group's min and max (scale + zero point) | `k8v8/k4v4_asym_exact`, `_tokK` | [alg3](../../algorithms/alg3_uniform_asymmetric.py) |
| A4 | Power-of-2 shift | Scale rounded **up** to 2ⁿ, so multiply/divide become shifts | `k8v8/k4v4 sym/asym pow2` | [alg4](../../algorithms/alg4_pow2_shift.py) |
| A5 | Mixed K/V precision | 8-bit keys + 4-bit values, and the reverse | `k8v4_*`, `k4v8_*` | [alg5](../../algorithms/alg5_mixed_kv_precision.py) |
| A6 | Head-dim reduction | Keep 48 or 32 of 64 dims with a learned PCA basis | `r48`, `r32`, `kr32`, `vr32` | [alg6](../../algorithms/alg6_headdim_reduction.py) |
| A7 | Head-dim + quantization | PCA, then quantize the coefficients | `r48_*`, `r32_*` | [alg7](../../algorithms/alg7_headdim_plus_quant.py) |
| A8 | Universal policy | One format for every prompt, picked by a cost/benefit score | K8 V4 asym pow2 | [alg8](../../algorithms/alg8_final_context_aware.py) |
| A9 | Dynamic policy | A tiny detector reads the prompt and picks a format per kind of text | K4 V4 or K8 V4 | [alg9](../../algorithms/alg9_dynamic_context_aware.py) |

Each file is standalone (torch + transformers only). It contains its own quantizer, cache subclass and memory accounting, and every change to the cache path is tagged `# KV CHANGE:`. Test 8 checks that each file produces the same logits as the experiment code to within 1e-5.

### A2 vs A3: where should the ruler start?

A toy key channel sits between −0.2 and 1.0. A symmetric 4-bit ruler spans −1 … +1, so only 9 of its 15 marks land on data and the step is 0.143. An asymmetric ruler fits −0.2 … 1.0 with all 16 marks, a step of 0.080. On Qwen at INT4 (prose) that is **+8.3% loss vs +1.5%**. The price is one zero point per group: 8 more stored bits and one subtract.

### A4: turning a multiply into a shift

Hardware never divides. It multiplies by a precomputed `1/s`, which costs a DSP slice. With `s = 2⁻²` the same operation is `q = x << 2`, plain wiring. Rounding `s` **up** never clips the largest value, but costs up to 1 bit of precision.

| What it costs | Exact scale | Power of 2 |
|---|---:|---:|
| Loss, INT8 asym (prose) | 0.00% | 0.05% |
| Loss, INT4 asym (prose) | 1.46% | 2.85% |
| Multiplies per step (Qwen, analytic) | 1.14× | 1.00× |
| Core time on the U55C (measured) | 1.23–1.34× | 1.00× |

### A5: keys need more bits than values

At the same 60% memory saving, the split matters:

| Loss vs INT16 | Prose % | Long docs % | Code % | Numbers % | Retrieval pp |
|---|---:|---:|---:|---:|---:|
| **K8 V4** | 0.76 | 1.01 | 0.53 | −0.09 | 0.0 |
| K4 V8 | 1.62 | 2.67 | 1.88 | 2.39 | 14.4 |

Keys decide *where* attention looks, and softmax magnifies their errors. Values are averaged, so their errors partly cancel. The hardware agrees. Our RTL model gives perplexity 11.89 (K8V4) vs 12.50 (K4V8). On the U55C we measured key reconstruction error of 0.47% at 8 bits vs 8.02% at 4.

### A6/A7: fewer numbers per word, a good idea that failed

PCA kept 98.5% / 94.8% of key energy at 48 / 32 dims, and 91.1% / 77.6% of value energy. Loss was still **+133%** perplexity on prose (r48) and **+677%** on long documents. On the board, 24 of 32 dims gave **+107%** perplexity and ran 5–22× slower. Keys are stored after RoPE, which keeps rotating them as position grows. A basis learned on 512-token windows drifts at 2,000+ tokens. Calibrating on 2,048 tokens cut prose loss from +133% to +57%: better, but far over 3%. **High retained energy did not mean low loss.**

### A8 and A9: choosing a format

A8 always uses K8 V4. A9 checks five rules in order and stops at the first match:

| Rule | Context | Format |
|---|---|---|
| digits > 5.4% of characters | Numbers | K8 V4 |
| repeated sentences > 48% | Retrieval | K8 V4 |
| code symbols > 4.1% | Code | K4 V4 |
| 2,048 tokens or more | Long document | K8 V4 |
| anything else | Short prose | K4 V4 |

Numbers never get 4-bit keys. On unseen data the detector was right on 100% of prompts. A9 saved **64.9%** on average with worst loss 2.94%, against **60.0%** and 2.22 for A8. The +4.9 points are below the 10-point bar we set *before* running anything for adding a second hardware format, so **the hardware recommendation is A8**. A9 stays as the documented option.

---

## 3. Design choices and why

| Choice | Why | What the data showed |
|---|---|---|
| INT16 as the reference | It is how the FPGA stores the cache today | INT16 = float exactly (0.00% loss) |
| Asymmetric for keys | Key channels sit off-centre | INT4: +1.5% vs +8.3% symmetric |
| Power-of-2 scales | Shifts instead of DSP multipliers | Free at INT8, +1.4 points at INT4. Board: 1.00× vs 1.23–1.34× cycles |
| Per-channel K, per-token V (KIVI) | Isolates outlier key channels | Per-token keys: +115% loss |
| Groups of 32 | Balances fit against metadata | Metadata ≈ 8% of K8 V4 bits |
| 32-token key buffer | A per-channel ruler needs the whole group. Without the buffer a lone new token gets a perfect ruler of its own. | Board bytes drop 16% (36,783 → 30,848) when a group closes |
| PCA, uncentered, prose + code calibration | Keep key offsets; cover code | Failed: RoPE drift at long context |
| Score = mem% + compute% − 10 × loss, loss ≤ 3% | A loss must buy real savings: 3% loss needs > 30 points of savings | Universal pick unchanged at W = 5 and W = 20 |
| 10% funnel before retrieval | Skip slow generation tests for clear losers | 12 of 27 settings went on |
| Selection / confirmation splits | Picking the best of 27 on the same data flatters the winner | Every winner stayed under 3% on unseen data |
| Rule-based detector | Transparent, near-zero runtime cost | 100% context accuracy on the confirmation split |

**Grouping toy example.** In a 4-token × 6-channel key table, channel 3 holds values near 10 while the rest sit within ±0.4. One ruler per *token* gets a step of 1.47, so five of six channels round to 0. One ruler per *channel* gives channel 3 its own big ruler and the others steps of about 0.06.

The full per-choice discussion is in [REPORT.md §2](../../REPORT.md). Every deviation from the spec is listed in [DECISIONS.md](../../DECISIONS.md).

---

## 4. Simulation results on Qwen2.5-0.5B

**Setup.** Qwen2.5-0.5B in float32, 24 layers, 14 query / 2 KV heads, head_dim 64. Five kinds of text:

- short prose: WikiText-2;
- long documents: PG-19, scoring the last 1,024 of 2,048 tokens;
- code: HumanEval;
- numbers: GSM8K;
- exact retrieval: passkey and key-value lookup generated locally, with paired prompts across configs.

Loss is relative to INT16: % perplexity for text, accuracy points for retrieval.

| Format | Memory saved | Prose % | Long docs % | Code % | Numbers % | Retrieval pp |
|---|---:|---:|---:|---:|---:|---:|
| INT16 (A1) | 0% | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 |
| K8 V8 asym, pow 2 | 47.7% | 0.05 | 0.02 | −0.01 | 0.06 | 0.0 |
| **K8 V4 asym, pow 2 (A8)** | **60.0%** | 0.76 | 1.01 | 0.53 | −0.09 | 0.0 |
| K8 V4 asym, exact | 58.5% | 0.23 | 0.56 | 0.46 | −0.11 | 0.0 |
| K4 V8 asym, pow 2 | 60.0% | 1.62 | 2.67 | 1.88 | 2.39 | 14.4 |
| K4 V4 asym, exact | 70.8% | 1.46 | 2.01 | 1.65 | 0.54 | 4.4 |
| K4 V4 asym, pow 2 | 72.3% | 2.85 | 3.57 | 2.35 | 2.24 | 17.8 |
| K4 V4 sym, exact | 72.3% | 8.34 | 15.8 | 7.79 | 6.49 | filtered |
| K4 V4 sym, pow 2 | 73.8% | 45.4 | 64.7 | 29.6 | 28.5 | filtered |
| K4 V4, per-token keys | 70.8% | 115 | 114 | 59.7 | 85.3 | filtered |
| Keep 48 dims (A6) | 24.8% | 133 | 677 | 115 | 147 | filtered |
| 32 dims, K8 V8 (A7) | 73.8% | 464 | 1,413 | 415 | 758 | filtered |

**Exact retrieval: 4-bit keys forget numbers as context grows.** Key-value lookup accuracy, 30 trials per bar (one trial = 3.3 points):

| Format | 1,024 tokens | 2,048 tokens | 4,096 tokens |
|---|---:|---:|---:|
| INT16 | 97% | 87% | 87% |
| K8 V4 pow 2 | 93% | 90% | 87% |
| K4 V4 exact | 90% | 90% | 77% |
| K4 V4 pow 2 | 80% | 70% | 67% |

Passkey retrieval was 100% for all four. Only K8 V4 stays inside the 3% band past 50% memory saved.

**Final policy on the confirmation split:**

| Kind of text | A9 picks | Loss | Memory saved |
|---|---|---:|---:|
| Short prose | K4 V4 | 2.94% | 72.3% |
| Code | K4 V4 | 2.22% | 72.3% |
| Long documents | K8 V4 | 1.03% | 60.0% |
| Numbers | K8 V4 | 0.56% | 60.0% |
| Exact retrieval | K8 V4 | 2.22 pp | 60.0% |

| Figure | Shows |
|---|---|
| ![](../../results/tradeoff_short_prose.png) | Memory saved vs loss, short prose |
| ![](../../results/retrieval_vs_length.png) | Retrieval accuracy vs context length |
| ![](../../results/k_vs_v.png) | K8V4 vs K4V8 by context |
| ![](../../results/pca_energy.png) | PCA retained energy per layer |

All five trade-off plots, the paired bar charts and full tables are in [results/](../../results/) and [results/tables.md](../../results/tables.md). The detailed write-up is [REPORT.md](../../REPORT.md).

---

## 5. The LLM in hardware: SimpleStories in SystemVerilog

We implemented **SimpleStories-V2-1.25M**, a pretrained Llama-style storyteller, directly in RTL so the cache formats could be tested where they would actually live.

| Layers | Width | Query / KV heads | Head dim | Vocabulary | Weights |
|---:|---:|---:|---:|---:|---|
| 4 | 128 | 4 / 2 (GQA) | 32 | 4,019 | INT8 |

```mermaid
flowchart LR
  E[Embed] --> N1[RMSNorm] --> QKV --> R[RoPE] --> KV[(KV cache codec)]
  KV --> A[Attention] --> N2[RMSNorm] --> S[SwiGLU] --> T[next token]
  style KV fill:#F9DCC8,stroke:#C2410C
```

**Design choices.**

- **One shared multiply engine.** A 32-lane matrix-vector unit does every matmul, one 256-bit weight word per cycle.
- **INT8 weights, 16-bit activations,** rescaled per row, with formats chosen from measured ranges on held-out stories.
- **Tables for hard maths.** Square roots, exponentials, sigmoid and RoPE are look-up tables. There is no floating point.
- **Cache codec as its own block.** It compresses on write and decompresses on read, so a format can change without touching attention.
- **Two homes for the cache:** on-chip BRAM or the U55C's HBM over AXI.
- **Bit-exact or it doesn't count.** Tokens, all 341 intermediate tensors and the cache image match Python, and 62 of 62 tests pass.

**Fixed point costs almost nothing.** Float perplexity was 11.715, our fixed point 11.731, and the two agreed on the top word 97.1% of the time.

**Seven cache modes** (16 held-out stories, 3,227 tokens):

| Mode | INT16 | INT8 | K8 V4 | GINT4 | K4 V8 | INT4 | P2 INT4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Δ perplexity vs float | +0.016 | +0.017 | +0.180 | +0.301 | +0.783 | +1.023 | +2.373 |
| Same top word as INT16 | 100% | 99.0% | 91.7% | 89.0% | 84.4% | 82.9% | 76.1% |

This is the same story as the simulation: 8 bits is free, keys are fragile (K8 V4 beats K4 V8 by 4×), and small groups rescue INT4 (GINT4 cuts INT4's loss by 70%).

Code and docs: [fpga_simplestories_kv/](../../fpga_simplestories_kv/README.md), [architecture](../../fpga_simplestories_kv/docs/architecture.md), [results](../../fpga_simplestories_kv/results/RESULTS.md).

---

## 6. Integration: V2 → V5 on the U55C

We put all nine algorithms into **one grouped U55C image at 100 MHz**. The host writes a mode register (0–7) before each call, so switching formats needs no rebuild.

| Algorithm | Idea | Mode | Format on the board |
|---|---|---|---|
| A1 | INT16 reference | M0 | K16 V16 |
| A2 | Uniform symmetric | M4 | K4 V4, exact scale |
| A3 | Uniform asymmetric | M5 | K4 V4, exact scale |
| A4 | Power-of-2 shift | M1 | K4 V4 symmetric, shifts |
| A5 | Mixed precision | M2 | K8 V4 asymmetric, shifts |
| A6 | Head-dim reduction | M6 | 24 of 32 channels, 16-bit |
| A7 | Head-dim + quant | M7 | 24 of 32 channels, K8 V8 |
| A8 | Universal policy | M2 | picks A5's format in software |
| A9 | Dynamic policy | M3 / M2 | K4 V4 or K8 V4, per prompt |

A8 and A9 only choose a mode, so they reuse the board measurements of the mode they pick.

**Four builds to a board that gives the right answer.** V1 was the original seven-mode design, verified in simulation. Each later step meant building on EWS for hours, testing on `hft01`, reading the counters and fixing:

| Build | Change | Outcome |
|---|---|---|
| V2 | All nine algorithms in a new grouped cache beside the transformer core: divider codec, shift codecs, PCA with a basis ROM | Routing congestion; timing failed (−25 ns slack) |
| V3 | Pipelined the dot products, matrix-vector unit, attention and KV cache; spread placement; kernel clock 300 → 100 MHz | Routed and met timing, but on `hft01` the board's tokens differed from the reference for identical inputs, even with no compression |
| V4 | Post-synthesis simulation showed attention heads 0 and 2 were wrong; separated their computation paths and changed how attention outputs are stored | A1, A2, A3, A6 and A7 pass on the board |
| V5 | Negative values were mis-rounded in power-of-2 quantization after synthesis; rewrote the signed rounding (round the magnitude, ties to even, restore the sign) | **All nine pass: 480 of 480 board runs match, plus 144/144 hardware regression tests** |

**Getting the design to route.** Early builds failed in routing because too much computation and data movement was packed into single clock cycles. Three changes together fixed it:

1. **Placement strategy:** Vivado's `Congestion_SpreadLogic_high` spreads logic more evenly. On its own it was not enough: 14,318 signals still failed to route.
2. **RTL pipelining:** the dot products, matrix-vector unit, attention and KV-cache logic were split into more pipeline stages, and memory access was reorganised.
3. **Clock:** the kernel clock went from 300 MHz to 100 MHz, so each cycle has 10 ns instead of 3.33 ns.

A successful build on EWS (Vivado/Vitis 2024.1) now takes about three hours, where earlier builds took almost a full day of failed routes, server reboots and debugging (one failed attempt spent eight hours in routing alone):

| Build | Synthesis and placement | Routing and final generation | Total |
|---|---:|---:|---:|
| V4 | 2 h 07 min | 50 min | 2 h 57 min |
| V5 | 2 h 13 min | 58 min | 3 h 11 min |

**For future groups:** budget about 4 h for a fresh build, 1 h for routing from a compatible completed placement, and 15–30 min for hardware benchmarking once the environment is set up (our 480 benchmark calls took about 10 min 21 s of board time, excluding setup and retries). A two-stage build lets you check timing and congestion after placement before committing hours to routing. To reproduce our results without building, use the prebuilt V5 `.xclbin` in the repository.

**Why rounding mattered (toy example).** Divide by 2 with a shift. "Add ½, then shift" sends every tie upward. The reference rounds ties to even.

| x ÷ 2 | Add ½, shift | Python reference | V5 rule |
|---:|---:|---:|---:|
| +3.5 | +4 | +4 | +4 |
| +2.5 | **+3** | +2 | +2 |
| −2.5 | −2 | −2 | −2 |
| −3.5 | **−3** | −4 | −4 |

One code off gives a different key, and a different key changes the words generated. (The table illustrates the class of mismatch V5 removed.)

**V5 design choices.**

- **Cache stays on chip:** a dedicated SRAM holds packed keys and values for up to 512 positions.
- **Same key buffer as the simulation:** an open group stays INT16 until its 32nd token.
- **Shifts for power-of-2:** modes M0–M3 run in exactly the same cycles as INT16.
- **One shared sequential divider** for exact scales: little area, but 23–34% more time.
- **PCA rebuilt serially:** one multiply-accumulate unit reconstructs each vector for attention, which is 5–22× slower.
- **Reproducible:** raw board captures are saved, and one script re-checks all 480 calls without a board.

Details: [sam-ews/README.md](../../sam-ews/README.md), [verification history](../../sam-ews/fpga_simplestories_kv/docs/verification.md), [deployment guide](../../sam-ews/fpga_simplestories_kv/docs/u55c_deployment.md).

---

## 7. Board results

Full report: [hft01_v5/README.md](../../sam-ews/fpga_simplestories_kv/results/hft01_v5/README.md). Ten prompt lengths (9–481 tokens), eight modes and 32 generated tokens per call gave 480 calls, all matching their fixed-point reference.

| Algorithm | Mode | Mean KV saved | Core time / A1 | Perplexity | Δ PPL (95% CI) | Top-1 |
|---|---|---:|---:|---:|---:|---:|
| A1 INT16 | M0 | 0.00% | 1.00× | 10.901 | — | 45.98% |
| A2 sym exact | M4 | 64.60% | 1.23–1.34× | 11.129 | +2.09% (1.80–2.38) | 45.50% |
| A3 asym exact | M5 | 64.60% | 1.23–1.34× | 11.028 | +1.17% (0.93–1.40) | 45.67% |
| A4 sym pow 2 | M1 | 64.60% | 1.00× | 11.359 | +4.20% (3.77–4.63) | 45.35% |
| **A5 / A8 K8 V4** | **M2** | **54.54%** | **1.00×** | 11.157 | +2.35% (2.02–2.68) | 45.53% |
| A6 PCA 24, K16 V16 | M6 | 22.65% | 5.11–21.64× | 22.525 | +107% | 33.64% |
| A7 PCA 24, K8 V8 | M7 | 54.95% | 5.11–21.64× | 22.524 | +107% | 33.58% |
| A9 dynamic | M3 / M2 | 57.19% | 1.00× | 11.189 | +2.64% (2.33–2.97) | 45.47% |

Quality was measured on 100 SimpleStories test stories (17,774 next-token targets), with paired intervals from 2,000 story resamples.

- **Baseline accuracy.** The original floating-point SimpleStories model and the uncompressed INT16 hardware model both predict the exact next token 45.98% of the time, so there is no loss at the starting point. For a 1.25M-parameter model the change matters more than the absolute number: A5 keeps 45.53% while cutting live KV memory by 54.54% on average.

- **Memory.** At 512 positions A5 held 246,784 live bytes against 574,464 for INT16, saving exactly 320 KiB.
- **Speed.** At 481 tokens (32 generated):

  | Platform | Time |
  |---|---:|
  | U55C, A5 | 976.83 ms |
  | Native C++ on one CPU thread, A5, same tokens | 39.92 ms |
  | Laptop CPU, PyTorch FP32 | 36.40 ms |
  | Laptop GPU, CUDA graph | 6.04 ms |

  84.4% of A5's core time is attention, which processes one key at a time at 100 MHz. The model is tiny, so it fits in CPU cache.
- **Retrieval.** SimpleStories recovered 0 of 180 passkey and key-value targets even at INT16, so recall could only be ranked in simulation.

| | |
|---|---|
| ![](../../sam-ews/fpga_simplestories_kv/results/hft01_v5/plots/02_live_cache.png) | ![](../../sam-ews/fpga_simplestories_kv/results/hft01_v5/plots/04_prediction_quality.png) |
| ![](../../sam-ews/fpga_simplestories_kv/results/hft01_v5/plots/05_reconstruction.png) | ![](../../sam-ews/fpga_simplestories_kv/results/hft01_v5/plots/08_platform_latency.png) |

**Simulation and hardware agree on every ranking.** A 0.5B model in simulation and a 1.25M model in RTL, about 400× apart in size, gave the same answers:

- K8 V4 beats K4 V8;
- asymmetric beats symmetric at INT4;
- power-of-2 is free at 8 bits and costly at 4;
- PCA fails.

---

## 8. Where this matters: uses by sector

A smaller cache means more concurrent conversations per chip, or longer context for the same users. In the 16 GB toy budget that is 2.5× more conversations with K8 V4.

| Sector | Why the cache matters | Format A9 would pick |
|---|---|---|
| **FinTech** | Filings, earnings calls and desk assistants run in-house; every digit must survive | K8 V4 |
| Healthcare | Long patient histories on hospital-owned hardware where privacy rules out the cloud | K8 V4 |
| Legal & compliance | Contracts and regulations hundreds of pages long | K8 V4 |
| Customer support | Thousands of short chats at once; capacity is cost | K4 V4 |
| Edge & automotive | Assistants on devices with a few GB and tight power budgets | K4 V4 |
| Software | Code assistants reading whole repositories; code took 4-bit keys at 2.2% loss | K4 V4 |

**FinTech spotlight (for the Future of FinTech Student Expo).** Take a toy prompt: *"Q3 revenue was $4.82B, up 12.7% from $4.28B. EPS was $1.37 against $1.21 expected."* Digits make up 19% of its characters, so the detector routes it to Numbers and K8 V4. Number-heavy text (GSM8K) lost only 0.56% on unseen data with 8-bit keys. At 4,096 tokens, finding a 5-digit value scored 87% for INT16 and K8 V4 but 67% for K4 V4: 4-bit keys lose about 1 lookup in 5. FPGAs already appear in trading because their timing is fixed. On our board K8 V4 ran in exactly INT16's cycles.

---

## 9. Limitations and next steps

**Limitations.**

- One model per platform: 0.5B in simulation, 1.25M on the board, batch size 1, up to 512 cached positions on hardware.
- Fake quantization in simulation, and a first-order analytic compute model in which only multiplies are counted.
- The V5 image reserves the same physical memory (1,047,488 KV bytes) for every mode. Live bytes shrink, but chip area doesn't yet.
- SimpleStories cannot do retrieval (0 of 180), so recall was tested only on Qwen.
- With 30 retrieval trials per bar, one trial moves accuracy 3.3 points.
- On the board, A9 chose K4 V4 for all 100 short stories, so the board quality test says little about switching formats.

**Next steps.**

1. **Faster attention:** score many keys per cycle and raise the clock. This is the largest measured cost.
2. **A dedicated K8 V4 image**, so saved bytes become saved BRAM and HBM traffic.
3. **A learned selector** in place of the five hand-written rules.
4. **Per-layer precision** and query-side PCA, which avoids rebuilding vectors, on a bigger model.

---

## 10. Reproduce everything

```bash
pip install -r requirements.txt
```

```bash
pytest -q
```

```bash
python run_all.py
```

```bash
python run_dynamic.py
```

```bash
python algorithms/alg5_mixed_kv_precision.py --config k8v4_asym_pow2
```

```bash
python sam-ews/fpga_simplestories_kv/results/hft01_v5/scripts/reproduce.py
```

- `pytest -q` runs the Phase 3 tests, including bit-equality of `algorithms/` with `kvc/`.
- `run_all.py` runs the full Qwen study. It is resumable and writes `results/`.
- `run_dynamic.py` builds and confirms A9.
- The `alg5` command is a one-algorithm demo.
- `reproduce.py` re-checks all 480 board calls from saved captures, with no FPGA needed.

For a new FPGA run, see the [V5 deployment guide](../../sam-ews/fpga_simplestories_kv/docs/u55c_deployment.md). For the RTL simulations, see [fpga_simplestories_kv/README.md](../../fpga_simplestories_kv/README.md).

---

## 11. Repository map

| Path | Contents |
|---|---|
| [kvc/](../../kvc/) · [run_all.py](../../run_all.py) · [tests/](../../tests/) | Simulation library, experiment driver, Phase 3 tests |
| [algorithms/](../../algorithms/README.md) | A1–A9 as standalone, hand-off-ready files |
| [results/](../../results/) · [REPORT.md](../../REPORT.md) · [DECISIONS.md](../../DECISIONS.md) | Qwen results, figures, full study report, decision log |
| [fpga_simplestories_kv/](../../fpga_simplestories_kv/README.md) | SimpleStories RTL, testbenches, Python reference, seven-mode results |
| [sam-ews/](../../sam-ews/README.md) | V5 grouped U55C integration, hardware benchmark, reproduction scripts |
| [Master spec PDF](../../KV%20Cache%20Compression%20Master%20Spec.pdf) | The experiment specification |

---

## 12. Team biographies

### Tian Sun

<img src="images/team/tian.jpg" alt="Tian Sun" width="150" align="right">

Tian “Sam” Sun is a Ph.D. student in Industrial Engineering at the University of Illinois Urbana-Champaign. He holds a B.S. in Statistics and an M.S. in Industrial Engineering with a concentration in Advanced Analytics. His research explores how people and AI systems make decisions together. He is also interested in optimization, quantitative research, and high-performance computing.

**Project contributions**

Sam integrated the team’s nine KV cache algorithms into the [SimpleStories FPGA implementation](../../sam-ews/README.md). He revised the hardware pipeline to meet timing at 100 MHz and fixed errors in attention and signed rounding. He validated the design on an AMD Alveo U55C and [compared its performance with CPU and GPU implementations](#7-board-results).

[tiansun2@illinois.edu](mailto:tiansun2@illinois.edu) · [GitHub](https://github.com/tiansun2)

### Ray Yang

Ray Yang is an undergraduate in Electrical Engineering at the University of Illinois Urbana-Champaign, with a minor in Computer Science. His interests lie in VLSI Design, AI Accelerated Hardware, Digital Systems, and EDA. FOr fun, Ray likes to play sports such as swimming and fishing.
Project contributions

Ray designed the implementation of the Simple Stories LLM on the u55c AMD Alveo FPGA, architecting the KV Cache Module separately such that different compression algorithms could be inserted into the design.

 [rayy2@illinois.edu](mailto:rayy2@illinois.edu) · [LinkedIn](https://www.linkedin.com/in/rrayy/) 


<!--
Ray Yang — replace the line above and this entire comment with your profile.
Use the template below and aim for 80–120 words across both paragraphs.
Update your degree, major, and school email in the Project team table as well.

[Your name] is a [degree] student in [major] at the University of Illinois Urbana-Champaign. [Describe your academic background and the research or professional questions that interest you.]

**Project contributions**

[Describe your role, one specific problem you worked on, and the result. Link to a relevant section of this report or to your work in the repository.]

[YOUR_NETID@illinois.edu](mailto:YOUR_NETID@illinois.edu) · [LinkedIn](PROFILE_URL) · [GitHub](PROFILE_URL)
Keep only the links you want to share publicly.
-->

### Gauresh Maheshwary

<img src="images/team/gauresh.JPG" alt="Gauresh Maheshwary" width="150" align="right">

Gauresh Maheshwary is an undergraduate in Computer Engineering at the University of Illinois Urbana-Champaign, with minors in Mathematics and Business. He researches under Professor Xiaofei Wang, building surrogate reduced-order models (ROMs) of HVAC systems so a reinforcement learning controller can be trained on them. His interests lie in hardware-aware modeling: compact, quantized models that fit the memory and compute limits of embedded and FPGA hardware. Outside of work, he plays soccer and poker.

**Project contributions**

Gauresh designed the [compression study](#4-simulation-results-on-qwen25-05b) on Qwen2.5-0.5B: 27 settings across five kinds of text, grouped into the [nine algorithms](#2-the-nine-algorithms) the team built in hardware. His selection rule chose 8-bit keys and 4-bit values, cutting cache memory by 60% with at most 1% loss.

[gaureshmaheshwary.com](https://gaureshmaheshwary.com) · [gauresh2@illinois.edu](mailto:gauresh2@illinois.edu) · [LinkedIn](https://www.linkedin.com/in/gaureshmaheshwary/) · [GitHub](https://github.com/gauresh2)

### Aditya Saxena

Aditya’s professional experience lies in software engineering, particularly in distributed backend systems and agentic harnesses that integrate AI with third-party applications. He also has a keen interest in derivatives markets, quantitative trading, and the underlying technology that powers electronic financial markets. Looking ahead, he hopes to explore the application of agentic AI to physical systems and robotics, particularly how autonomous agents can reason, plan, and interact with real-world environments.

**Project contributions**

Aditya contributed to the preliminary exploration of KV-cache compression techniques and software prototyping, focusing on quantization and model-quality evaluation.

[Back to the project team](#project-team)
