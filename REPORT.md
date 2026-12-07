# KV Cache Compression on Qwen2.5-0.5B: Simulation, Comparison and Final Algorithm

IE 421 final project. All numbers come from `run_all.py` (tier 2, Apple M2 / MPS); every deviation from the spec is listed in `DECISIONS.md`.

**Bottom line.** Store keys as INT8 and values as INT4, both asymmetric with power-of-2 scales (`k8v4_asym_pow2`). It cuts KV memory by 60% (2.5×) with no extra multipliers, stays within 1.1% perplexity and 2.2 pp exact-retrieval accuracy of INT16 on unseen data, and is the best choice for all five context types, so one fixed format is recommended (universal, not adaptive). INT4 keys break exact retrieval at 4k tokens, and PCA head-dimension reduction is not viable for this model.

## 1. Setup

**Model.** `Qwen/Qwen2.5-0.5B` (base), float32. Read from `model.config`: 24 layers, 14 query heads, **2 KV heads** (grouped-query attention), head_dim 64, 32k context. At INT16 the cache costs 24 × 2 (K,V) × 2 heads × 64 dims × 2 B = 12 KB per token (≈384 MB at 32k tokens).

**GQA note.** The 14 query heads share 2 KV heads, so the cache is already 7× smaller than with classic multi-head attention. The flip side is that every cached number is read by 7 query heads, so any compression error is reused 7 times. This model is therefore expected to be *more* sensitive to KV compression than older non-GQA models, and the results confirm it (Section 4, Q6).

**Machine.** Apple M2, 16 GB unified memory, PyTorch MPS backend → **tier 2**: 8 + 8 windows (selection + confirmation) for prose / code / numeric at 1024 tokens; 6 + 6 long-document windows at 2048 tokens (last 1024 scored); retrieval at 1k / 2k / 4k tokens with 10 + 10 trials per (task, length, depth), i.e. 90 selection prompts per task. torch 2.15, transformers 5.26 (v5 cache API, all cache tests pass so no pin was needed), datasets 5.2.

**Datasets (no fallbacks were needed).** Short prose: WikiText-2 raw test. Long documents: `emozilla/pg19-test` (one 2048-token window per book). Code: OpenAI HumanEval (prompt + canonical solution). Number-heavy: GSM8K main test (question + answer). Retrieval: passkey and key-value retrieval prompts generated locally from fixed seeds. PCA calibration: WikiText-2 **train** + MBPP train code (never evaluation data).

**Simulation assumptions.**
- *Fake quantization:* K/V are quantized and immediately dequantized when written to the cache, so attention sees exactly what a real compressed cache returns. Accuracy numbers equal those of real bit-packed storage; no packing is implemented.
- *Key buffer:* a per-channel key group can only be quantized once its 32 tokens exist, so the newest ≤ 31 tokens per layer stay at full precision. Their memory (< 32 tokens) is left out of the accounting.
- *Analytic costs:* memory is counted in bits per token per layer per KV head including scale/zero-point metadata (Section 6.2 of the spec); compute is a first-order count of multiplies per decode step per layer at T = 4096, where shifts, adds and zero-point subtractions are free because on an FPGA they use LUTs, not DSP slices.

## 2. Design choices and why

| choice | why | what the results showed |
|---|---|---|
| INT16 (pow2 fixed point) as the reference | It is how the FPGA stores the cache today, so every saving is measured against real hardware. | Lossless: `int16` and `fp` give the same perplexity to 3 decimals on all 4 datasets, KL 0.0000, top-1 agreement 100%, identical retrieval accuracy (passkey 100%, kv 90.0%). |
| Compare symmetric vs asymmetric | Symmetric is cheaper (no zero point); asymmetric wastes no levels on offset data. | At INT8 both are lossless (≤ 0.2%). At INT4 asymmetric wins everywhere by 4–20×: k4v4_sym_exact +6.5 to +15.8% vs k4v4_asym_exact +0.5 to +2.0%. Zero-point logic is worth paying for at 4 bits. |
| Power-of-2 scales, rounded **up** (ceil) | Quantize/dequantize become shifts (no DSP multipliers); ceil never clips the largest value. 8-bit exponent instead of a 16-bit scale. | Free at INT8 (≤ 0.2% ppl). At INT4 it costs ~0.5–1.7 points of ppl (asym) and much more on kv retrieval (4.4 → 17.8 pp). The chosen config uses pow2 with no feasibility problem. |
| Keys per-channel, values per-token (KIVI) | Key outlier channels would dominate a per-token scale and crush the rest. | Per-token keys (`k4v4_asym_exact_tokK`) lose +60 to +115% vs +0.5 to +2.0% for per-channel keys at the same bits. The single biggest design factor after bit width. |
| Group size 32 | Balances fit (small groups) against metadata (one scale/zero per group). | Metadata is 8–24 bits per 32 values (e.g. 32 of 832 bits for the winner). Not ablated. |
| 32-token key residual buffer | A per-channel group can only be quantized once its 32 tokens exist; keeps decode honest. | Verified by test 3 (tokens 0–95 quantized after a 100-token prefill, 96–127 after 28 decode steps). At most 31 tokens per layer stay INT16; excluded from memory accounting. |
| PCA basis: uncentered, per (layer, KV head), K and V separate, WikiText-2 train + MBPP calibration | Uncentered keeps the key offsets attention uses; mixed prose+code avoids a prose-only basis; never eval data. | Calibration energy looked high (K r48 98.5%, V r48 91.1%), yet every reduced config failed (+48% to +1600%). Keys are post-RoPE: their subspace drifts at positions beyond the 512-token calibration windows (key error 2% → 17%). Calibrating on 2048-token windows cuts r48 from +676% to +78% on long docs, still far over 3%. |
| Query-side projection in hardware | `q·(PPᵀk) = (qP)·(kP)`: attention runs in r dims, saving compute on long contexts. | compute_rel 0.763 (r48) / 0.509 (r32) would be real savings, but no reduced config is accurate enough to use them. |
| 5 context types | Each stresses something different: general prose, accumulation over long contexts, exact symbols, digits, exact copying. | Long documents are the most sensitive perplexity set for every lossy config; kv retrieval at 4k is the most sensitive overall; passkey and GSM8K perplexity barely move. |
| Score only the last 1024 tokens of long windows | Those predictions depend on thousands of cached tokens, so accumulated error shows. | Long-doc loss is 1.2–1.9× the prose loss for quantization and up to 5× for PCA, which confirms that error accumulates with context length. |
| Paired retrieval trials (identical prompts for every config) | Removes prompt-to-prompt variance from the comparison. | Differences of one prompt (1.1 pp) are visible. Noise is still real: k8v8_sym_pow2 "beats" int16 by 3.3 pp on kv retrieval, which is noise in the other direction. |
| 10% funnel before retrieval | Generation is the most expensive test; > 10% ppl loss can't pass 3% anyway. | 15 of 27 configs filtered (each had at least one dataset above +15%); retrieval ran 12 × 180 prompts instead of 27 × 180. No filtered config was a candidate. |
| W = 10 (1% accuracy = 10% resources) | Encodes "a loss is acceptable only when it buys real savings". | Universal choice is stable at W = 5, 10, 20. Per-context winners flip (W = 5: k4v4_asym_pow2 for prose/code/numeric; W = 20: k8v8_sym_pow2 for prose/long). |
| 3% hard limit | Bounds the worst case per context. | Binding for k4v4_asym_pow2 (long docs 3.57%, retrieval 17.8 pp) and k4v4_asym_exact / k4v8_asym_exact (retrieval 4.4 / 3.3 pp). |
| Rule-based detector | Transparent, nearly free at runtime, seed of a learned selector. | 100% on prose, long docs and code; 12.5% on GSM8K (its `<<48/2=24>>` annotations look like code) and 0% on retrieval prompts. Harmless here because every context picked the same config. |
| Adaptive only if ≥ 10 points more memory saved | Multi-width hardware costs FPGA area and verification time. | Adaptive = universal (gain 0.0 points), so the recommendation is **universal**. |

## 3. Results (selection split)

Loss = % perplexity increase vs `int16` (prose, long, code, numeric) or percentage-point accuracy drop (retrieval = max of passkey and kv retrieval). Retrieval for funnel-filtered configs is "filtered". Full per-item data: `results/items_ppl.csv`, `results/items_ret.csv`; aggregated rows: `results/results.csv`; these tables: `results/tables.md`.


### Loss matrix (% perplexity increase; retrieval in percentage points)

| config | bits | ratio | mem saved % | compute_rel | kv MB @4k | proj KB | short_prose | long_docs | code | numeric | retrieval | funnel |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fp | 2080 | 1.000 | 0.0 | 1.000 | 48.75 | 0 | -0.00 | -0.00 | 0.00 | -0.00 | 0.00 | pass |
| int16 | 2080 | 1.000 | 0.0 | 1.000 | 48.75 | 0 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | pass |
| k8v8_sym_exact | 1088 | 1.912 | 47.7 | 1.143 | 25.50 | 0 | 0.05 | 0.00 | -0.02 | -0.18 | 1.11 | pass |
| k8v8_sym_pow2 | 1056 | 1.970 | 49.2 | 1.000 | 24.75 | 0 | -0.07 | 0.16 | 0.19 | 0.03 | 0.00 | pass |
| k8v8_asym_exact | 1120 | 1.857 | 46.2 | 1.143 | 26.25 | 0 | 0.00 | 0.00 | -0.02 | -0.01 | 0.00 | pass |
| k8v8_asym_pow2 | 1088 | 1.912 | 47.7 | 1.000 | 25.50 | 0 | 0.05 | 0.02 | -0.01 | 0.06 | 0.00 | pass |
| k4v4_sym_exact | 576 | 3.611 | 72.3 | 1.143 | 13.50 | 0 | 8.34 | 15.83 | 7.79 | 6.49 | filtered | filtered |
| k4v4_sym_pow2 | 544 | 3.824 | 73.8 | 1.000 | 12.75 | 0 | 45.44 | 64.70 | 29.57 | 28.50 | filtered | filtered |
| k4v4_asym_exact | 608 | 3.421 | 70.8 | 1.143 | 14.25 | 0 | 1.46 | 2.01 | 1.65 | 0.54 | 4.44 | pass |
| k4v4_asym_pow2 | 576 | 3.611 | 72.3 | 1.000 | 13.50 | 0 | 2.85 | 3.57 | 2.35 | 2.24 | 17.78 | pass |
| k8v4_asym_exact | 864 | 2.407 | 58.5 | 1.143 | 20.25 | 0 | 0.23 | 0.56 | 0.46 | -0.11 | 0.00 | pass |
| k8v4_asym_pow2 | 832 | 2.500 | 60.0 | 1.000 | 19.50 | 0 | 0.76 | 1.01 | 0.53 | -0.09 | 0.00 | pass |
| k4v8_asym_exact | 864 | 2.407 | 58.5 | 1.143 | 20.25 | 0 | 0.87 | 1.41 | 0.90 | 0.80 | 3.33 | pass |
| k4v8_asym_pow2 | 832 | 2.500 | 60.0 | 1.000 | 19.50 | 0 | 1.62 | 2.67 | 1.88 | 2.39 | 14.44 | pass |
| k4v4_asym_exact_tokK | 608 | 3.421 | 70.8 | 1.143 | 14.25 | 0 | 114.87 | 113.74 | 59.66 | 85.33 | filtered | filtered |
| r48 | 1564 | 1.330 | 24.8 | 0.763 | 36.66 | 576 | 132.75 | 676.50 | 115.21 | 146.59 | filtered | filtered |
| r32 | 1040 | 2.000 | 50.0 | 0.509 | 24.38 | 384 | 463.60 | 1412.03 | 415.00 | 757.95 | filtered | filtered |
| kr32 | 1560 | 1.333 | 25.0 | 0.754 | 36.56 | 192 | 229.25 | 1262.04 | 240.16 | 323.76 | filtered | filtered |
| vr32 | 1560 | 1.333 | 25.0 | 0.754 | 36.56 | 192 | 113.54 | 213.96 | 48.55 | 99.40 | filtered | filtered |
| r48_k8v8_asym_exact | 852 | 2.441 | 59.0 | 0.871 | 19.97 | 576 | 132.87 | 677.34 | 115.17 | 146.85 | filtered | filtered |
| r48_k8v8_asym_pow2 | 824 | 2.524 | 60.4 | 0.763 | 19.31 | 576 | 132.76 | 675.11 | 115.27 | 146.28 | filtered | filtered |
| r48_k4v4_asym_exact | 468 | 4.444 | 77.5 | 0.871 | 10.97 | 576 | 137.11 | 693.53 | 119.12 | 155.40 | filtered | filtered |
| r48_k4v4_asym_pow2 | 440 | 4.727 | 78.8 | 0.763 | 10.31 | 576 | 147.79 | 722.78 | 120.92 | 160.52 | filtered | filtered |
| r32_k8v8_asym_exact | 560 | 3.714 | 73.1 | 0.580 | 13.12 | 384 | 463.66 | 1412.43 | 414.95 | 758.26 | filtered | filtered |
| r32_k8v8_asym_pow2 | 544 | 3.824 | 73.8 | 0.509 | 12.75 | 384 | 463.77 | 1413.34 | 415.36 | 758.38 | filtered | filtered |
| r32_k4v4_asym_exact | 304 | 6.842 | 85.4 | 0.580 | 7.12 | 384 | 477.18 | 1438.06 | 422.70 | 789.93 | filtered | filtered |
| r32_k4v4_asym_pow2 | 288 | 7.222 | 86.2 | 0.509 | 6.75 | 384 | 502.36 | 1595.21 | 440.09 | 798.54 | filtered | filtered |

### short_prose (wikitext2)

| config | ppl | KL | top-1 agree % | loss % | net (W=10) | feasible |
|---|---|---|---|---|---|---|
| fp | 16.440 | 0.0000 | 100.0 | -0.00 | nan | yes |
| int16 | 16.440 | 0.0000 | 100.0 | 0.00 | 0.0 | yes |
| k8v8_sym_exact | 16.449 | 0.0004 | 98.9 | 0.05 | 32.9 | yes |
| k8v8_sym_pow2 | 16.428 | 0.0008 | 98.4 | -0.07 | 50.0 | yes |
| k8v8_asym_exact | 16.441 | 0.0001 | 99.6 | 0.00 | 31.8 | yes |
| k8v8_asym_pow2 | 16.449 | 0.0001 | 99.4 | 0.05 | 47.2 | yes |
| k4v4_sym_exact | 17.811 | 0.0970 | 82.8 | 8.34 | -25.4 | no |
| k4v4_sym_pow2 | 23.911 | 0.3855 | 68.9 | 45.44 | -380.6 | no |
| k4v4_asym_exact | 16.680 | 0.0161 | 93.4 | 1.46 | 41.9 | yes |
| k4v4_asym_pow2 | 16.909 | 0.0325 | 90.2 | 2.85 | 43.8 | yes |
| k8v4_asym_exact | 16.478 | 0.0053 | 96.3 | 0.23 | 41.9 | yes |
| k8v4_asym_pow2 | 16.566 | 0.0111 | 94.0 | 0.76 | 52.4 | yes |
| k4v8_asym_exact | 16.583 | 0.0097 | 94.5 | 0.87 | 35.5 | yes |
| k4v8_asym_pow2 | 16.707 | 0.0206 | 92.2 | 1.62 | 43.8 | yes |
| k4v4_asym_exact_tokK | 35.326 | 0.7735 | 58.2 | 114.87 | -1092.2 | no |
| r48 | 38.265 | 0.8649 | 56.2 | 132.75 | -1279.0 | no |
| r32 | 92.659 | 1.7419 | 40.1 | 463.60 | -4536.9 | no |
| kr32 | 54.130 | 1.2036 | 48.8 | 229.25 | -2243.0 | no |
| vr32 | 35.107 | 0.7740 | 59.1 | 113.54 | -1085.8 | no |
| r48_k8v8_asym_exact | 38.285 | 0.8655 | 56.2 | 132.87 | -1256.7 | no |
| r48_k8v8_asym_pow2 | 38.266 | 0.8645 | 56.1 | 132.76 | -1243.5 | no |
| r48_k4v4_asym_exact | 38.981 | 0.8851 | 55.6 | 137.11 | -1280.6 | no |
| r48_k4v4_asym_pow2 | 40.737 | 0.9320 | 54.6 | 147.79 | -1375.4 | no |
| r32_k8v8_asym_exact | 92.669 | 1.7420 | 40.1 | 463.66 | -4521.6 | no |
| r32_k8v8_asym_pow2 | 92.685 | 1.7424 | 40.1 | 463.77 | -4514.7 | no |
| r32_k4v4_asym_exact | 94.892 | 1.7658 | 39.9 | 477.18 | -4644.5 | no |
| r32_k4v4_asym_pow2 | 99.030 | 1.8064 | 39.2 | 502.36 | -4888.3 | no |

### long_docs (pg19)

| config | ppl | KL | top-1 agree % | loss % | net (W=10) | feasible |
|---|---|---|---|---|---|---|
| fp | 25.349 | 0.0000 | 100.0 | -0.00 | nan | yes |
| int16 | 25.349 | 0.0000 | 100.0 | 0.00 | 0.0 | yes |
| k8v8_sym_exact | 25.350 | 0.0006 | 98.6 | 0.00 | 33.4 | yes |
| k8v8_sym_pow2 | 25.391 | 0.0013 | 98.0 | 0.16 | 47.6 | yes |
| k8v8_asym_exact | 25.350 | 0.0001 | 99.6 | 0.00 | 31.8 | yes |
| k8v8_asym_pow2 | 25.355 | 0.0002 | 99.3 | 0.02 | 47.5 | yes |
| k4v4_sym_exact | 29.362 | 0.1654 | 77.6 | 15.83 | -100.3 | no |
| k4v4_sym_pow2 | 41.752 | 0.5272 | 60.6 | 64.70 | -573.2 | no |
| k4v4_asym_exact | 25.859 | 0.0197 | 91.9 | 2.01 | 36.4 | yes |
| k4v4_asym_pow2 | 26.254 | 0.0383 | 89.1 | 3.57 | 36.6 | no |
| k8v4_asym_exact | 25.492 | 0.0056 | 95.8 | 0.56 | 38.6 | yes |
| k8v4_asym_pow2 | 25.605 | 0.0120 | 94.1 | 1.01 | 49.9 | yes |
| k4v8_asym_exact | 25.708 | 0.0144 | 93.3 | 1.41 | 30.0 | yes |
| k4v8_asym_pow2 | 26.025 | 0.0263 | 91.7 | 2.67 | 33.3 | yes |
| k4v4_asym_exact_tokK | 54.182 | 0.7890 | 53.9 | 113.74 | -1080.9 | no |
| r48 | 196.837 | 2.1015 | 27.8 | 676.50 | -6716.5 | no |
| r32 | 383.290 | 2.7644 | 22.6 | 1412.03 | -14021.2 | no |
| kr32 | 345.269 | 2.6748 | 21.8 | 1262.04 | -12570.9 | no |
| vr32 | 79.587 | 1.1930 | 47.2 | 213.96 | -2090.1 | no |
| r48_k8v8_asym_exact | 197.049 | 2.1023 | 27.7 | 677.34 | -6701.4 | no |
| r48_k8v8_asym_pow2 | 196.485 | 2.0986 | 27.9 | 675.11 | -6667.0 | no |
| r48_k4v4_asym_exact | 201.153 | 2.1279 | 28.0 | 693.53 | -6844.8 | no |
| r48_k4v4_asym_pow2 | 208.570 | 2.1606 | 27.8 | 722.78 | -7125.3 | no |
| r32_k8v8_asym_exact | 383.390 | 2.7639 | 22.7 | 1412.43 | -14009.2 | no |
| r32_k8v8_asym_pow2 | 383.621 | 2.7651 | 22.7 | 1413.34 | -14010.5 | no |
| r32_k4v4_asym_exact | 389.886 | 2.7767 | 22.5 | 1438.06 | -14253.2 | no |
| r32_k4v4_asym_pow2 | 429.725 | 2.8744 | 21.2 | 1595.21 | -15816.9 | no |

### code (humaneval)

| config | ppl | KL | top-1 agree % | loss % | net (W=10) | feasible |
|---|---|---|---|---|---|---|
| fp | 2.744 | 0.0000 | 100.0 | 0.00 | nan | yes |
| int16 | 2.744 | 0.0000 | 100.0 | 0.00 | 0.0 | yes |
| k8v8_sym_exact | 2.743 | 0.0005 | 99.3 | -0.02 | 33.6 | yes |
| k8v8_sym_pow2 | 2.749 | 0.0007 | 99.1 | 0.19 | 47.4 | yes |
| k8v8_asym_exact | 2.743 | 0.0001 | 99.7 | -0.02 | 32.1 | yes |
| k8v8_asym_pow2 | 2.744 | 0.0001 | 99.7 | -0.01 | 47.7 | yes |
| k4v4_sym_exact | 2.958 | 0.0876 | 90.2 | 7.79 | -19.9 | no |
| k4v4_sym_pow2 | 3.555 | 0.2725 | 82.0 | 29.57 | -221.8 | no |
| k4v4_asym_exact | 2.789 | 0.0153 | 95.8 | 1.65 | 40.0 | yes |
| k4v4_asym_pow2 | 2.808 | 0.0314 | 94.1 | 2.35 | 48.8 | yes |
| k8v4_asym_exact | 2.756 | 0.0051 | 97.6 | 0.46 | 39.6 | yes |
| k8v4_asym_pow2 | 2.758 | 0.0109 | 96.7 | 0.53 | 54.7 | yes |
| k4v8_asym_exact | 2.769 | 0.0099 | 96.6 | 0.90 | 35.1 | yes |
| k4v8_asym_pow2 | 2.795 | 0.0196 | 95.3 | 1.88 | 41.2 | yes |
| k4v4_asym_exact_tokK | 4.381 | 0.4896 | 75.4 | 59.66 | -540.1 | no |
| r48 | 5.905 | 0.7850 | 68.0 | 115.21 | -1103.6 | no |
| r32 | 14.130 | 1.6448 | 51.1 | 415.00 | -4050.9 | no |
| kr32 | 9.333 | 1.2337 | 60.0 | 240.16 | -2352.1 | no |
| vr32 | 4.076 | 0.4156 | 77.4 | 48.55 | -435.9 | no |
| r48_k8v8_asym_exact | 5.904 | 0.7848 | 67.9 | 115.17 | -1079.7 | no |
| r48_k8v8_asym_pow2 | 5.906 | 0.7855 | 68.0 | 115.27 | -1068.7 | no |
| r48_k4v4_asym_exact | 6.012 | 0.8054 | 67.6 | 119.12 | -1100.8 | no |
| r48_k4v4_asym_pow2 | 6.061 | 0.8146 | 66.7 | 120.92 | -1106.7 | no |
| r32_k8v8_asym_exact | 14.129 | 1.6447 | 51.1 | 414.95 | -4034.5 | no |
| r32_k8v8_asym_pow2 | 14.140 | 1.6459 | 51.2 | 415.36 | -4030.6 | no |
| r32_k4v4_asym_exact | 14.342 | 1.6621 | 50.8 | 422.70 | -4099.7 | no |
| r32_k4v4_asym_pow2 | 14.819 | 1.6944 | 50.3 | 440.09 | -4265.7 | no |

### numeric (gsm8k)

| config | ppl | KL | top-1 agree % | loss % | net (W=10) | feasible |
|---|---|---|---|---|---|---|
| fp | 3.107 | 0.0000 | 100.0 | -0.00 | nan | yes |
| int16 | 3.107 | 0.0000 | 100.0 | 0.00 | 0.0 | yes |
| k8v8_sym_exact | 3.102 | 0.0005 | 99.5 | -0.18 | 35.2 | yes |
| k8v8_sym_pow2 | 3.108 | 0.0012 | 99.0 | 0.03 | 49.0 | yes |
| k8v8_asym_exact | 3.107 | 0.0001 | 99.7 | -0.01 | 32.0 | yes |
| k8v8_asym_pow2 | 3.109 | 0.0002 | 99.5 | 0.06 | 47.1 | yes |
| k4v4_sym_exact | 3.309 | 0.1249 | 88.6 | 6.49 | -6.9 | no |
| k4v4_sym_pow2 | 3.993 | 0.3809 | 78.9 | 28.50 | -211.2 | no |
| k4v4_asym_exact | 3.124 | 0.0223 | 95.1 | 0.54 | 51.0 | yes |
| k4v4_asym_pow2 | 3.177 | 0.0489 | 92.9 | 2.24 | 49.9 | yes |
| k8v4_asym_exact | 3.104 | 0.0068 | 97.4 | -0.11 | 45.3 | yes |
| k8v4_asym_pow2 | 3.105 | 0.0144 | 96.2 | -0.09 | 60.9 | yes |
| k4v8_asym_exact | 3.132 | 0.0157 | 96.2 | 0.80 | 36.2 | yes |
| k4v8_asym_pow2 | 3.182 | 0.0325 | 94.3 | 2.39 | 36.1 | yes |
| k4v4_asym_exact_tokK | 5.759 | 0.7836 | 67.8 | 85.33 | -796.8 | no |
| r48 | 7.663 | 1.0698 | 62.7 | 146.59 | -1417.4 | no |
| r32 | 26.660 | 2.3505 | 39.7 | 757.95 | -7480.4 | no |
| kr32 | 13.168 | 1.6119 | 54.1 | 323.76 | -3188.0 | no |
| vr32 | 6.196 | 0.8724 | 66.2 | 99.40 | -944.5 | no |
| r48_k8v8_asym_exact | 7.671 | 1.0710 | 62.7 | 146.85 | -1396.5 | no |
| r48_k8v8_asym_pow2 | 7.653 | 1.0684 | 62.6 | 146.28 | -1378.7 | no |
| r48_k4v4_asym_exact | 7.936 | 1.1065 | 61.6 | 155.40 | -1463.5 | no |
| r48_k4v4_asym_pow2 | 8.095 | 1.1234 | 61.5 | 160.52 | -1502.7 | no |
| r32_k8v8_asym_exact | 26.670 | 2.3512 | 39.8 | 758.26 | -7467.5 | no |
| r32_k8v8_asym_pow2 | 26.673 | 2.3510 | 39.7 | 758.38 | -7460.8 | no |
| r32_k4v4_asym_exact | 27.654 | 2.3842 | 39.2 | 789.93 | -7772.0 | no |
| r32_k4v4_asym_pow2 | 27.921 | 2.3975 | 39.2 | 798.54 | -7850.1 | no |

### retrieval (selection split, pooled over kept lengths and depths)

Kept lengths: {'passkey': [1024, 2048, 4096], 'kv_retrieval': [1024, 2048, 4096]}

| config | passkey acc % | kv acc % | loss pp (max) | net (W=10) |
|---|---|---|---|---|
| fp | 100.0 | 90.0 | 0.0 | nan |
| int16 | 100.0 | 90.0 | 0.0 | 0.0 |
| k8v8_sym_exact | 100.0 | 88.9 | 1.1 | 22.3 |
| k8v8_sym_pow2 | 100.0 | 93.3 | 0.0 | 49.2 |
| k8v8_asym_exact | 100.0 | 90.0 | 0.0 | 31.9 |
| k8v8_asym_pow2 | 100.0 | 91.1 | 0.0 | 47.7 |
| k4v4_sym_exact | filtered | filtered | filtered | - |
| k4v4_sym_pow2 | filtered | filtered | filtered | - |
| k4v4_asym_exact | 100.0 | 85.6 | 4.4 | 12.0 |
| k4v4_asym_pow2 | 100.0 | 72.2 | 17.8 | -105.5 |
| k8v4_asym_exact | 100.0 | 90.0 | 0.0 | 44.2 |
| k8v4_asym_pow2 | 100.0 | 90.0 | 0.0 | 60.0 |
| k4v8_asym_exact | 100.0 | 86.7 | 3.3 | 10.8 |
| k4v8_asym_pow2 | 100.0 | 75.6 | 14.4 | -84.4 |
| k4v4_asym_exact_tokK | filtered | filtered | filtered | - |
| r48 | filtered | filtered | filtered | - |
| r32 | filtered | filtered | filtered | - |
| kr32 | filtered | filtered | filtered | - |
| vr32 | filtered | filtered | filtered | - |
| r48_k8v8_asym_exact | filtered | filtered | filtered | - |
| r48_k8v8_asym_pow2 | filtered | filtered | filtered | - |
| r48_k4v4_asym_exact | filtered | filtered | filtered | - |
| r48_k4v4_asym_pow2 | filtered | filtered | filtered | - |
| r32_k8v8_asym_exact | filtered | filtered | filtered | - |
| r32_k8v8_asym_pow2 | filtered | filtered | filtered | - |
| r32_k4v4_asym_exact | filtered | filtered | filtered | - |
| r32_k4v4_asym_pow2 | filtered | filtered | filtered | - |

### retrieval accuracy by length (selection split)

| config | pk 1k | pk 2k | pk 4k | pk 8k | kv 1k | kv 2k | kv 4k | kv 8k |
|---|---|---|---|---|---|---|---|---|
| fp | 100 | 100 | 100 | - | 97 | 87 | 87 | - |
| int16 | 100 | 100 | 100 | - | 97 | 87 | 87 | - |
| k8v8_sym_exact | 100 | 100 | 100 | - | 97 | 87 | 83 | - |
| k8v8_sym_pow2 | 100 | 100 | 100 | - | 97 | 87 | 97 | - |
| k8v8_asym_exact | 100 | 100 | 100 | - | 97 | 87 | 87 | - |
| k8v8_asym_pow2 | 100 | 100 | 100 | - | 97 | 87 | 90 | - |
| k4v4_asym_exact | 100 | 100 | 100 | - | 90 | 90 | 77 | - |
| k4v4_asym_pow2 | 100 | 100 | 100 | - | 80 | 70 | 67 | - |
| k8v4_asym_exact | 100 | 100 | 100 | - | 97 | 87 | 87 | - |
| k8v4_asym_pow2 | 100 | 100 | 100 | - | 93 | 90 | 87 | - |
| k4v8_asym_exact | 100 | 100 | 100 | - | 100 | 90 | 70 | - |
| k4v8_asym_pow2 | 100 | 100 | 100 | - | 80 | 80 | 67 | - |

### Confirmation split losses

| config | short_prose | long_docs | code | numeric | retrieval |
|---|---|---|---|---|---|
| int16 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| k8v4_asym_pow2 | 0.94 | 1.03 | 0.72 | 0.56 | 2.22 |

`kv MB @4k` = KV cache of the whole model (24 layers, 2 KV heads) at 4096 tokens; `proj KB` = one-time size of the projection matrices (16-bit).

Figures: `results/tradeoff_<context>.png` (5), `results/sym_vs_asym.png`, `results/exact_vs_pow2.png`, `results/k_vs_v.png`, `results/equal_memory.png`, `results/retrieval_vs_length.png`, `results/pca_energy.png`.

## 4. Answers to the 7 comparison questions

**1. Symmetric vs asymmetric.** At INT8 both are effectively lossless (all four k8v8 configs within ±0.2% ppl; retrieval within noise). At INT4 asymmetric wins on every context type by a wide margin: exact scale +0.5 to +2.0% (asym) vs +6.5 to +15.8% (sym); pow2 scale +2.2 to +3.6% vs +28.5 to +64.7%. The asymmetric range matters because key channels carry large offsets, and symmetric INT4 has only 15 levels centred on zero. If hardware runs INT8 everywhere, the cheaper symmetric path is enough; at 4 bits the zero point is needed. Symmetric never clearly beat asymmetric, so no symmetric follow-up configs are suggested.

**2. Power-of-2 scales.** Accuracy cost: none measurable at INT8 (≤ 0.2%). At INT4 asymmetric it adds about 0.5–1.7 ppl points (1.46 → 2.85% prose, 2.01 → 3.57% long, 1.65 → 2.35% code, 0.54 → 2.24% numeric), and on kv retrieval 4.4 → 17.8 pp. Symmetric INT4 is hit hardest (+8% → +45% prose). On the mixed config K8V4 the cost is small (0.23 → 0.76% prose, 0.56 → 1.01% long). Hardware saving: no dequantization multiply per element read (compute_rel 1.143 → 1.000, i.e. 12.5% fewer multiplies per decode step at T = 4096, freeing DSP slices the LLM matmuls also need) and no quantization multiply on write; re-quantizing INT16 → INT8/INT4 is `q_b = (q16 + round_bit) >> k`; the scale is stored as an 8-bit exponent instead of 16 bits (832 vs 864 bits per token per head for K8V4).

**3. Is INT16 lossless vs fp?** Yes. Perplexity equal to 3 decimals on all four datasets (16.440, 25.349, 2.744, 3.107), KL(p_int16 ‖ p_fp) = 0.0000, top-1 agreement 100%. Retrieval: identical passkey; kv retrieval 90.0% for both.

**4. K8V4 vs K4V8.** Keys are the more sensitive side. With exact scales K4V8 loses 0.80–1.41% ppl vs 0.23–0.56% for K8V4 (and −0.11% on numeric); with pow2 1.6–2.7% vs 0.5–1.0%. On kv retrieval the gap is large: K4V8 loses 3.3 pp (exact) / 14.4 pp (pow2), K8V4 0.0 pp for both. The same holds for head dims: kr32 (keys reduced) is 2–6× worse than vr32 (values reduced), even though keys keep more PCA energy. Attention logits q·k amplify key errors through the softmax, and each key is read by 7 query heads.

**5. 64 → 48 / 32 head dims.** Not viable for this model. Memory saved per accuracy lost is terrible: r48 saves 24.8% memory (and 24% compute) for +115 to +677% ppl; r32 saves 50% for +415 to +1412%. At equal memory (544 bits per token per head), `k4v4_sym_pow2` loses +28 to +65% while `r32_k8v8_asym_pow2` loses +415 to +1413%: **lower bits beat fewer dimensions by roughly 10–20×**. The better 4-bit configs (k4v4_asym_pow2 at 576 bits) get to +2.2–3.6%. Root causes: (a) values lose ~9% (r48) / 22% (r32) of their energy at every position; (b) keys are post-RoPE, and their dominant subspace drifts with position, so a basis fitted on 512-token windows misses later positions (key reconstruction error 2.2% at positions 0–512 vs 17.4% at 1024–2048). Calibrating on 2048-token windows helps a lot (r48 long docs +676% → +78%) but is still 25× over the 3% limit. A pre-RoPE basis would remove the position drift; see Future work.

**6. Which context types break first? Does INT4 break exact retrieval at long contexts?** Long documents break first among the perplexity sets: they have the largest loss for every lossy config, and k4v4_asym_pow2 fails the 3% limit only there (3.57%). Number-heavy text is the least sensitive in perplexity. Exact kv retrieval is the most fragile of all, and **yes, INT4 keys break it at long context**: at 4k tokens, int16 gets 87%, k4v4_asym_exact 77%, k4v8_asym_exact 70%, k4v8_asym_pow2 67%, k4v4_asym_pow2 67%, while all INT8-key configs stay at 83–97%. Accuracy with INT4 keys falls steadily with length (k4v4_asym_pow2: 80% → 70% → 67% at 1k → 2k → 4k; k4v8_asym_exact: 100% → 90% → 70%), so retrieval damage accumulates with context. Passkey stays at 100% for every tested config: a single number repeated twice in highly redundant filler is too easy to discriminate configs. Perplexity alone would have accepted k4v4_asym_exact (≤ 2% loss everywhere) even though it loses 4.4 pp of exact retrieval (10 pp at 4k), which is the failure the retrieval tasks were added to catch.

**7. The final algorithm.** `k8v4_asym_pow2` is the universal config and wins all five context types: keys INT8, values INT4, asymmetric, power-of-2 scales, keys per-channel in 32-token groups, values per-token in 32-channel groups. It saves 60.0% of KV memory (2.5× smaller, 832 vs 2080 bits per token per head) at the same multiply count as INT16, with confirmation-split losses of 0.94% (prose), 1.03% (long), 0.72% (code), 0.56% (numeric) and 2.22 pp (retrieval).

## 5. Final algorithm

**Per-context winners (selection split, W = 10; confirmation loss on unseen windows and fresh retrieval seeds).**

| context type | winner | sel loss | conf loss | mem saved | compute_rel | net |
|---|---|---|---|---|---|---|
| Short prose | k8v4_asym_pow2 | 0.76% | 0.94% | 60.0% | 1.000 | 52.4 |
| Long documents | k8v4_asym_pow2 | 1.01% | 1.03% | 60.0% | 1.000 | 49.9 |
| Code | k8v4_asym_pow2 | 0.53% | 0.72% | 60.0% | 1.000 | 54.7 |
| Number-heavy | k8v4_asym_pow2 | −0.09% | 0.56% | 60.0% | 1.000 | 60.9 |
| Exact retrieval | k8v4_asym_pow2 | 0.0 pp | 2.22 pp | 60.0% | 1.000 | 60.0 |

Runners-up (net within the top 3): k8v8_sym_pow2 (49.2% memory, lossless, simplest hardware: no zero point), k8v8_asym_pow2, and k4v4_asym_pow2 for code/numeric (72.3% memory, but 3.57% on long docs and 17.8 pp on retrieval).

**Universal config:** `k8v4_asym_pow2`, mean net 55.6 over the 5 contexts (selection), worst confirmation loss 2.22 pp. No winner or universal config broke the 3% limit on confirmation, so no replacements were made.

**Detector.** Features per prompt: token count, digit fraction, code-symbol fraction (`{}()[];=_:#<>`). Thresholds from selection-split medians: t_code = 0.0423 (HumanEval median 0.079 vs others 0.004), t_num = 0.0544 (GSM8K median 0.094 vs others 0.014), t_long = 2048 tokens (≥, see DECISIONS.md). Rules: code-symbol > t_code → code winner; digit > t_num → the more conservative of the numeric and retrieval winners; tokens ≥ 2048 → long-document winner; else → short-prose winner. Confirmation accuracy: 100% prose, 100% long docs, 100% code, 12.5% GSM8K (calculator annotations `<<a*b=c>>` push the code-symbol fraction to 0.047), 0% retrieval (kv lines `Key: … -> Value:` look like code; passkey filler has almost no digits). Item-weighted overall 11% (dominated by the 180 retrieval prompts); context-balanced 62.5%.

**Adaptive vs universal (confirmation split).** Adaptive: 60.0% average memory saved, worst loss 2.22 pp. Universal: 60.0%, worst loss 2.22 pp. Gain 0.0 points (needs ≥ 10). **Recommendation: universal `k8v4_asym_pow2`.** Because every context type selected the same config, the detector routes every prompt to it regardless of its mistakes; the hardware needs one fixed format.

**Robustness to W.** Universal config: `k8v4_asym_pow2` at W = 5, 10 and 20 (stable). Per-context winners: W = 5 picks k4v4_asym_pow2 for prose, code and numeric (more memory, more loss) and keeps k8v4_asym_pow2 for long docs and retrieval; W = 20 picks k8v8_sym_pow2 for prose and long docs. So the per-context choice is fragile (nets are within a few points), but the universal choice and the recommendation are not. Even under W = 5 an adaptive policy would have to add INT4-key support for a 12-point memory gain on three contexts while retrieval stays at K8V4, which is exactly the complexity the 10-point rule is designed to question.

Outputs: `results/final_algorithm.json` (full settings, thresholds, confirmation metrics, robustness), `algorithms/alg8_final_context_aware.py`. No winner uses projection, so `results/final_proj/` is empty.

### 5b. Dynamic context-aware policy (alg9)

The spec's rule picks one config for every context, so its "adaptive" policy never switches. To get a policy that really changes with the context, `run_dynamic.py` re-ran the decision with **W = 5** (the spec's own robustness setting, which values memory more) and kept the **3% hard limit**, re-checked on the confirmation split. The detector was also fixed, because the original one misrouted GSM8K and every retrieval prompt.

**Detector v2** (rules in order, thresholds = midpoints of selection-split medians):
1. digit fraction > 0.0544 → number-heavy / retrieval (the more conservative of the two winners: K8V4);
2. repeated-sentence fraction > 0.483 → exact retrieval (passkey-style filler is 97% repeated sentences; real text ≤ 7%);
3. code-symbol fraction > 0.0412 → code;
4. tokens ≥ 2048 → long documents;
5. otherwise → short prose.

Checking digits first fixes the GSM8K and key-value misroutes, and the repetition feature catches passkey. Accuracy is **100% on all 5 context types** on both splits (was 100 / 100 / 100 / 12.5 / 0%).

| detected context | config | keys / values | confirmation loss | memory saved |
|---|---|---|---|---|
| Short prose | k4v4_asym_pow2 | INT4 / INT4 | 2.94% | 72.3% |
| Long documents | k8v4_asym_pow2 | INT8 / INT4 | 1.03% | 60.0% |
| Code | k4v4_asym_pow2 | INT4 / INT4 | 2.22% | 72.3% |
| Number-heavy | k8v4_asym_pow2 (conservative route) | INT8 / INT4 | 0.56% | 60.0% |
| Exact retrieval | k8v4_asym_pow2 | INT8 / INT4 | 2.22 pp | 60.0% |

**Result.** Average memory saved is 64.9% vs 60.0% for the universal config (**+4.9 points**). Worst-case loss is 2.94% vs 2.22%. Compute is unchanged (both formats use pow2 scales: compute_rel 1.000). For hardware, only the **key bit width switches (4 or 8)**: values, grouping, pow2 exponents and zero points are identical in both formats, so the format is chosen once per sequence at prefill.

**Is it worth it?** By the spec's criterion (adaptive only if ≥ 10 more points of memory), no: +4.9 points is below the bar, so the spec recommendation stays the universal K8V4 (alg8). The dynamic policy (alg9) is the better choice if the hardware already supports INT4 keys, or if prose and code workloads dominate (each gets 72.3% instead of 60%). Its prose loss (2.94%) sits close to the 3% limit. Known limitation: a single short math question can fall just under the digit threshold (the alg9 demo prompt has digit fraction 0.052) and get INT4 keys. Number-heavy text under INT4 keys still stayed within 3% (1.7–2.2%), but exact copying of numbers is exactly where INT4 keys fail at long context. Full numbers are in `results/dynamic_algorithm.json`.

## 6. Hardware handoff notes

**Format to implement (recommended policy, one fixed format).**
- Keys: 8-bit unsigned codes, asymmetric. One (8-bit exponent e, 8-bit zero point z) pair per channel per 32-token group → 64 × 8 + 64 × 16 / 32 = 544 bits per token per KV head.
- Values: 4-bit unsigned codes, asymmetric. One (8-bit exponent, 8-bit zero point) pair per token per 32-channel group (2 groups) → 64 × 4 + 2 × 16 = 288 bits.
- Total 832 bits per token per layer per KV head (vs 2080 for INT16): 4.875 KB per token for the whole model (vs 12.19 KB), 19.5 MB at 4k tokens (vs 48.75 MB), 156 MB at 32k (vs 390 MB).
- Bit widths the hardware must support: INT8 for K, INT4 for V, INT16 for the key residual buffer. The dynamic policy (alg9) additionally needs INT4 keys (same asym pow2 format, 4-bit codes), selected once per sequence.

**Formulas (b bits, m = 2^b − 1).** Per group: `e = ceil(log2((max − min) / m))`, `z = round(−min · 2^−e)`.
- Quantize: `q = clamp(round(x · 2^−e) + z, 0, m)`. From an INT16 code with exponent e16 (x = q16 · 2^e16) this is `q = clamp(((q16 + (1 << (k−1))) >> k) + z, 0, m)` with `k = e − e16`: an add and a shift, no multiplier.
- Dequantize: `x̂ = (q − z) · 2^e`, i.e. a subtract and a shift into the INT16 / fixed-point datapath.
- The group's exponent only needs the group's min and max (comparators). Rounding the exponent **up** guarantees `max − min ≤ m · 2^e`, so nothing clips.

**32-token key buffer.** Keys are grouped along tokens, so the newest (T mod 32) keys of each layer stay in INT16 until 32 have arrived; then the group's per-channel min/max are taken, the 64 exponent/zero pairs are written and the 32 × 64 block is packed to INT8. Values are per-token and are quantized immediately on write. Attention must read the buffer (INT16) and the packed groups (INT8 → shift) for keys.

**Query-side projection (not used by the recommended policy).** If a reduced-dim config is ever used: project the query once per step, `q_r = q · P_K` (n_q × 64 × r multiplies), run `q_r · k_r` over r dims, and apply `P_Vᵀ` once to the attention output. Matrices would be exported to `results/final_proj/L{l}_K_r{r}.npy` / `L{l}_V_r{r}.npy`, shape `[n_kv, 64, r]`; with the current results none are needed.

**Compute.** Same multiply count as INT16 (compute_rel 1.000): attention 14 × 4096 × 128 multiplies per decode step per layer; quant/dequant are shifts, adds and comparisons on LUTs. An exact-scale variant would add one multiply per element read (+14.3%).

## 7. Limitations

- **One small model.** Qwen2.5-0.5B with GQA (each KV value read by 7 query heads). Larger models, or models without large key offsets, may tolerate INT4 keys or head-dim reduction better.
- **Fake quantization.** Accuracy is exact for the stored values, but bit-packing, memory bandwidth and real latency are not measured.
- **First-order compute model.** It counts multiplies only; shifts/adds/comparators are free, memory bandwidth (the real benefit of a 2.5× smaller cache) and the cost of the INT16 key buffer path are not modelled.
- **Sample sizes (tier 2).** 8 windows per short dataset (≈ 8k scored tokens), 6 long windows (6k scored tokens); retrieval has 10 trials per (task, length, depth): 90 prompts per task pooled, so **one prompt = 1.1 pp pooled and 3.3 pp at a single length**. The winner's 2.22 pp confirmation loss is two prompts; differences below ~2–3 pp in retrieval are within noise (e.g. k8v8_sym_pow2's +3.3 pp "gain").
- **Context lengths.** Retrieval stops at 4k tokens and long documents at 2048 on this tier; the trend for INT4 keys suggests further degradation beyond 4k that was not measured.
- **Passkey is too easy** to separate configs (100% for all), so exact-retrieval decisions rest on kv retrieval.
- **PCA basis** was calibrated on 512-token windows as specified; this is the main reason head-dim reduction failed so badly (see Q5), so the head-dim results are a lower bound on what a better-calibrated projection could do.
- **Detector** (spec version) misroutes GSM8K and retrieval prompts; this did not affect the spec result only because every context chose the same config. Detector v2 (Section 5b) fixes both but is tuned on these 5 datasets only.

## 8. Future work

- **Learned selector** replacing the rule-based detector (e.g. a tiny classifier on cheap prompt features or early-layer statistics), trained on the per-item results already logged in `results/items_*.csv`. Needed only if a future model or W makes per-context winners differ.
- **Per-layer precision:** some layers may tolerate INT4 keys; a per-layer K4/K8 map could push memory saved toward 70% while keeping retrieval intact.
- **Head-dim reduction done right:** pre-RoPE key PCA (project before rotation, re-apply RoPE in the reduced space), calibration at the deployed context length, and values-only reduction combined with INT8.
- **Validation on the FPGA model:** run the same pipeline (`python run_all.py --model <path>`) on the model the U55C team deploys, then check the bit-exact hardware path against `algorithms/alg5_mixed_kv_precision.py --config k8v4_asym_pow2`.
- Larger retrieval sample sizes and 8k+ contexts (tier 1) to tighten the 2–3 pp uncertainty.
