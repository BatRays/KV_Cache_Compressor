# KV-cache compression on the Alveo U55C

**SimpleStories-V2-1.25M · V5 grouped kernel · 100 MHz · IE 421**

How much KV-cache storage can we save without slowing down generation, and how much prediction quality do we give up?

**Among the fixed compression formats that matched INT16 speed, A5 preserved prediction quality best.** Its 8-bit keys and 4-bit values reduced live KV storage by **54.54%** on average. It used exactly the same core cycles as INT16 at every tested prompt length. On 100 test stories, top-1 accuracy fell from 45.98% to 45.53%.

**A3 was the better choice when storage and prediction quality mattered more than latency.** It saved **64.60%** on average and had the smallest perplexity increase among compressed formats, **1.17%**. Its core time was 23–34% longer than INT16.

[1. Correctness](#experiment-1-hardware-correctness) · [2. Memory](#experiment-2-live-kv-memory) · [3. Speed](#experiment-3-inference-speed) · [4. Quality](#experiment-4-prediction-quality) · [5. Reconstruction](#experiment-5-kv-reconstruction) · [6. Retrieval](#experiment-6-retrieval-baseline)

## Results at a glance

We used hardware counters for timing and calculated live storage from the cache layout reported by the host. The local SimpleStories model supplied perplexity and accuracy on a separate test set. Lower perplexity and higher accuracy are better. A core time of 1.00× means the same number of cycles as A1.

| Algorithm | Format or policy | Mode | Mean KV saved | Core time / A1 | Perplexity | Top-1 |
|---|---|---|---:|---:|---:|---:|
| A1 | INT16 reference | M0 | 0.00% | 1.00× | 10.901 | 45.98% |
| A2 | Symmetric K4/V4, exact scale | M4 | 64.60% | 1.23–1.34× | 11.129 | 45.50% |
| A3 | Asymmetric K4/V4, exact scale | M5 | 64.60% | 1.23–1.34× | 11.028 | 45.67% |
| A4 | Symmetric K4/V4, power of two | M1 | 64.60% | 1.00× | 11.359 | 45.35% |
| A5 | Asymmetric K8/V4, power of two | M2 | 54.54% | 1.00× | 11.157 | 45.53% |
| A6 | PCA to 24 dimensions, K16/V16 | M6 | 22.65% | 5.11–21.64× | 22.525 | 33.64% |
| A7 | PCA to 24 dimensions, K8/V8 | M7 | 54.95% | 5.11–21.64× | 22.524 | 33.58% |
| A8 | Universal policy | M2 | 54.54% | 1.00× | 11.157 | 45.53% |
| A9 | Dynamic policy | M2 or M3 | 57.19% | 1.00× | 11.189 | 45.47% |

K and V denote key and value bit widths. An exact scale still quantizes the stored values. The time range spans prompt lengths. [All nine results and confidence intervals](data/comparison.csv)

### Why nine algorithms use eight hardware modes

A1–A7 each use a fixed format. A8 and A9 choose a format in software. We assign each policy the measured result for its chosen mode, excluding selection overhead. We count each physical run once.

- A8 always chose M2, so it reproduced A5.
- A9 chose M3 (asymmetric K4/V4 with power-of-two scales) for 9, 32 and 33 input tokens. Repeated text triggered its retrieval rule on the other seven prompts, selecting M2. Those three shorter prompts explain all **2.65 percentage points** of extra average savings over A8.
- On the separate quality test, A9 chose M3 for all 100 story prefixes. These stories tell us how M3 handles short prose. They provide little evidence about the benefit of switching formats.

## Experiment 1. Hardware correctness

**Does the board reproduce the reference?**

The V5 build met timing at 100 MHz on EWS. The U55C on `hft01` ran the resulting image at a 100 MHz data clock. All modes used the same four-layer transformer with INT8 weights, four query heads and two KV heads per layer. Each of eight hardware modes generated 32 tokens per call. We compared every generated ID with that mode’s fixed-point reference.

| Input tokens | Prompt lengths | Calls | Warm-ups | Timed calls |
|---|---:|---:|---:|---:|
| 9, 32, 33, 64, 65, 128, 129 | 7 | 336 | 56 | 280 |
| 225, 353, 481 | 3 | 144 | 24 | 120 |
| **Total** | **10** | **480** | **80** | **400** |

**All 480 retained calls matched their references.** The local replay also matched all 15,360 generated IDs. A separate streaming check agreed with the batched model on every logit at 97 seeded positions per mode. The two implementations share weights and codec routines.

Each prompt and mode had one warm-up and five measured calls. We report the median of those five. A timeout interrupted the first 353-token batch after five rows. We excluded those rows, retained the completed 225-token batch once and used complete batches for 353 and 481. The cause remains unresolved. These timing results describe completed calls.

The [nine-algorithm checks and 144-call regression](https://github.com/BatRays/KV_Cache_Compressor/blob/57784df355aa315640956c2eb337609b815d1916/fpga_simplestories_kv/docs/verification.md#v5-board-results) were separate checks. Matching the reference establishes implementation agreement. Experiment 4 tests whether the reference predicts the actual text well.

[Per-mode validation](data/hardware/board_validation.csv) · [Reference replay](scripts/analysis/validate.py)

## Experiment 2. Live KV memory

**How much cache space does compression save?**

We compared live KV bytes with A1 at each prompt length, then averaged the ten percentage reductions with equal weight. The host calculates live bytes from the key and value payloads, metadata and keys awaiting compression.

![Live cache size by context and the drop when A5 closes groups of 32 keys](plots/02_live_cache.png)

**At 512 cached positions, A5 saved exactly 320 KiB.** The cache held 574,464 live bytes with INT16 and 246,784 with A5, a 57.04% reduction. Of the 327,680 bytes saved, 131,072 came from keys and 196,608 from values. Both formats used 50,176 metadata bytes.

The drops in the right panel occur because the accelerator keeps each unfinished group of 32 keys in INT16. At 63 positions, A5 used 36,783 bytes. Adding one token compressed the group and reduced the total to 30,848 bytes.

All three longer prompts ended on full groups. Adding them raised the A5 mean from 53.46% over seven lengths to 54.54% over ten. A workload with different group boundaries can give a different average.

**The physical allocation stayed fixed.** All modes shared one image with 1,047,488 reserved KV bytes. A smaller FPGA resource footprint, reduced HBM traffic and lower power would each require separate evidence.

[Storage breakdown](data/hardware/storage_by_component.csv) · [Shared design resources](data/hardware/resources.csv) · [Layout calculation](scripts/analysis/compare.py)

## Experiment 3. Inference speed

**Does compression make inference faster?**

Prefill processes the input and produces the first output. Decode produces the remaining 31 outputs. The last output is never fed back, so a 481-token prompt uses all 512 cache positions. At 100 MHz, core time in milliseconds equals core cycles divided by 100,000.

![Core time on a log scale and decode throughput across the ten measured cache lengths](plots/03_core_and_decode.png)

**M0–M3 had identical core and decode cycle counts at each length.** Compression saved space without accelerating this kernel. The 512-position case shows where the extra time went for the other modes.

| Modes at 512 positions | Prefill (ms) | Decode (ms) | Core (ms) | Decode tokens/s |
|---|---:|---:|---:|---:|
| M0–M3 · INT16 and shifts | 866.37 | 110.43 | 976.79 | 280.73 |
| M4–M5 · Exact scales | 1,072.99 | 132.71 | 1,205.70 | 233.59 |
| M6–M7 · PCA | 18,630.75 | 2,507.39 | 21,138.14 | 12.36 |

A5 spent 824.32 ms in attention, or 84.4% of core time. A3 took 228.90 ms longer, with 142.64 ms extra in attention and 86.26 ms extra appending KV entries. The PCA modes spent 98.9% of their core time in attention, including cache waits.

For A5, **280.73 tokens/s** describes decode alone. The host observed **32.76 outputs/s** across all 32 outputs including prefill, measured from kernel launch to completion. Initial host setup and result transfer fall outside that interval.

[All hardware modes](data/hardware/hardware_modes.csv) · [Policy choices](data/hardware/hardware_algorithms.csv) · [Time by stage](data/hardware/cycles_by_stage.csv) · [Counter analysis](scripts/analysis/cycles.py)

## Experiment 4. Prediction quality

**How much prediction quality is lost?**

We scored the first 100 stories from the [SimpleStories test split](https://huggingface.co/datasets/SimpleStories/SimpleStories/tree/e63b8adc3b1a1bdc7cac5b500d150b71346b0628), capped at 256 tokens each. Each policy chose once from the first 32 tokens. At each subsequent step the model received the true preceding text. This gave every algorithm the same **17,774 next-token targets**.

![Changes in perplexity and top-1 accuracy relative to INT16 with paired 95 percent intervals](plots/04_prediction_quality.png)

The points show changes from A1. Bars show paired 95% intervals from 2,000 resamples of whole stories with seed 421. The figure focuses on scalar formats and policies. The table above includes PCA, whose perplexity more than doubled.

- **A3** increased perplexity by 1.17% (95% interval 0.93–1.40%). It had the highest top-1 accuracy among compressed choices.
- **A5** increased perplexity by 2.35% (2.02–2.68%). Its top-1 accuracy dropped by 0.44 percentage points using unrounded scores. It agreed with A1’s top prediction 90.00% of the time.
- **A4** saved 10.06 percentage points more live memory than A5 with the same core time. Its perplexity rose by 4.20% (3.77–4.63%).

The FP32 comparison scored 10.887 perplexity against 10.901 for A1. The longer board prompts repeated text blocks to exercise cache capacity. These measurements leave long-document comprehension open.

[Algorithm scores](data/quality/quality_algorithms.csv) · [Per-story statistics](data/quality/story_stats.csv) · [Evaluation code](scripts/analysis/quality.py)

## Experiment 5. KV reconstruction

**Which cache entries lose the most information?**

For each mode, we compared reconstructed vectors with that mode’s own pre-encoding vectors across all four layers. Relative RMS error is the norm of the reconstruction error divided by the norm of the input. We counted keys in complete groups and values at every position.

![Relative error for keys and values in the seven compressed hardware modes](plots/05_reconstruction.png)

**Eight-bit keys reduced key error from 8.02% in M3 to 0.47% in M2.** Both modes use four-bit values with about 12.35% error. The PCA modes had almost identical key errors near 47.54% despite different storage precision. The shared dimensionality reduction warrants investigation before increasing precision.

[Per-layer errors](data/reconstruction/reconstruction.csv) · [Reconstruction model](scripts/analysis/v5_model.py)

## Experiment 6. Retrieval baseline

**Can this model support a retrieval comparison?**

We first tested the local INT16 baseline on two tasks that required returning a five-digit number. Each task used three input lengths, three insertion depths and ten trials per depth.

| Task | 128 tokens | 256 tokens | 448 tokens |
|---|---:|---:|---:|
| Passkey recall | 0/30 | 0/30 | 0/30 |
| Key–value lookup | 0/30 | 0/30 | 0/30 |

**INT16 recovered 0 of 180 targets.** With no successful baseline trials, a further drop from compression would be impossible to detect. We stopped at the baseline and make no retrieval ranking.

[Retrieval summary](data/retrieval/retrieval_int16.csv) · [Individual trials](data/retrieval/retrieval_int16_trials.csv) · [Test generation](scripts/analysis/retrieval.py)

## Reproduce the report

From this folder, check the saved hardware outputs and recompute the main comparison with standard Python.

```bash
python scripts/reproduce.py
```

| Location | Contents |
|---|---|
| [Original capture](IE421_HFT01_V5_Raw.zip) and [long-context capture](IE421_HFT01_V5_Long_Raw.zip) | Unmodified host output files, run manifests and clock records |
| [data](data/README.md) | Comparison table and CSV files grouped by experiment |
| [plots](plots/) | The four figures embedded above |
| [scripts](scripts/README.md) | Commands to verify the data, regenerate plots, rerun the local model and repeat the hardware sweep |

The [V5 source snapshot](https://github.com/BatRays/KV_Cache_Compressor/tree/57784df355aa315640956c2eb337609b815d1916) uses the `ss_llm_grouped` kernel and the [SimpleStories-V2-1.25M checkpoint](https://huggingface.co/SimpleStories/SimpleStories-V2-1.25M/tree/2f445183fbfc45753adb1f9444f81bbdddde9b84). Results here apply to this grouped implementation. The repository’s original seven-mode simulations and separate Qwen experiments use different comparisons.
