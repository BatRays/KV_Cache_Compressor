# KV-cache compression on the Alveo U55C

**SimpleStories-V2-1.25M · V5 grouped kernel · 100 MHz · IE 421**

How much KV-cache storage can we save without slowing down generation, and how much prediction quality do we give up?

**Among the fixed compression formats that matched INT16 speed, A5 preserved prediction quality best.** Its 8-bit keys and 4-bit values reduced live KV storage by **54.54%** on average. It used exactly the same core cycles as INT16 at every tested prompt length. On 100 test stories, top-1 accuracy fell from 45.98% to 45.53%.

**A3 was the better choice when storage and prediction quality mattered more than latency.** It saved **64.60%** on average and had the smallest perplexity increase among compressed formats, **1.17%**. Its core time was 23–34% longer than INT16.

**The CPU won the speed comparison.** On the longest prompt, native C++ generated 32 tokens with A5 in **39.92 ms** on one CPU thread. The U55C took **976.83 ms** for the same output. Our strongest result is the reduction in live cache storage at unchanged FPGA cycle count.

[1. Correctness](#experiment-1-hardware-correctness) · [2. Memory](#experiment-2-live-kv-memory) · [3. Speed](#experiment-3-inference-speed) · [4. Quality](#experiment-4-prediction-quality) · [5. Reconstruction](#experiment-5-kv-reconstruction) · [6. Retrieval](#experiment-6-retrieval-baseline) · [7. Names](#experiment-7-name-recall) · [8. Platform latency](#experiment-8-platform-latency)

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

Each prompt and mode had one warm-up and five measured calls. We report the median of those five. Earlier attempts stalled during the 65- and 353-token batches. We excluded the incomplete batches, counted the completed 225-token batch once and used the successful retries. The cause remains unresolved. These timings describe completed calls and exclude retry delays.

The [nine-algorithm checks and 144-call regression](../../docs/verification.md#v5-board-results) were separate checks. Matching the reference establishes implementation agreement. Experiment 4 tests whether the reference predicts the actual text well.

[Per-mode validation](data/hardware/board_validation.csv) · [Reference replay](scripts/analysis/validate.py)

## Experiment 2. Live KV memory

**How much cache space does compression save?**

We compared live KV bytes with A1 at each prompt length, then averaged the ten percentage reductions with equal weight. The host calculates live bytes from the key and value payloads, metadata and keys awaiting compression.

![Live cache size by context and the drop when A5 closes groups of 32 keys](plots/02_live_cache.png)

**At 512 cached positions, A5 saved exactly 320 KiB.** The cache held 574,464 live bytes with INT16 and 246,784 with A5, a 57.04% reduction. Of the 327,680 bytes saved, 131,072 came from keys and 196,608 from values. Both formats used 50,176 metadata bytes.

The drops in the right panel occur because the accelerator keeps each unfinished group of 32 keys in INT16. At 63 positions, A5 used 36,783 bytes. Adding one token compressed the group and reduced the total to 30,848 bytes.

All three longer prompts ended on full groups. Adding them raised the A5 mean from 53.46% over seven lengths to 54.54% over ten. A workload with different group boundaries can give a different average.

**The physical allocation stayed fixed.** All modes shared one image with 1,047,488 reserved KV bytes. The routed dynamic region used 46,010 LUTs, 54,524 registers, 541 BRAMs, 214 DSPs and two URAMs across the shared design. Live-byte savings alone tell us neither how much FPGA area a dedicated A5 design would use nor how much data it would transfer to HBM.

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

**Top-1 accuracy** counts how often the model’s first choice is the actual next token. Several words may fit a story, but the score gives credit only for the one the author wrote. Both FP32 and A1 scored 45.98% here. That baseline score is already present before KV compression.

**Perplexity** uses the probability assigned to the actual next token, even when another token ranks first. It equals the reciprocal of the geometric mean of those probabilities. For example, a model assigning 10% to each true next token would score 10. Lower is better.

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

## Experiment 7. Name recall

**Can the model repeat a name when we change only that name in a story?**

We created six story templates at each of 32, 64, 128, 256 and 448 tokens. For every template we substituted five names, each encoded as a single token. That gave 30 groups of five prompts. The local software models predicted the next token freely, then we checked which of the five candidate names had the highest score. The FPGA did not run this experiment.

One 32-token example ended like this.

> once upon a time, there was a little child named lily. it had a green door. a leaf fell from a tree. the child's name was

The INT16 model predicted **leo**. Changing only *lily* to *mia* changed the prediction to **mia**. Substituting *sam*, *ben* or *tim* brought the prediction back to **leo**.

| Model or format | Exact next token | Best of five names | Templates with all five substitutions correct |
|---|---:|---:|---:|
| FP32 | 20/150 | 30/150 | 0/30 |
| A1 · INT16 | 20/150 | 30/150 | 0/30 |
| A3 · Exact K4/V4 | 20/150 | 30/150 | 0/30 |
| A5 · K8/V4 | 19/150 | 30/150 | 0/30 |

**Every exact hit across all tested formats was for Mia.** FP32, A1 and A5 chose Mia on all 150 trials when restricted to the five names. Always choosing one name earns 20% on this balanced test. The model’s preference for Mia makes these trials a poor basis for ranking compression methods by recall.

[Prompt texts and IDs](data/names/prompts.json) · [Per-mode predictions](data/names/name_modes.jsonl) · [All formats and lengths](data/names/name_summary.csv) · [Name experiment](scripts/experiments/name_recall.py)

## Experiment 8. Platform latency

**How quickly does each implementation produce 32 tokens from the same input?**

We used the same ten prompts with batch size one and greedy generation. Each result is the median of five timed calls after one warm-up. The model and input were ready before timing. We reused the board captures from Experiment 1. All numbers below are milliseconds per request, including prefill.

### Fixed-point CPU and U55C

A single thread on an AMD EPYC 9V74 ran a C++ implementation using the V5 quantized model and arithmetic. All **120 CPU calls** produced the same 32 IDs as their corresponding FPGA mode, including 20 warm-ups. Matching each mode matters because different formats can generate different valid sequences.

| Prompt tokens | A1 CPU | A1 U55C | A5 CPU | A5 U55C | A5 U55C time / CPU time |
|---:|---:|---:|---:|---:|---:|
| 9 | 1.76 | 22.17 | 2.03 | 22.17 | 10.92× |
| 65 | 3.89 | 62.83 | 5.33 | 62.83 | 11.79× |
| 225 | 16.16 | 286.57 | 12.03 | 286.57 | 23.81× |
| 481 | 38.56 | 976.83 | 39.92 | 976.83 | 24.47× |

The native CPU was faster for both formats at all ten lengths. Its A5 implementation keeps reconstructed INT16 rows for later reads, so this comparison does not establish equal memory use. The CPU timer spans model execution through the last token choice. The FPGA host timer spans kernel launch through completion, excluding initial buffer transfers and result readback.

### Floating-point laptop comparison

PyTorch used the original floating-point checkpoint. Eager execution submits individual operations. CUDA graphs record a fixed sequence of GPU operations for replay. The GPU times include synchronization and exclude graph capture. These measurements show the effect of execution method on the same RTX 4090 Laptop GPU.

| Prompt tokens | CPU FP32, one thread | GPU FP32 eager | GPU FP32 graph | GPU FP16 eager | GPU FP16 graph |
|---:|---:|---:|---:|---:|---:|
| 9 | 23.35 | 56.83 | 9.81 | 68.71 | 7.48 |
| 65 | 24.56 | 67.26 | 7.89 | 77.22 | 6.43 |
| 225 | 28.79 | 69.47 | 9.46 | 78.83 | 7.66 |
| 481 | 36.40 | 70.30 | 6.04 | 80.24 | 8.01 |

![A5 CPU and FPGA latency on a logarithmic scale, alongside laptop CPU and GPU timing across ten prompts](plots/08_platform_latency.png)

At 481 tokens, FP32 graph replay took **6.04 ms** compared with **70.30 ms** in eager execution. All six floating-point configurations, including the Linux CPU control, produced identical token sequences on these ten prompts. They agreed with A1 on five complete sequences. The native C++ comparison above gives the closer test of FPGA arithmetic.

[All ten lengths and timing ranges](data/platforms/latency.csv) · [Raw CPU and GPU calls](data/platforms/) · [Reproduction commands](scripts/README.md#5-optional-software-experiments)

## What we would change next

For this model, use **A5** when keeping INT16 throughput on the U55C matters, or **A3** when a smaller cache and higher prediction quality justify extra latency. A5 spent 84.4% of its longest request’s core time in attention. Improving that stage and measuring it again would address the largest observed cost. A dedicated image would also let us test whether the live-byte savings translate into a smaller physical allocation.

These results cover one 1.25-million-parameter model at batch size one and up to 512 cached positions. They do not establish a speed advantage for V5 over the tested CPU or GPU implementations. A stronger retrieval baseline would be necessary to judge how compression affects recall.

## Reproduce the report

From this folder, check the saved hardware outputs and recompute the main comparison with standard Python.

```bash
python scripts/reproduce.py
```

| Location | Contents |
|---|---|
| [Original capture](IE421_HFT01_V5_Raw.zip) and [long-context capture](IE421_HFT01_V5_Long_Raw.zip) | Unmodified host output files, run manifests and clock records |
| [data](data/README.md) | Per-call records, prompts, environment details and summary tables by experiment |
| [plots](plots/) | The five figures embedded above |
| [scripts](scripts/README.md) | Commands to verify the data, regenerate plots, rerun the local model and repeat the hardware sweep |

The [V5 source snapshot](https://github.com/BatRays/KV_Cache_Compressor/tree/57784df355aa315640956c2eb337609b815d1916) uses the `ss_llm_grouped` kernel and the [SimpleStories-V2-1.25M checkpoint](https://huggingface.co/SimpleStories/SimpleStories-V2-1.25M/tree/2f445183fbfc45753adb1f9444f81bbdddde9b84). Results here apply to this grouped implementation. The repository’s original seven-mode simulations and separate Qwen experiments use different comparisons.
