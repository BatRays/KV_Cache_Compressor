# Data guide

[Return to the benchmark](../README.md)

The [comparison table](comparison.csv) joins the board results and the story evaluation by algorithm. It has nine rows. Start with the hardware modes table if you want to compute your own performance numbers.

## Hardware

Two archives preserve the [seven original workloads](../IE421_HFT01_V5_Raw.zip) and [three longer workloads](../IE421_HFT01_V5_Long_Raw.zip). Each contains a manifest with input IDs and expected sequences, a clock record and one host output file per prompt. Each line of a host output file is a JSON record. The long archive contains the original five evidence files from the retry. We excluded its generated summary CSV.

| Table | Rows | Unit of analysis |
|---|---:|---|
| [Board validation](hardware/board_validation.csv) | 80 | One input and hardware mode, including warm-up |
| [Mode measurements](hardware/hardware_modes.csv) | 80 | Median of five measured runs per input and mode |
| [Algorithm measurements](hardware/hardware_algorithms.csv) | 90 | One input and algorithm, with selected mode and route |
| [Timing by stage](hardware/cycles_by_stage.csv) | 80 | Core time by operation, in milliseconds and percent |
| [Storage components](hardware/storage_by_component.csv) | 80 | Open and closed keys, values and metadata in bytes |
| [Routed resources](hardware/resources.csv) | 2 | Dynamic and static regions of the same V5 image |

The measurement key is `(prompt, mode, repeat)`. Each length has one input sequence. Repeat 0 is a warm-up. Use repeats 1–5 for medians. A8 and A9 reuse selected hardware modes. Summing the algorithm rows would count some board calls more than once.

- `core_ms` equals `c_total / 100000` at 100 MHz. It excludes loading and host setup. `host_ms` measures the software interval from kernel launch to completion.
- `decode_tps` equals `31 × 100000000 / c_decode`. Prefill produces output 1. The last generated token does not enter the cache.
- `saved_pct` equals `100 × (1 − live_bytes / INT16_live_bytes)` for a matched input. The comparison averages these ten percentages equally.
- `int16_sequence_match` asks whether the generated sequence equals the INT16 output. Every hardware correctness check instead uses the selected mode’s reference.
- The `route` column records how the policy classified a prompt. A retrieval label means the classifier detected repetition. Experiment 6 measures retrieval correctness separately.

## Local model evaluation

| Table | Rows | Unit of analysis |
|---|---:|---|
| [Algorithm quality](quality/quality_algorithms.csv) | 10 | FP32 and A1–A9 scored after 32 prefix tokens |
| [Mode quality](quality/quality_modes.csv) | 9 | FP32 and M0–M7 scored after the first token |
| [Story statistics](quality/story_stats.csv) | 1,800 | 100 stories × 9 model settings × 2 prefix lengths |
| [Reconstruction error](reconstruction/reconstruction.csv) | 80 | 8 modes × 2 vector types × 4 layers plus each aggregate |
| [Cache statistics](reconstruction/cache_story_stats.csv) | 6,400 | 100 stories × 8 modes × 4 layers × keys and values |
| [Retrieval summary](retrieval/retrieval_int16.csv) | 6 | Two tasks × three lengths |
| [Retrieval trials](retrieval/retrieval_int16_trials.csv) | 180 | One expected target and prediction per trial |

Use `prefix=32` in the story statistics to reproduce the report. Mode −1 is FP32. Mode 0 is the fixed-point INT16 baseline. Pool negative log-likelihood and correct counts across stories before dividing by total targets.

- Perplexity = `exp(sum(nll) / sum(targets))`.
- Top-1 accuracy = `100 × sum(correct) / sum(targets)`.
- Perplexity change = `100 × (PPL / PPL_INT16 − 1)`. Accuracy change is the difference in percentage points.
- KV reconstruction error = `100 × sqrt(sum(sq_error) / sum(sq_ref))`. Each mode uses its own pre-encoding reference.

The two prefix lengths cover overlapping targets. Report 17,774 targets for the 32-token prefix comparison or 20,874 for the one-token prefix comparison. Never pool them.

## Controlled name recall

The [prompt file](names/prompts.json) contains 150 texts, their token IDs, the name position, the target and the A9 selection. Each group has the same length, template and surrounding IDs. Only the name changes.

| File | Rows | Contents |
|---|---:|---|
| [Predictions](names/name_modes.jsonl) | 1,350 | One next-token prediction for each prompt in FP32 and eight fixed-point modes |
| [Name summary](names/name_summary.csv) | 60 | FP32 and nine algorithms, each at five lengths plus a pooled row |

Use the zero-based `case` field to look up the prompt. `predicted` is the top token ID over the full vocabulary and `token` is its text. `choice` is the highest-scoring candidate among five names. `rank` and `probability` describe the target. A8 and A9 reuse the selected mode’s prediction. All name prompts selected M3 for A9. The `all` rows aggregate the five length-specific rows.

## CPU, GPU and FPGA latency

[Latency by platform](platforms/latency.csv) contains 100 rows. Each of ten configurations has one row for each of ten input lengths. The U55C rows come from the same hardware captures as Experiment 1. The other rows summarize the three sets of per-call records below.

| Source | Saved calls | Timed calls | Configurations |
|---|---:|---:|---|
| [Native C++](platforms/fixed/fixed_runs.csv) · [Environment](platforms/fixed/environment.json) | 120 | 100 | AMD EPYC 9V74 with V5 arithmetic for A1 and A5 |
| [Linux PyTorch](platforms/linux/platform_runs.csv) · [Environment](platforms/linux/environment.json) | 60 | 50 | Single-thread FP32 on the EPYC |
| [Laptop PyTorch](platforms/laptop/platform_runs.csv) · [Environment](platforms/laptop/environment.json) | 300 | 250 | CPU FP32 plus GPU FP32 and FP16, each GPU precision in eager and graph execution |
| [U55C subset](hardware/hardware_modes.csv) | 120 | 100 | M0 (A1) and M2 (A5), already counted in the 480 hardware calls |

The software records preserve 32 output IDs per call. Repeat 0 is the warm-up. The summary uses repeats 1–5. Time columns are in milliseconds. Stage medians are computed separately and need not add to the host median. GPU stage times come from CUDA events and U55C stage times from cycle counters. Host time uses each implementation’s timing boundary described in [Experiment 8](../README.md#experiment-8-platform-latency).

- `decode_tps` is 31,000 divided by median decode milliseconds. `host_output_tps` is 32,000 divided by median host milliseconds.
- `same_sequence_as_a1` compares all 32 tokens with INT16. A5 can differ from A1 while matching its own expected sequence. The native CPU `match` field checks the corresponding mode. The PyTorch `match_a1` field compares against A1.
- The software timings describe these machines and implementations. Rerunning the programs can produce different timings even with identical output IDs.

The archive preserves the recorded values. For review in Git, the prompt array uses one line per prompt and text files use LF in the repository. The offline verifier checks the eight source files for these two experiments by SHA-256 after normalizing Windows line endings.
