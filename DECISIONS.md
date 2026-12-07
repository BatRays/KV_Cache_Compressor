# DECISIONS.md

One line per decision or deviation: what was chosen and why.

## Setup
- Machine: Apple M2, 16 GB unified memory, macOS. Device = `mps`, so **tier 2** (8+8 short windows, 6+6 long windows at 2048, retrieval 1k/2k/4k, 10+10 trials). Why: spec Section 8.4 auto-tier rule.
- Created `.venv` with Python 3.11.7 (anaconda base, no venv active). Installed versions: torch 2.15.0, transformers 5.26.0, datasets 5.2.0.
- transformers is v5; kept it because the Phase 3 cache tests pass on it (no need to pin 4.46.3). In v5 `Cache.update(k, v, layer_idx, *args, **kwargs)` passes `kwargs=` by keyword, so the cache subclasses accept `*args, **kwargs` and forward them unchanged.
- Model `Qwen/Qwen2.5-0.5B` config read from `model.config`: 24 layers, 14 query heads, 2 KV heads, head_dim 64, max_position 32768. Matches the spec.
- All primary datasets loaded (wikitext-2 test/train, pg19-test streamed, HumanEval, GSM8K, MBPP train). No fallbacks were needed.

## Implementation
- `qdq` is a vectorized version of the spec 5.7 loop (groups reshaped into a trailing axis). Test 4 asserts it is bit-identical to the reference loop (`qdq_ref`). Why: ~30x fewer GPU kernel launches on MPS.
- KVCCache compresses all complete key groups in one call instead of one call per group (groups are independent, so results are identical). Why: speed.
- Key buffer also applies to projected configs (r48, r32, kr32, ...): buffered keys stay unprojected at full precision until their 32-token group is full, exactly like the spec's `KVCCache.update`.
- `k4v4_asym_exact_tokK`: keys are compressed on write per token (no buffer). Why: a per-token group is complete as soon as the token exists, so a real cache would not buffer; buffering would unfairly help this ablation.
- PCA: eigen-decomposition done in float64 on CPU, basis stored in float32, eigenvectors sorted by descending eigenvalue. Calibration = first 8 x 512-token windows of WikiText-2 train + first 8 x 512-token windows of MBPP train code (joined with "\n\n"). PCA ran before the tests because tests 6-8 need a basis; calibration is not an experiment.
- Retrieval prompts: passkey uses the standard intro sentence ("There is an important info hidden inside a lot of irrelevant text...") before the filler; KV retrieval starts with "Below is a list of keys and their values. Remember them." Why: the base model needs a hint of the task format; every config sees identical prompts.
- Retrieval answer = first run of exactly 5 digits in the output (regex `(?<!\d)\d{5}(?!\d)`); decoding stops early once such a run is followed by a non-digit, or at 10 tokens / EOS.
- Context length of a retrieval prompt is approximate (filler/line count chosen from token estimates); actual token counts are logged per item.
- Stage A uses window-outer / config-inner order so the int16 reference log-probs for one window (~0.6 GB) are computed once and reused for KL by all 27 configs. Checkpointing is per item in `results/items_ppl.csv` and `results/items_ret.csv`; `results/results.csv` is rebuilt from them after each stage (same columns as the spec). Why: needed to compute KL without storing GBs of reference log-probs; still fully resumable.
- Perplexity per (config, dataset) is token-weighted: exp(sum NLL / sum scored tokens) over all windows; KL and top-1 are per-token means.
- `fp` is excluded from the decision candidates (it is not a hardware storage format); it is only the losslessness check for int16.
- Universal config = among configs feasible (loss <= 3) on all 5 context types, the highest mean net over the 5 contexts, with the same rule-3 tie-break; int16 if none has mean net > 0.
- Detector thresholds: t_code = midpoint of median code-symbol fraction of HumanEval windows vs the pooled prose+long+numeric windows; t_num = midpoint of median digit fraction of GSM8K windows vs pooled prose+long+code windows (selection split). Passkey prompts are not used for t_num because their filler has almost no digits.
- Detector rule 3 uses tokens >= 2048 instead of > 2048. Why: on tier 2 the long-document windows are exactly 2048 tokens, so "> 2048" could never fire on them (smallest change that keeps the rule meaningful).
- Adaptive vs universal: memory saved is averaged per item within each context, then equally over the 5 contexts. Every config the policy can route to is evaluated on every context's confirmation data, so routed items always have a measured result.
- If the universal config fails 3% on confirmation it is replaced the same way as a per-context winner.
- run_all: device mps, tier 2 (auto).

## Run log
- pandas 3.x returns string-typed columns; fixed `.map(...)` in `kvc/decide.py` with `.to_dict()` + `.astype(float)` (aggregation only, no experiment rerun needed).
- Stage A (selection): 27 configs x 4 datasets done (810 window evaluations). 12 configs pass the 10% funnel: fp, int16, the four k8v8 configs, k4v4_asym_exact, k4v4_asym_pow2, k8v4_asym_exact/pow2, k4v8_asym_exact/pow2. All head-dim-reduction configs and both symmetric INT4 configs and the per-token-key ablation are filtered.
- Diagnostic (not part of the grid): PCA reconstruction error on one pg19 window by position. Keys r48: 2.2% (pos 0-512), 11.9% (512-1024), 17.4% (1024-2048); values r48: ~15% at all positions. Why it matters: the basis is fitted on post-RoPE keys from 512-token calibration windows, and RoPE rotates the low-frequency key dims further at later positions, so the key subspace drifts out of the calibrated basis. Values are position-independent but lose ~15% energy at r48. This explains why r48/r32 fail even though calibration energy looked high (K r48 98.5%).
- Retrieval baseline (int16, selection): passkey 100% at 1k/2k/4k; kv retrieval 97% / 87% / 87%. All lengths kept (>= 60%).
- Stage B (selection): 12 funnel configs x 180 retrieval prompts. Decision (W = 10): k8v4_asym_pow2 wins all 5 context types and is the universal config. Confirmation (fresh windows + fresh retrieval seeds): worst loss 2.22 pp (retrieval), so no replacements were needed. Recommendation = universal (adaptive gains 0 points of memory because every context picked the same config).
- Robustness: universal winner is unchanged at W = 5, 10 and 20; per-context winners flip (W = 5 -> k4v4_asym_pow2 for prose/code/numeric; W = 20 -> k8v8_sym_pow2 for prose/long). Reported as fragile per-context choice, stable universal choice.
- Detector on confirmation: 100% on prose/long/code, 12.5% on GSM8K (its "<<48/2=24>>" calculator annotations push code-symbol fraction 0.047 > t_code 0.042, routed to code) and 0% on retrieval prompts (kv lines "Key: .. -> Value:" look like code; passkey filler has no digits, routed to prose/long). Reported as-is; no effect on the final policy because all routes give the same config.
- Supplementary diagnostic `diag_pca_calib_length.py` (not used for decisions): refitting PCA on 4 x 2048-token windows instead of 8 x 512 (same token budget) cuts r48 loss from +133% to +58% (prose) and +676% to +78% (pg19). Still far above 3%, so the head-dim conclusion stands, but calibration length must cover the deployed context length. Results in `results/diag_pca_calib_length.csv`.
- `results/windows_t8_2048.pt` caches the tokenized evaluation windows so reruns use identical inputs.

## Dynamic policy (added at the user's request, after the spec run)
- The user asked for a truly dynamic algorithm. The spec rule (W = 10) gives one config for all contexts, so `run_dynamic.py` builds the policy with W = 5 (the spec's own robustness setting) and the unchanged 3% hard limit. W = 5 winners: prose/code/numeric -> k4v4_asym_pow2, long docs/retrieval -> k8v4_asym_pow2. Results go to `results/dynamic_algorithm.json`; `final_algorithm.json` (spec result) is untouched.
- Detector v2 (dynamic policy only): digit rule checked first, then a new repeated-sentence feature (fraction of sentences/lines > 10 chars that repeat an earlier one), then code symbols, then length. Why: GSM8K calculator annotations and "Key: .. -> Value:" lines contain code symbols, and passkey filler has no digits but is ~97% repeated sentences. Thresholds use the same midpoint-of-medians method on selection data: t_num 0.0544, t_rep 0.483 (passkey vs all real text), t_code 0.0412 (HumanEval vs prose+long), t_long 2048.
- Number-heavy prompts still route to the more conservative of the numeric and retrieval winners (spec rule), so they get K8 even though the numeric winner alone is K4.
- Confirmation: k4v4_asym_pow2 evaluated on all confirmation data (30 windows + 180 prompts). No winner broke 3%. Policy: detector 100% on all 5 contexts (both splits), worst loss 2.94% (prose), average memory saved 64.9% vs 60.0% universal (+4.9 pts), below the spec's 10-pt bar, so the spec recommendation stays universal; alg9 is delivered as the dynamic option.
- Known detector limitation: a single short math question (the alg9 demo prompt, digit fraction 0.052) falls just under t_num and is routed as prose (INT4 keys). Number-heavy text under INT4 keys stayed within 3% (1.7-2.2%), so the misroute is mild for fluency.
