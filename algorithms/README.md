# KV cache compression algorithms (standalone files)

One file per algorithm. Each file imports only `torch`, `transformers`, `numpy` and the standard library,
contains its own quantizer, its own `DynamicCache` subclass and its own memory/compute accounting, and marks
every change to the KV cache path with a `# KV CHANGE:` comment. Test 8 (`tests/test_phase3.py`) checks that every
file gives the same logits as the experiment code in `kvc/` (max abs diff ≤ 1e-5, measured 0.0); test 9 does the
same for `alg8`.

Model: `Qwen/Qwen2.5-0.5B`, float32. Results are from the selection split (tier 2, Apple M2 / MPS). "Worst loss" is
the largest loss over the 5 context types (% perplexity increase, or percentage points for exact retrieval);
"filtered" means the config lost more than 10% perplexity on some dataset and was not run on retrieval.

| file | algorithm | configs | best config: worst loss, mem saved, compute_rel |
|---|---|---|---|
| `alg1_int16_reference.py` | INT16 reference | fp, int16 | int16 is lossless vs fp (identical ppl, KL 0.0000): 0.00%, 0%, 1.000 |
| `alg2_uniform_symmetric.py` | Uniform symmetric, exact scale | k8v8_sym_exact, k4v4_sym_exact | k8v8_sym_exact: 1.1 pp (kv retrieval), 47.7%, 1.143. INT4 symmetric fails (+6.5 to +15.8% ppl) |
| `alg3_uniform_asymmetric.py` | Uniform asymmetric, exact scale | k8v8_asym_exact, k4v4_asym_exact, k4v4_asym_exact_tokK | k8v8_asym_exact: 0.0, 46.2%, 1.143. k4v4_asym_exact: ≤ 2.0% ppl but 4.4 pp retrieval loss. Per-token keys: +60 to +115% ppl |
| `alg4_pow2_shift.py` | Power-of-2 (shift) scales | k8v8/k4v4 × sym/asym, pow2 | k8v8_sym_pow2: 0.19%, 49.2%, 1.000. k4v4_asym_pow2: 3.6% ppl, 17.8 pp retrieval. k4v4_sym_pow2: +28 to +65% ppl |
| `alg5_mixed_kv_precision.py` | Mixed K/V precision | k8v4_*, k4v8_* | **k8v4_asym_pow2: 1.0%, 60.0%, 1.000 (the final algorithm)**. K4V8 is 2-4x worse on ppl and up to 14.4 pp worse on retrieval |
| `alg6_headdim_reduction.py` | Head-dim reduction (PCA) | r48, r32, kr32, vr32 | all filtered. r48: +115 to +677% ppl, 24.8%, 0.763 |
| `alg7_headdim_plus_quant.py` | Head-dim reduction + quantization | r48_*, r32_* | all filtered. r48_k8v8_asym_pow2: up to +675% ppl, 60.4%, 0.763 |
| `alg8_final_context_aware.py` | Final context-aware policy | winners from `results/final_algorithm.json` | k8v4_asym_pow2 everywhere (universal). Confirmation: worst loss 2.22 pp, 60.0% memory saved, compute_rel 1.000 |
| `alg9_dynamic_context_aware.py` | **Dynamic** context-aware policy (W = 5) | k4v4_asym_pow2, k8v4_asym_pow2 from `results/dynamic_algorithm.json` | Prose and code get INT4 keys, everything else INT8 keys. Detector 100% on all 5 context types. Confirmation: worst loss 2.94%, 64.9% average memory saved (+4.9 pts vs universal), compute_rel 1.000 |

## How to run the demos

From the project root (with the venv active, `pip install -r requirements.txt`):

```bash
python algorithms/alg1_int16_reference.py --config int16
```

```bash
python algorithms/alg4_pow2_shift.py --config k4v4_asym_pow2
```

```bash
python algorithms/alg5_mixed_kv_precision.py --config k8v4_asym_pow2
```

```bash
python algorithms/alg6_headdim_reduction.py --config r48
```

```bash
python algorithms/alg8_final_context_aware.py --prompt code
```

```bash
python algorithms/alg9_dynamic_context_aware.py --prompt retrieval
```

Every demo loads the model, runs a short prompt through the compressed cache with greedy decoding, and prints the
generated text, bits per token per KV head, ratio vs INT16 and compute_rel. Pass `--config <name>` with any config
listed in the file's `CONFIGS` dict. `alg6`/`alg7` load `results/pca.pt` (or calibrate quickly on built-in text if
it is missing). `alg9` reads `results/dynamic_algorithm.json` (run `python run_dynamic.py` after `run_all.py`) and prints the detected context; `--prompt` also accepts `retrieval`. `alg8` reads `results/final_algorithm.json` and `results/final_proj/` (only needed if a chosen config
reduces head dims); `--prompt` takes `short_prose`, `code`, `numeric` or any text, and `--config` forces a config.
