# Model specification: SimpleStories/SimpleStories-V2-1.25M

The design implements this exact pretrained checkpoint. Nothing is retrained, distilled or
substituted.

| Item | Value |
|---|---|
| Hugging Face repository | `SimpleStories/SimpleStories-V2-1.25M` |
| Revision | `2f445183fbfc45753adb1f9444f81bbdddde9b84` (recorded in `weights/model_manifest.json`) |
| Weight checksums | SHA-256 of every downloaded file in `weights/model_manifest.json` |
| Architecture | `LlamaForCausalLM` |
| Layers | 4 |
| d_model | 128 |
| Attention | 4 query heads, 2 key/value heads (GQA, group size 2), head_dim 32 |
| MLP | SwiGLU, d_ff 341 |
| Normalization | RMSNorm (ε = 1e-6), pre-norm, final norm |
| Position | RoPE, θ = 10000, rotate-half convention, max 512 positions |
| Vocabulary | 4019, tied input embedding / LM head |
| Biases | none |

`python/ssmodel.py::check_config` asserts every one of these values against the downloaded
`config.json` and the weight shapes before any export runs.

## Tokenizer

* **Encoding:** the checkpoint's own tokenizer, called with `add_special_tokens=False`.
  `[EOS]` is id 1.
* **Prompts:** text is lower-cased by the tokenizer's normalizer. The eight fixed prompts are in
  `python/ssmodel.py::PROMPTS`.
* **Evaluation text:** held-out stories from the `test` split of `SimpleStories/SimpleStories`.

## Reference chain

1. **Hugging Face model** (PyTorch, float32). Cached generation (`use_cache=True`) and uncached
   recomputation produce identical tokens for all 8 prompts × 32 generated tokens. Their logits
   differ by at most 2.0e-5.
2. **NumPy float model** (`ssmodel.FloatModel`), one token at a time with an explicit KV cache.
   Its logits differ from HF by at most 1.7e-5 and its tokens are identical. It captures golden
   intermediates in `test_vectors/float_golden.npz`.
3. **Fixed-point model.** [FixedModel](../python/fixed_point_reference.py)
   accepts a cache implementation. The [adapter](../python/gauresh_cache.py)
   selects the algorithm, and the [PCA reference](../python/pca_cache.py)
   implements the deployed integer projection.
4. **Hardware.** The [board checks](verification.md) compare generated IDs
   with the selected format’s reference.

[Baseline results](../results/baseline_report.json) preserve the original
prompts and floating-point comparisons. The optional `python/baseline.py`
generates the intermediate tensor archive locally. V5 verification uses the
committed inputs.
