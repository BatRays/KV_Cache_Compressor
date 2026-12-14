# Algorithm references for SimpleStories V5

[Project overview](../README.md) · [FPGA mapping](../fpga_simplestories_kv/docs/u55c_deployment.md#gauresh-cache-on-the-u55c) · [Benchmark](../fpga_simplestories_kv/results/hft01_v5/README.md)

[Gauresh's original modules](https://github.com/BatRays/KV_Cache_Compressor/tree/426326336142e20f9acda05136ba9372d8d19a7f/algorithms)
define the cache operations. The [SimpleStories adapter](../fpga_simplestories_kv/python/gauresh_cache.py)
loads these nine files by name. It converts fixed-point KV vectors to the tensor
interface and scales the PCA rank from 48 of 64 dimensions to 24 of 32.
The standalone demos use Qwen. Use the [grouped board plan](../fpga_simplestories_kv/test_vectors/gauresh_u55c_plan.json)
for SimpleStories.

| Algorithm | Reference | V5 selection |
|---|---|---|
| A1 | [INT16](alg1_int16_reference.py) | M0 |
| A2 | [Uniform symmetric](alg2_uniform_symmetric.py) | M4, K4/V4 with an exact scale |
| A3 | [Uniform asymmetric](alg3_uniform_asymmetric.py) | M5, K4/V4 with an exact scale |
| A4 | [Power of two](alg4_pow2_shift.py) | M1, symmetric K4/V4 |
| A5 | [Mixed precision](alg5_mixed_kv_precision.py) | M2, asymmetric K8/V4 |
| A6 | [PCA](alg6_headdim_reduction.py) | M6, 24 coefficients with K16/V16 |
| A7 | [PCA with quantization](alg7_headdim_plus_quant.py) | M7, 24 coefficients with K8/V8 |
| A8 | [Universal policy](alg8_final_context_aware.py) | M2 from the [saved policy](../results/final_algorithm.json) |
| A9 | [Dynamic policy](alg9_dynamic_context_aware.py) | M2 or M3 from the [saved detector](../results/dynamic_algorithm.json) |

The FPGA uses the committed [SimpleStories PCA basis](../fpga_simplestories_kv/weights/quant/ss_pca24.hex).
The [original Qwen study](https://github.com/BatRays/KV_Cache_Compressor/blob/27c89bab969aad19b11da086cb2b17de1a478184/REPORT.md)
documents how the configurations were selected.
