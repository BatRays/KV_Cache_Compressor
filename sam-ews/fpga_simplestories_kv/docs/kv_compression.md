# KV formats in the grouped kernel

[Algorithm and mode table](u55c_deployment.md#gauresh-cache-on-the-u55c) · [Cache memory](memory_architecture.md) · [Checks](verification.md)

Each inference uses one format. Keys are quantized by channel across
32 positions. An incomplete group stays in INT16. Each value vector
can be encoded when it arrives. The [selector](../rtl/kv_cache/ss_gauresh_cache.sv)
chooses the following paths.

| Modes | Path | Reference |
|---|---|---|
| M0 | INT16 | [Baseline cache](../../algorithms/alg1_int16_reference.py) |
| M1–M3 | [Scalar cache](../rtl/kv_cache/ss_grouped_cache.sv) with power-of-two shifts | [Signed shift formats](../../algorithms/alg4_pow2_shift.py) and [mixed precision](../../algorithms/alg5_mixed_kv_precision.py) |
| M4–M5 | [Exact-scale codec](../rtl/kv_cache/ss_exact4_codec.sv) | [Symmetric](../../algorithms/alg2_uniform_symmetric.py) and [asymmetric](../../algorithms/alg3_uniform_asymmetric.py) scaling |
| M6–M7 | [PCA cache](../rtl/kv_cache/ss_pca_cache.sv) | [Fixed-point projection](../python/pca_cache.py) |

The two software policies choose among these same modes. The [measurement
guide](../results/hft01_v5/data/README.md) explains how policy results are counted.

## Shared reference files

The fixed-point model imports [kv_quantization.py](../python/kv_quantization.py)
for the original cache interface. The shared RTL file list also includes
[ss_kv_codec.sv](../rtl/kv_cache/ss_kv_codec.sv) and [ss_kv_cache.sv](../rtl/kv_cache/ss_kv_cache.sv).
Their [original packing specification](https://github.com/BatRays/KV_Cache_Compressor/blob/27c89bab969aad19b11da086cb2b17de1a478184/fpga_simplestories_kv/docs/kv_compression.md)
uses a separate seven-mode numbering scheme. For example, mode 1 means INT8
there and symmetric K4/V4 with power-of-two scales in the grouped kernel.
