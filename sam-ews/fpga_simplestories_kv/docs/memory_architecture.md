# Memory architecture

## On-chip model memories (`ss_accel_top`)

| Memory | Size | Content | Loaded from |
|---|---|---|---|
| Weight RAM | 38764 × 256 b (1.18 MiB) | All int8 matrices, row-major, 32 weights per word | load port, selector 0 |
| Rowscale RAM | 8795 × 32 b | `{S[7:0], M[23:0]}` per output row | selector 1 |
| Gamma RAM | 1152 × 16 b | RMSNorm gains, Q3.12 | selector 2 |
| Prompt RAM | 1024 × 16 b | Token ids | selector 3 |
| Output RAM | 1024 × 48 b | `{cycle stamp, token}` | host read port |

### Weight RAM word map

The map is generated in `rtl/common/ss_params.svh`.

* **Layer blocks:** layer `l` starts at `l × 5672`. Within a layer, QKV is at offset 0, O at
  1024, gate/up at 1536 and down at 4264.
* **Embedding / LM head:** starts at word 22688 (4019 rows × 4 words).
* **Rowscale and gamma:** use the same order, with row offsets QKV 0, O 256, GU 384, D 1066 per
  1194-row layer, the embedding at row 4776, the final-norm gains at 1024 and 1152 gains in total.

### Host image (`weights/quant/model_image.bin`)

The image is little-endian. Each section is 64-byte aligned so that a 256-bit AXI master can
burst it:

| Section | Byte offset | Entries |
|---|---:|---|
| Weights | 0 | 38764 × 32 B |
| Rowscale | 1240448 | 8795 × 4 B (`uint32 {S, M}`) |
| Gamma | 1275648 | 1152 × 2 B |
| End | 1277952 | |

[Image layout](../weights/quant/image_layout.json) records the byte offsets.
The host transfers [model_image.bin](../weights/quant/model_image.bin) to
device memory. The kernel loads it into the on-chip memories on request.

## V5 grouped KV storage

The cache holds up to 512 positions. Keys stay in INT16 while a group
is open. On the 32nd key the group closes. Values are encoded on append.
PCA modes use 24 coefficients and reconstruct 32 channels for attention.

The host reports live bytes for packed data, metadata and any open keys.
Both cache paths occupy space in this image. The declared arrays total
1,047,488 bytes for every mode. The PCA basis ROM accounts for another
36,864 bytes. A lower live byte count does not free physical FPGA blocks.

Use [storage by component](../results/hft01_v5/data/hardware/storage_by_component.csv)
for per-mode comparisons and [routed resources](../results/hft01_v5/data/hardware/resources.csv)
for utilization of the static and dynamic regions of the image.
