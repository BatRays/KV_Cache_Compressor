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

`weights/quant/image_layout.json` records the same values. The U55C kernels read this file
directly from device memory.

## KV cache

`ss_kv_cache` talks to storage through an in-order word-memory port:

```
request:  mrq_valid/mrq_ready, mrq_addr (word), mrq_len (1..MAXB words)
response: mrs_valid, mrs_data (128 b), in request order, no back-pressure
write:    mw_valid/mw_ready, mw_addr, mw_data (128 b), mw_strb (16 b)
```

* **No response back-pressure:** the controller issues a read request only when its response
  FIFO has room for every requested word (credit counting), so the memory never needs to be
  stalled.
* **Burst sizing:** a burst is cut at the remaining length, the next metadata word, MAXB = 16
  and the next 4 KB boundary, and is limited by the available FIFO credits.

### Backends

* **`ss_kv_mem_bram`** (on chip, `KV_EXT = 0`): expands each burst into single-word reads with
  1-cycle latency. Its depth is 16 streams × 512 positions × 4 words = 32768 × 128 b (512 KiB),
  sized for the INT16 worst case. Compressed modes use part of it.
* **`ss_kv_mem_axi`** (HBM, `KV_EXT = 1`, `ss_llm_hbm` and `ss_kvbench_kernel`):
  * Reads: each request becomes one AXI4 INCR burst (`ARLEN = len - 1`, 16-byte beats), with
    RREADY tied high (safe because of the credits).
  * Writes: each write becomes a single-beat AXI write, with up to 16 B responses outstanding.
  * The HBM port is 128 bits; the platform's interconnect adapts it to the HBM pseudo-channel
    width.

### Traffic per decode step

At position `p`, one decode step reads 8 streams of K and 8 streams of V, `p + 1` vectors each:

```
read words  = Σ_streams [ (p+1)·DW + ceil-ish metadata words ]   (exact: expected_traffic())
write words = 8 · (DW_K + DW_V + [MB_K > 0] + [MB_V > 0])
```

Compared with INT16, the data words read are halved by INT8 and quartered by the 4-bit codecs.
The metadata adds `MB/16` words per vector. The RTL counters (`kv_words_rd`, `kv_words_wr`,
`kv_bytes_wr`, `kv_logical_rd/wr`, `kv_rd_bursts`, `kv_rd_stall`) are checked against the
analytic counts in the integration tests and in the kernel tests.

## Why the cache can be the bottleneck

In this design the MVU cost per token is fixed (about 22.8k cycles, plus 16.1k when logits are
computed). Attention costs about 2 × (p + 1) vector cycles per KV head per layer, plus the time
the cache needs to deliver the stream.

* **Short contexts:** the MVU dominates.
* **Long contexts:** attention grows linearly. With on-chip BRAM the decompressed stream arrives
  at one vector per cycle in every mode, so compression mostly saves capacity.
* **Behind long-latency memory (HBM):** each vector costs DW + MB/16 words of bandwidth, so the
  compressed modes need fewer and shorter bursts.

The synthetic benchmark isolates this effect at contexts up to 16384 (see
[benchmarking.md](benchmarking.md)).
