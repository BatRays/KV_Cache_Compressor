# KV-cache compression: shared codec specification

This document is the single specification of the KV-cache formats. Two implementations follow
it bit for bit:

* Python: `python/kv_quantization.py` (`quantize`, `dequantize`, `pack`, `unpack`, `CacheLayout`, `CacheImage`)
* RTL: `rtl/kv_cache/ss_kv_codec.sv` (`ss_kv_compress`, `ss_kv_decompress`) and `rtl/kv_cache/ss_kv_cache.sv` (layout)

`tb/unit/tb_kv_codec.sv` checks the packed data, the metadata and the reconstruction against
Python vectors. `tb/unit/tb_kv_cache.sv` and the end-to-end KV-image comparison check the memory
layout byte for byte (see [verification.md](verification.md)).

## Vectors

The cache stores one 32-element vector (head_dim = 32) per (layer, KV head, kind, position):

* keys after RoPE, int16 Q5.10;
* values, int16 Q2.13.

The codecs work only on the int16 integers and know nothing about the fixed-point scale, so
reconstruction keeps each tensor's format.

## Codecs

| id | name   | data bytes | metadata bytes | metadata content |
|----|--------|-----------:|---------------:|------------------|
| 0  | INT16  | 64 | 0 | none |
| 1  | INT8   | 32 | 2 | uint16 `m` = max\|x\| |
| 2  | INT4   | 16 | 2 | uint16 `m` = max\|x\| |
| 3  | GINT4  | 16 | 8 | 4 × uint16 `m_g`, groups of 8 consecutive elements |
| 4  | P2INT4 | 16 | 1 | uint8 `e`, scale 2^e |

Logical bytes per vector (data plus metadata):

| Codec | INT16 | INT8 | INT4 | GINT4 | P2INT4 |
|---|---:|---:|---:|---:|---:|
| Bytes | 64 | 34 | 18 | 24 | 17 |

### Symmetric scaled quantization (INT8, INT4, GINT4)

`Q = 127` for INT8 and `Q = 7` for INT4 and GINT4. GINT4 applies the steps below to each group
of 8 elements. The others apply them once per vector.

```
m      = max_i |x_i|                              0..32768 (x = -32768 gives m = 32768; fits uint16)
R      = floor(Q * 2^31 / m)                      one division per vector/group; R = 0 when m = 0
|q_i|  = min(Q, (|x_i| * R + 2^30) >> 31)          round half away from zero (on the magnitude)
q_i    = sign(x_i) * |q_i|                        q in [-Q, Q] (the code -8 / -128 is never produced)
```

Reconstruction (decompressor):

```
DQ     = round(2^24 / Q)                          Q = 127 -> 132104 ; Q = 7 -> 2396745
x^_i   = sat16( sign(q_i) * ((|q_i| * m * DQ + 2^23) >> 24) )
```

`R` takes the place of a per-element division. The RTL computes it with a restoring divider,
and the compressor runs four dividers in parallel, one per GINT4 group. INT8 and INT4 use only
divider 0.

### Power-of-two INT4 (P2INT4)

```
e      = smallest e in [0, 15] with m <= 7 * 2^e
|q_i|  = min(7, (|x_i| + (e > 0 ? 2^(e-1) : 0)) >> e)     round half away from zero
x^_i   = sat16(q_i * 2^e)
```

P2INT4 has no division and no multiplier.

### Packing

* **INT16:** byte `2j` is the low byte of `x_j`, byte `2j+1` the high byte (little endian).
* **INT8:** byte `j = q_j & 0xFF`.
* **INT4:** byte `j = (q_{2j} & 0xF) | ((q_{2j+1} & 0xF) << 4)`. The element with the lower
  index goes in the low nibble.
* **Metadata:** multi-byte fields are little endian. GINT4 stores `m_0..m_3` in group order.

## Mixed modes

A mode selects the key codec and the value codec separately:

| mode | name   | K codec | V codec |
|------|--------|---------|---------|
| 0    | INT16  | INT16   | INT16   |
| 1    | INT8   | INT8    | INT8    |
| 2    | INT4   | INT4    | INT4    |
| 3    | GINT4  | GINT4   | GINT4   |
| 4    | P2INT4 | P2INT4  | P2INT4  |
| 5    | K8V4   | INT8    | INT4    |
| 6    | K4V8   | INT4    | INT8    |

## Memory layout

The memory is an array of 16-byte words. Word addresses are used on the cache port. The AXI
byte address is `base + 16 * word`.

* **Streams:** 16 streams, `s = (layer * 2 + kv_head) * 2 + kind`, where kind 0 is K and kind 1
  is V. An even stream uses the mode's key codec; an odd stream uses its value codec.
* **Data plane:** stream `s` owns `CTX * DW(codec_s)` consecutive words, starting at
  `base_d(s) = Σ_{s'<s} CTX * DW(codec_s')`. Vector `t` occupies words `base_d(s) + t*DW …`
  through `+ DW - 1`. DW is 4, 2, 1, 1 or 1 words for the five codecs.
* **Metadata plane:** follows the data plane. Stream `s` owns `CTX * MB` bytes, starting at byte
  `base_m(s) = 16 * total_data_words + Σ_{s'<s} CTX * MB(codec_s')`. Vector `t` metadata is at
  bytes `base_m(s) + t*MB …`. MB is 0, 2, 2, 8 or 1 bytes. Because MB divides 16 and every
  stream base is a multiple of 16, a metadata record never crosses a word.

Both planes are densely packed, so compression shrinks the footprint and the traffic in
proportion to the logical bytes.

* **Append:** writes DW full words, plus one byte-strobed metadata word when MB > 0.
* **Read stream:** for position `p` (vectors `0..p`), reads `(p+1) * DW` contiguous data words
  as bursts, plus one metadata word for every `16 / MB` vectors.
* **Burst limits:** a burst is limited by the remaining words, the metadata-word boundary, MAXB,
  a 4 KB boundary and the free response-FIFO credits.

`python/integration_checks.py::expected_traffic` gives the resulting word counts in closed form.
The RTL counters match these counts exactly.

## Where errors come from

* **INT8:** the error is at most half a step, `m / (2·127)` per element. Measured perplexity
  barely moves.
* **INT4:** one outlier per vector sets `m` and coarsens all 32 elements. Keys suffer most,
  because q·k errors are amplified by the softmax.
* **GINT4:** 4 scales per vector confine an outlier to its group of 8, for 6 extra metadata
  bytes per vector.
* **P2INT4:** the scale is rounded up to a power of two, which wastes up to half the INT4 range.
  It is the cheapest decoder and has the largest error.
* **Mixed modes:** K8V4 keeps keys at INT8 and degrades much less than K4V8. Measured
  perplexities are in `results/accuracy_mode*.json` and [benchmarking.md](benchmarking.md).
