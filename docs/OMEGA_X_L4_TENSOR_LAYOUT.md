# OX-Ultra L4 — derived tensor layout

## Status

This artifact is PDF_SPEC + DERIVED. It is not a trained OX checkpoint and does not claim that weights have been pretrained. The layout generator turns the PDF's integer-exact module budgets into tensor names, shapes, dtypes, initialization classes and precision fences.

## Source-derived equations

The PDF describes each L4B/L4C dendritic expert with two dense input projections, one Dale-constrained soma projection, and four per-hidden-unit dendritic vectors:

P(L23 expert) = 2*H*D + H*D + 4*H = H*(3*D+4)

The peripheral L4D SwiGLU expert has two unsigned input projections and one Dale output:

P(L4D expert) = 2*H*D + H*D = 3*H*D

For D=4096, the PDF table gives 4 L4B experts, 36 L4C experts (18 FPN +18 DMN), and 24 L4D experts. The independent integer equations all resolve to H=294,912, expansion ratio 72.

| Module | Experts | Parameters | Derived H |
|---|---:|---:|---:|
| L4B RichClub L23 | 4 | 14,500,233,216 | 294,912 |
| L4C FPN/DMN L23 | 36 | 130,502,098,944 | 294,912 |
| L4D Peripheral SwiGLU | 24 | 86,973,087,744 | 294,912 |
| **Total** | **64** | **231,975,419,904** | |

The 80/20 split at this hidden dimension is 235,930 excitatory and 58,982 inhibitory channels. The full L4 state map contains 480 named tensor specifications: 416 trainable parameter tensors plus 64 scalar `scale_guard` buffers. Buffers are included in the checkpoint index but excluded from the integer parameter budgets. Its initializer footprint, using BF16 for dense projections and FP32 for Dale log magnitudes / dendritic control vectors, is approximately 576.18 GiB. This is a raw storage estimate, not the PDF's 122.95 GiB inference claim; KV cache, runtime buffers, quantization metadata and full-model memory are outside this L4-only map.

## Precision fence

- L4B/L4C dendritic input projections: BF16 master tensors, with FP8/BF16 inference only after validation.
- L4B/L4C/L4D Dale soma: FP32 log magnitudes, BioMix-4.7 log-26L or separately approved FP8. Preserve signs and row balance.
- L4D w1 and w3: unsigned TQ2_0/T-MAC only after separate tensor allowlist and byte-level validation.
- L4D w2_Dale: signed Dale projection; it never enters the TQ2_0 path.

## Source discrepancy handled explicitly

The PDF's later implementation listing routes all 60 experts through one HumanL23DendriticExpert class. That conflicts with the earlier exact module table, which assigns 36 experts to L4C and 24 distinct SwiGLU experts to L4D, and with the precision table restricting TQ2_0 to L4D w1/w3. The tensor layout follows the separate integer budgets and precision policy rather than copying the conflicting all-dendritic routing listing.

## Export

Run from the repository root:

    PYTHONPATH=src python scripts/export_ox_ultra_l4_layout.py --manifest configs/ox_ultra_tensor_manifest.json --output configs/ox_ultra_l4_tensor_layout.json

The exporter validates the existing 20-row manifest, proves exact L4 parameter equality, and atomically refuses to overwrite an existing layout file.
