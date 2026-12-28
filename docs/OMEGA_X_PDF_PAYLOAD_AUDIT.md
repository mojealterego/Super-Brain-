# OMEGA-X PDF binary-payload audit

**Date:** 2026-12-28

## Scope

Inspected the three PDFs supplied in this conversation:
- OMEGA-X UNIFIED Abliterated (2) (1).pdf — 94 pages.
- OMEGA-X UNIFIED Abliterated (3).pdf — 81 pages.
- Analiza Ultra Mózgu i Instrukcji (2).pdf — 28 pages.

The inspection covered PDF embedded-file entries, page image XObjects, extracted text and payload indicators.

## Container inspection

| Check | Result across all three PDFs |
|---|---:|
| Embedded file attachments | 0 |
| Embedded raster page images | 0 |
| Extracted Safetensors data_offsets strings | 0 |
| Base64/data URI payload markers | 0 |
| Long Base64 payload runs (128+ chars) | 0 |
| Full tensor value dumps | 0 |

## What the architecture PDF does contain

The 94-page OMEGA-X document includes a textual omega-x-base directory tree on page 85. The tree names:
- model.safetensors.index.json
- model-00001-of-00004.safetensors through model-00004-of-00004.safetensors
- abliterated_l6e_cone.safetensors
- ox_20_modules_map.json
- proposed_deltas.safetensors
- configuration, tokenizer, datasets and provenance files

Page 89 includes SHA-256 values in an example SLSA provenance statement for calib_1000.jsonl, heldout_eval.jsonl and proposed_deltas.safetensors. These are digests only. They are not file contents and cannot reconstruct the source files.

The second OMEGA-X PDF contains architecture and Python implementation listings. The third PDF is an analysis/instructions document, not a model-weight archive.

## Conclusion

The PDFs contain a substantial architecture specification: module source snippets, tensor dimensions/budgets, intended filenames, package layout and some integrity digests. They do not contain the original Safetensors shard bytes, the L6E cone payload or the proposed-delta payload as embedded files.

This distinction is mandatory:
- **Source-derived initialization:** can be generated deterministically from the specified architecture and tensor contract.
- **Original pretrained checkpoint:** cannot be recovered from filenames, parameter counts or SHA-256 digests alone.

The L1 checkpoint delivered by the builder is explicitly INITIALIZED_NOT_TRAINED, with pretrained=false and trained=false. It is not a recovered original OMEGA-X checkpoint.
