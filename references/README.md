# OMEGA-X source references

## Imported architecture sources

- `OMEGA-X-UNIFIED-Abliterated-94p.txt` — page-marked text extraction of the 94-page architecture PDF. It contains the 18-file `omega-x-unified` source listing (source pages 25–80).
- `OMEGA-X-UNIFIED-Abliterated-81p.txt` — page-marked text extraction of the second, 81-page architecture PDF. The uploaded file has 81 pages; it is not silently relabelled as the 85-page source cited by older repository notes.
- `SOURCE_PROVENANCE.json` — original attachment byte sizes, SHA-256 digests, page counts, extraction paths and limitations.

## Interpretation and limits

These files are source references, not proof that the PDF's claimed implementation results were reproduced in this repository. The 94-page document's 18-file listing must be read together with `docs/OMEGA_X_SOURCE_AUDIT.md`: for example, the listing's HMAC-based signature envelope is not ML-DSA/SLH-DSA, its CLI stubs do not implement training, and its NumPy ring buffer does not prove a lock-free concurrent SPSC implementation.

The text extracts preserve page boundaries and selectable text. Embedded figures, diagrams and raster-only table content remain in the original uploaded PDFs and must be checked visually against their source pages when needed.

These PDFs do not contain:
- the pinned `omega-x-weights-integration 0.2.0` binary ZIP archive;
- its 25-part Base64 payload;
- the original OX-Ultra Safetensors checkpoint shards;
- a complete real tensor-key/shape/shard map;
- the 85-page historical reference or release-history archive mentioned by older notes.

A successful reference import therefore does not unblock A6 or B2.
