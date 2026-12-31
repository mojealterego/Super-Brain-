# L2B DINT derived checkpoint

The repository now provides `scripts/build_l2b_dint_checkpoint.py`, which creates
a new deterministic initialization checkpoint from the exact derived B3.15
contract. It never claims to recover the absent OMEGA-X checkpoint.

## Verified build

Command executed on a fresh checkout:

```bash
python scripts/build_l2b_dint_checkpoint.py \
  --output-dir artifacts/l2b_dint_initialized \
  --root-seed 20261231 \
  --max-shard-gib 1 \
  --reserve-mib 256
```

Result:

- status: `CHECKPOINT_VERIFIED_INITIALIZED_NOT_TRAINED`
- parameters: `1,208,209,152`
- tensors: `84`
- raw tensor bytes: `2,416,917,504`
- shards: `3`
- manifest SHA-256: `8c217f118e3b1e8cd8368b17aba2ce6d9759550c189456de12928bc4987fa19f`

The three shard SHA-256 values are stored in the generated
`checkpoint_manifest.json`. The builder performs header read-back, shape/dtype
comparison, contiguous byte-range validation, tensor-count validation and
published-checkpoint inspection. It refuses to overwrite an existing output.

The artifact is `INITIALIZED_NOT_TRAINED`, `pretrained=false`,
`trained=false`, and `source_kind=DERIVED_IMPLEMENTATION_CONTRACT`. It is a new
deterministic initialization, not original or pretrained OMEGA-X data.
