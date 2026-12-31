# L2B DINT initialized checkpoint

This directory records the verified checkpoint publication contract. The binary
shards are intentionally not committed to ordinary Git: their combined size is
approximately 2.4 GB, above GitHub Contents limits. They are reproducibly
generated from the repository builder.

Generate the exact checkpoint from a clean checkout:

```bash
python scripts/build_l2b_dint_checkpoint.py \
  --output-dir checkpoints/l2b_dint_initialized \
  --root-seed 20261231 \
  --max-shard-gib 1 \
  --reserve-mib 256
```

The builder refuses to overwrite an existing directory. After generation,
compare `checkpoint_manifest.json` and all shard hashes with
`checkpoint_manifest.expected.json` in this directory.

This is a new deterministic initialization checkpoint:
`INITIALIZED_NOT_TRAINED`, `pretrained=false`, `trained=false`.
It is not the original OMEGA-X checkpoint.
