# Binary checkpoint location

The binary checkpoint is stored in the requested Google Drive folder:

https://drive.google.com/drive/folders/1Opnq68Nhjcpi6-VWFkWLctqnuMGVSiH7

Dedicated subfolder:

https://drive.google.com/drive/folders/1n0TtdiHJDDdFmFvT04_HOekKd3yMIVmY

Because the Drive upload API limits a single file to 100 MB, each verified
Safetensors shard is stored there as ordered 90 MiB parts:

- `model-00001-of-00003.part-000` through `.part-010`
- `model-00002-of-00003.part-000` through `.part-010`
- `model-00003-of-00003.part-000` through `.part-004`

Reconstruct the original three shards in a clean local directory:

```bash
for shard in 00001 00002 00003; do
  cat "model-${shard}-of-00003.part-"* > "model-${shard}-of-00003.safetensors"
done
```

Then verify the reconstructed files against `checkpoint_manifest.json` and run
the repository Safetensors inspector. The expected original shard hashes are
also recorded in `checkpoints/l2b_dint_initialized/checkpoint_manifest.expected.json`.

Drive metadata files uploaded to the same subfolder:

- `checkpoint_manifest.json`
- `model.safetensors.index.json`
- `l2b_dint_derived_tensor_contract.json`
