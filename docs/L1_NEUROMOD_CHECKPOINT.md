# L1_Neuromod — tensor contract and checkpoint builder

## Source contract

The OMEGA-X source defines a 4-channel neuromodulator controller: dopamine (DA), noradrenaline (NE), acetylcholine (ACh) and serotonin (5-HT). The trunk consumes pooled model features plus entropy and surprise, applies Linear, SiLU and a four-channel sigmoid output. Per-layer low-rank FiLM uses rank 16 across 48 layers.

For OX-Ultra:
- model width: 4096
- number of layers: 48
- hidden width: 512
- FiLM rank: 16
- channels: 4
- parameter budget: 8,395,268
- tensor count: 148
- F32 master storage: 33,581,072 bytes
- declared inference dtype: BF16

## Exact tensor equation

The trunk contributes 2,100,740 parameters:
\[
512\cdot4098 + 512 + 4\cdot512 + 4 = 2,100,740.
\]

Each layer contributes 131,136 FiLM parameters:
\[
16\cdot4096 + 4096\cdot16 + 16\cdot4 = 131,136.
\]

Across 48 layers:
\[
2,100,740 + 48\cdot131,136 = 8,395,268.
\]

The four trunk tensors plus three tensors per layer give:
\[
4 + 3\cdot48 = 148.
\]

## Tensor names

Names are stored with the full model namespace model.l1_neuromod:
- trunk.0.weight: [512, 4098], fan_in 4098
- trunk.0.bias: [512], fan_in 4098
- trunk.2.weight: [4, 512], fan_in 512
- trunk.2.bias: [4], fan_in 512
- For every layer index 0–47:
  - a_film.i.weight: [16, 4096], fan_in 4096
  - b_film.i.weight: [4096, 16], fan_in 16
  - g_film.i.weight: [16, 4], fan_in 4

All tensors are FP32 master parameters. Inference conversion to BF16 is a separate operation and is not performed by this initialization builder.

## Initialization and checkpoint semantics

Each tensor receives an independent deterministic seed derived from root_seed and its full tensor name. The linear-uniform initializer uses the PyTorch Linear default bound:
\[
W_{ij}, b_i \sim U(-1/\sqrt{fan\_in}, +1/\sqrt{fan\_in}).
\]

The Safetensors output is one shard named model.safetensors, with an index, layout JSON and checkpoint manifest. The builder verifies names, tensor count, shapes, dtypes, byte offsets, metadata and SHA-256 after writing. It refuses to overwrite an existing destination and uses an exclusive lock plus staging directory for publication.

Every generated artifact is explicitly INITIALIZED_NOT_TRAINED with pretrained=false and trained=false. This output is a deterministic initialization artifact; it must not be described as the original trained OMEGA-X checkpoint.

## Commands

Dry run:

    python scripts/build_l1_neuromod_checkpoint.py --dry-run

Build the initialization checkpoint:

    python scripts/build_l1_neuromod_checkpoint.py --output-dir checkpoints/l1_neuromod_initialized

Export only the tensor map:

    python scripts/build_l1_neuromod_checkpoint.py --layout-only

The full default tensor payload is 33,581,072 bytes before Safetensors header and sidecar files. Use the dry-run preflight before writing.
