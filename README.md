# Super-Brain — OMEGA-X Weight Integration

This repository is the integration workspace for the original OMEGA-X UNIFIED weights.

## Scope
- Preserve the original OX-Ultra architecture and its 20-module tensor contract.
- Validate checkpoint shard completeness, Safetensors headers, tensor mappings and SHA-256 digests before mutation.
- Apply only explicitly permitted transformations (L6E/MPOA, BioMix-4.7 and TQ2_0/T-MAC) under a fail-closed policy.
- Keep the trusted computing base (TCB) independent from mutable model code.
- Never substitute Qwen, Wan or any other upstream model weights for OMEGA-X weights.

## Repository status
The initial integration package is being imported. This repository does not yet contain an original OMEGA-X tensor checkpoint. Therefore no model weights are claimed to be loaded, transformed, trained or accepted.

## Source package
The intended complete integration package target is `packages/omega-x-weights-integration/`. It is not yet present on `main`. The current `src/omega_x_weights/` package is only the bootstrap manifest validator and read-only Safetensors inspector; it is not the complete 0.2.0 transformation/TCB pipeline.

## Verification
Tests are run locally and their reports are committed with the source. A passing software test suite is not proof that the original model checkpoint exists or that the full OMEGA-X model has been trained.

## Safety invariants
1. Never overwrite source checkpoint files.
2. Reject missing, duplicate, unexpected or mis-mapped tensors.
3. Reject non-finite values and invalid tensor dimensions.
4. Require verified cryptographic evidence before promoting a candidate.
5. Keep original checkpoint provenance and immutable hashes in the ledger.


## Continuous verification

The primary verification path is the local, network-independent harness in `scripts/local_verify.py`. It records the exact commit, working-tree state, compilation, branch-aware pytest, coverage and step receipts in a no-overwrite JSON report. GitHub Actions is informational only and is not required for local acceptance. See `docs/LOCAL_VERIFICATION.md`.

## Integration package state

The full 49-file consolidation archive is built locally and pinned in `docs/STATUS.md`. Its GitHub import workflow is fail-closed and requires a complete, correctly ordered payload plus a matching SHA-256 before extraction. No READY marker has been published while the payload integrity check is unresolved.

## Original model weights

The committed OX-Ultra manifest defines parameter budgets and module-level constraints only. It is not a checkpoint. Actual model weights are not present in this repository; no load, training, transformation or TCB acceptance is claimed.


## Architecture-derived initialization work

The OX-Ultra L4 tensor layout is being built from the PDF's exact 20-module parameter contract. The first exported slice derives the full L4B/L4C/L4D names and shapes from integer budgets; it is not a trained or pretrained checkpoint. Raw initialization size and available storage are preflighted before any large shard write.

## L4 initialization tooling

The repository includes a PDF-derived L4 tensor map, deterministic block initializer, Safetensors shard writer and disk-preflighted checkpoint builder. Any generated checkpoint from this path is labelled INITIALIZED_NOT_TRAINED. It is an architecture-derived initialization artifact, not a pretrained or trained OX-Ultra checkpoint.

## PyTorch L4 state model

The L4 expert banks can be constructed on PyTorch's `meta` device to verify all 480 checkpoint state entries, tensor shapes and dtypes without allocating the full model. The `model` optional dependency installs PyTorch; initialization and Safetensors export remain a separate explicit build step.

## L1 neuromodulator initialization

The L1 source-defined DA/NE/ACh/5-HT controller now has an exact 148-tensor layout, a PyTorch state model and a deterministic FP32 Safetensors builder. The builder verifies the generated header, tensor offsets, shapes, dtypes and SHA-256 before atomically publishing a checkpoint. Generated files are marked INITIALIZED_NOT_TRAINED and are not represented as original pretrained OMEGA-X weights. See the L1 checkpoint engineering note and docs/STATUS.md.
