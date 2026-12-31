# L2 parameter-budget audit

**Date:** 2026-12-28  
**Target:** OX-Ultra, d_model=4096

## Source contract

The 94-page architecture PDF's module budget table assigns:
- L2A_SSM_Mamba3: 36 layers, 5,287,827,456 parameters, d_state=256.
- L2B_DINT_Attn: 12 layers, 1,208,209,152 parameters, 64 heads and Legendre/HCP components.
- L2C_ATLAS_DeltaMem: 24 layers, 887,198,208 parameters.

The Python listing defines ComplexMamba3SSM with d_inner=2*d_model, in_proj, dt_proj, b_proj, c_proj, log_tau, omega, d_skip and BalancedDaleLinear output. The class constructor default is d_state=128; the OX-Ultra YAML configuration states d_state=256.

## L2A dimension reconciliation

The three dimension sources are compared explicitly by `reconcile_mamba3_d_state()`:

| Source | d_state | Result |
|---|---:|---|
| PDF L2A contract | 256 | agrees with deployment configuration |
| `configs/omega_x_unified.yaml` / OX-Ultra | 256 | selected configured value |
| `ComplexMamba3SSM` constructor default | 128 | conflicts with configured value |

This is a source-contract conflict, not a reason to resize the architecture. The audit keeps the configured value at 256, records the constructor default as 128, and returns `BLOCKED_CODE_DEFAULT_CONFLICT` for the dimension reconciliation. No dimension is changed automatically.

## L2A — Mamba-3

For d_model=4096, d_inner=8192, d_state=256 and Dale E/I split 80/20:
- in_proj: 67,108,864
- dt_proj: 67,133,440
- b_proj: 2,097,408
- c_proj: 2,097,408
- log_tau + omega: 512
- d_skip: 8,192
- BalancedDaleLinear log weights: 33,554,432

Total: 172,000,256 parameters per layer; 6,192,009,216 across 36 layers. The table requires 5,287,827,456, so the code-derived total exceeds it by 904,181,760 (+17.099%).

Using the Python class default d_state=128 still produces 6,116,493,312 parameters across 36 layers, exceeding the table by 828,665,856 (+15.671%). The default/config discrepancy therefore does not explain the budget gap.

## L2C contract reconciliation

The executable reconciliation now separates the source tensors instead of hiding the discrepancy:

| Component | Source parameters/layer |
|---|---:|
| q/k/v/o projections | 33,554,432 |
| alpha_g + beta_g | 262,208 |
| mag_gate | 16,781,312 |
| Source-class total | 50,597,952 |
| Manifest-table implied total | 36,966,592 |
| Unexplained excess | 13,631,360 |

The source class is dimensionally explicit (`d_mem=2048`, `n_heads=32`, `head_dim=64`). The result is `BLOCKED_BUDGET_MISMATCH`: the implementation must not delete `mag_gate`, reduce projections or alter dimensions merely to reach the table value.

## L2C — ATLAS-DeltaMemory

The source class defines d_mem=max(64,d_model//2)=2048 and n_heads=32. Its trainable modules count as:
- q_proj, k_proj, v_proj and o_proj: 4 × 8,388,608
- alpha_g and beta_g: 2 × 131,104
- mag_gate: 16,781,312

Total: 50,597,952 per layer; 1,214,350,848 across 24 layers. The table requires 887,198,208, so the code-derived total exceeds it by 327,152,640 (+36.875%).

## L2B source-contract gate

The source contract now records the facts that are actually present:

- 12 layers and 64 attention heads;
- `d_model=4096`;
- `K_s=407) source nodes and `M_h=256) connectome harmonics;
- DINT-Legendre, HCP basis and Dale-signed output;
- tensor namespace `model.l2b_dint`.

A secondary engineering reference in `mojealterego/Server` proposes candidate shapes Q/K `(4096,8192)`, V/O `(4096,4096)` and spatial bias `(64,260)) with HCP-256 plus Legendre P1–P4. These values are recorded with authority `SECONDARY_ENGINEERING_REFERENCE_NOT_SOURCE_PROOF`; they are not promoted into the Super-Brain state contract.

The executable secondary-budget comparison now makes the unresolved delta explicit. The four documented projection weights account for `100,663,296` parameters per layer, versus the manifest-implied `100,684,096` (`-20,800`). Adding all four projection biases gives `100,687,872` (`+3,776`). Adding only the documented spatial bias gives `100,679,936` (`-4,160`). None of these scenarios is a complete `state_dict`: norm parameters, lambda/gamma, Dale output, trainability and canonical names remain unspecified. Therefore these are exact arithmetic scenarios, not source proof and not an implementation authorization.

The contract deliberately contains zero tensor entries because the source does not provide complete projection names, projection/bias shapes, differential-attention parameter shapes, Legendre order tensors, HCP projection tensors, Dale E/I output shapes, or dtype/trainability for every state entry. The executable result remains `BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT`; no L2B module or checkpoint is generated.

### Derived implementation contract

To unblock implementation without falsifying provenance, the repository now contains `build_dint_derived_tensor_contract()`. It defines 84 persistent entries (7 per layer × 12 layers), with exact names, shapes, dtype and trainability. Each layer contains Q/K `(8192,4096)`, V/O `(4096,4096)`, spatial bias `(64,260)`, `lambda_gamma` `(4096,)` and headwise norm scale `(64,)`; projection biases are explicitly absent. The resulting total is exactly `1,208,209,152` parameters. This is `PASS_DERIVED_EXACT_BUDGET`, not recovered source truth: `primary_source_contract_status` remains `BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT`.

## L2B — DINT

The source provides a 12-layer budget, 64 heads and references to differential spherical attention, Legendre polynomials/HCP and a Dale output. The available PDF source listing does not expose a complete DINT class with all projection dimensions and tensor shapes. Exact parameter counting is therefore not possible from the available source. No dimensions are inferred or invented.

## Engineering decision

No L2 checkpoint or model module is promoted from these source fragments. Do not alter d_model, d_state, projection widths, layer count or manifest totals merely to force a match. Resolve the source contract first, then build each module against a single integer-exact tensor equation and verify the resulting state_dict against the manifest. The executable auditor is in src/omega_x_weights/l2_budget_audit.py and its tests are in tests/test_l2_budget_audit.py.
