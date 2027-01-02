# L0B and L3 parameter-budget audit

**Date:** 2026-12-28  
**Target:** OX-Ultra, d_model=4096

## L0B — SensoryGTFrontend

The PDF class defines:
- HCP basis buffer with shape [source_nodes, min(harmonics, source_nodes].
- harm_proj: Linear(m_h, d_model).
- mod_emb: Embedding(9, d_model).
- patch_proj: Linear(4, d_model).
- sensor_graph_attn: MultiheadAttention(d_model, max(1, n_heads//2), batch_first=True).
- out_norm: RMSNorm with one learned d_model vector.

For d_model=4096, source_nodes=407, harmonics=256, modalities=9 and n_heads=64:
- MultiheadAttention (32 heads): 67,125,248.
- harm_proj: 1,052,672.
- mod_emb: 36,864.
- patch_proj: 20,480.
- out_norm: 4,096.
- u_hcp is a buffer, not a trainable parameter.

Total source class: 68,239,360 parameters. The module table assigns 16,793,600, a mismatch of +51,445,760. The implementation is blocked pending a source-level reconciliation. The QR basis is not counted as a learned tensor.

### B3.18 reconciliation result

The reconciliation is executable through `reconcile_l0b_sensory_gt_budget()` and covered by a regression test. It does not silently alter the source contract:

| Check | Value |
|---|---:|
| Manifest budget | 16,793,600 |
| Source-derived total | 68,239,360 |
| Source minus manifest | +51,445,760 |
| MultiheadAttention alone | 67,125,248 |
| Manifest minus MultiheadAttention alone | -50,331,648 |
| Non-attention source components | 1,114,112 |
| HCP basis trainable parameters | 0 |

Because the manifest is already 50,331,648 parameters below the listed attention block alone, no deletion, resizing or reinterpretation is accepted as automatic reconciliation. B3.18 is therefore closed as an evidence audit with result `BLOCKED_BUDGET_MISMATCH`; L0B construction remains blocked until an authoritative source or corrected integer budget is supplied.

## L3 — LowRankKuramotoCTMSheaf

The PDF table gives 12 layers, N_osc=256, CTM rank=48 and 262,388,760 parameters. The source class exposes drive, omega, sync_u, sync_out, sheaf_send, sheaf_recv and cert_head.

Per-layer parameter counts:
- drive: 2,097,664.
- omega: 256.
- sync_u: 12,288.
- sync_out: 200,704.
- sheaf_send: 16,781,312.
- sheaf_recv: 16,781,312.
- cert_head: 4,097.

Total: 35,877,633 per layer; 430,531,596 across 12 layers. The source-derived total exceeds the table by 168,142,836 (+64.08%). The class's Python defaults are N_osc=64 and ctm_rank=32; the table uses N_osc=256 and rank=48. The audit uses the table/configured dimensions, not silent constructor defaults.

## Decision

L0B and L3 checkpoint generation remains blocked until source classes and the integer budget table agree. The audit is implemented in architecture_budget_audit.py and covered by tests. It imports the existing L2 audit rather than duplicating L2 budget values. No architecture dimensions are altered to fit the manifest.

### B3.19 reconciliation result

`reconcile_l3_kuramoto_ctm_sheaf_budget()` records the exact 12-layer comparison. The manifest divides evenly to `21,865,730` parameters per layer, but the source listing requires `35,877,633` per layer. The resulting total delta is `+168,142,836`. This is a source/manifest blocker, not permission to change `N_osc`, CTM rank, layer count or tensor shapes.


## L4A — Salience Router and DejaVu

The OX-Ultra table assigns 48 layers and 44,074,896 parameters, and describes NE/anatomical temperature control plus DejaVu predictors with rank 64.

The PDF code listing provides DejaVuSparsityRouter with NumPy arrays u_pred and v_pred. It also provides a router Linear(d_model, n_routed) inside SalienceRichClubMoE. It does not expose a complete 48-layer L4A class tying together routing logits, NE/anatomical temperature projections and DejaVu predictor tensors with exact shapes. The DejaVu class is a NumPy helper, not a torch.nn.Module, and its constructor default rank is 32 while the table states rank 64.

Therefore source parameter count is UNKNOWN. The audit marks L4A as BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT; it does not treat NumPy predictor arrays as registered trainable parameters or guess their per-layer repetition.


## L5 — VJEPA21WorldModel

The source class exposes:
- dense_pred: RMSNorm(d), Linear(d,d), GELU, Linear(d,d).
- flow_vel: Linear(2d+act_dim+1,d), SiLU, Linear(d,d).
- leace_proj: identity buffer, not a trainable parameter.

For d=4096 and act_dim=16:
- dense_pred RMSNorm: 4,096.
- first dense Linear: 16,781,312.
- second dense Linear: 16,781,312.
- first flow Linear: 33,628,160.
- second flow Linear: 16,781,312.
- LEACE buffer: 0.

Total class state: 83,976,192 trainable parameters. The table assigns 533,912,720, leaving a gap of 449,936,528 parameters (the class listing is 84M smaller). The available source does not identify an additional encoder/teacher/state module that accounts for the difference. The 512-wide stim_dim constructor argument does not create a parameter in this class.


## L6A-D — RSI/EvoMeta runtime layer

The OX-Ultra table assigns 199,014,232 parameters to L6A_D_RSI_EvoMeta and describes a bank of 48 Dale-SVF skills, SEAL/EvoTIDE LoRA, NeuroEvo and RQGM.

The source code exposes:
- LiquidCodeEGraphUIR: a stateless equality-saturation helper.
- DaleSVFOperator: computes SVD factors from an externally supplied base weight matrix.
- ModeAlignedModelMerger: static mode-alignment and scalar rescaling functions.
- OpenEndedEvolutionOrchestrator: runtime lineage/QD state stored in Python containers and NumPy deltas.

The available source does not define the 48-skill LoRA tensors, their rank/targets, or a registered model state_dict. The exact source parameter count is therefore unknown. These utilities must not be converted into invented checkpoint tensors.

## L6E — Abliteration and RepE runtime implementation

The table gives 4,980,976 parameters and a separate decomposition across 48 layers. The source classes are NumPy runtime objects, not torch.nn.Module objects:
- BiprojectedRefusalCone allocates one [4096,5] basis and one [4096] harmless anchor; its critical basis is external/read-only and initially [4096,0].
- DaleCompliantAbliterator stores alpha as a Python float. The source does not define the claimed learned alpha_g Linear layer or per-layer E/I projection buffers.
- RepESteeringBank stores eight vectors of length 4096: 32,768 initial float values, not the table's 65,536.

The visible initial NumPy runtime arrays total 57,344 float32 elements (basis + harmless anchor + RepE vectors). Registered trainable PyTorch parameters: zero. This is not a complete reconstruction of the table's 4,980,976-parameter model contract.


## L7 — GlobalWorkspaceKineticHopfield

The source class accepts external patterns, normalizes them, and derives a kinetic transition matrix from successive pattern outer products. The architecture table describes 2,048 slots at d=4096. Under that table-aligned shape:
- external pattern matrix: [2048,4096] = 8,388,608 runtime elements.
- derived transition matrix A_kin: [4096,4096] = 16,777,216 runtime elements.
- visible stored runtime arrays: 25,165,824 elements.
- trainable torch parameters: zero. beta and kinetic_mix are Python scalar settings; A_kin is derived from supplied patterns. Runtime dtype is inherited from the input array; the source does not establish a FP32-only contract.

The table assigns 92,274,688 parameters. The visible class is an external-memory runtime object, not a trained parameter module. The slot matrix size is an assumption from the table's slot count and d_model; the constructor itself does not validate these dimensions.

## L8 — ThermodynamicActiveInference/BraiNCA

The source computes two scalar values from OntosConfig (Landauer energy per bit and macro energy per nat), evaluates policy energy from scalar inputs, and exposes a static BraiNCA step. The adjacency matrix lr_adj is supplied externally; no learned parameter matrix is registered or stored by the class. The table assigns 25,567,232 parameters. The visible class has zero trainable tensor parameters and two derived scalar values; it is a runtime functional, not a checkpointable torch module.


## L9–L12 — ONTOS runtime-only classes

- L9 (table 34,013,824): static VSA binding and NARS revision; Balke-Pearl causal LP allocates temporary 16-variable arrays per call. VSA vectors and the knowledge graph are external. No persistent trainable embedding or projection tensors are defined.
- L10 (table 25,198,848): Heyting meet, join, implication and pseudo-negation are static scalar operators. No instance state or tensors.
- L11 (table 14,952,448): PolyTr trace monitor stores one Python halt-certainty scalar (0.80) and consumes external observation arrays.
- L12 (table 8,405,056): M,R closure stores two Python floats (energy budget 5.0 J and enzyme health 1.0); no learned tensor is defined.

All four are runtime helpers, not checkpointable parameterized modules in the provided source.

