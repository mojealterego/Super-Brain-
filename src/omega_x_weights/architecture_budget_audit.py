"""Source-derived parameter audits for OMEGA-X modules.

The audit counts only trainable parameters exposed by the PDF class listings.
It deliberately blocks module construction when source and manifest disagree.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .l2_budget_audit import audit_l2_contract


class ArchitectureAuditError(ValueError):
    """Invalid source dimensions or budget inputs."""


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ArchitectureAuditError(f"{name} must be a positive integer")
    return value


def _linear(in_features: int, out_features: int, bias: bool = True) -> int:
    return in_features * out_features + (out_features if bias else 0)


@dataclass(frozen=True, slots=True)
class BudgetAudit:
    module: str
    layers: int
    manifest_parameters: int
    source_parameters_per_layer: int | None
    source_parameters_total: int | None
    delta_parameters: int | None
    matches_manifest: bool | None
    status: str
    breakdown: dict[str, int | str | bool | None]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def audit_l0b_sensory_gt(
    manifest_parameters: int = 16_793_600,
    d_model: int = 4096,
    n_source_nodes: int = 407,
    n_harmonics: int = 256,
    num_modalities: int = 9,
    n_heads: int = 64,
) -> BudgetAudit:
    """Count SensoryGTFrontend, including PyTorch MultiheadAttention parameters."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    d = _positive_int(d_model, "d_model")
    source_nodes = _positive_int(n_source_nodes, "n_source_nodes")
    harmonics = min(_positive_int(n_harmonics, "n_harmonics"), source_nodes)
    modalities = _positive_int(num_modalities, "num_modalities")
    heads = _positive_int(n_heads, "n_heads")
    attention_heads = max(1, heads // 2)
    if d % attention_heads:
        raise ArchitectureAuditError("d_model must be divisible by MultiheadAttention head count")

    mha = 4 * d * d + 4 * d
    parts = {
        "sensor_graph_attn": mha,
        "harm_proj": _linear(harmonics, d),
        "mod_emb": modalities * d,
        "patch_proj": _linear(4, d),
        "out_norm": d,
        "u_hcp_buffer": 0,
    }
    per_layer = sum(parts.values())
    return BudgetAudit(
        module="L0B_SensoryGT",
        layers=1,
        manifest_parameters=target,
        source_parameters_per_layer=per_layer,
        source_parameters_total=per_layer,
        delta_parameters=per_layer - target,
        matches_manifest=per_layer == target,
        status="PASS" if per_layer == target else "BLOCKED_BUDGET_MISMATCH",
        breakdown=parts,
    )


def reconcile_l0b_sensory_gt_budget(
    manifest_parameters: int = 16_793_600,
    d_model: int = 4096,
    n_source_nodes: int = 407,
    n_harmonics: int = 256,
    num_modalities: int = 9,
    n_heads: int = 64,
) -> dict[str, Any]:
    """Produce the explicit B3.18 reconciliation record without resizing the source."""
    audit = audit_l0b_sensory_gt(
        manifest_parameters=manifest_parameters,
        d_model=d_model,
        n_source_nodes=n_source_nodes,
        n_harmonics=n_harmonics,
        num_modalities=num_modalities,
        n_heads=n_heads,
    )
    attention = audit.breakdown["sensor_graph_attn"]
    total = audit.source_parameters_total
    assert isinstance(attention, int)
    assert isinstance(total, int)
    non_attention = total - attention
    manifest_minus_attention = audit.manifest_parameters - attention
    matches = audit.matches_manifest is True
    return {
        "module": audit.module,
        "status": audit.status,
        "matches_manifest": audit.matches_manifest,
        "manifest_parameters": audit.manifest_parameters,
        "source_parameters_total": total,
        "delta_parameters_source_minus_manifest": audit.delta_parameters,
        "manifest_residual_after_all_source_components": audit.manifest_parameters - total,
        "source_dimensions": {
            "d_model": d_model,
            "n_source_nodes": n_source_nodes,
            "n_harmonics_effective": min(n_harmonics, n_source_nodes),
            "num_modalities": num_modalities,
            "n_heads_configured": n_heads,
            "n_heads_attention": max(1, n_heads // 2),
        },
        "component_breakdown": dict(audit.breakdown),
        "attention_parameters": attention,
        "non_attention_parameters": non_attention,
        "manifest_minus_attention_parameters": manifest_minus_attention,
        "u_hcp_is_trainable": False,
        "resolution": "SOURCE_AND_MANIFEST_AGREE" if matches else "BLOCKED_BUDGET_MISMATCH",
        "decision": (
            "Build may proceed from the reconciled source contract."
            if matches
            else "Do not build L0B weights: manifest is lower than the source-listed "
            "MultiheadAttention alone; source tensors and dimensions require an "
            "authoritative correction."
        ),
    }


def audit_l3_kuramoto_ctm_sheaf(
    manifest_parameters: int = 262_388_760,
    layers: int = 12,
    d_model: int = 4096,
    n_osc: int = 256,
    ctm_rank: int = 48,
    stalk_dim: int = 8,
) -> BudgetAudit:
    """Count the PDF LowRankKuramotoCTMSheaf state_dict using configured dimensions."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    layer_count = _positive_int(layers, "layers")
    d = _positive_int(d_model, "d_model")
    oscillators = _positive_int(n_osc, "n_osc")
    rank = _positive_int(ctm_rank, "ctm_rank")
    _positive_int(stalk_dim, "stalk_dim")

    parts = {
        "drive": _linear(d, oscillators * 2),
        "omega": oscillators,
        "sync_u": _linear(oscillators, rank, bias=False),
        "sync_out": _linear(rank, d),
        "sheaf_send": _linear(d, d),
        "sheaf_recv": _linear(d, d),
        "cert_head": _linear(d, 1),
    }
    per_layer = sum(parts.values())
    total = per_layer * layer_count
    return BudgetAudit(
        module="L3_Kuramoto_CTM_Sheaf",
        layers=layer_count,
        manifest_parameters=target,
        source_parameters_per_layer=per_layer,
        source_parameters_total=total,
        delta_parameters=total - target,
        matches_manifest=total == target,
        status="PASS" if total == target else "BLOCKED_BUDGET_MISMATCH",
        breakdown=parts,
    )


def reconcile_l3_kuramoto_ctm_sheaf_budget(
    manifest_parameters: int = 262_388_760,
    layers: int = 12,
    d_model: int = 4096,
    n_osc: int = 256,
    ctm_rank: int = 48,
    stalk_dim: int = 8,
) -> dict[str, Any]:
    """Produce the explicit B3.19 reconciliation record without resizing L3."""
    audit = audit_l3_kuramoto_ctm_sheaf(
        manifest_parameters=manifest_parameters,
        layers=layers,
        d_model=d_model,
        n_osc=n_osc,
        ctm_rank=ctm_rank,
        stalk_dim=stalk_dim,
    )
    per_layer = audit.source_parameters_per_layer
    total = audit.source_parameters_total
    assert isinstance(per_layer, int)
    assert isinstance(total, int)
    manifest_per_layer, remainder = divmod(audit.manifest_parameters, layers)
    return {
        "module": audit.module,
        "status": audit.status,
        "matches_manifest": audit.matches_manifest,
        "manifest_parameters": audit.manifest_parameters,
        "source_parameters_per_layer": per_layer,
        "source_parameters_total": total,
        "delta_parameters_source_minus_manifest": audit.delta_parameters,
        "manifest_residual_after_all_source_components": audit.manifest_parameters - total,
        "manifest_division": {
            "floor_per_layer": manifest_per_layer,
            "remainder": remainder,
            "layers": layers,
        },
        "component_breakdown_per_layer": dict(audit.breakdown),
        "resolution": "SOURCE_AND_MANIFEST_AGREE"
        if audit.matches_manifest
        else "BLOCKED_BUDGET_MISMATCH",
        "decision": (
            "Build may proceed from the reconciled source contract."
            if audit.matches_manifest
            else "Do not build L3 weights: the source-derived 12-layer total "
            "requires an authoritative correction to the source contract or "
            "integer manifest budget."
        ),
    }


def audit_l4a_source_coverage(
    manifest_parameters: int = 44_074_896,
    layers: int = 48,
    dejavu_rank: int = 64,
) -> BudgetAudit:
    """Fail closed: available PDF code does not define the complete L4A tensor contract."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    layer_count = _positive_int(layers, "layers")
    rank = _positive_int(dejavu_rank, "dejavu_rank")
    return BudgetAudit(
        module="L4A_SN_Router_DejaVu",
        layers=layer_count,
        manifest_parameters=target,
        source_parameters_per_layer=None,
        source_parameters_total=None,
        delta_parameters=None,
        matches_manifest=None,
        status="BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT",
        breakdown={
            "dejavu_predictor_rank": rank,
            "dejavu_predictor_is_numpy_array": True,
            "complete_48_layer_router_class_found": False,
            "reason": "The PDF lists a NumPy DejaVuSparsityRouter with u_pred and v_pred "
                      "but does not provide complete trainable per-layer tensor shapes "
                      "for the L4A router and NE/anatomical temperature path.",
        },
    )


def audit_l5_vjepa21(
    manifest_parameters: int = 533_912_720,
    d_model: int = 4096,
    act_dim: int = 16,
) -> BudgetAudit:
    """Count the complete VJEPA21WorldModel constructor state shown in the PDF."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    d = _positive_int(d_model, "d_model")
    action_dim = _positive_int(act_dim, "act_dim")

    parts = {
        "dense_pred_rms_norm": d,
        "dense_pred_linear_1": _linear(d, d),
        "dense_pred_linear_2": _linear(d, d),
        "flow_vel_linear_1": _linear(2 * d + action_dim + 1, d),
        "flow_vel_linear_2": _linear(d, d),
        "leace_proj_buffer": 0,
    }
    total = sum(parts.values())
    return BudgetAudit(
        module="L5_World_VJEPA21",
        layers=1,
        manifest_parameters=target,
        source_parameters_per_layer=total,
        source_parameters_total=total,
        delta_parameters=total - target,
        matches_manifest=total == target,
        status="PASS" if total == target else "BLOCKED_BUDGET_MISMATCH",
        breakdown=parts,
    )


def audit_l6a_runtime_coverage(
    manifest_parameters: int = 199_014_232,
    layers: int = 1,
    skill_count: int = 48,
) -> BudgetAudit:
    """Fail closed: RSI tooling is runtime code, not a fully specified parameterized module."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    layer_count = _positive_int(layers, "layers")
    skills = _positive_int(skill_count, "skill_count")
    return BudgetAudit(
        module="L6A_D_RSI_EvoMeta",
        layers=layer_count,
        manifest_parameters=target,
        source_parameters_per_layer=None,
        source_parameters_total=None,
        delta_parameters=None,
        matches_manifest=None,
        status="BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT",
        breakdown={
            "described_skill_count": skills,
            "dale_svf_is_svd_of_external_weight_matrix": True,
            "liquid_code_egraph_is_stateless": True,
            "mode_aligned_merger_is_static_utility": True,
            "complete_48_skill_lora_tensor_contract_found": False,
        },
    )


def audit_l6e_runtime_implementation(
    manifest_parameters: int = 4_980_976,
    d_model: int = 4096,
    cone_rank: int = 5,
    repe_styles: int = 8,
) -> BudgetAudit:
    """Count registered trainable parameters and separately report NumPy runtime arrays."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    d = _positive_int(d_model, "d_model")
    rank = _positive_int(cone_rank, "cone_rank")
    styles = _positive_int(repe_styles, "repe_styles")

    basis = d * rank
    harmless_anchor = d
    critical_subspace_initial = 0
    repe_vectors = d * styles
    runtime_arrays = basis + harmless_anchor + critical_subspace_initial + repe_vectors
    registered_trainable = 0
    return BudgetAudit(
        module="L6E_Abliterated_RepE",
        layers=1,
        manifest_parameters=target,
        source_parameters_per_layer=registered_trainable,
        source_parameters_total=registered_trainable,
        delta_parameters=registered_trainable - target,
        matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={
            "torch_nn_module": False,
            "registered_trainable_parameters": registered_trainable,
            "numpy_basis_elements": basis,
            "numpy_harmless_anchor_elements": harmless_anchor,
            "critical_subspace_initial_elements": critical_subspace_initial,
            "repe_vector_elements": repe_vectors,
            "total_initial_numpy_runtime_elements": runtime_arrays,
            "python_alpha_scalar_is_trainable": False,
            "alpha_g_linear_layer_found": False,
            "48_layer_replication_found": False,
            "table_parameters": target,
        },
    )


def audit_l7_runtime_coverage(
    manifest_parameters: int = 92_274_688,
    d_model: int = 4096,
    hopfield_slots: int = 2048,
) -> BudgetAudit:
    """Separate external Hopfield patterns and derived transition matrix from trained weights."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    d = _positive_int(d_model, "d_model")
    slots = _positive_int(hopfield_slots, "hopfield_slots")
    pattern_elements = slots * d
    transition_elements = d * d
    return BudgetAudit(
        module="L7_GNW_KineticHopfield",
        layers=1,
        manifest_parameters=target,
        source_parameters_per_layer=0,
        source_parameters_total=0,
        delta_parameters=-target,
        matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={
            "torch_nn_module": False,
            "registered_trainable_parameters": 0,
            "external_patterns_shape": f"[{slots}, {d}]",
            "patterns_runtime_elements": pattern_elements,
            "a_kin_shape": f"[{d}, {d}]",
            "a_kin_runtime_elements": transition_elements,
            "derived_runtime_array_elements": pattern_elements + transition_elements,
            "a_kin_is_derived_from_patterns": True,
            "runtime_dtype_is_inherited_from_input": True,
            "input_patterns_are_external": True,
            "table_parameters": target,
        },
    )


def audit_l8_runtime_coverage(
    manifest_parameters: int = 25_567_232,
) -> BudgetAudit:
    """Count no trainable tensors in the source-defined thermodynamic planner."""
    target = _positive_int(manifest_parameters, "manifest_parameters")
    return BudgetAudit(
        module="L8_ActiveInf_BraiNCA",
        layers=1,
        manifest_parameters=target,
        source_parameters_per_layer=0,
        source_parameters_total=0,
        delta_parameters=-target,
        matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={
            "torch_nn_module": False,
            "registered_trainable_parameters": 0,
            "stored_trainable_tensors": 0,
            "stored_config_derived_scalars": 2,
            "brainca_is_static_function": True,
            "lr_adj_is_external_input": True,
            "brainca_grid_size_from_config": 8,
            "table_parameters": target,
        },
    )


def audit_l9_runtime_coverage(manifest_parameters: int = 34_013_824) -> BudgetAudit:
    target = _positive_int(manifest_parameters, "manifest_parameters")
    return BudgetAudit(
        module="L9_VSA_NARS_BalkePearl", layers=1, manifest_parameters=target,
        source_parameters_per_layer=0, source_parameters_total=0,
        delta_parameters=-target, matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={"registered_trainable_parameters": 0, "vsa_inputs_external": True,
                   "nars_revision_static": True, "causal_lp_variables_per_call": 16,
                   "causal_lp_state_temporary": True, "knowledge_graph_external": True},
    )


def audit_l10_runtime_coverage(manifest_parameters: int = 25_198_848) -> BudgetAudit:
    target = _positive_int(manifest_parameters, "manifest_parameters")
    return BudgetAudit(
        module="L10_ToM_Heyting", layers=1, manifest_parameters=target,
        source_parameters_per_layer=0, source_parameters_total=0,
        delta_parameters=-target, matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={"registered_trainable_parameters": 0, "stored_instance_state": False,
                   "operators_static": True},
    )


def audit_l11_runtime_coverage(manifest_parameters: int = 14_952_448) -> BudgetAudit:
    target = _positive_int(manifest_parameters, "manifest_parameters")
    return BudgetAudit(
        module="L11_Metacog_PolyTr", layers=1, manifest_parameters=target,
        source_parameters_per_layer=0, source_parameters_total=0,
        delta_parameters=-target, matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={"registered_trainable_parameters": 0, "python_scalar_state": 1,
                   "halt_certainty_default": 0.80, "trace_inputs_external": True},
    )


def audit_l12_runtime_coverage(manifest_parameters: int = 8_405_056) -> BudgetAudit:
    target = _positive_int(manifest_parameters, "manifest_parameters")
    return BudgetAudit(
        module="L12_MR_Autopoiesis", layers=1, manifest_parameters=target,
        source_parameters_per_layer=0, source_parameters_total=0,
        delta_parameters=-target, matches_manifest=False,
        status="BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH",
        breakdown={"registered_trainable_parameters": 0, "python_scalar_runtime_state": 2,
                   "energy_budget_j_default": 5.0, "enzyme_health_initial": 1.0},
    )


def audit_complete_known_source_contracts() -> dict[str, Any]:
    l0b = audit_l0b_sensory_gt()
    l2_modules = audit_l2_contract()["modules"]
    l3 = audit_l3_kuramoto_ctm_sheaf()
    l4a = audit_l4a_source_coverage()
    l5 = audit_l5_vjepa21()
    l6a = audit_l6a_runtime_coverage()
    l6e = audit_l6e_runtime_implementation()
    l7 = audit_l7_runtime_coverage()
    l8 = audit_l8_runtime_coverage()
    l9 = audit_l9_runtime_coverage()
    l10 = audit_l10_runtime_coverage()
    l11 = audit_l11_runtime_coverage()
    l12 = audit_l12_runtime_coverage()
    audits = {
        "L0B": l0b.as_dict(),
        "L2A": l2_modules["L2A"],
        "L2B": l2_modules["L2B"],
        "L2C": l2_modules["L2C"],
        "L3": l3.as_dict(),
        "L4A": l4a.as_dict(),
        "L5": l5.as_dict(),
        "L6A-D": l6a.as_dict(),
        "L6E": l6e.as_dict(),
        "L7": l7.as_dict(),
        "L8": l8.as_dict(),
        "L9": l9.as_dict(),
        "L10": l10.as_dict(),
        "L11": l11.as_dict(),
        "L12": l12.as_dict(),
    }
    passed = all(item["status"] == "PASS" for item in audits.values())
    return {
        "schema_version": "1.0.0",
        "model": "OX-Ultra",
        "audits": audits,
        "all_known_contracts_pass": passed,
        "status": "PASS" if passed else "BLOCKED",
    }

