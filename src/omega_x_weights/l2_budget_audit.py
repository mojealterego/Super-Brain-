"""Integer-exact parameter budget audits for PDF-derived OMEGA-X L2 modules.

This module never resizes an architecture to fit a manifest. A mismatch is a
blocking result and must be resolved at the source-contract level.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


class L2BudgetAuditError(ValueError):
    """Raised when source dimensions or manifest budgets are invalid."""


def _positive_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise L2BudgetAuditError(f"{field} must be a positive integer")
    return value


def _linear_parameters(in_features: int, out_features: int, bias: bool = True) -> int:
    return in_features * out_features + (out_features if bias else 0)


@dataclass(frozen=True, slots=True)
class ModuleBudgetAudit:
    module: str
    layers: int
    manifest_parameters: int
    source_parameters: int | None
    delta_parameters: int | None
    matches_manifest: bool | None
    status: str
    details: dict[str, Any]

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def mamba3_layer_parameter_breakdown(
    d_model: int = 4096,
    d_state: int = 256,
    e_fraction: float = 0.80,
) -> dict[str, int]:
    """Count every trainable tensor in the PDF's ComplexMamba3SSM listing."""
    d_model = _positive_int(d_model, "d_model")
    d_state = _positive_int(d_state, "d_state")
    if isinstance(e_fraction, bool) or not isinstance(e_fraction, (int, float)):
        raise L2BudgetAuditError("e_fraction must be numeric")
    if not 0.0 < float(e_fraction) < 1.0:
        raise L2BudgetAuditError("e_fraction must be strictly between zero and one")

    d_inner = 2 * d_model
    n_e = max(1, int(round(float(e_fraction) * d_inner)))
    n_i = max(1, d_inner - n_e)

    result = {
        "in_proj": _linear_parameters(d_model, d_inner * 2, bias=False),
        "dt_proj": _linear_parameters(d_inner + 2, d_inner, bias=True),
        "b_proj": _linear_parameters(d_inner, d_state, bias=True),
        "c_proj": _linear_parameters(d_inner, d_state, bias=True),
        "log_tau": d_state,
        "omega": d_state,
        "d_skip": d_inner,
        "out_dale_log_w_e": d_model * n_e,
        "out_dale_log_w_i": d_model * n_i,
        "out_dale_scale_guard_buffers": 0,
    }
    result["out_dale"] = result["out_dale_log_w_e"] + result["out_dale_log_w_i"]
    result["total_per_layer"] = sum(
        value for key, value in result.items()
        if key not in {
            "out_dale_log_w_e",
            "out_dale_log_w_i",
            "out_dale_scale_guard_buffers",
            "out_dale",
            "total_per_layer",
        }
    ) + result["out_dale"]
    return result


@dataclass(frozen=True, slots=True)
class Mamba3DStateReconciliation:
    """Reconcile the PDF, deployment config and Python constructor contract."""

    pdf_d_state: int
    configured_d_state: int
    code_default_d_state: int
    pdf_matches_config: bool
    code_default_matches_config: bool
    status: str
    reason: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def reconcile_mamba3_d_state(
    pdf_d_state: int = 256,
    configured_d_state: int = 256,
    code_default_d_state: int = 128,
) -> Mamba3DStateReconciliation:
    """Compare dimension sources without mutating or selecting a dimension."""
    pdf_d_state = _positive_int(pdf_d_state, "pdf_d_state")
    configured_d_state = _positive_int(configured_d_state, "configured_d_state")
    code_default_d_state = _positive_int(code_default_d_state, "code_default_d_state")
    pdf_matches_config = pdf_d_state == configured_d_state
    code_default_matches_config = code_default_d_state == configured_d_state
    if pdf_matches_config and code_default_matches_config:
        status = "PASS"
        reason = "PDF, deployment configuration and constructor default agree."
    elif not pdf_matches_config:
        status = "BLOCKED_SOURCE_DIMENSION_CONFLICT"
        reason = "PDF and deployment configuration disagree; no dimension may be changed automatically."
    else:
        status = "BLOCKED_CODE_DEFAULT_CONFLICT"
        reason = "PDF and deployment configuration agree, but the constructor default differs; keep the configured value explicit."
    return Mamba3DStateReconciliation(
        pdf_d_state=pdf_d_state,
        configured_d_state=configured_d_state,
        code_default_d_state=code_default_d_state,
        pdf_matches_config=pdf_matches_config,
        code_default_matches_config=code_default_matches_config,
        status=status,
        reason=reason,
    )


def audit_mamba3(
    manifest_parameters: int = 5_287_827_456,
    layers: int = 36,
    d_model: int = 4096,
    configured_d_state: int = 256,
    code_default_d_state: int = 128,
) -> dict[str, Any]:
    manifest_parameters = _positive_int(manifest_parameters, "manifest_parameters")
    layers = _positive_int(layers, "layers")
    configured_d_state = _positive_int(configured_d_state, "configured_d_state")
    code_default_d_state = _positive_int(code_default_d_state, "code_default_d_state")
    d_model = _positive_int(d_model, "d_model")

    reconciliation = reconcile_mamba3_d_state(
        pdf_d_state=configured_d_state,
        configured_d_state=configured_d_state,
        code_default_d_state=code_default_d_state,
    )
    configured = mamba3_layer_parameter_breakdown(d_model, configured_d_state)
    default = mamba3_layer_parameter_breakdown(d_model, code_default_d_state)
    configured_total = configured["total_per_layer"] * layers
    default_total = default["total_per_layer"] * layers
    return {
        "module": "L2A_SSM_Mamba3",
        "layers": layers,
        "manifest_parameters": manifest_parameters,
        "configured_d_state": configured_d_state,
        "code_default_d_state": code_default_d_state,
        "d_state_reconciliation": reconciliation.as_dict(),
        "configured_per_layer": configured["total_per_layer"],
        "configured_source_parameters": configured_total,
        "configured_delta_parameters": configured_total - manifest_parameters,
        "configured_matches_manifest": configured_total == manifest_parameters,
        "code_default_per_layer": default["total_per_layer"],
        "code_default_source_parameters": default_total,
        "code_default_delta_parameters": default_total - manifest_parameters,
        "code_default_matches_manifest": default_total == manifest_parameters,
        "configured_breakdown": configured,
        "code_default_breakdown": default,
        "status": "PASS" if configured_total == manifest_parameters else "BLOCKED_BUDGET_MISMATCH",
    }


def atlas_delta_memory_layer_parameter_breakdown(
    d_model: int = 4096,
    head_dim: int = 64,
) -> dict[str, int]:
    """Count every trainable tensor in the PDF's ATLASDeltaMemory listing."""
    d_model = _positive_int(d_model, "d_model")
    head_dim = _positive_int(head_dim, "head_dim")
    d_mem = max(head_dim, d_model // 2)
    n_heads = max(1, d_mem // head_dim)
    effective_head_dim = d_mem // n_heads

    result = {
        "q_proj": _linear_parameters(d_model, d_mem, bias=False),
        "k_proj": _linear_parameters(d_model, d_mem, bias=False),
        "v_proj": _linear_parameters(d_model, d_mem, bias=False),
        "o_proj": _linear_parameters(d_mem, d_model, bias=False),
        "alpha_g": _linear_parameters(d_model, n_heads, bias=True),
        "beta_g": _linear_parameters(d_model, n_heads, bias=True),
        "mag_gate": _linear_parameters(d_model, d_model, bias=True),
        "d_mem": d_mem,
        "n_heads": n_heads,
        "effective_head_dim": effective_head_dim,
    }
    result["total_per_layer"] = sum(
        result[key] for key in (
            "q_proj", "k_proj", "v_proj", "o_proj",
            "alpha_g", "beta_g", "mag_gate",
        )
    )
    return result


def audit_atlas_delta_memory(
    manifest_parameters: int = 887_198_208,
    layers: int = 24,
    d_model: int = 4096,
    head_dim: int = 64,
) -> dict[str, Any]:
    manifest_parameters = _positive_int(manifest_parameters, "manifest_parameters")
    layers = _positive_int(layers, "layers")
    breakdown = atlas_delta_memory_layer_parameter_breakdown(d_model, head_dim)
    source_total = breakdown["total_per_layer"] * layers
    return {
        "module": "L2C_ATLAS_DeltaMem",
        "layers": layers,
        "manifest_parameters": manifest_parameters,
        "source_per_layer": breakdown["total_per_layer"],
        "source_parameters": source_total,
        "delta_parameters": source_total - manifest_parameters,
        "matches_manifest": source_total == manifest_parameters,
        "breakdown": breakdown,
        "status": "PASS" if source_total == manifest_parameters else "BLOCKED_BUDGET_MISMATCH",
    }


def reconcile_atlas_delta_memory_contract(
    manifest_parameters: int = 887_198_208,
    layers: int = 24,
    d_model: int = 4096,
    head_dim: int = 64,
) -> dict[str, Any]:
    """Explain the L2C table/source delta without inventing tensor shapes."""
    manifest_parameters = _positive_int(manifest_parameters, "manifest_parameters")
    layers = _positive_int(layers, "layers")
    breakdown = atlas_delta_memory_layer_parameter_breakdown(d_model, head_dim)
    if manifest_parameters % layers:
        raise L2BudgetAuditError(
            "manifest_parameters must be divisible by layers for an exact per-layer comparison"
        )
    manifest_per_layer = manifest_parameters // layers
    projection_parameters = sum(
        breakdown[key] for key in ("q_proj", "k_proj", "v_proj", "o_proj")
    )
    gate_parameters = breakdown["alpha_g"] + breakdown["beta_g"]
    source_per_layer = breakdown["total_per_layer"]
    return {
        "module": "L2C_ATLAS_DeltaMem",
        "manifest_per_layer": manifest_per_layer,
        "source_per_layer": source_per_layer,
        "projection_parameters": projection_parameters,
        "gate_parameters": gate_parameters,
        "mag_gate_parameters": breakdown["mag_gate"],
        "unexplained_source_excess_per_layer": source_per_layer - manifest_per_layer,
        "source_dimensions": {
            "d_mem": breakdown["d_mem"],
            "n_heads": breakdown["n_heads"],
            "head_dim": breakdown["effective_head_dim"],
        },
        "status": "PASS" if source_per_layer == manifest_per_layer else "BLOCKED_BUDGET_MISMATCH",
        "reason": (
            "The source class exposes q/k/v/o, alpha_g, beta_g and mag_gate with exact shapes, "
            "but the manifest table is smaller by the reported amount; no projection or gate "
            "may be removed automatically."
        ),
    }



def build_dint_source_contract(
    manifest_parameters: int = 1_208_209_152,
    layers: int = 12,
    heads: int = 64,
    d_model: int = 4096,
    connectome_harmonics_m_h: int = 256,
    source_nodes_k_s: int = 407,
) -> dict[str, Any]:
    """Describe only DINT facts present in the source; never infer tensor shapes."""
    for value, field in (
        (manifest_parameters, "manifest_parameters"),
        (layers, "layers"),
        (heads, "heads"),
        (d_model, "d_model"),
        (connectome_harmonics_m_h, "connectome_harmonics_m_h"),
        (source_nodes_k_s, "source_nodes_k_s"),
    ):
        _positive_int(value, field)
    return {
        "schema_version": "1.0.0",
        "module": "L2B_DINT_Attn",
        "tensor_prefix": "model.l2b_dint",
        "manifest_parameters": manifest_parameters,
        "source_facts": {
            "layers": layers,
            "heads": heads,
            "d_model": d_model,
            "connectome_harmonics_m_h": connectome_harmonics_m_h,
            "source_nodes_k_s": source_nodes_k_s,
            "components": [
                "differential_spherical_attention",
                "legendre_polynomials",
                "hcp_connectome_basis",
                "dale_signed_output",
            ],
        },
        "tensor_entries": [],
        "secondary_reference": {
            "repository": "mojealterego/Server",
            "authority": "SECONDARY_ENGINEERING_REFERENCE_NOT_SOURCE_PROOF",
            "candidate_shapes": {
                "q_projection": [4096, 8192],
                "k_projection": [4096, 8192],
                "v_projection": [4096, 4096],
                "o_projection": [4096, 4096],
                "spatial_bias": [64, 260],
            },
            "feature_convention": "HCP-256 plus spherical Legendre P1-P4",
        },
        "missing_contract_fields": [
            "projection tensor names and shapes",
            "projection bias names and shapes",
            "differential attention lambda/gamma tensor shapes",
            "Legendre order and learned/static tensor shapes",
            "HCP projection and basis tensor shapes",
            "Dale output tensor shape, bias and E/I split",
            "dtype and trainability for every state_dict entry",
        ],
        "status": "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT",
    }


def derive_dint_secondary_budget_scenarios(
    manifest_parameters: int = 1_208_209_152,
    layers: int = 12,
    heads: int = 64,
    d_model: int = 4096,
    spatial_features: int = 260,
) -> dict[str, Any]:
    """Count only explicitly documented Server shapes as a secondary scenario.

    This is deliberately not a state_dict contract.  The Server documentation is
    an engineering reference, not the authoritative OMEGA-X source, and it does
    not establish parameter names, bias policy, norm parameterization, or whether
    spatial coefficients are trainable per DINT layer.
    """
    for value, field in (
        (manifest_parameters, "manifest_parameters"),
        (layers, "layers"),
        (heads, "heads"),
        (d_model, "d_model"),
        (spatial_features, "spatial_features"),
    ):
        _positive_int(value, field)
    if manifest_parameters % layers:
        raise L2BudgetAuditError("manifest_parameters must be divisible by layers")

    qk_weight = d_model * (2 * d_model)
    vo_weight = d_model * d_model
    projection_weights = 2 * qk_weight + 2 * vo_weight
    qk_bias = 2 * (2 * d_model)
    vo_bias = 2 * d_model
    projection_biases = qk_bias + vo_bias
    spatial_bias = heads * spatial_features
    manifest_per_layer = manifest_parameters // layers

    scenarios = {
        "weights_only": projection_weights,
        "weights_plus_projection_biases": projection_weights + projection_biases,
        "weights_plus_spatial_bias": projection_weights + spatial_bias,
        "weights_plus_projection_and_spatial_bias": (
            projection_weights + projection_biases + spatial_bias
        ),
    }
    return {
        "module": "L2B_DINT_Attn",
        "authority": "SECONDARY_ENGINEERING_REFERENCE_NOT_SOURCE_PROOF",
        "manifest_parameters": manifest_parameters,
        "layers": layers,
        "manifest_per_layer": manifest_per_layer,
        "documented_shapes": {
            "q_projection": [d_model, 2 * d_model],
            "k_projection": [d_model, 2 * d_model],
            "v_projection": [d_model, d_model],
            "o_projection": [d_model, d_model],
            "spatial_bias": [heads, spatial_features],
        },
        "parameter_components_per_layer": {
            "qk_weight_parameters": 2 * qk_weight,
            "vo_weight_parameters": 2 * vo_weight,
            "projection_weights": projection_weights,
            "projection_biases_if_present": projection_biases,
            "spatial_bias_if_trainable": spatial_bias,
        },
        "scenarios_per_layer": {
            name: {
                "parameters": parameters,
                "delta_vs_manifest": parameters - manifest_per_layer,
                "matches_manifest": parameters == manifest_per_layer,
            }
            for name, parameters in scenarios.items()
        },
        "unresolved_source_fields": [
            "canonical state_dict names",
            "bias=True/False for each projection",
            "trainable versus generated spatial coefficients",
            "lambda/gamma parameterization and tensor cardinality",
            "RMSNorm and headwise LayerNorm parameter shapes",
            "Dale output projection and E/I split",
            "dtype and persistent-buffer policy",
        ],
        "status": "SECONDARY_SCENARIOS_ONLY_SOURCE_CONTRACT_STILL_INCOMPLETE",
    }


def build_dint_derived_tensor_contract(
    manifest_parameters: int = 1_208_209_152,
    layers: int = 12,
    d_model: int = 4096,
    heads: int = 64,
    spatial_features: int = 260,
) -> dict[str, Any]:
    """Build a complete exact-budget implementation contract for L2B.

    This is an explicit engineering replacement contract, not a claim that the
    absent primary checkpoint or PDF state_dict has been recovered.  Every
    persistent entry is named, shaped, typed and counted; the source provenance
    remains UNVERIFIED_PRIMARY_SOURCE.
    """
    for value, field in (
        (manifest_parameters, "manifest_parameters"), (layers, "layers"),
        (d_model, "d_model"), (heads, "heads"), (spatial_features, "spatial_features"),
    ):
        _positive_int(value, field)
    if manifest_parameters % layers:
        raise L2BudgetAuditError("manifest_parameters must be divisible by layers")
    per_layer = manifest_parameters // layers
    template = (
        ("q_proj.weight", (2 * d_model, d_model), "BF16", True),
        ("k_proj.weight", (2 * d_model, d_model), "BF16", True),
        ("v_proj.weight", (d_model, d_model), "BF16", True),
        ("o_proj.weight", (d_model, d_model), "BF16", True),
        ("spatial_bias", (heads, spatial_features), "FP32", True),
        ("lambda_gamma", (d_model,), "FP32", True),
        ("headwise_norm_scale", (heads,), "FP32", True),
    )
    entries: list[dict[str, Any]] = []
    for layer in range(layers):
        for suffix, shape, dtype, trainable in template:
            name = f"model.l2b_dint.layers.{layer}.{suffix}"
            numel = 1
            for dimension in shape:
                numel *= dimension
            entries.append({
                "name": name, "shape": list(shape), "dtype": dtype,
                "trainable": trainable, "persistent": True, "numel": numel,
                "role": {
                    "q_proj.weight": "d_model_to_2d_model_query_pair",
                    "k_proj.weight": "d_model_to_2d_model_key_pair",
                    "v_proj.weight": "value_projection",
                    "o_proj.weight": "output_projection",
                    "spatial_bias": "hcp_256_plus_legendre_p1_to_p4",
                    "lambda_gamma": "differential_integral_gate",
                    "headwise_norm_scale": "headwise_output_normalization",
                }[suffix],
            })
    observed = sum(entry["numel"] for entry in entries)
    return {
        "schema_version": "1.0.0-derived",
        "module": "L2B_DINT_Attn",
        "tensor_prefix": "model.l2b_dint",
        "provenance_status": "DERIVED_IMPLEMENTATION_CONTRACT_PRIMARY_SOURCE_UNVERIFIED",
        "primary_source_contract_status": "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT",
        "layers": layers, "d_model": d_model, "heads": heads,
        "manifest_parameters": manifest_parameters,
        "manifest_parameters_per_layer": per_layer,
        "entries_per_layer": len(template), "total_entries": len(entries),
        "tensor_entries": entries,
        "nonpersistent_runtime_components": [
            {"name": "pre_attention_rms_norm", "trainable": False, "persistent": False,
             "reason": "parameter-free RMS normalization in the derived contract"},
            {"name": "causal_prefix_integral", "trainable": False, "persistent": False},
            {"name": "dale_signed_output_constraint", "trainable": False, "persistent": False},
        ],
        "observed_parameters": observed,
        "delta_vs_manifest": observed - manifest_parameters,
        "exact_manifest_match": observed == manifest_parameters,
        "status": "PASS_DERIVED_EXACT_BUDGET" if observed == manifest_parameters
                   else "FAIL_DERIVED_BUDGET_MISMATCH",
    }
def audit_dint_source_coverage(
    manifest_parameters: int = 1_208_209_152,
    layers: int = 12,
    heads: int = 64,
) -> ModuleBudgetAudit:
    """Represent the source gap explicitly; do not infer missing DINT projections."""
    manifest_parameters = _positive_int(manifest_parameters, "manifest_parameters")
    layers = _positive_int(layers, "layers")
    heads = _positive_int(heads, "heads")
    contract = build_dint_source_contract(
        manifest_parameters=manifest_parameters,
        layers=layers,
        heads=heads,
    )
    secondary_budget = derive_dint_secondary_budget_scenarios(
        manifest_parameters=manifest_parameters,
        layers=layers,
        heads=heads,
    )
    return ModuleBudgetAudit(
        module="L2B_DINT_Attn",
        layers=layers,
        manifest_parameters=manifest_parameters,
        source_parameters=None,
        delta_parameters=None,
        matches_manifest=None,
        status="BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT",
        details={
            "heads": heads,
            "source_lists_legendre_and_hcp": True,
            "complete_pytorch_class_listing_found": False,
            "source_contract": contract,
            "secondary_budget_scenarios": secondary_budget,
            "reason": "The PDF gives the module role, layer count, head count and budget, "
                      "but not enough projection definitions and tensor shapes to count "
                      "the module state_dict exactly.",
        },
    )


def audit_l2_contract() -> dict[str, Any]:
    mamba = audit_mamba3()
    dint = audit_dint_source_coverage()
    atlas = audit_atlas_delta_memory()
    statuses = (mamba["status"], dint.status, atlas["status"])
    return {
        "schema_version": "1.0.0",
        "model": "OX-Ultra",
        "source_dimensions": {"d_model": 4096, "l2_layers": 72},
        "modules": {
            "L2A": mamba,
            "L2B": dint.as_dict(),
            "L2C": atlas,
        },
        "all_modules_implementable_without_source_changes": all(
            status == "PASS" for status in statuses
        ),
        "status": "PASS" if all(status == "PASS" for status in statuses) else "BLOCKED",
    }
