from __future__ import annotations

import pytest

from omega_x_weights.l2_budget_audit import (
    L2BudgetAuditError,
    audit_atlas_delta_memory,
    audit_dint_source_coverage,
    audit_l2_contract,
    audit_mamba3,
    atlas_delta_memory_layer_parameter_breakdown,
    build_dint_source_contract,
    derive_dint_secondary_budget_scenarios,
    build_dint_derived_tensor_contract,
    mamba3_layer_parameter_breakdown,
    reconcile_mamba3_d_state,
    reconcile_atlas_delta_memory_contract,
)


def test_mamba3_configured_d_state_256_exactly_exposes_manifest_mismatch() -> None:
    report = audit_mamba3()
    assert report["configured_per_layer"] == 172_000_256
    assert report["configured_source_parameters"] == 6_192_009_216
    assert report["manifest_parameters"] == 5_287_827_456
    assert report["configured_delta_parameters"] == 904_181_760
    assert report["configured_matches_manifest"] is False
    assert report["status"] == "BLOCKED_BUDGET_MISMATCH"


def test_mamba3_code_default_128_does_not_resolve_mismatch() -> None:
    report = audit_mamba3()
    assert report["code_default_per_layer"] == 169_902_592
    assert report["code_default_source_parameters"] == 6_116_493_312
    assert report["code_default_delta_parameters"] == 828_665_856
    assert report["code_default_matches_manifest"] is False


def test_mamba3_dale_split_accounts_for_all_output_parameters() -> None:
    report = mamba3_layer_parameter_breakdown(d_model=4096, d_state=256)
    assert report["out_dale_log_w_e"] == 26_845_184
    assert report["out_dale_log_w_i"] == 6_709_248
    assert report["out_dale"] == 33_554_432
    assert report["out_dale_scale_guard_buffers"] == 0


def test_atlas_exact_code_shapes_expose_manifest_mismatch() -> None:
    report = audit_atlas_delta_memory()
    assert report["source_per_layer"] == 50_597_952
    assert report["source_parameters"] == 1_214_350_848
    assert report["manifest_parameters"] == 887_198_208
    assert report["delta_parameters"] == 327_152_640
    assert report["matches_manifest"] is False
    assert report["status"] == "BLOCKED_BUDGET_MISMATCH"


def test_atlas_layer_shapes_match_source_code_defaults() -> None:
    report = atlas_delta_memory_layer_parameter_breakdown()
    assert report["d_mem"] == 2048
    assert report["n_heads"] == 32
    assert report["effective_head_dim"] == 64
    assert report["q_proj"] == 8_388_608
    assert report["mag_gate"] == 16_781_312


def test_atlas_reconciliation_explains_projection_and_mag_gate_delta() -> None:
    report = reconcile_atlas_delta_memory_contract()
    assert report["manifest_per_layer"] == 36_966_592
    assert report["projection_parameters"] == 33_554_432
    assert report["gate_parameters"] == 262_208
    assert report["mag_gate_parameters"] == 16_781_312
    assert report["source_per_layer"] == 50_597_952
    assert report["unexplained_source_excess_per_layer"] == 13_631_360
    assert report["status"] == "BLOCKED_BUDGET_MISMATCH"


def test_dint_source_contract_records_facts_and_missing_fields() -> None:
    contract = build_dint_source_contract()
    assert contract["tensor_prefix"] == "model.l2b_dint"
    assert contract["source_facts"]["layers"] == 12
    assert contract["source_facts"]["heads"] == 64
    assert contract["source_facts"]["d_model"] == 4096
    assert contract["source_facts"]["connectome_harmonics_m_h"] == 256
    assert contract["source_facts"]["source_nodes_k_s"] == 407
    assert contract["tensor_entries"] == []
    assert contract["secondary_reference"]["authority"] == "SECONDARY_ENGINEERING_REFERENCE_NOT_SOURCE_PROOF"
    assert contract["secondary_reference"]["candidate_shapes"]["q_projection"] == [4096, 8192]
    assert contract["secondary_reference"]["candidate_shapes"]["spatial_bias"] == [64, 260]
    assert len(contract["missing_contract_fields"]) == 7
    assert contract["status"] == "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT"


def test_dint_is_blocked_without_fabricating_missing_shapes() -> None:
    report = audit_dint_source_coverage()
    assert report.status == "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT"
    assert report.source_parameters is None
    assert report.matches_manifest is None
    assert report.details["heads"] == 64


def test_dint_secondary_budget_scenarios_are_exact_but_not_source_proof() -> None:
    report = derive_dint_secondary_budget_scenarios()
    assert report["manifest_per_layer"] == 100_684_096
    assert report["parameter_components_per_layer"]["projection_weights"] == 100_663_296
    assert report["parameter_components_per_layer"]["projection_biases_if_present"] == 24_576
    assert report["parameter_components_per_layer"]["spatial_bias_if_trainable"] == 16_640
    assert report["scenarios_per_layer"]["weights_only"]["delta_vs_manifest"] == -20_800
    assert report["scenarios_per_layer"]["weights_plus_projection_biases"]["delta_vs_manifest"] == 3_776
    assert report["scenarios_per_layer"]["weights_plus_spatial_bias"]["delta_vs_manifest"] == -4_160
    assert report["status"] == "SECONDARY_SCENARIOS_ONLY_SOURCE_CONTRACT_STILL_INCOMPLETE"


def test_dint_derived_contract_is_complete_and_exact_budget() -> None:
    contract = build_dint_derived_tensor_contract()
    assert contract["provenance_status"] == "DERIVED_IMPLEMENTATION_CONTRACT_PRIMARY_SOURCE_UNVERIFIED"
    assert contract["primary_source_contract_status"] == "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT"
    assert contract["entries_per_layer"] == 7
    assert contract["total_entries"] == 84
    assert contract["observed_parameters"] == 1_208_209_152
    assert contract["delta_vs_manifest"] == 0
    assert contract["exact_manifest_match"] is True
    assert contract["status"] == "PASS_DERIVED_EXACT_BUDGET"
    assert contract["tensor_entries"][0]["name"] == "model.l2b_dint.layers.0.q_proj.weight"
    assert contract["tensor_entries"][0]["shape"] == [8192, 4096]
    assert contract["tensor_entries"][-1]["name"] == "model.l2b_dint.layers.11.headwise_norm_scale"


def test_l2_aggregate_fails_closed() -> None:
    report = audit_l2_contract()
    assert report["status"] == "BLOCKED"
    assert report["all_modules_implementable_without_source_changes"] is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d_model": 0},
        {"configured_d_state": 0},
        {"layers": 0},
        {"manifest_parameters": -1},
        {"d_model": True},
    ],
)
def test_mamba_budget_audit_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(L2BudgetAuditError):
        audit_mamba3(**kwargs)


def test_atlas_budget_audit_rejects_invalid_dimensions() -> None:
    with pytest.raises(L2BudgetAuditError):
        audit_atlas_delta_memory(d_model=0)


def test_mamba3_d_state_reconciliation_is_explicit_and_fail_closed() -> None:
    report = reconcile_mamba3_d_state()
    assert report.pdf_d_state == 256
    assert report.configured_d_state == 256
    assert report.code_default_d_state == 128
    assert report.pdf_matches_config is True
    assert report.code_default_matches_config is False
    assert report.status == "BLOCKED_CODE_DEFAULT_CONFLICT"


def test_mamba3_d_state_source_conflict_never_selects_a_dimension() -> None:
    report = reconcile_mamba3_d_state(pdf_d_state=128, configured_d_state=256, code_default_d_state=128)
    assert report.status == "BLOCKED_SOURCE_DIMENSION_CONFLICT"
    assert report.pdf_d_state == 128
    assert report.configured_d_state == 256
