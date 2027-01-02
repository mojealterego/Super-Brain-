from __future__ import annotations

import pytest

from omega_x_weights.architecture_budget_audit import (
    ArchitectureAuditError,
    audit_complete_known_source_contracts,
    audit_l0b_sensory_gt,
    reconcile_l0b_sensory_gt_budget,
    audit_l3_kuramoto_ctm_sheaf,
    reconcile_l3_kuramoto_ctm_sheaf_budget,
    audit_l4a_source_coverage,
    audit_l5_vjepa21,
    audit_l6a_runtime_coverage,
    audit_l6e_runtime_implementation,
    audit_l7_runtime_coverage,
    audit_l8_runtime_coverage,
    audit_l9_runtime_coverage,
    audit_l10_runtime_coverage,
    audit_l11_runtime_coverage,
    audit_l12_runtime_coverage,
)


def test_l0b_counts_all_source_class_parameters() -> None:
    report = audit_l0b_sensory_gt()
    assert report.breakdown["sensor_graph_attn"] == 67_125_248
    assert report.breakdown["harm_proj"] == 1_052_672
    assert report.breakdown["mod_emb"] == 36_864
    assert report.breakdown["patch_proj"] == 20_480
    assert report.breakdown["out_norm"] == 4_096
    assert report.source_parameters_total == 68_239_360
    assert report.manifest_parameters == 16_793_600
    assert report.delta_parameters == 51_445_760
    assert report.status == "BLOCKED_BUDGET_MISMATCH"


def test_l0b_hcp_basis_is_buffer_not_parameter() -> None:
    report = audit_l0b_sensory_gt()
    assert report.breakdown["u_hcp_buffer"] == 0


def test_b318_l0b_reconciliation_is_explicit_and_fail_closed() -> None:
    report = reconcile_l0b_sensory_gt_budget()
    assert report["status"] == "BLOCKED_BUDGET_MISMATCH"
    assert report["manifest_parameters"] == 16_793_600
    assert report["source_parameters_total"] == 68_239_360
    assert report["delta_parameters_source_minus_manifest"] == 51_445_760
    assert report["manifest_residual_after_all_source_components"] == -51_445_760
    assert report["attention_parameters"] == 67_125_248
    assert report["non_attention_parameters"] == 1_114_112
    assert report["manifest_minus_attention_parameters"] == -50_331_648
    assert report["u_hcp_is_trainable"] is False
    assert report["resolution"] == "BLOCKED_BUDGET_MISMATCH"
    assert "MultiheadAttention alone" in report["decision"]


def test_l0b_supports_source_node_harmonic_clamping() -> None:
    report = audit_l0b_sensory_gt(n_source_nodes=64, n_harmonics=256)
    assert report.breakdown["harm_proj"] == 64 * 4096 + 4096


def test_l3_exactly_counts_all_source_class_tensors() -> None:
    report = audit_l3_kuramoto_ctm_sheaf()
    assert report.breakdown == {
        "drive": 2_097_664,
        "omega": 256,
        "sync_u": 12_288,
        "sync_out": 200_704,
        "sheaf_send": 16_781_312,
        "sheaf_recv": 16_781_312,
        "cert_head": 4_097,
    }
    assert report.source_parameters_per_layer == 35_877_633
    assert report.source_parameters_total == 430_531_596
    assert report.manifest_parameters == 262_388_760
    assert report.delta_parameters == 168_142_836
    assert report.status == "BLOCKED_BUDGET_MISMATCH"


def test_l3_rank_and_oscillator_dimensions_are_explicit() -> None:
    report = audit_l3_kuramoto_ctm_sheaf(n_osc=64, ctm_rank=32)
    assert report.breakdown["drive"] == 4096 * 128 + 128
    assert report.breakdown["omega"] == 64
    assert report.breakdown["sync_u"] == 64 * 32


def test_b319_l3_reconciliation_is_explicit_and_fail_closed() -> None:
    report = reconcile_l3_kuramoto_ctm_sheaf_budget()
    assert report["status"] == "BLOCKED_BUDGET_MISMATCH"
    assert report["manifest_parameters"] == 262_388_760
    assert report["source_parameters_per_layer"] == 35_877_633
    assert report["source_parameters_total"] == 430_531_596
    assert report["delta_parameters_source_minus_manifest"] == 168_142_836
    assert report["manifest_residual_after_all_source_components"] == -168_142_836
    assert report["manifest_division"] == {
        "floor_per_layer": 21_865_730,
        "remainder": 0,
        "layers": 12,
    }
    assert report["resolution"] == "BLOCKED_BUDGET_MISMATCH"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"manifest_parameters": 0},
        {"d_model": 0},
        {"n_source_nodes": -1},
        {"n_harmonics": 0},
        {"num_modalities": True},
        {"n_heads": 0},
    ],
)
def test_l0b_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l0b_sensory_gt(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"manifest_parameters": 0},
        {"layers": 0},
        {"d_model": 0},
        {"n_osc": 0},
        {"ctm_rank": 0},
        {"stalk_dim": False},
    ],
)
def test_l3_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l3_kuramoto_ctm_sheaf(**kwargs)


def test_l4a_is_blocked_without_complete_router_tensor_shapes() -> None:
    report = audit_l4a_source_coverage()
    assert report.module == "L4A_SN_Router_DejaVu"
    assert report.manifest_parameters == 44_074_896
    assert report.source_parameters_total is None
    assert report.matches_manifest is None
    assert report.status == "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT"
    assert report.breakdown["dejavu_predictor_rank"] == 64
    assert report.breakdown["dejavu_predictor_is_numpy_array"] is True


def test_l5_counts_all_vjepa21_trainable_tensors_and_excludes_buffer() -> None:
    report = audit_l5_vjepa21()
    assert report.breakdown == {
        "dense_pred_rms_norm": 4_096,
        "dense_pred_linear_1": 16_781_312,
        "dense_pred_linear_2": 16_781_312,
        "flow_vel_linear_1": 33_628_160,
        "flow_vel_linear_2": 16_781_312,
        "leace_proj_buffer": 0,
    }
    assert report.source_parameters_total == 83_976_192
    assert report.manifest_parameters == 533_912_720
    assert report.delta_parameters == -449_936_528
    assert report.status == "BLOCKED_BUDGET_MISMATCH"


@pytest.mark.parametrize(
    "kwargs",
    [{"manifest_parameters": 0}, {"d_model": 0}, {"act_dim": False}],
)
def test_l5_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l5_vjepa21(**kwargs)


def test_l6a_runtime_tools_do_not_claim_an_implemented_weight_layout() -> None:
    report = audit_l6a_runtime_coverage()
    assert report.module == "L6A_D_RSI_EvoMeta"
    assert report.manifest_parameters == 199_014_232
    assert report.source_parameters_total is None
    assert report.status == "BLOCKED_INCOMPLETE_SOURCE_TENSOR_CONTRACT"
    assert report.breakdown["described_skill_count"] == 48
    assert report.breakdown["dale_svf_is_svd_of_external_weight_matrix"] is True


def test_l6e_reports_numpy_runtime_arrays_separately_from_trainable_parameters() -> None:
    report = audit_l6e_runtime_implementation()
    assert report.manifest_parameters == 4_980_976
    assert report.source_parameters_total == 0
    assert report.breakdown["numpy_basis_elements"] == 20_480
    assert report.breakdown["numpy_harmless_anchor_elements"] == 4_096
    assert report.breakdown["repe_vector_elements"] == 32_768
    assert report.breakdown["total_initial_numpy_runtime_elements"] == 57_344
    assert report.breakdown["python_alpha_scalar_is_trainable"] is False
    assert report.breakdown["alpha_g_linear_layer_found"] is False
    assert report.breakdown["48_layer_replication_found"] is False
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


@pytest.mark.parametrize(
    "kwargs",
    [{"manifest_parameters": 0}, {"skill_count": 0}],
)
def test_l6a_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l6a_runtime_coverage(**kwargs)


@pytest.mark.parametrize(
    "kwargs",
    [{"manifest_parameters": 0}, {"d_model": 0}, {"cone_rank": 0}, {"repe_styles": False}],
)
def test_l6e_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l6e_runtime_implementation(**kwargs)


def test_l7_runtime_arrays_are_not_counted_as_trainable_weights() -> None:
    report = audit_l7_runtime_coverage()
    assert report.module == "L7_GNW_KineticHopfield"
    assert report.manifest_parameters == 92_274_688
    assert report.source_parameters_total == 0
    assert report.breakdown["patterns_runtime_elements"] == 8_388_608
    assert report.breakdown["a_kin_runtime_elements"] == 16_777_216
    assert report.breakdown["derived_runtime_array_elements"] == 25_165_824
    assert report.breakdown["a_kin_is_derived_from_patterns"] is True
    assert report.breakdown["runtime_dtype_is_inherited_from_input"] is True
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


def test_l8_energy_planner_has_no_registered_trainable_tensors() -> None:
    report = audit_l8_runtime_coverage()
    assert report.module == "L8_ActiveInf_BraiNCA"
    assert report.manifest_parameters == 25_567_232
    assert report.source_parameters_total == 0
    assert report.breakdown["stored_config_derived_scalars"] == 2
    assert report.breakdown["brainca_is_static_function"] is True
    assert report.breakdown["lr_adj_is_external_input"] is True
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


@pytest.mark.parametrize(
    "kwargs",
    [{"manifest_parameters": 0}, {"d_model": 0}, {"hopfield_slots": False}],
)
def test_l7_rejects_invalid_dimensions(kwargs) -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l7_runtime_coverage(**kwargs)


def test_l8_rejects_invalid_budget() -> None:
    with pytest.raises(ArchitectureAuditError):
        audit_l8_runtime_coverage(manifest_parameters=0)


def test_l9_has_no_registered_trainable_tensors_and_temporary_lp_only() -> None:
    report = audit_l9_runtime_coverage()
    assert report.module == "L9_VSA_NARS_BalkePearl"
    assert report.manifest_parameters == 34_013_824
    assert report.source_parameters_total == 0
    assert report.breakdown["vsa_inputs_external"] is True
    assert report.breakdown["causal_lp_variables_per_call"] == 16
    assert report.breakdown["causal_lp_state_temporary"] is True
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


def test_l10_heyting_lattice_is_stateless() -> None:
    report = audit_l10_runtime_coverage()
    assert report.manifest_parameters == 25_198_848
    assert report.source_parameters_total == 0
    assert report.breakdown["stored_instance_state"] is False
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


def test_l11_polytr_monitor_has_one_python_scalar_only() -> None:
    report = audit_l11_runtime_coverage()
    assert report.manifest_parameters == 14_952_448
    assert report.source_parameters_total == 0
    assert report.breakdown["python_scalar_state"] == 1
    assert report.breakdown["halt_certainty_default"] == 0.80
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


def test_l12_autopoiesis_keeps_two_runtime_scalars_not_weights() -> None:
    report = audit_l12_runtime_coverage()
    assert report.manifest_parameters == 8_405_056
    assert report.source_parameters_total == 0
    assert report.breakdown["python_scalar_runtime_state"] == 2
    assert report.breakdown["energy_budget_j_default"] == 5.0
    assert report.breakdown["enzyme_health_initial"] == 1.0
    assert report.status == "BLOCKED_IMPLEMENTATION_SEMANTICS_MISMATCH"


@pytest.mark.parametrize(
    "function",
    [audit_l9_runtime_coverage, audit_l10_runtime_coverage,
     audit_l11_runtime_coverage, audit_l12_runtime_coverage],
)
def test_l9_to_l12_reject_non_positive_budgets(function) -> None:
    with pytest.raises(ArchitectureAuditError):
        function(manifest_parameters=0)


def test_combined_contract_audit_is_fail_closed() -> None:
    report = audit_complete_known_source_contracts()
    assert report["status"] == "BLOCKED"
    assert report["all_known_contracts_pass"] is False
    assert report["audits"]["L2B"]["source_parameters"] is None
    assert report["audits"]["L4A"]["source_parameters_total"] is None
    assert report["audits"]["L5"]["source_parameters_total"] == 83_976_192
    assert report["audits"]["L6A-D"]["source_parameters_total"] is None
    assert report["audits"]["L6E"]["source_parameters_total"] == 0
    assert report["audits"]["L7"]["source_parameters_total"] == 0
    assert report["audits"]["L8"]["source_parameters_total"] == 0
    assert report["audits"]["L9"]["source_parameters_total"] == 0
    assert report["audits"]["L10"]["source_parameters_total"] == 0
    assert report["audits"]["L11"]["source_parameters_total"] == 0
    assert report["audits"]["L12"]["source_parameters_total"] == 0

