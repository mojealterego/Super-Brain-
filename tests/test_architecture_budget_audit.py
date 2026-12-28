from __future__ import annotations

import pytest

from omega_x_weights.architecture_budget_audit import (
    ArchitectureAuditError,
    audit_complete_known_source_contracts,
    audit_l0b_sensory_gt,
    audit_l3_kuramoto_ctm_sheaf,
    audit_l4a_source_coverage,
    audit_l5_vjepa21,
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


def test_combined_contract_audit_is_fail_closed() -> None:
    report = audit_complete_known_source_contracts()
    assert report["status"] == "BLOCKED"
    assert report["all_known_contracts_pass"] is False
    assert report["audits"]["L2B"]["source_parameters"] is None
    assert report["audits"]["L4A"]["source_parameters_total"] is None
    assert report["audits"]["L5"]["source_parameters_total"] == 83_976_192
