from __future__ import annotations

import json

import pytest

from omega_x_weights.safetensors import inspect_checkpoint
from omega_x_weights.l2_budget_audit import build_dint_derived_tensor_contract
from scripts.build_l2b_dint_checkpoint import L2BBuildBlocked, build_checkpoint


def test_l2b_checkpoint_builder_creates_verified_new_checkpoint(tmp_path) -> None:
    output = tmp_path / "l2b"
    contract = build_dint_derived_tensor_contract(
        manifest_parameters=800, layers=2, d_model=8, heads=2, spatial_features=3
    )
    report = build_checkpoint(output, root_seed=7, max_shard_bytes=512, reserve_bytes=0, contract=contract)
    assert report["status"] == "CHECKPOINT_VERIFIED_INITIALIZED_NOT_TRAINED"
    assert report["parameter_count"] == 800
    assert report["tensor_count"] == 14
    manifest = json.loads((output / "checkpoint_manifest.json").read_text())
    contract = json.loads((output / "l2b_dint_derived_tensor_contract.json").read_text())
    assert manifest["source_kind"] == "DERIVED_IMPLEMENTATION_CONTRACT"
    assert manifest["primary_source_status"] == "UNVERIFIED_PRIMARY_SOURCE"
    assert contract["exact_manifest_match"] is True
    inspection = inspect_checkpoint(output, [item["path"] for item in report["shards"]])
    assert inspection["tensor_count"] == 14


def test_l2b_checkpoint_refuses_overwrite(tmp_path) -> None:
    output = tmp_path / "l2b"
    contract = build_dint_derived_tensor_contract(
        manifest_parameters=800, layers=2, d_model=8, heads=2, spatial_features=3
    )
    build_checkpoint(output, root_seed=1, max_shard_bytes=512, reserve_bytes=0, contract=contract)
    with pytest.raises(L2BBuildBlocked, match="refusing to overwrite"):
        build_checkpoint(output, root_seed=1, max_shard_bytes=512, reserve_bytes=0, contract=contract)
