from __future__ import annotations

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from omega_x_weights.l4_layout import load_layout
from omega_x_weights.l4_modules import L4ExpertBanks, L4ModuleError, build_l4_expert_banks


def make_layout():
    root = Path(__file__).resolve().parents[1]
    return load_layout(root / "configs" / "ox_ultra_tensor_manifest.json")


def test_meta_bank_matches_all_safetensors_keys_and_shapes() -> None:
    layout = make_layout()
    model = build_l4_expert_banks(layout, device="meta")
    result = model.validate_state_layout()
    assert result["parameter_count"] == 231_975_419_904
    assert result["state_tensor_count"] == 23_040
    assert result["buffer_count"] == 3_072


def test_expert_topology_and_parameter_budgets_are_exact() -> None:
    model = L4ExpertBanks(make_layout(), device="meta")
    assert len(model.model.l4b_rich_club) == 48
    assert len(model.model.l4b_rich_club[0].experts) == 4
    assert len(model.model.l4c_fpn_dmn) == 48
    assert len(model.model.l4c_fpn_dmn[0].experts) == 36
    assert len(model.model.l4d_periph) == 48
    assert len(model.model.l4d_periph[0].experts) == 24
    assert sum(p.numel() for p in model.model.l4b_rich_club.parameters()) == 14_500_233_216
    assert sum(p.numel() for p in model.model.l4c_fpn_dmn.parameters()) == 130_502_098_944
    assert sum(p.numel() for p in model.model.l4d_periph.parameters()) == 86_973_087_744


def test_route_indices_reject_out_of_range_and_duplicates() -> None:
    model = L4ExpertBanks(make_layout(), device="meta")
    with pytest.raises(L4ModuleError, match="out-of-range"):
        model.run_rich_club(0, torch.empty(1, 4096, device="meta"), torch.empty(1, 4096, device="meta"), [4])
    with pytest.raises(L4ModuleError, match="duplicate"):
        model.run_peripheral(0, torch.empty(1, 4096, device="meta"), [1, 1])
