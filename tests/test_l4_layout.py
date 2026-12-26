from __future__ import annotations

import json
from pathlib import Path

import pytest

from omega_x_weights.l4_layout import TensorLayoutError, build_l4_layout, write_layout
from omega_x_weights.manifest import load_manifest


def manifest() -> dict:
    root = Path(__file__).resolve().parents[1]
    return load_manifest(root / "configs" / "ox_ultra_tensor_manifest.json")


def test_exact_l4_budgets_and_hidden_dimension() -> None:
    result = build_l4_layout(manifest())
    assert result.hidden_dim == 294_912
    assert result.excitatory_dim == 235_930
    assert result.inhibitory_dim == 58_982
    assert result.module_parameter_counts == {
        "L4B_RichClub_L23": 14_500_233_216,
        "L4C_FPN_DMN_L23": 130_502_098_944,
        "L4D_Periph_SwiGLU": 86_973_087_744,
    }
    assert result.total_parameters == 231_975_419_904
    assert len(result.tensors) == 416


def test_l4d_precision_firewall() -> None:
    result = build_l4_layout(manifest())
    peripheral = [item for item in result.tensors if item.module == "L4D_Periph_SwiGLU"]
    assert peripheral
    assert all(not item.signed_dale for item in peripheral if ".w1." in item.name or ".w3." in item.name)
    assert all(item.signed_dale for item in peripheral if ".w2_Dale." in item.name)
    assert all("TQ2_0" in item.inference_policy for item in peripheral if ".w1." in item.name or ".w3." in item.name)


def test_wrong_parameter_budget_is_rejected() -> None:
    source = manifest()
    source["modules"][8]["parameters"] += 1
    with pytest.raises(TensorLayoutError):
        build_l4_layout(source)


def test_layout_writer_is_atomic_and_refuses_overwrite(tmp_path: Path) -> None:
    layout = build_l4_layout(manifest())
    target = tmp_path / "layout.json"
    write_layout(layout, target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["tensor_count"] == 480
    with pytest.raises(FileExistsError):
        write_layout(layout, target)
