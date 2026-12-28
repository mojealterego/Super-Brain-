from __future__ import annotations

import json
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from omega_x_weights.l1_layout import L1LayoutError, build_l1_layout
from omega_x_weights.l1_neuromod import (
    L1ModuleError,
    build_l1_neuromodulator,
)


def source_manifest(d_model: int = 4096, layers: int = 48, rank: int = 16):
    hidden = max(64, d_model // 8)
    parameters = (
        hidden * (d_model + 2) + hidden + 4 * hidden + 4
        + layers * rank * (2 * d_model + 4)
    )
    return {
        "model": {"d_model": d_model, "layers": layers},
        "modules": [{"name": "L1_Neuromod", "parameters": parameters}],
    }


def test_source_dimensions_resolve_exact_148_tensor_layout() -> None:
    layout = build_l1_layout(source_manifest())
    assert layout.d_model == 4096
    assert layout.n_layers == 48
    assert layout.rank == 16
    assert layout.hidden_dim == 512
    assert layout.total_parameters == 8_395_268
    assert layout.total_bytes == 33_581_072
    assert len(layout.tensors) == 148
    assert all(item.dtype == "F32" for item in layout.tensors)
    assert all(item.inference_policy == "BF16" for item in layout.tensors)


def test_l1_layout_fails_closed_on_budget_mismatch() -> None:
    source = source_manifest()
    source["modules"][0]["parameters"] += 1
    with pytest.raises(L1LayoutError, match="manifest requires"):
        build_l1_layout(source)


def test_meta_module_matches_every_layout_key_and_shape() -> None:
    layout = build_l1_layout(source_manifest())
    model = build_l1_neuromodulator(layout, device="meta")
    report = model.validate_state_layout(layout)
    assert report == {
        "tensor_count": 148,
        "parameter_count": 8_395_268,
        "all_fp32": True,
        "all_meta": True,
        "status": "STATE_LAYOUT_VALIDATED",
    }


def test_small_controller_computes_four_bounded_channels_and_modulates() -> None:
    layout = build_l1_layout(source_manifest(d_model=32, layers=2, rank=4), rank=4)
    model = build_l1_neuromodulator(layout, device="cpu")
    pooled = torch.randn(3, 32)
    entropy = torch.randn(3)
    surprise = torch.randn(3)
    state = model.compute_state(pooled, entropy, surprise)
    inputs = torch.randn(3, 5, 32)
    output = model.modulate(inputs, state, layer_idx=1)
    assert state.shape == (3, 4)
    assert torch.all((state >= 0.0) & (state <= 1.0))
    assert output.shape == inputs.shape
    assert torch.isfinite(output).all()


def test_controller_supports_single_token_batch_and_rejects_bad_shapes() -> None:
    layout = build_l1_layout(source_manifest(d_model=32, layers=2, rank=4), rank=4)
    model = build_l1_neuromodulator(layout, device="cpu")
    state = model.compute_state(torch.randn(2, 32), torch.randn(2, 1), torch.randn(2))
    output = model.modulate(torch.randn(2, 32), state, layer_idx=0)
    assert output.shape == (2, 32)
    with pytest.raises(L1ModuleError, match="outside"):
        model.modulate(torch.randn(2, 32), state, layer_idx=2)
    with pytest.raises(L1ModuleError, match="pooled"):
        model.compute_state(torch.randn(2, 31), torch.randn(2), torch.randn(2))


def test_layout_export_is_atomic_and_refuses_overwrite(tmp_path: Path) -> None:
    from omega_x_weights.l1_layout import write_l1_layout

    layout = build_l1_layout(source_manifest())
    target = tmp_path / "layout.json"
    write_l1_layout(layout, target)
    data = json.loads(target.read_text(encoding="utf-8"))
    assert data["tensor_count"] == 148
    assert data["parameter_count"] == 8_395_268
    with pytest.raises(FileExistsError):
        write_l1_layout(layout, target)
