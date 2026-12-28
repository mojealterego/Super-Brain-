from __future__ import annotations

import json
from pathlib import Path

import pytest

from omega_x_weights.l1_layout import build_l1_layout
from omega_x_weights.safetensors import inspect_safetensors
from scripts.build_l1_neuromod_checkpoint import (
    L1BuildBlocked,
    build_checkpoint,
    disk_preflight,
)


def small_layout():
    d_model = 32
    layers = 2
    rank = 4
    hidden = max(64, d_model // 8)
    parameters = hidden * (d_model + 2) + hidden + 4 * hidden + 4 + layers * rank * (2 * d_model + 4)
    return build_l1_layout({
        "model": {"d_model": d_model, "layers": layers},
        "modules": [{"name": "L1_Neuromod", "parameters": parameters}],
    }, rank=rank)


def test_checkpoint_builder_writes_and_reads_back_complete_safetensors(tmp_path: Path) -> None:
    layout = small_layout()
    output = tmp_path / "checkpoint"
    report = build_checkpoint(layout, output, root_seed=123, reserve_bytes=0, block_elements=127)
    manifest = json.loads((output / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    inspection = inspect_safetensors(output / "model.safetensors")
    assert report["status"] == "CHECKPOINT_VERIFIED_INITIALIZED_NOT_TRAINED"
    assert report["tensor_count"] == 10
    assert inspection["tensor_count"] == 10
    assert inspection["sha256"] == report["safetensors_sha256"]
    assert manifest["pretrained"] is False
    assert manifest["trained"] is False
    assert manifest["checkpoint_state"] == "INITIALIZED_NOT_TRAINED"
    assert len(json.loads((output / "model.safetensors.index.json").read_text())["weight_map"]) == 10


def test_checkpoint_rejects_overwrite_and_invalid_seed(tmp_path: Path) -> None:
    layout = small_layout()
    output = tmp_path / "checkpoint"
    build_checkpoint(layout, output, root_seed=1, reserve_bytes=0)
    with pytest.raises(L1BuildBlocked, match="overwrite"):
        build_checkpoint(layout, output, root_seed=1, reserve_bytes=0)
    with pytest.raises(L1BuildBlocked, match="root_seed"):
        build_checkpoint(layout, tmp_path / "other", root_seed=-1, reserve_bytes=0)


def test_checkpoint_is_reproducible_for_same_seed(tmp_path: Path) -> None:
    layout = small_layout()
    first = build_checkpoint(layout, tmp_path / "one", root_seed=987, reserve_bytes=0)
    second = build_checkpoint(layout, tmp_path / "two", root_seed=987, reserve_bytes=0)
    assert first["safetensors_sha256"] == second["safetensors_sha256"]


def test_checkpoint_changes_for_different_seed(tmp_path: Path) -> None:
    layout = small_layout()
    first = build_checkpoint(layout, tmp_path / "one", root_seed=987, reserve_bytes=0)
    second = build_checkpoint(layout, tmp_path / "two", root_seed=988, reserve_bytes=0)
    assert first["safetensors_sha256"] != second["safetensors_sha256"]


def test_disk_preflight_checks_reserve_and_rejects_invalid_values() -> None:
    assert disk_preflight(1000, 1049, 0)["sufficient"] is False
    assert disk_preflight(1000, 1050, 0)["sufficient"] is True
    with pytest.raises(L1BuildBlocked, match="non-negative"):
        disk_preflight(-1, 100, 0)


def test_builder_does_not_remove_another_builders_lock(tmp_path: Path) -> None:
    layout = small_layout()
    lock = tmp_path / ".checkpoint.lock"
    lock.write_text("owner=another-process\n", encoding="ascii")
    with pytest.raises(L1BuildBlocked, match="locked"):
        build_checkpoint(layout, tmp_path / "checkpoint", root_seed=1, reserve_bytes=0)
    assert lock.read_text(encoding="ascii") == "owner=another-process\n"
    assert not (tmp_path / "checkpoint").exists()
