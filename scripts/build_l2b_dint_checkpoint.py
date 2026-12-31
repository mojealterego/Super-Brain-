"""Build a deterministic initialized L2B DINT checkpoint from the derived contract.

This creates new initialization weights, never recovered or pretrained weights.
The builder validates every tensor header, exact parameter count, shard index,
SHA-256 and no-overwrite publication.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Iterable

from omega_x_weights.l2_budget_audit import build_dint_derived_tensor_contract
from omega_x_weights.l4_layout import TensorSpec
from omega_x_weights.safetensors import inspect_safetensors, inspect_checkpoint
from omega_x_weights.streaming_safetensors import write_safetensors


class L2BBuildBlocked(RuntimeError):
    """The derived L2B checkpoint failed a consistency or safety gate."""


def _write_json(path: Path, payload: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _plan_shards(tensors: Iterable[TensorSpec], max_shard_bytes: int) -> list[list[TensorSpec]]:
    if isinstance(max_shard_bytes, bool) or not isinstance(max_shard_bytes, int) or max_shard_bytes <= 0:
        raise L2BBuildBlocked("max_shard_bytes must be a positive integer")
    shards: list[list[TensorSpec]] = []
    current: list[TensorSpec] = []
    current_bytes = 0
    for tensor in tensors:
        if tensor.nbytes > max_shard_bytes:
            raise L2BBuildBlocked(f"{tensor.name} exceeds shard limit")
        if current and current_bytes + tensor.nbytes > max_shard_bytes:
            shards.append(current)
            current, current_bytes = [], 0
        current.append(tensor)
        current_bytes += tensor.nbytes
    if current:
        shards.append(current)
    if not shards:
        raise L2BBuildBlocked("cannot build an empty checkpoint")
    return shards


def _tensor_specs(contract: dict[str, Any]) -> tuple[TensorSpec, ...]:
    specs: list[TensorSpec] = []
    for entry in contract["tensor_entries"]:
        name = entry["name"]
        suffix = name.rsplit(".", 1)[-1]
        if suffix == "weight":
            initializer, fan_in = "linear_uniform", int(entry["shape"][-1])
        elif suffix == "spatial_bias":
            initializer, fan_in = "normal_fan_in", int(entry["shape"][-1])
        elif suffix == "lambda_gamma":
            initializer, fan_in = "constant_0_95", None
        elif suffix == "headwise_norm_scale":
            initializer, fan_in = "constant_1", None
        else:
            raise L2BBuildBlocked(f"unsupported derived tensor entry: {name}")
        specs.append(TensorSpec(
            name=name,
            module="L2B_DINT_Attn",
            shape=tuple(int(value) for value in entry["shape"]),
            dtype="F32" if entry["dtype"] == "FP32" else entry["dtype"],
            initializer=initializer,
            signed_dale=False,
            inference_policy="BF16_MASTER_FP32_CONTROL" if entry["dtype"] == "BF16" else "FP32_CONTROL",
            initializer_fan_in=fan_in,
        ))
    return tuple(specs)


def build_checkpoint(
    output_dir: str | Path,
    root_seed: int = 20261231,
    max_shard_bytes: int = 1 * 1024**3,
    reserve_bytes: int = 256 * 1024**2,
    block_elements: int = 1_048_576,
    contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
        raise L2BBuildBlocked("root_seed must be a non-negative integer")
    contract = build_dint_derived_tensor_contract() if contract is None else contract
    specs = _tensor_specs(contract)
    if sum(spec.numel for spec in specs) != contract["manifest_parameters"]:
        raise L2BBuildBlocked("derived tensor specs do not match exact manifest budget")
    shards = _plan_shards(specs, max_shard_bytes)
    destination = Path(output_dir).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise L2BBuildBlocked(f"refusing to overwrite checkpoint: {destination}")
    raw_bytes = sum(spec.nbytes for spec in specs)
    free = shutil.disk_usage(destination.parent).free
    required = raw_bytes + reserve_bytes
    if free < required:
        raise L2BBuildBlocked(f"insufficient disk space: need {required}, have {free}")
    lock_path = destination.parent / f".{destination.name}.lock"
    try:
        lock_fd = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise L2BBuildBlocked("another L2B checkpoint build owns the lock") from exc
    os.close(lock_fd)
    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        weight_map: dict[str, str] = {}
        shard_reports: list[dict[str, Any]] = []
        for index, shard_specs in enumerate(shards, start=1):
            filename = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
            report = write_safetensors(
                staging / filename, shard_specs, root_seed=root_seed,
                metadata={
                    "format": "safetensors", "model": "OMEGA-X-UNIFIED",
                    "scope": "L2B_DINT_Attn", "checkpoint_state": "INITIALIZED_NOT_TRAINED",
                    "source_kind": "DERIVED_IMPLEMENTATION_CONTRACT",
                    "pretrained": "false", "trained": "false", "root_seed": str(root_seed),
                }, block_elements=block_elements,
            )
            inspected = inspect_safetensors(staging / filename)
            expected = {spec.name: {"dtype": spec.dtype, "shape": list(spec.shape)} for spec in shard_specs}
            observed = {name: {"dtype": value["dtype"], "shape": value["shape"]}
                        for name, value in inspected["tensors"].items()}
            if inspected["sha256"] != report["sha256"] or observed != expected:
                raise L2BBuildBlocked(f"{filename}: read-back header or SHA mismatch")
            weight_map.update({spec.name: filename for spec in shard_specs})
            shard_reports.append({
                "path": filename, "sha256": report["sha256"], "bytes": report["bytes"],
                "tensor_count": report["tensor_count"], "parameter_count": report["parameter_count"],
            })
        if len(weight_map) != len(specs):
            raise L2BBuildBlocked("weight_map tensor count mismatch")
        index = {"metadata": {"total_size": raw_bytes, "tensor_count": len(specs),
                               "checkpoint_state": "INITIALIZED_NOT_TRAINED"},
                 "weight_map": weight_map}
        index_path = staging / "model.safetensors.index.json"
        _write_json(index_path, index)
        contract_path = staging / "l2b_dint_derived_tensor_contract.json"
        _write_json(contract_path, contract)
        manifest_path = staging / "checkpoint_manifest.json"
        manifest = {
            "schema_version": "1.0.0-derived",
            "model": "OMEGA-X-UNIFIED", "scope": "L2B_DINT_Attn",
            "checkpoint_state": "INITIALIZED_NOT_TRAINED", "pretrained": False, "trained": False,
            "source_kind": "DERIVED_IMPLEMENTATION_CONTRACT",
            "primary_source_status": "UNVERIFIED_PRIMARY_SOURCE",
            "root_seed": root_seed, "parameter_count": len(specs) and sum(spec.numel for spec in specs),
            "tensor_count": len(specs), "raw_tensor_bytes": raw_bytes,
            "files": {"model.safetensors.index.json": {"sha256": _sha256_file(index_path)},
                      "l2b_dint_derived_tensor_contract.json": {"sha256": _sha256_file(contract_path)},
                      "shards": shard_reports},
        }
        _write_json(manifest_path, manifest)
        if destination.exists() or destination.is_symlink():
            raise L2BBuildBlocked("checkpoint path appeared during build")
        os.rename(staging, destination)
        inspection = inspect_checkpoint(destination, [item["path"] for item in shard_reports])
        if inspection["tensor_count"] != len(specs):
            raise L2BBuildBlocked("published checkpoint read-back tensor count mismatch")
        return {"status": "CHECKPOINT_VERIFIED_INITIALIZED_NOT_TRAINED", "checkpoint": str(destination),
                "parameter_count": manifest["parameter_count"], "tensor_count": len(specs),
                "raw_tensor_bytes": raw_bytes, "shard_count": len(shards),
                "manifest_sha256": _sha256_file(destination / "checkpoint_manifest.json"),
                "shards": shard_reports}
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    finally:
        try:
            lock_path.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/l2b_dint_initialized"))
    parser.add_argument("--root-seed", type=int, default=20261231)
    parser.add_argument("--max-shard-gib", type=float, default=1.0)
    parser.add_argument("--reserve-mib", type=float, default=256.0)
    args = parser.parse_args()
    try:
        if not math.isfinite(args.max_shard_gib) or args.max_shard_gib <= 0:
            raise L2BBuildBlocked("--max-shard-gib must be finite and positive")
        if not math.isfinite(args.reserve_mib) or args.reserve_mib < 0:
            raise L2BBuildBlocked("--reserve-mib must be finite and non-negative")
        print(json.dumps(build_checkpoint(args.output_dir, args.root_seed,
                                           int(args.max_shard_gib * 1024**3),
                                           int(args.reserve_mib * 1024**2)), indent=2))
        return 0
    except (L2BBuildBlocked, ValueError, OSError) as exc:
        print(f"BLOCKED: {exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
