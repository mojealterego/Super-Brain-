"""Build the PDF-derived OX-Ultra L4 initialization checkpoint safely.

Generated weights are INITIALIZED_NOT_TRAINED. The command never claims
pretraining and never overwrites an existing checkpoint directory.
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
from typing import Iterable

from omega_x_weights.l4_layout import L4Layout, TensorSpec, load_layout, write_layout
from omega_x_weights.safetensors import inspect_safetensors
from omega_x_weights.streaming_safetensors import write_safetensors


class BuildBlocked(RuntimeError):
    """The build could not pass a preflight or safety invariant."""


def plan_shards(tensors: Iterable[TensorSpec], max_shard_bytes: int) -> list[list[TensorSpec]]:
    if isinstance(max_shard_bytes, bool) or not isinstance(max_shard_bytes, int) or max_shard_bytes <= 0:
        raise BuildBlocked("max_shard_bytes must be a positive integer")
    shards: list[list[TensorSpec]] = []
    current: list[TensorSpec] = []
    current_bytes = 0
    for tensor in tensors:
        if tensor.nbytes > max_shard_bytes:
            raise BuildBlocked(
                f"{tensor.name} is {tensor.nbytes} bytes and exceeds shard limit {max_shard_bytes}"
            )
        if current and current_bytes + tensor.nbytes > max_shard_bytes:
            shards.append(current)
            current = []
            current_bytes = 0
        current.append(tensor)
        current_bytes += tensor.nbytes
    if current:
        shards.append(current)
    if not shards:
        raise BuildBlocked("the tensor layout is empty")
    return shards


def disk_preflight(required_bytes: int, free_bytes: int, reserve_bytes: int) -> dict[str, int | bool]:
    for value, name in (
        (required_bytes, "required_bytes"),
        (free_bytes, "free_bytes"),
        (reserve_bytes, "reserve_bytes"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise BuildBlocked(f"{name} must be a non-negative integer")
    reserve = max(reserve_bytes, math.ceil(required_bytes * 0.05))
    needed = required_bytes + reserve
    return {
        "required_bytes": required_bytes,
        "reserve_bytes": reserve,
        "needed_free_bytes": needed,
        "free_bytes": free_bytes,
        "sufficient": free_bytes >= needed,
    }


def _write_json(path: Path, value: object) -> None:
    data = json.dumps(value, indent=2, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_checkpoint(
    layout: L4Layout,
    output_dir: str | Path,
    root_seed: int,
    max_shard_bytes: int,
    reserve_bytes: int,
    block_elements: int,
) -> dict[str, object]:
    destination = Path(output_dir).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise BuildBlocked(f"refusing to overwrite existing checkpoint: {destination}")
    if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
        raise BuildBlocked("root_seed must be a non-negative integer")

    shards = plan_shards(layout.tensors, max_shard_bytes)
    free = shutil.disk_usage(destination.parent).free
    preflight = disk_preflight(layout.total_bytes, free, reserve_bytes)
    if not preflight["sufficient"]:
        raise BuildBlocked(
            f"insufficient disk space: need {preflight['needed_free_bytes']} bytes "
            f"including reserve, have {preflight['free_bytes']}"
        )

    lock = destination.parent / f".{destination.name}.build.lock"
    try:
        lock_fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    except FileExistsError as exc:
        raise BuildBlocked(f"another build owns lock {lock}") from exc
    os.close(lock_fd)

    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=destination.parent))
    try:
        weights_map: dict[str, str] = {}
        shard_reports: list[dict[str, object]] = []
        total_file_bytes = 0
        for index, specs in enumerate(shards, start=1):
            filename = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
            report = write_safetensors(
                staging / filename,
                specs,
                root_seed,
                metadata={
                    "format": "safetensors",
                    "model": "OMEGA-X-UNIFIED",
                    "scope": "L4B+L4C+L4D",
                    "checkpoint_state": "INITIALIZED_NOT_TRAINED",
                    "root_seed": str(root_seed),
                },
                block_elements=block_elements,
            )
            inspected = inspect_safetensors(staging / filename)
            expected_tensors = {
                spec.name: {"dtype": spec.dtype, "shape": list(spec.shape)}
                for spec in specs
            }
            observed_tensors = {
                name: {"dtype": value["dtype"], "shape": value["shape"]}
                for name, value in inspected["tensors"].items()
            }
            if inspected["sha256"] != report["sha256"]:
                raise BuildBlocked(f"{filename}: SHA-256 changed during read-back")
            if observed_tensors != expected_tensors:
                raise BuildBlocked(f"{filename}: Safetensors read-back header mismatch")
            if int(inspected["tensor_count"]) != len(specs):
                raise BuildBlocked(f"{filename}: tensor count mismatch after read-back")
            for spec in specs:
                weights_map[spec.name] = filename
            total_file_bytes += int(report["bytes"])
            shard_reports.append(report)

        if len(weights_map) != len(layout.tensors):
            raise BuildBlocked("index tensor count does not equal layout tensor count")
        total_parameters = sum(spec.numel for spec in layout.tensors)
        if total_parameters != layout.total_parameters:
            raise BuildBlocked("layout parameter sum changed during build")

        index = {
            "metadata": {
                "total_size": layout.total_bytes,
                "checkpoint_state": "INITIALIZED_NOT_TRAINED",
                "tensor_count": len(weights_map),
            },
            "weight_map": weights_map,
        }
        _write_json(staging / "model.safetensors.index.json", index)
        _write_json(staging / "tensor_layout.json", layout.as_dict())
        checkpoint_manifest = {
            "schema_version": "1.0.0",
            "model": "OX-Ultra-NSFW",
            "scope": ["L4B_RichClub_L23", "L4C_FPN_DMN_L23", "L4D_Periph_SwiGLU"],
            "checkpoint_state": "INITIALIZED_NOT_TRAINED",
            "pretrained": False,
            "trained": False,
            "source": "PDF integer-exact architecture budgets and tensor layout",
            "root_seed": root_seed,
            "hidden_dim": layout.hidden_dim,
            "d_model": layout.d_model,
            "expansion_ratio": layout.hidden_dim // layout.d_model,
            "topology": {
                "rich_club_shared": layout.topology.rich_club_shared,
                "fpn": layout.topology.fpn_experts,
                "dmn": layout.topology.dmn_experts,
                "peripheral": layout.topology.peripheral_experts,
            },
            "parameter_count": total_parameters,
            "tensor_count": len(weights_map),
            "raw_tensor_bytes": layout.total_bytes,
            "safetensors_file_bytes": total_file_bytes,
            "shards": [
                {
                    "path": Path(str(report["path"])).name,
                    "sha256": report["sha256"],
                    "bytes": report["bytes"],
                    "tensor_count": report["tensor_count"],
                }
                for report in shard_reports
            ],
        }
        _write_json(staging / "checkpoint_manifest.json", checkpoint_manifest)

        if destination.exists():
            raise BuildBlocked(f"checkpoint path appeared during build: {destination}")
        if hasattr(os, "O_DIRECTORY"):
            staging_fd = os.open(staging, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(staging_fd)
            finally:
                os.close(staging_fd)
        os.rename(staging, destination)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        return {
            "status": "INITIALIZED_NOT_TRAINED",
            "checkpoint": str(destination),
            "parameter_count": total_parameters,
            "tensor_count": len(weights_map),
            "shard_count": len(shards),
            "shards": checkpoint_manifest["shards"],
            "manifest_sha256": _sha256_file(destination / "checkpoint_manifest.json"),
        }
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise
    finally:
        try:
            lock.unlink()
        except FileNotFoundError:
            pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/ox_ultra_tensor_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/ox_ultra_l4_initialized"))
    parser.add_argument("--root-seed", type=int, default=20261222)
    parser.add_argument("--max-shard-gib", type=float, default=4.0)
    parser.add_argument("--reserve-gib", type=float, default=2.0)
    parser.add_argument("--block-elements", type=int, default=1_048_576)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--layout-only", action="store_true")
    parser.add_argument("--layout-output", type=Path, default=Path("configs/ox_ultra_l4_tensor_layout.json"))
    args = parser.parse_args()
    try:
        layout = load_layout(args.manifest)
        if args.layout_only:
            write_layout(layout, args.layout_output)
            print(json.dumps({
                "status": "LAYOUT_EXPORTED",
                "checkpoint_state": "LAYOUT_ONLY_NO_TRAINED_WEIGHTS",
                "output": str(args.layout_output),
                "tensor_count": len(layout.tensors),
                "parameter_count": layout.total_parameters,
            }, indent=2))
            return 0
        if not math.isfinite(args.max_shard_gib) or args.max_shard_gib <= 0:
            raise BuildBlocked("--max-shard-gib must be finite and positive")
        if not math.isfinite(args.reserve_gib) or args.reserve_gib < 0:
            raise BuildBlocked("--reserve-gib must be finite and non-negative")
        max_shard_bytes = int(args.max_shard_gib * (1024 ** 3))
        reserve_bytes = int(args.reserve_gib * (1024 ** 3))
        shards = plan_shards(layout.tensors, max_shard_bytes)
        args.output_dir.absolute().parent.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(args.output_dir.absolute().parent).free
        preflight = disk_preflight(layout.total_bytes, free, reserve_bytes)
        if args.dry_run:
            print(json.dumps({
                "status": "PLAN_ONLY",
                "checkpoint_state": "INITIALIZED_NOT_TRAINED",
                "scope": "L4B+L4C+L4D_ONLY",
                "d_model": layout.d_model,
                "expert_hidden_dim": layout.hidden_dim,
                "expert_expansion_ratio": layout.hidden_dim // layout.d_model,
                "tensor_count": len(layout.tensors),
                "parameter_count": layout.total_parameters,
                "raw_tensor_bytes": layout.total_bytes,
                "raw_tensor_gib": round(layout.total_bytes / (1024 ** 3), 4),
                "shard_count": len(shards),
                "max_shard_bytes": max_shard_bytes,
                "disk_preflight": preflight,
                "output_dir": str(args.output_dir),
            }, indent=2))
            return 0 if preflight["sufficient"] else 3
        result = build_checkpoint(
            layout, args.output_dir, args.root_seed, max_shard_bytes,
            reserve_bytes, args.block_elements
        )
    except (OSError, ValueError, BuildBlocked) as exc:
        parser.exit(2, f"BUILD_BLOCKED: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
