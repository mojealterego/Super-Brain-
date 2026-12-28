"""Build and read-back verify the L1 initialized Safetensors checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any

from omega_x_weights.l1_layout import L1Layout, load_l1_layout
from omega_x_weights.safetensors import inspect_safetensors
from omega_x_weights.streaming_safetensors import write_safetensors


class L1BuildBlocked(RuntimeError):
    """The L1 checkpoint build failed a safety or consistency gate."""


def _write_json(path: Path, payload: object) -> None:
    encoded = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def disk_preflight(required_bytes: int, free_bytes: int, reserve_bytes: int) -> dict[str, int | bool]:
    for value, name in (
        (required_bytes, "required_bytes"),
        (free_bytes, "free_bytes"),
        (reserve_bytes, "reserve_bytes"),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise L1BuildBlocked(f"{name} must be a non-negative integer")
    reserve = max(reserve_bytes, math.ceil(required_bytes * 0.05))
    needed = required_bytes + reserve
    return {
        "required_bytes": required_bytes,
        "reserve_bytes": reserve,
        "needed_free_bytes": needed,
        "free_bytes": free_bytes,
        "sufficient": free_bytes >= needed,
    }


def _fsync_directory(path: Path) -> None:
    if not hasattr(os, "O_DIRECTORY"):
        return
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _expected_tensor_header(layout: L1Layout) -> dict[str, dict[str, object]]:
    expected: dict[str, dict[str, object]] = {}
    offset = 0
    for tensor in layout.tensors:
        end = offset + tensor.nbytes
        expected[tensor.name] = {
            "dtype": tensor.dtype,
            "shape": list(tensor.shape),
            "data_offsets": [offset, end],
        }
        offset = end
    return expected


def build_checkpoint(
    layout: L1Layout,
    output_dir: str | Path,
    root_seed: int,
    reserve_bytes: int = 64 * 1024 * 1024,
    block_elements: int = 1_048_576,
) -> dict[str, Any]:
    if isinstance(root_seed, bool) or not isinstance(root_seed, int) or root_seed < 0:
        raise L1BuildBlocked("root_seed must be a non-negative integer")
    if isinstance(block_elements, bool) or not isinstance(block_elements, int) or block_elements <= 0:
        raise L1BuildBlocked("block_elements must be a positive integer")
    if isinstance(reserve_bytes, bool) or not isinstance(reserve_bytes, int) or reserve_bytes < 0:
        raise L1BuildBlocked("reserve_bytes must be a non-negative integer")

    requested = Path(output_dir).expanduser().absolute()
    requested.parent.mkdir(parents=True, exist_ok=True)
    parent = requested.parent.resolve(strict=True)
    destination = parent / requested.name
    if destination.name in {"", ".", ".."}:
        raise L1BuildBlocked("output directory name is invalid")
    if destination.exists() or destination.is_symlink():
        raise L1BuildBlocked(f"refusing to overwrite existing checkpoint: {destination}")

    lock_path = parent / f".{destination.name}.lock"
    lock_fd = None
    lock_created = False
    staging: Path | None = None
    try:
        flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        lock_fd = os.open(lock_path, flags, 0o600)
        lock_created = True
        os.write(lock_fd, f"pid={os.getpid()}\n".encode("ascii"))
        os.fsync(lock_fd)

        free = shutil.disk_usage(parent).free
        preflight = disk_preflight(layout.total_bytes, free, reserve_bytes)
        if not preflight["sufficient"]:
            raise L1BuildBlocked(
                f"insufficient disk space: need {preflight['needed_free_bytes']} bytes, "
                f"have {free}"
            )

        staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}.staging-", dir=parent))
        tensor_path = staging / "model.safetensors"
        metadata = {
            "format": "pt",
            "model": "OMEGA-X-UNIFIED",
            "scope": "L1_Neuromod",
            "checkpoint_state": "INITIALIZED_NOT_TRAINED",
            "pretrained": "false",
            "trained": "false",
            "root_seed": str(root_seed),
        }
        write_report = write_safetensors(
            tensor_path,
            layout.tensors,
            root_seed=root_seed,
            metadata=metadata,
            block_elements=block_elements,
        )
        inspection = inspect_safetensors(tensor_path)
        expected_header = _expected_tensor_header(layout)
        if inspection["sha256"] != write_report["sha256"]:
            raise L1BuildBlocked("Safetensors SHA-256 changed during read-back")
        if inspection["tensor_count"] != len(layout.tensors):
            raise L1BuildBlocked("Safetensors tensor count differs from L1 layout")
        if inspection["tensors"] != expected_header:
            raise L1BuildBlocked("Safetensors keys, shapes, dtypes or offsets differ from L1 layout")
        if inspection["metadata"] != metadata:
            raise L1BuildBlocked("Safetensors metadata did not survive read-back")
        if inspection["size_bytes"] != write_report["bytes"]:
            raise L1BuildBlocked("Safetensors byte count differs from writer report")

        layout_path = staging / "neuromod_layout.json"
        _write_json(layout_path, layout.as_dict())
        index_path = staging / "model.safetensors.index.json"
        _write_json(index_path, {
            "metadata": {"total_size": layout.total_bytes},
            "weight_map": {item.name: "model.safetensors" for item in layout.tensors},
        })
        manifest_path = staging / "checkpoint_manifest.json"
        checkpoint_manifest = {
            "schema_version": "1.0.0",
            "model": "OMEGA-X-UNIFIED",
            "scope": "L1_Neuromod",
            "checkpoint_state": "INITIALIZED_NOT_TRAINED",
            "pretrained": False,
            "trained": False,
            "training_dtype": "F32",
            "inference_dtype": "BF16",
            "root_seed": root_seed,
            "d_model": layout.d_model,
            "n_layers": layout.n_layers,
            "rank": layout.rank,
            "hidden_dim": layout.hidden_dim,
            "tensor_count": len(layout.tensors),
            "parameter_count": layout.total_parameters,
            "tensor_bytes": layout.total_bytes,
            "files": {
                "model.safetensors": {
                    "bytes": inspection["size_bytes"],
                    "sha256": inspection["sha256"],
                },
                "neuromod_layout.json": {"sha256": _sha256_file(layout_path)},
                "model.safetensors.index.json": {"sha256": _sha256_file(index_path)},
            },
        }
        _write_json(manifest_path, checkpoint_manifest)
        _fsync_directory(staging)

        # The exclusive lock serializes builders using this interface; rename publishes
        # the complete directory in one operation after all read-back gates pass.
        if destination.exists() or destination.is_symlink():
            raise L1BuildBlocked(f"output path appeared during build: {destination}")
        os.rename(staging, destination)
        staging = None
        _fsync_directory(parent)
        return {
            "status": "CHECKPOINT_VERIFIED_INITIALIZED_NOT_TRAINED",
            "output_dir": str(destination),
            "tensor_count": len(layout.tensors),
            "parameter_count": layout.total_parameters,
            "tensor_bytes": layout.total_bytes,
            "safetensors_bytes": inspection["size_bytes"],
            "safetensors_sha256": inspection["sha256"],
            "preflight": preflight,
        }
    except FileExistsError as exc:
        raise L1BuildBlocked(f"checkpoint build is locked or output already exists: {exc}") from exc
    finally:
        if staging is not None and staging.exists():
            shutil.rmtree(staging)
        if lock_fd is not None:
            os.close(lock_fd)
        if lock_created:
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=Path("configs/ox_ultra_tensor_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/l1_neuromod_initialized"))
    parser.add_argument("--root-seed", type=int, default=20261228)
    parser.add_argument("--reserve-mib", type=float, default=64.0)
    parser.add_argument("--block-elements", type=int, default=1_048_576)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--layout-only", action="store_true")
    parser.add_argument("--layout-output", type=Path, default=Path("configs/l1_neuromod_tensor_layout.json"))
    args = parser.parse_args()
    try:
        if not math.isfinite(args.reserve_mib) or args.reserve_mib < 0:
            raise L1BuildBlocked("--reserve-mib must be finite and non-negative")
        layout = load_l1_layout(args.manifest)
        if args.layout_only:
            from omega_x_weights.l1_layout import write_l1_layout
            write_l1_layout(layout, args.layout_output)
            print(json.dumps({
                "status": "LAYOUT_EXPORTED",
                "tensor_count": len(layout.tensors),
                "parameter_count": layout.total_parameters,
                "output": str(args.layout_output),
            }, indent=2))
            return 0
        reserve = int(args.reserve_mib * 1024 * 1024)
        parent = args.output_dir.expanduser().absolute().parent
        parent.mkdir(parents=True, exist_ok=True)
        preflight = disk_preflight(
            layout.total_bytes,
            shutil.disk_usage(parent).free,
            reserve,
        )
        if args.dry_run:
            print(json.dumps({
                "status": "PLAN_ONLY",
                "checkpoint_state": "INITIALIZED_NOT_TRAINED",
                "tensor_count": len(layout.tensors),
                "parameter_count": layout.total_parameters,
                "tensor_bytes": layout.total_bytes,
                "disk_preflight": preflight,
                "output_dir": str(args.output_dir),
            }, indent=2))
            return 0 if preflight["sufficient"] else 3
        result = build_checkpoint(
            layout,
            args.output_dir,
            root_seed=args.root_seed,
            reserve_bytes=reserve,
            block_elements=args.block_elements,
        )
    except (OSError, ValueError, L1BuildBlocked) as exc:
        parser.exit(2, f"BUILD_BLOCKED: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
