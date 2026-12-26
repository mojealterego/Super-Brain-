"""Atomic streaming writer for the standard Safetensors format."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
from typing import Iterable, Mapping

from .initialization import iter_tensor_bytes
from .l4_layout import TensorSpec


class SafetensorsWriteError(RuntimeError):
    """A Safetensors shard could not be safely published."""


def write_safetensors(
    path: str | Path,
    tensors: Iterable[TensorSpec],
    root_seed: int,
    metadata: Mapping[str, str] | None = None,
    block_elements: int = 1_048_576,
) -> dict[str, object]:
    specs = tuple(tensors)
    if not specs:
        raise SafetensorsWriteError("refusing to write an empty Safetensors shard")
    names = [spec.name for spec in specs]
    if len(names) != len(set(names)) or "__metadata__" in names:
        raise SafetensorsWriteError("duplicate or reserved tensor name")
    if metadata is not None and any(
        not isinstance(key, str) or not isinstance(value, str)
        for key, value in metadata.items()
    ):
        raise SafetensorsWriteError("Safetensors metadata keys and values must be strings")

    header: dict[str, object] = {}
    offset = 0
    for spec in specs:
        if spec.dtype not in {"BF16", "F32"}:
            raise SafetensorsWriteError(f"{spec.name}: unsupported dtype {spec.dtype}")
        byte_count = spec.numel * {"BF16": 2, "F32": 4}[spec.dtype]
        header[spec.name] = {
            "dtype": spec.dtype,
            "shape": list(spec.shape),
            "data_offsets": [offset, offset + byte_count],
        }
        offset += byte_count
    if metadata:
        header["__metadata__"] = dict(metadata)

    encoded = json.dumps(header, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    encoded += b" " * ((-len(encoded)) % 8)
    prefix = struct.pack("<Q", len(encoded)) + encoded
    destination = Path(path).absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"refusing to overwrite existing shard: {destination}")

    fd, temporary = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    digest = hashlib.sha256()
    written_data = 0
    published = False
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(prefix)
            digest.update(prefix)
            for spec in specs:
                expected = spec.numel * {"BF16": 2, "F32": 4}[spec.dtype]
                actual = 0
                for block in iter_tensor_bytes(spec, root_seed, block_elements):
                    stream.write(block)
                    digest.update(block)
                    actual += len(block)
                if actual != expected:
                    raise SafetensorsWriteError(
                        f"{spec.name}: wrote {actual} bytes, expected {expected}"
                    )
                written_data += actual
            stream.flush()
            os.fsync(stream.fileno())

        # Hard-link publication is atomic and refuses to replace a concurrent file.
        os.link(temporary, destination)
        published = True
        os.unlink(temporary)
        if hasattr(os, "O_DIRECTORY"):
            directory_fd = os.open(destination.parent, os.O_RDONLY | os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
    except Exception:
        if published:
            try:
                destination.unlink()
            except FileNotFoundError:
                pass
        try:
            os.unlink(temporary)
        except FileNotFoundError:
            pass
        raise

    return {
        "path": str(destination),
        "sha256": digest.hexdigest(),
        "bytes": len(prefix) + written_data,
        "tensor_count": len(specs),
        "parameter_count": sum(spec.numel for spec in specs),
        "status": "INITIALIZED_NOT_TRAINED",
    }
