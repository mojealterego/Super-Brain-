#!/usr/bin/env python3
"""Fail-closed importer for the pinned OMEGA-X 0.2.0 source release."""
from __future__ import annotations

import argparse
import base64
import binascii
import hashlib
import io
import json
import os
import shutil
import stat
import tempfile
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath


@dataclass(frozen=True)
class ReleaseSpec:
    version: str
    sha256: str
    archive_size: int
    encoded_length: int
    chunk_size: int
    chunk_count: int
    file_count: int
    uncompressed_size: int
    package_path: str
    archive_path: str
    required_files: tuple[str, ...]

    @property
    def chunk_lengths(self) -> tuple[int, ...]:
        full, remainder = divmod(self.encoded_length, self.chunk_size)
        return (self.chunk_size,) * full + ((remainder,) if remainder else ())

    @property
    def ready_content(self) -> str:
        return (
            f"version={self.version}\n"
            f"sha256={self.sha256}\n"
            f"bytes={self.archive_size}\n"
            f"base64_chars={self.encoded_length}\n"
            f"chunk_size={self.chunk_size}\n"
            f"chunks={self.chunk_count}\n"
        )


SPEC = ReleaseSpec(
    "0.2.0",
    "cd4465d5f476675b0b2da1ec810da0e9081ef72292ec922cff43ad5237e32afd",
    74943, 99924, 4000, 25, 41, 246238,
    "packages/omega-x-weights-integration",
    "packages/releases/omega-x-weights-integration-0.2.0.zip",
    (
        "LICENSE", "README.md", "IMPLEMENTATION_REPORT_2026-12-24.md", "pyproject.toml",
        "configs/ox_ultra_l6e_policy.json", "configs/ox_ultra_tensor_manifest.json",
        "omega_x_tcb/__init__.py", "omega_x_tcb/errors.py", "omega_x_tcb/guard.py",
        "omega_x_tcb/ledger.py", "omega_x_weights/__init__.py", "omega_x_weights/cli.py",
        "omega_x_weights/manifest.py", "omega_x_weights/safetensors_stream.py",
        "tests/test_manifest.py", "tests/test_safetensors_stream.py",
    ),
)


class ReleaseImportError(RuntimeError):
    """The supplied release did not pass an integrity or safety gate."""


def _read_payload(payload_dir: Path, spec: ReleaseSpec) -> bytes:
    if not payload_dir.is_dir():
        raise ReleaseImportError("payload directory is missing")
    marker = payload_dir / "READY"
    if not marker.is_file():
        raise ReleaseImportError("READY marker is missing; import remains blocked")
    if marker.read_text(encoding="ascii") != spec.ready_content:
        raise ReleaseImportError("READY marker does not match the pinned release contract")

    names = [f"part-{index:03d}.b64" for index in range(1, spec.chunk_count + 1)]
    actual = sorted(path.name for path in payload_dir.glob("part-*.b64"))
    if actual != names or len(spec.chunk_lengths) != spec.chunk_count:
        raise ReleaseImportError("payload chunk inventory mismatch")

    alphabet = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/="
    chunks: list[bytes] = []
    for index, (name, expected_length) in enumerate(zip(names, spec.chunk_lengths), 1):
        content = (payload_dir / name).read_bytes()
        if len(content) != expected_length or any(byte not in alphabet for byte in content):
            raise ReleaseImportError(f"invalid chunk length or Base64 content: {name}")
        if b"=" in content and index != spec.chunk_count:
            raise ReleaseImportError(f"Base64 padding before final chunk: {name}")
        chunks.append(content)

    encoded = b"".join(chunks)
    if len(encoded) != spec.encoded_length:
        raise ReleaseImportError("concatenated Base64 length mismatch")
    try:
        archive = base64.b64decode(encoded, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ReleaseImportError(f"Base64 decoding failed: {exc}") from exc
    if len(archive) != spec.archive_size:
        raise ReleaseImportError("archive size mismatch")
    if hashlib.sha256(archive).hexdigest() != spec.sha256:
        raise ReleaseImportError("archive SHA-256 mismatch")
    return archive


def _validate_zip(archive: bytes, spec: ReleaseSpec) -> tuple[zipfile.ZipInfo, ...]:
    try:
        with zipfile.ZipFile(io.BytesIO(archive), "r") as bundle:
            entries = tuple(bundle.infolist())
    except zipfile.BadZipFile as exc:
        raise ReleaseImportError("invalid ZIP archive") from exc

    names = [entry.filename for entry in entries]
    if len(entries) != spec.file_count or len(names) != len(set(names)):
        raise ReleaseImportError("ZIP entry count or duplicate-path check failed")
    if sum(entry.file_size for entry in entries) != spec.uncompressed_size:
        raise ReleaseImportError("ZIP uncompressed size mismatch")
    if not set(spec.required_files).issubset(names):
        raise ReleaseImportError("ZIP is missing required source files")

    for entry in entries:
        name = entry.filename
        path = PurePosixPath(name)
        mode = stat.S_IFMT(entry.external_attr >> 16)
        if (
            not name or "\\" in name or path.is_absolute()
            or ".." in path.parts or "." in path.parts or ":" in path.parts[0]
            or entry.is_dir() or entry.flag_bits & 0x1
            or mode not in (0, stat.S_IFREG) or entry.file_size < 0
            or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
        ):
            raise ReleaseImportError(f"unsafe or unsupported ZIP entry: {name!r}")
    return entries


def import_release(payload_dir: Path, repo_root: Path, spec: ReleaseSpec = SPEC) -> dict[str, object]:
    payload_dir = payload_dir.resolve()
    repo_root = repo_root.resolve()
    package = repo_root / spec.package_path
    archive_path = repo_root / spec.archive_path
    checksum_path = archive_path.with_suffix(archive_path.suffix + ".SHA256")

    archive = _read_payload(payload_dir, spec)
    entries = _validate_zip(archive, spec)

    if package.exists() or archive_path.exists() or checksum_path.exists():
        checksum_ok = (
            checksum_path.is_file()
            and checksum_path.read_text(encoding="ascii") == f"{spec.sha256}  {archive_path.name}\n"
        )
        package_ok = package.is_dir() and all((package / name).is_file() for name in spec.required_files)
        archive_ok = archive_path.is_file() and hashlib.sha256(archive_path.read_bytes()).hexdigest() == spec.sha256
        if checksum_ok and package_ok and archive_ok:
            return {"status": "ALREADY_IMPORTED", "version": spec.version,
                    "sha256": spec.sha256, "file_count": len(entries)}
        raise ReleaseImportError("refusing to overwrite an existing or partial package")

    package.parent.mkdir(parents=True, exist_ok=True)
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".omega-x-release-", dir=package.parent))
    temporary_archive = archive_path.parent / f".{archive_path.name}.tmp"
    temporary_checksum = checksum_path.parent / f".{checksum_path.name}.tmp"
    package_published = archive_published = checksum_published = False
    try:
        with zipfile.ZipFile(io.BytesIO(archive), "r") as bundle:
            for entry in entries:
                relative = Path(*PurePosixPath(entry.filename).parts)
                target = (staging / relative).resolve()
                if not target.is_relative_to(staging.resolve()):
                    raise ReleaseImportError(f"ZIP path escaped staging: {entry.filename}")
                target.parent.mkdir(parents=True, exist_ok=True)
                with bundle.open(entry, "r") as source, target.open("xb") as destination:
                    shutil.copyfileobj(source, destination, length=1024 * 1024)
                if target.stat().st_size != entry.file_size:
                    raise ReleaseImportError(f"extracted file size mismatch: {entry.filename}")

        extracted_files = [path for path in staging.rglob("*") if path.is_file()]
        if len(extracted_files) != spec.file_count:
            raise ReleaseImportError("extracted ZIP file count mismatch")
        if not all((staging / name).is_file() for name in spec.required_files):
            raise ReleaseImportError("extracted package is missing required files")

        with temporary_archive.open("xb") as stream:
            stream.write(archive)
            stream.flush()
            os.fsync(stream.fileno())
        with temporary_checksum.open("x", encoding="ascii", newline="\n") as stream:
            stream.write(f"{spec.sha256}  {archive_path.name}\n")
            stream.flush()
            os.fsync(stream.fileno())

        os.replace(staging, package)
        package_published = True
        os.replace(temporary_archive, archive_path)
        archive_published = True
        os.replace(temporary_checksum, checksum_path)
        checksum_published = True
        return {"status": "IMPORTED", "version": spec.version, "sha256": spec.sha256,
                "archive_bytes": len(archive), "file_count": len(extracted_files),
                "package": str(package.relative_to(repo_root)),
                "archive": str(archive_path.relative_to(repo_root))}
    except Exception:
        if checksum_published and checksum_path.exists():
            checksum_path.unlink()
        if archive_published and archive_path.exists():
            archive_path.unlink()
        if package_published and package.exists():
            shutil.rmtree(package)
        if temporary_archive.exists():
            temporary_archive.unlink()
        if temporary_checksum.exists():
            temporary_checksum.unlink()
        raise
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--payload-dir", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    try:
        result = import_release(args.payload_dir, args.repo_root)
    except (OSError, ReleaseImportError) as exc:
        parser.exit(2, f"IMPORT_BLOCKED: {exc}\n")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
