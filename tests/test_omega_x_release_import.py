from __future__ import annotations

import base64
import hashlib
import io
import stat
import zipfile
from dataclasses import replace
from pathlib import Path

import pytest

from scripts.omega_x_release_import import ReleaseImportError, ReleaseSpec, import_release


def make_zip(entries: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for name, value in entries.items():
            bundle.writestr(name, value)
    return buffer.getvalue()


def make_spec(archive: bytes, required: tuple[str, ...], chunk_size: int = 64) -> ReleaseSpec:
    encoded_length = len(base64.b64encode(archive))
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        info = tuple(bundle.infolist())
        uncompressed = sum(item.file_size for item in info)
    chunks = (encoded_length + chunk_size - 1) // chunk_size
    return ReleaseSpec("test", hashlib.sha256(archive).hexdigest(), len(archive), encoded_length,
                       chunk_size, chunks, len(info), uncompressed,
                       "packages/test-package", "packages/releases/test.zip", required)


def stage_payload(folder: Path, archive: bytes, spec: ReleaseSpec) -> None:
    folder.mkdir()
    encoded = base64.b64encode(archive).decode("ascii")
    (folder / "READY").write_text(spec.ready_content, encoding="ascii")
    for index in range(spec.chunk_count):
        start = index * spec.chunk_size
        (folder / f"part-{index + 1:03d}.b64").write_text(encoded[start:start + spec.chunk_size], encoding="ascii")


def test_valid_import_and_idempotent_replay(tmp_path: Path) -> None:
    files = {"LICENSE": b"license", "README.md": b"readme", "pyproject.toml": b"[project]",
             "omega_x_weights/cli.py": b"def main(): pass\n"}
    archive = make_zip(files)
    spec = make_spec(archive, ("LICENSE", "README.md", "pyproject.toml"))
    payload, root = tmp_path / "payload", tmp_path / "repo"
    stage_payload(payload, archive, spec)
    first = import_release(payload, root, spec)
    assert first["status"] == "IMPORTED"
    assert (root / spec.package_path / "omega_x_weights/cli.py").read_bytes() == files["omega_x_weights/cli.py"]
    assert hashlib.sha256((root / spec.archive_path).read_bytes()).hexdigest() == spec.sha256
    assert import_release(payload, root, spec)["status"] == "ALREADY_IMPORTED"


def test_rejects_missing_ready(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("README.md",))
    payload = tmp_path / "payload"
    payload.mkdir()
    with pytest.raises(ReleaseImportError, match="READY"):
        import_release(payload, tmp_path / "repo", spec)


def test_rejects_wrong_ready_manifest(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("README.md",))
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    (payload / "READY").write_text("version=wrong\n", encoding="ascii")
    with pytest.raises(ReleaseImportError, match="READY marker"):
        import_release(payload, tmp_path / "repo", spec)


def test_rejects_invalid_chunk_length(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("README.md",))
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    (payload / "part-001.b64").write_text("short", encoding="ascii")
    with pytest.raises(ReleaseImportError, match="chunk length"):
        import_release(payload, tmp_path / "repo", spec)


def test_rejects_extra_chunk(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("README.md",))
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    (payload / "part-999.b64").write_text("AAAA", encoding="ascii")
    with pytest.raises(ReleaseImportError, match="inventory"):
        import_release(payload, tmp_path / "repo", spec)


def test_rejects_archive_digest_mismatch(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("README.md",))
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    wrong = replace(spec, sha256="0" * 64)
    (payload / "READY").write_text(wrong.ready_content, encoding="ascii")
    with pytest.raises(ReleaseImportError, match="SHA-256"):
        import_release(payload, tmp_path / "repo", wrong)


@pytest.mark.parametrize("bad_name", ["../escape.txt", "/absolute.txt", "safe\\..\\escape.txt"])
def test_rejects_unsafe_zip_paths(tmp_path: Path, bad_name: str) -> None:
    archive = make_zip({bad_name: b"bad"})
    spec = make_spec(archive, ())
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    with pytest.raises(ReleaseImportError, match="unsafe or unsupported"):
        import_release(payload, tmp_path / "repo", spec)


def test_rejects_symlink_entry(tmp_path: Path) -> None:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        info = zipfile.ZipInfo("link")
        info.external_attr = (stat.S_IFLNK | 0o777) << 16
        bundle.writestr(info, "target")
    archive = buffer.getvalue()
    spec = make_spec(archive, ())
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    with pytest.raises(ReleaseImportError, match="unsafe or unsupported"):
        import_release(payload, tmp_path / "repo", spec)


def test_refuses_partial_existing_target(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("README.md",))
    payload, root = tmp_path / "payload", tmp_path / "repo"
    stage_payload(payload, archive, spec)
    (root / spec.package_path).mkdir(parents=True)
    with pytest.raises(ReleaseImportError, match="refusing to overwrite"):
        import_release(payload, root, spec)


def test_rejects_missing_required_file(tmp_path: Path) -> None:
    archive = make_zip({"README.md": b"x"})
    spec = make_spec(archive, ("pyproject.toml",))
    payload = tmp_path / "payload"
    stage_payload(payload, archive, spec)
    with pytest.raises(ReleaseImportError, match="missing required source"):
        import_release(payload, tmp_path / "repo", spec)
