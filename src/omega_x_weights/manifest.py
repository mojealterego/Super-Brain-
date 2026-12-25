"""Strict OX-Ultra manifest validation; no model weights are bundled here."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

EXPECTED_TOTAL_PARAMETERS = 240_840_618_962
EXPECTED_ACTIVE_PARAMETERS = 44_624_169_094


class ManifestError(ValueError):
    """Raised when an OMEGA-X manifest is incomplete or inconsistent."""


def load_manifest(path: str | Path) -> dict[str, Any]:
    try:
        raw = Path(path).read_text(encoding="utf-8")
        data = json.loads(raw)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ManifestError(f"cannot read manifest: {exc}") from exc
    validate_manifest(data)
    return data


def _integer(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ManifestError(f"{field} must be a non-negative integer")
    return value


def validate_manifest(data: dict[str, Any]) -> None:
    if not isinstance(data, dict):
        raise ManifestError("manifest root must be an object")
    if data.get("schema_version") != 1:
        raise ManifestError("unsupported schema_version")
    modules = data.get("modules")
    if not isinstance(modules, list) or len(modules) != 20:
        raise ManifestError("exactly 20 modules are required")
    names: set[str] = set()
    total = active = 0
    for index, module in enumerate(modules):
        if not isinstance(module, dict):
            raise ManifestError(f"modules[{index}] must be an object")
        name = module.get("name")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ManifestError(f"modules[{index}].name is empty or duplicated")
        names.add(name)
        total += _integer(module.get("parameters"), f"{name}.parameters")
        active += _integer(module.get("active_parameters"), f"{name}.active_parameters")
    if total != EXPECTED_TOTAL_PARAMETERS:
        raise ManifestError(f"parameter total mismatch: {total}")
    if active != EXPECTED_ACTIVE_PARAMETERS:
        raise ManifestError(f"active parameter total mismatch: {active}")
    if active > total:
        raise ManifestError("active parameters exceed total parameters")
    precision = data.get("precision")
    if not isinstance(precision, dict):
        raise ManifestError("precision policy is required")
    for key in ("storage", "compute"):
        value = precision.get(key)
        if value not in ("BF16", "FP16", "FP32"):
            raise ManifestError(f"precision.{key} is unsupported")
    metadata = data.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ManifestError("metadata must be an object")
    for key, value in metadata.items():
        if isinstance(value, float) and not math.isfinite(value):
            raise ManifestError(f"metadata.{key} must be finite")
