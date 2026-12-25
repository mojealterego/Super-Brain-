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
        data = json.loads(Path(path).read_text(encoding="utf-8"))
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
    if data.get("schema_version") not in (1, "1.0.0"):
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
        params = _integer(module.get("parameters"), f"{name}.parameters")
        active_params = _integer(module.get("active_parameters"), f"{name}.active_parameters")
        if active_params > params:
            raise ManifestError(f"{name}.active_parameters exceeds parameters")
        total += params
        active += active_params
    if total != EXPECTED_TOTAL_PARAMETERS:
        raise ManifestError(f"parameter total mismatch: {total}")
    if active != EXPECTED_ACTIVE_PARAMETERS:
        raise ManifestError(f"active parameter total mismatch: {active}")
    totals = data.get("totals")
    if not isinstance(totals, dict):
        raise ManifestError("totals object is required")
    if _integer(totals.get("parameters"), "totals.parameters") != total:
        raise ManifestError("totals.parameters disagrees with module sum")
    if _integer(totals.get("active_parameters"), "totals.active_parameters") != active:
        raise ManifestError("totals.active_parameters disagrees with module sum")
    if _integer(totals.get("module_count"), "totals.module_count") != len(modules):
        raise ManifestError("totals.module_count mismatch")
    model = data.get("model")
    if not isinstance(model, dict) or model.get("d_model") != 4096 or model.get("layers") != 48:
        raise ManifestError("OX-Ultra model dimensions mismatch")
    policy = data.get("precision_policy")
    if not isinstance(policy, dict) or policy.get("tq2_0_on_dale") is not False:
        raise ManifestError("TQ2_0 must be explicitly forbidden on Dale-signed tensors")
    l6e = data.get("l6e")
    if not isinstance(l6e, dict) or l6e.get("cone_rank") != 5 or l6e.get("critical_subspace_dimensions") != 4:
        raise ManifestError("L6E protected-subspace contract mismatch")
    for section_name, section in (("totals", totals), ("model", model), ("precision_policy", policy), ("l6e", l6e)):
        for key, value in section.items():
            if isinstance(value, float) and not math.isfinite(value):
                raise ManifestError(f"{section_name}.{key} must be finite")
