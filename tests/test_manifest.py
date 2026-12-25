import pytest

from omega_x_weights.manifest import (
    EXPECTED_ACTIVE_PARAMETERS,
    EXPECTED_TOTAL_PARAMETERS,
    ManifestError,
    validate_manifest,
)


def valid_manifest():
    modules = []
    total_left = EXPECTED_TOTAL_PARAMETERS
    active_left = EXPECTED_ACTIVE_PARAMETERS
    for i in range(20):
        count = total_left if i == 19 else EXPECTED_TOTAL_PARAMETERS // 20
        active = active_left if i == 19 else EXPECTED_ACTIVE_PARAMETERS // 20
        total_left -= count
        active_left -= active
        modules.append({"name": f"module-{i}", "parameters": count, "active_parameters": active})
    return {
        "schema_version": "1.0.0",
        "model": {"d_model": 4096, "layers": 48},
        "totals": {"parameters": EXPECTED_TOTAL_PARAMETERS, "active_parameters": EXPECTED_ACTIVE_PARAMETERS, "module_count": 20},
        "precision_policy": {"tq2_0_on_dale": False},
        "l6e": {"cone_rank": 5, "critical_subspace_dimensions": 4},
        "modules": modules,
    }


def test_accepts_exact_contract():
    validate_manifest(valid_manifest())


def test_rejects_wrong_module_count():
    data = valid_manifest()
    data["modules"].pop()
    with pytest.raises(ManifestError):
        validate_manifest(data)


def test_rejects_total_mismatch():
    data = valid_manifest()
    data["modules"][0]["parameters"] += 1
    with pytest.raises(ManifestError):
        validate_manifest(data)


def test_rejects_boolean_as_integer():
    data = valid_manifest()
    data["modules"][0]["parameters"] = True
    with pytest.raises(ManifestError):
        validate_manifest(data)


def test_rejects_duplicate_names():
    data = valid_manifest()
    data["modules"][1]["name"] = data["modules"][0]["name"]
    with pytest.raises(ManifestError):
        validate_manifest(data)


def test_rejects_tq2_on_dale():
    data = valid_manifest()
    data["precision_policy"]["tq2_0_on_dale"] = True
    with pytest.raises(ManifestError):
        validate_manifest(data)


def test_rejects_incorrect_l6e_dimensions():
    data = valid_manifest()
    data["l6e"]["critical_subspace_dimensions"] = 5
    with pytest.raises(ManifestError):
        validate_manifest(data)
