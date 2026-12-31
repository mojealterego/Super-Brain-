#!/usr/bin/env python3
"""Deterministic local verification harness for Super-Brain.

This replaces remote CI as an engineering verification path. It never mutates
source files and writes a report only when the requested output does not exist.
"""
from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any


def run_step(name: str, argv: list[str], root: Path) -> dict[str, Any]:
    started = time.monotonic()
    process = subprocess.run(
        argv,
        cwd=root,
        text=True,
        capture_output=True,
        check=False,
    )
    return {
        "name": name,
        "argv": argv,
        "returncode": process.returncode,
        "duration_seconds": round(time.monotonic() - started, 3),
        "stdout": process.stdout,
        "stderr": process.stderr,
        "status": "PASS" if process.returncode == 0 else "FAIL",
    }


def git_value(root: Path, argv: list[str]) -> str | None:
    try:
        process = subprocess.run(
            ["git", *argv],
            cwd=root,
            text=True,
            capture_output=True,
            check=False,
        )
    except OSError:
        return None
    return process.stdout.strip() if process.returncode == 0 else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root / "pyproject.toml").is_file():
        raise SystemExit(f"Not a Super-Brain checkout: {root}")

    coverage_available = shutil.which("coverage") is not None
    steps: list[dict[str, Any]] = [
        run_step(
            "compile",
            [sys.executable, "-m", "compileall", "-q", "src", "tests"],
            root,
        )
    ]
    if coverage_available:
        steps.append(run_step("coverage_erase", ["coverage", "erase"], root))
        steps.append(
            run_step(
                "pytest_with_branch_coverage",
                ["coverage", "run", "--branch", "-m", "pytest"],
                root,
            )
        )
        steps.append(
            run_step(
                "coverage_report",
                ["coverage", "report", "--format=total"],
                root,
            )
        )
    else:
        steps.append(
            {
                "name": "coverage_dependency",
                "argv": ["coverage"],
                "returncode": 127,
                "duration_seconds": 0.0,
                "stdout": "",
                "stderr": "coverage executable is not installed",
                "status": "FAIL",
            }
        )

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "status": "PASS" if all(step["status"] == "PASS" for step in steps) else "FAIL",
        "repository": "mojealterego/Super-Brain-",
        "branch": git_value(root, ["branch", "--show-current"]),
        "commit": git_value(root, ["rev-parse", "HEAD"]),
        "working_tree": git_value(root, ["status", "--porcelain"]),
        "python": sys.version,
        "platform": platform.platform(),
        "steps": steps,
    }

    if args.output is not None:
        output = args.output.resolve()
        if output.exists():
            raise SystemExit(f"Refusing to overwrite verification report: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    print(json.dumps({
        "status": report["status"],
        "commit": report["commit"],
        "steps": [
            {"name": step["name"], "status": step["status"], "returncode": step["returncode"]}
            for step in steps
        ],
    }, ensure_ascii=False))
    return 0 if report["status"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
