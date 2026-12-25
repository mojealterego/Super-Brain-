"""Command line entry point."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .manifest import ManifestError, load_manifest
from .safetensors import CheckpointError, inspect_checkpoint


def main() -> int:
    parser = argparse.ArgumentParser(prog="super-brain-omega")
    sub = parser.add_subparsers(dest="command", required=True)
    manifest = sub.add_parser("validate-manifest")
    manifest.add_argument("path", type=Path)
    inspect = sub.add_parser("inspect-checkpoint")
    inspect.add_argument("root", type=Path)
    inspect.add_argument("shards", nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "validate-manifest":
            data = load_manifest(args.path)
            print(json.dumps({"status": "PASS", "module_count": len(data["modules"])}, indent=2))
        else:
            result = inspect_checkpoint(args.root, args.shards)
            print(json.dumps(result, indent=2))
        return 0
    except (ManifestError, CheckpointError, OSError) as exc:
        print(json.dumps({"status": "FAIL", "error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
