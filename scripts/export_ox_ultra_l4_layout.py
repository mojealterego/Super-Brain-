from __future__ import annotations

import argparse
import json
from pathlib import Path

from omega_x_weights.l4_layout import L4Topology, load_layout, write_layout


def main() -> int:
    parser = argparse.ArgumentParser(description="Export exact OX-Ultra L4 tensor map.")
    parser.add_argument("--manifest", type=Path, default=Path("configs/ox_ultra_tensor_manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("configs/ox_ultra_l4_tensor_layout.json"))
    parser.add_argument("--rich-club-shared", type=int, default=4)
    parser.add_argument("--fpn-experts", type=int, default=18)
    parser.add_argument("--dmn-experts", type=int, default=18)
    parser.add_argument("--peripheral-experts", type=int, default=24)
    args = parser.parse_args()
    topology = L4Topology(
        args.rich_club_shared, args.fpn_experts, args.dmn_experts, args.peripheral_experts
    )
    layout = load_layout(args.manifest, topology)
    write_layout(layout, args.output)
    print(json.dumps({
        "status": "LAYOUT_EXPORTED",
        "checkpoint_state": "LAYOUT_ONLY_NO_TRAINED_WEIGHTS",
        "output": str(args.output),
        "tensor_count": len(layout.tensors),
        "hidden_dim": layout.hidden_dim,
        "parameter_count": layout.total_parameters,
        "raw_initialization_gib": round(layout.total_bytes / (1024 ** 3), 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
