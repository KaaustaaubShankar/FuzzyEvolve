"""Small visualizer for fuzzy tree configs.

Usage examples:
  python visualize_fuzzy_tree.py --config tree_config.json
  python visualize_fuzzy_tree.py --config tree_config.json --save-mermaid tree.mmd
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def load_config(path: Path) -> Dict:
    """Load a tree config from JSON."""
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")

    with path.open("r", encoding="utf-8") as f:
        cfg = json.load(f)

    if "nodes" not in cfg or not isinstance(cfg["nodes"], list):
        raise ValueError("Config must contain a 'nodes' list.")

    return cfg


def validate_config(cfg: Dict) -> Tuple[Dict[str, Dict], Dict[int, List[str]]]:
    """Basic validation and indexing helpers."""
    node_by_id: Dict[str, Dict] = {}
    layer_map: Dict[int, List[str]] = defaultdict(list)

    for node in cfg["nodes"]:
        node_id = node.get("node_id")
        layer = node.get("layer")

        if not node_id:
            raise ValueError("Every node must define 'node_id'.")
        if node_id in node_by_id:
            raise ValueError(f"Duplicate node_id found: {node_id}")
        if layer is None:
            raise ValueError(f"Node '{node_id}' missing 'layer'.")

        node_by_id[node_id] = node
        layer_map[int(layer)].append(node_id)

    return node_by_id, layer_map


def summarize_tree(cfg: Dict, node_by_id: Dict[str, Dict], layer_map: Dict[int, List[str]]) -> str:
    """Create a text summary with layer-by-layer details."""
    lines: List[str] = []

    tree_id = cfg.get("tree_id", "<unknown>")
    lines.append(f"Tree ID: {tree_id}")
    lines.append(f"Total nodes: {len(node_by_id)}")
    lines.append(f"Layers: {sorted(layer_map.keys())}")
    lines.append("")

    for layer in sorted(layer_map.keys()):
        lines.append(f"Layer {layer}")
        for node_id in layer_map[layer]:
            node = node_by_id[node_id]
            order = node.get("tsk_config", {}).get("order", "?")
            inputs = node.get("input_mapping", [])
            input_desc = ", ".join(f"{m.get('source')}[{m.get('num_mf')}]" for m in inputs)
            declared_rules = node.get("rule_base_meta", {}).get("total_rules", "?")

            computed_rules = 1
            for m in inputs:
                computed_rules *= int(m.get("num_mf", 1))

            rule_check = "ok" if declared_rules == computed_rules else f"mismatch (declared={declared_rules}, computed={computed_rules})"
            lines.append(
                f"  - {node_id}: order={order}, inputs=({input_desc}), rules={rule_check}"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def to_mermaid(cfg: Dict, node_by_id: Dict[str, Dict]) -> str:
    """Render config into Mermaid flowchart syntax."""
    lines: List[str] = ["flowchart TD"]

    # Collect raw sources (inputs not present as node ids)
    raw_sources = set()
    for node in cfg["nodes"]:
        for mapping in node.get("input_mapping", []):
            source = mapping.get("source")
            if source and source not in node_by_id:
                raw_sources.add(source)

    for raw in sorted(raw_sources):
        lines.append(f"  raw_{sanitize(raw)}([\"{escape_label(raw)}\"]) ")

    for node in cfg["nodes"]:
        node_id = node["node_id"]
        layer = node.get("layer", "?")
        order = node.get("tsk_config", {}).get("order", "?")
        lines.append(
            f"  {sanitize(node_id)}[\"{escape_label(node_id)}\\nL{layer} | TSK-{order}\"]"
        )

    for node in cfg["nodes"]:
        target = sanitize(node["node_id"])
        for mapping in node.get("input_mapping", []):
            source = mapping.get("source")
            num_mf = mapping.get("num_mf", "?")
            if source in node_by_id:
                src = sanitize(source)
            else:
                src = f"raw_{sanitize(source)}"
            lines.append(f"  {src} -->|mf={num_mf}| {target}")

    return "\n".join(lines) + "\n"


def sanitize(name: str) -> str:
    """Make a Mermaid-safe node identifier."""
    return "".join(ch if ch.isalnum() else "_" for ch in str(name))


def escape_label(name: str) -> str:
    """Escape label text for Mermaid."""
    return str(name).replace('"', "\\\"")


def main() -> None:
    parser = argparse.ArgumentParser(description="Visualize a fuzzy tree config.")
    parser.add_argument(
        "--config",
        required=True,
        type=str,
        help="Path to JSON config file",
    )
    parser.add_argument(
        "--save-mermaid",
        type=str,
        default="",
        help="Optional output path to save Mermaid graph (.mmd)",
    )

    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    node_by_id, layer_map = validate_config(cfg)

    print(summarize_tree(cfg, node_by_id, layer_map))

    mermaid = to_mermaid(cfg, node_by_id)
    print("Mermaid graph:\n")
    print(mermaid)

    if args.save_mermaid:
        out_path = Path(args.save_mermaid)
        out_path.write_text(mermaid, encoding="utf-8")
        print(f"Saved Mermaid graph to: {out_path}")


if __name__ == "__main__":
    main()
