#!/usr/bin/env python3
"""Export the prerequisite DAG in multiple formats."""

import json
import os
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
OUT_DIR = ROOT / "data" / "graph"

CATEGORY_COLORS = {
    "PHY": "#4a90d9", "MAT": "#7b68ee", "CHE": "#e67e22", "BIO": "#27ae60",
    "GEO": "#8b4513", "AST": "#1a1a2e", "MED": "#e74c3c", "INF": "#2ecc71",
    "ING": "#95a5a6", "FIL": "#9b59b6", "SOC": "#f39c12", "STO": "#d4a574",
    "ART": "#e91e63", "LET": "#ff7043", "MUS": "#00bcd4",
}


def load_all():
    defs = []
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        for line in open(fpath, "r", encoding="utf-8"):
            if line.strip():
                defs.append(json.loads(line.strip()))
    return defs


def concept_title(d):
    return d.get("concept") or d.get("concept_it") or d.get("id", "?")


def export_dot(defs, path):
    """Export as Graphviz DOT format."""
    with open(path, "w", encoding="utf-8") as f:
        f.write("digraph SmallWorlds {\n")
        f.write("  rankdir=LR;\n")
        f.write("  node [shape=box, style=filled, fontsize=9];\n")
        f.write("  edge [color=\"#666666\", arrowsize=0.6];\n\n")
        for d in defs:
            color = CATEGORY_COLORS.get(d["category"], "#cccccc")
            label = d["id"] + "\\n" + concept_title(d)[:30].replace('"', "'")
            f.write(f'  "{d["id"]}" [label="{label}", fillcolor="{color}", fontcolor="white"];\n')
        f.write("\n")
        for d in defs:
            for prereq in d["prerequisites"]:
                f.write(f'  "{prereq}" -> "{d["id"]}";\n')
        f.write("}\n")


def export_adjacency(defs, path):
    """Export as JSON adjacency list."""
    adj = {}
    for d in defs:
        adj[d["id"]] = {
            "concept": concept_title(d),
            "category": d["category"],
            "era": d["era"],
            "year": d["year"],
            "prerequisites": d["prerequisites"],
            "dependents": [],
        }
    for d in defs:
        for prereq in d["prerequisites"]:
            if prereq in adj:
                adj[prereq]["dependents"].append(d["id"])
    with open(path, "w", encoding="utf-8") as f:
        json.dump(adj, f, indent=2, ensure_ascii=False)


def compute_stats(defs):
    """Compute graph statistics."""
    id_map = {d["id"]: d for d in defs}
    referenced = set(p for d in defs for p in d["prerequisites"])
    all_ids = set(d["id"] for d in defs)

    # Depth calculation
    depth_cache = {}
    def get_depth(did):
        if did in depth_cache:
            return depth_cache[did]
        d = id_map.get(did)
        if not d or not d["prerequisites"]:
            depth_cache[did] = 0
            return 0
        depth = 1 + max(get_depth(p) for p in d["prerequisites"] if p in id_map)
        depth_cache[did] = depth
        return depth
    for d in defs:
        get_depth(d["id"])

    # Hub nodes (most referenced)
    ref_counts = defaultdict(int)
    for d in defs:
        for p in d["prerequisites"]:
            ref_counts[p] += 1

    return {
        "total_nodes": len(defs),
        "total_edges": sum(len(d["prerequisites"]) for d in defs),
        "orphans": len(all_ids - referenced),
        "roots": len([d for d in defs if not d["prerequisites"]]),
        "max_depth": max(depth_cache.values()) if depth_cache else 0,
        "avg_depth": sum(depth_cache.values()) / len(depth_cache) if depth_cache else 0,
        "top_hubs": sorted(ref_counts.items(), key=lambda x: -x[1])[:10],
    }


def main():
    defs = load_all()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    dot_path = OUT_DIR / "prerequisites.dot"
    adj_path = OUT_DIR / "adjacency.json"
    stats_path = OUT_DIR / "graph_stats.json"

    print("▸ Exporting DOT format...")
    export_dot(defs, dot_path)
    print(f"  → {dot_path}")

    print("▸ Exporting adjacency list...")
    export_adjacency(defs, adj_path)
    print(f"  → {adj_path}")

    print("▸ Computing graph statistics...")
    stats = compute_stats(defs)
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"  → {stats_path}")

    print(f"\n  Nodes: {stats['total_nodes']}")
    print(f"  Edges: {stats['total_edges']}")
    print(f"  Roots (no prereqs): {stats['roots']}")
    print(f"  Orphans (no dependents): {stats['orphans']}")
    print(f"  Max depth: {stats['max_depth']}")
    print(f"  Avg depth: {stats['avg_depth']:.1f}")
    print(f"\n  Top 5 hub nodes:")
    for nid, cnt in stats["top_hubs"][:5]:
        d = next((d for d in defs if d["id"] == nid), None)
        name = concept_title(d)[:40] if d else "?"
        print(f"    {nid:10s} ({cnt:2d} refs) - {name}")

    print(f"\n  To render: dot -Tsvg {dot_path} -o {OUT_DIR / 'prerequisites.svg'}")


if __name__ == "__main__":
    main()
