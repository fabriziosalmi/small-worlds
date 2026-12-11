#!/usr/bin/env python3
"""Auto-generate semantic anchor tokens for each definition.

Anchors are structural special tokens derived from metadata, not content.
They provide the model with gratis semantic signals as training prefixes.

Inspired by anchors.md: emoji as "pre-linguistic semantic anchors" →
here we use text-based special tokens instead of emoji.

Anchor taxonomy:
  <CAT>        Category    e.g. <PHY>, <BIO>, <MAT>
  <DISC:x>     Discipline  e.g. <DISC:mechanics>, <DISC:genetics>
  <ERA:x>      Era         e.g. <ERA:origins>, <ERA:contemporary>
  <L1>..<L5>   Level       difficulty/depth
  <DEPTH:n>    DAG depth   how deep in the prerequisite chain
  <ROOT>       No prereqs  foundational axiom
  <LEAF>       Never referenced by others
  <HUB>        Referenced by 5+ others
  <HAS_AUTHOR> Has a named author
  <HAS_SOURCE> Has a named source work
  <CROSS>      Prerequisites span 2+ categories
"""

import json
import glob
import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"


def load_all():
    defs = []
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        for line in open(fpath, "r", encoding="utf-8"):
            if line.strip():
                defs.append(json.loads(line.strip()))
    return defs


def compute_anchors(defs):
    """Compute anchors for all definitions."""
    id_map = {d["id"]: d for d in defs}

    # Pre-compute: reference counts (who is prereq'd by whom)
    ref_counts = Counter()
    for d in defs:
        for p in d["prerequisites"]:
            ref_counts[p] += 1

    # Pre-compute: DAG depth
    depth_cache = {}
    def dag_depth(did):
        if did in depth_cache:
            return depth_cache[did]
        d = id_map.get(did)
        if not d or not d["prerequisites"]:
            depth_cache[did] = 0
            return 0
        depth_cache[did] = 1 + max(
            dag_depth(p) for p in d["prerequisites"] if p in id_map
        )
        return depth_cache[did]

    for d in defs:
        dag_depth(d["id"])

    # Referenced set
    referenced = set(p for d in defs for p in d["prerequisites"])

    results = {}
    for d in defs:
        anchors = []

        # Category anchor
        anchors.append(f"<{d['category']}>")

        # Discipline anchor (normalized)
        disc = d["discipline"].replace(" ", "_").upper()
        anchors.append(f"<DISC:{disc}>")

        # Era anchor
        anchors.append(f"<ERA:{d['era'].upper()}>")

        # Level anchor
        anchors.append(f"<L{d['level']}>")

        # DAG depth bucket: 0, 1-5, 6-15, 16+
        depth = depth_cache.get(d["id"], 0)
        if depth == 0:
            anchors.append("<DEPTH:0>")
        elif depth <= 5:
            anchors.append("<DEPTH:SHALLOW>")
        elif depth <= 15:
            anchors.append("<DEPTH:MID>")
        else:
            anchors.append("<DEPTH:DEEP>")

        # Structural role
        if not d["prerequisites"]:
            anchors.append("<ROOT>")
        if d["id"] not in referenced:
            anchors.append("<LEAF>")
        if ref_counts.get(d["id"], 0) >= 5:
            anchors.append("<HUB>")

        # Attribution
        if d.get("author"):
            anchors.append("<HAS_AUTHOR>")
        if d.get("source_work"):
            anchors.append("<HAS_SOURCE>")

        # Cross-category prerequisites
        prereq_cats = set(
            id_map[p]["category"] for p in d["prerequisites"]
            if p in id_map
        )
        if len(prereq_cats) >= 2:
            anchors.append("<CROSS>")

        results[d["id"]] = anchors

    return results


def main():
    defs = load_all()
    anchors_map = compute_anchors(defs)

    # Inject anchors into seed files
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        updated = []
        for line in open(fpath, "r", encoding="utf-8"):
            if not line.strip():
                continue
            d = json.loads(line.strip())
            d["anchors"] = anchors_map.get(d["id"], [])
            updated.append(d)
        with open(fpath, "w", encoding="utf-8") as f:
            for d in updated:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    # Stats
    all_anchors = Counter()
    for anchors in anchors_map.values():
        for a in anchors:
            all_anchors[a] += 1

    print(f"✓ Generated anchors for {len(anchors_map)} definitions")
    print(f"  Unique anchor tokens: {len(all_anchors)}")
    print(f"  Avg anchors/def: {sum(len(v) for v in anchors_map.values()) / len(anchors_map):.1f}")
    print(f"\n  Top 20 anchors:")
    for anchor, cnt in all_anchors.most_common(20):
        print(f"    {anchor:25s} {cnt:4d}")


if __name__ == "__main__":
    main()
