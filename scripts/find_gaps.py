#!/usr/bin/env python3
"""Automated gap detection for Small Worlds dataset."""

import json
import glob
import os
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"

VALID_ERAS = [
    "origins", "ancient_civ", "classical", "medieval",
    "renaissance", "scientific_rev", "industrial", "modern", "contemporary"
]
VALID_CATEGORIES = [
    "PHY", "MAT", "CHE", "BIO", "GEO", "AST", "MED",
    "INF", "ING", "FIL", "SOC", "STO", "ART", "LET", "MUS"
]
# Categories that legitimately don't exist before a certain era
EXPECTED_EMPTY = {
    ("INF", "origins"), ("INF", "ancient_civ"), ("INF", "classical"),
    ("INF", "medieval"), ("INF", "renaissance"), ("INF", "scientific_rev"),
    ("INF", "industrial"),
    ("ING", "origins"), ("LET", "origins"), ("MED", "origins"),
    ("MAT", "origins"), ("SOC", "origins"), ("FIL", "origins"),
    ("STO", "origins"),
}


def load_all():
    defs = []
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        for line in open(fpath, "r", encoding="utf-8"):
            if line.strip():
                defs.append(json.loads(line.strip()))
    return defs


def main():
    defs = load_all()
    print("=" * 60)
    print("Small Worlds - Gap Analysis")
    print(f"({len(defs)} definitions)")
    print("=" * 60)

    # --- Category × Era zero-coverage ---
    matrix = defaultdict(lambda: defaultdict(int))
    for d in defs:
        matrix[d["category"]][d["era"]] += 1

    print("\n▸ Zero-coverage cells (category × era with 0 definitions):")
    gaps = []
    for cat in VALID_CATEGORIES:
        for era in VALID_ERAS:
            if matrix[cat][era] == 0 and (cat, era) not in EXPECTED_EMPTY:
                gaps.append((cat, era))
                print(f"  ⚠ {cat} × {era}")
    if not gaps:
        print("  ✓ No unexpected zero-coverage cells")

    # --- Underpopulated categories ---
    print("\n▸ Underpopulated categories (below average):")
    cat_counts = Counter(d["category"] for d in defs)
    avg_cat = len(defs) / len(VALID_CATEGORIES)
    for cat in sorted(cat_counts, key=lambda c: cat_counts[c]):
        cnt = cat_counts[cat]
        if cnt < avg_cat * 0.6:
            print(f"  ⚠ {cat}: {cnt} defs (avg is {avg_cat:.0f})")

    # --- Orphan definitions ---
    print("\n▸ Orphan definitions (never referenced by any prerequisite):")
    referenced = set(p for d in defs for p in d["prerequisites"])
    all_ids = set(d["id"] for d in defs)
    orphans_by_era = defaultdict(list)
    for d in defs:
        if d["id"] not in referenced:
            orphans_by_era[d["era"]].append(d["id"])
    for era in VALID_ERAS:
        era_defs = [d for d in defs if d["era"] == era]
        orph = orphans_by_era.get(era, [])
        pct = len(orph) / len(era_defs) * 100 if era_defs else 0
        flag = " ← HIGH" if pct > 35 else ""
        print(f"  {era:20s}  {len(orph):2d}/{len(era_defs):2d}  ({pct:.0f}%){flag}")

    # --- Geographic diversity ---
    print("\n▸ Geographic diversity:")
    non_western_kw = [
        "china", "chinese", "cina", "cinese", "arab", "arabo", "islamic", "islam",
        "indian", "india", "indiano", "japan", "giappon", "persia", "african", "africa",
        "mesopotam", "maya", "inca", "aztec", "ottoman", "mughal", "buddhis", "sanscrit",
    ]
    nw_count = 0
    for d in defs:
        tags = " ".join(d["tags"]).lower()
        title = d.get("concept") or d.get("concept_it") or ""
        body = d.get("answer") or d.get("def_it") or ""
        concept = f"{title} {body}".lower()
        if any(kw in tags or kw in concept for kw in non_western_kw):
            nw_count += 1
    pct = nw_count / len(defs) * 100
    flag = " <- LOW, target >=15%" if pct < 15 else ""
    print(f"  Non-Western definitions: {nw_count}/{len(defs)} ({pct:.1f}%){flag}")

    # --- Disconnected nodes (0 prereqs AND never referenced) ---
    print("\n▸ Isolated nodes (no prereqs AND never referenced):")
    isolated = [d for d in defs if len(d["prerequisites"]) == 0 and d["id"] not in referenced]
    for d in isolated:
        title = d.get("concept") or d.get("concept_it") or "?"
        print(f"  ⚠ {d['id']} - {title}")
    if not isolated:
        print("  ✓ None")

    # --- Max ID per category (including retired_ids.txt) ---
    print("\n▸ ID registry (next available):")
    retired_path = ROOT / "retired_ids.txt"
    retired = (
        [l.strip() for l in retired_path.read_text(encoding="utf-8").splitlines() if l.strip() and not l.startswith("#")]
        if retired_path.exists()
        else []
    )
    max_ids = {}
    for d in defs:
        cat = d["category"]
        seq = int(d["id"].split("-")[1])
        max_ids[cat] = max(max_ids.get(cat, 0), seq)
    for rid in retired:
        cat, seq = rid.split("-")[0], int(rid.split("-")[1])
        max_ids[cat] = max(max_ids.get(cat, 0), seq)
    for cat in sorted(max_ids):
        print(f"  {cat}-{max_ids[cat]+1:03d}")

    print()


if __name__ == "__main__":
    main()
