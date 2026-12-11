#!/usr/bin/env python3
"""Print statistics about the Small Worlds dataset."""

import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"

CATEGORY_NAMES = {
    "PHY": "Physics", "MAT": "Mathematics", "CHE": "Chemistry",
    "BIO": "Biology", "GEO": "Earth Sciences", "AST": "Astronomy",
    "MED": "Medicine", "INF": "Computer Science", "ING": "Engineering",
    "FIL": "Philosophy", "SOC": "Social Sciences", "STO": "History",
    "ART": "Art", "LET": "Literature", "MUS": "Music"
}

ERA_NAMES = {
    "origins": "Origins", "ancient_civ": "Ancient Civilizations",
    "classical": "Classical", "medieval": "Medieval",
    "renaissance": "Renaissance", "scientific_rev": "Scientific Revolution",
    "industrial": "Industrial Age", "modern": "Modern Era",
    "contemporary": "Contemporary"
}

ERA_ORDER = list(ERA_NAMES.keys())


def load_all():
    defs = []
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    defs.append(json.loads(line))
    return defs


def print_bar(label, count, max_count, width=40):
    bar_len = int((count / max_count) * width) if max_count > 0 else 0
    bar = "█" * bar_len + "░" * (width - bar_len)
    print(f"  {label:<28s} {bar} {count:>4d}")


def main():
    defs = load_all()
    if not defs:
        print("No definitions found.")
        return

    print("=" * 72)
    print(f"  Small Worlds - Dataset Statistics")
    print(f"  Total definitions: {len(defs)}")
    print("=" * 72)

    # --- By era ---
    by_era = defaultdict(int)
    for d in defs:
        by_era[d["era"]] += 1
    max_era = max(by_era.values()) if by_era else 1

    print(f"\n▸ By Era:")
    for era in ERA_ORDER:
        count = by_era.get(era, 0)
        label = ERA_NAMES.get(era, era)
        print_bar(label, count, max_era)

    # --- By category ---
    by_cat = defaultdict(int)
    for d in defs:
        by_cat[d["category"]] += 1
    max_cat = max(by_cat.values()) if by_cat else 1

    print(f"\n▸ By Category:")
    for cat in sorted(by_cat.keys()):
        label = f"{cat} ({CATEGORY_NAMES.get(cat, cat)})"
        print_bar(label, by_cat[cat], max_cat)

    # --- By discipline ---
    by_disc = defaultdict(int)
    for d in defs:
        by_disc[f"{d['category']}/{d['discipline']}"] += 1

    print(f"\n▸ By Discipline (top 20):")
    max_disc = max(by_disc.values()) if by_disc else 1
    for disc, count in sorted(by_disc.items(), key=lambda x: -x[1])[:20]:
        print_bar(disc, count, max_disc)

    # --- By level ---
    by_level = defaultdict(int)
    for d in defs:
        by_level[d["level"]] += 1
    max_level = max(by_level.values()) if by_level else 1

    print(f"\n▸ By Level:")
    for lvl in sorted(by_level.keys()):
        print_bar(f"Level {lvl}", by_level[lvl], max_level)

    # --- Prerequisites graph ---
    total_prereqs = sum(len(d.get("prerequisites", [])) for d in defs)
    defs_with_prereqs = sum(1 for d in defs if d.get("prerequisites"))
    max_prereqs = max((len(d.get("prerequisites", [])) for d in defs), default=0)

    print(f"\n▸ Prerequisites Graph:")
    print(f"  Total prerequisite links: {total_prereqs}")
    print(f"  Definitions with prerequisites: {defs_with_prereqs}/{len(defs)} ({100*defs_with_prereqs/len(defs):.1f}%)")
    print(f"  Max prerequisites on single def: {max_prereqs}")

    # --- Definitions per century (last 2500 years) ---
    by_century = defaultdict(int)
    for d in defs:
        year = d["year"]
        if year >= -600:
            century = (year // 100) * 100
            by_century[century] += 1

    if by_century:
        max_century = max(by_century.values())
        print(f"\n▸ Density by Century (from 600 BC):")
        for century in sorted(by_century.keys()):
            if century < 0:
                label = f"{abs(century)} BC"
            else:
                label = f"{century}s"
            print_bar(label, by_century[century], max_century)

    # --- Italian Q&A and DNS TXT coverage ---
    v4_count = sum(1 for d in defs if d.get("question") and d.get("answer") and d.get("slug"))
    dns_ok = sum(
        1 for d in defs
        if isinstance(d.get("answer"), str) and len(d["answer"].encode("utf-8")) <= 255
    )
    print(f"\n▸ Italian Q&A & DNS TXT Coverage:")
    print(f"  Native IT Q&A (v4): {v4_count}/{len(defs)} ({100*v4_count/len(defs):.1f}%)")
    print(f"  DNS TXT <=255B:     {dns_ok}/{len(defs)} ({100*dns_ok/len(defs):.1f}%)")

    print()


if __name__ == "__main__":
    main()
