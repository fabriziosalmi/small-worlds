#!/usr/bin/env python3
"""Split seed files into by_era, by_category, by_discipline views and full consolidated dataset."""

import hashlib
import json
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
DATA_DIR = ROOT / "data"


def load_all_definitions():
    """Load all seed JSONL files in sorted order, return list of dicts."""
    all_defs = []
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    all_defs.append(json.loads(line))
    return all_defs


def write_jsonl(filepath, items):
    """Write list of dicts to JSONL file."""
    filepath.parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"  ✓ {filepath.relative_to(ROOT)} ({len(items)} entries)")


def main():
    print("=" * 60)
    print("Small Worlds - Dataset Splitter")
    print("=" * 60)

    defs = load_all_definitions()
    if not defs:
        print("No definitions found in seeds/")
        return

    # Sort by year globally
    defs.sort(key=lambda d: (d["year"], d["id"]))
    print(f"\nLoaded {len(defs)} definitions total\n")

    # Views are rebuilt from scratch: a file whose era, category or discipline no
    # longer has any definition must not survive from a previous run.
    for view in ("by_era", "by_category", "by_discipline"):
        for stale in (DATA_DIR / view).glob("*.jsonl"):
            stale.unlink()

    # --- Full consolidated ---
    full_dir = DATA_DIR / "full"
    write_jsonl(full_dir / "all_definitions.jsonl", defs)

    # --- By era ---
    print("\nBy era:")
    by_era = defaultdict(list)
    for d in defs:
        by_era[d["era"]].append(d)
    for era, items in sorted(by_era.items(), key=lambda x: defs[0]["year"] if not x[1] else x[1][0]["year"]):
        era_dir = DATA_DIR / "by_era"
        idx = ["origins", "ancient_civ", "classical", "medieval",
               "renaissance", "scientific_rev", "industrial", "modern", "contemporary"].index(era) + 1
        write_jsonl(era_dir / f"{idx:02d}_{era}.jsonl", items)

    # --- By category ---
    print("\nBy category:")
    by_cat = defaultdict(list)
    for d in defs:
        by_cat[d["category"]].append(d)
    for cat, items in sorted(by_cat.items()):
        write_jsonl(DATA_DIR / "by_category" / f"{cat}.jsonl", items)

    # --- By discipline ---
    print("\nBy discipline:")
    by_disc = defaultdict(list)
    for d in defs:
        key = f"{d['category']}_{d['discipline']}"
        by_disc[key].append(d)
    for key, items in sorted(by_disc.items()):
        write_jsonl(DATA_DIR / "by_discipline" / f"{key}.jsonl", items)

    # --- Metadata ---
    digest = hashlib.sha256()
    for d in defs:
        digest.update(json.dumps(d, sort_keys=True, ensure_ascii=False).encode("utf-8"))
        digest.update(b"\n")

    # Compute graph stats
    referenced = set(p for d in defs for p in d["prerequisites"])
    all_ids = set(d["id"] for d in defs)
    total_links = sum(len(d["prerequisites"]) for d in defs)

    # Max chain depth
    id_map = {d["id"]: d for d in defs}
    depth_cache = {}
    def _depth(did):
        if did in depth_cache: return depth_cache[did]
        d = id_map.get(did)
        if not d or not d["prerequisites"]:
            depth_cache[did] = 0; return 0
        depth_cache[did] = 1 + max(_depth(p) for p in d["prerequisites"] if p in id_map)
        return depth_cache[did]
    for d in defs: _depth(d["id"])

    meta = {
        "version": "1.0.0",
        "dataset_sha256": digest.hexdigest(),
        "total_definitions": len(defs),
        "languages": ["it"],
        "dns_txt_max_bytes": 255,
        "year_range": [defs[0]["year"], defs[-1]["year"]],
        "eras": {era: len(items) for era, items in sorted(by_era.items())},
        "categories": {cat: len(items) for cat, items in sorted(by_cat.items())},
        "disciplines": {disc: len(items) for disc, items in sorted(by_disc.items())},
        "graph": {
            "total_prerequisite_links": total_links,
            "avg_prerequisites_per_def": round(total_links / len(defs), 2),
            "max_chain_depth": max(depth_cache.values()) if depth_cache else 0,
            "orphan_count": len(all_ids - referenced),
            "root_count": sum(1 for d in defs if not d["prerequisites"]),
        },
    }
    meta_path = ROOT / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
        f.write("\n")
    print(f"\n  ✓ metadata.json written (v{meta['version']})")

    print(f"\n✓ Done! {len(defs)} definitions split into {len(by_era)} eras, {len(by_cat)} categories, {len(by_disc)} disciplines")


if __name__ == "__main__":
    main()
