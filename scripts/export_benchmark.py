#!/usr/bin/env python3
"""Export deterministic, DAG-grounded LLM evaluation benchmarks from Small Worlds."""

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
BENCH_OUT_DIR = ROOT / "data" / "benchmark"


def load_definitions():
    defs = []
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        with open(fpath, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if line:
                    defs.append(json.loads(line))
    return defs


def compute_ancestors(defs):
    """Compute transitive ancestor sets for every node in the prerequisite DAG."""
    adj = {d["id"]: d.get("prerequisites", []) for d in defs}
    cache = {}

    def _anc(did):
        if did in cache:
            return cache[did]
        res = set()
        for p in adj.get(did, []):
            res.add(p)
            res.update(_anc(p))
        cache[did] = res
        return res

    for did in adj:
        _anc(did)
    return cache


def build_prerequisite_mcq(defs, ancestors, seed=42):
    """Build 4-way MMLU-style MCQ testing real DAG prerequisite knowledge with hard distractors."""
    rng = random.Random(seed)
    id_map = {d["id"]: d for d in defs}
    by_cat = defaultdict(list)
    for d in defs:
        by_cat[d["category"]].append(d)

    items = []
    for d in defs:
        prereqs = [p for p in d.get("prerequisites", []) if p in id_map]
        if not prereqs:
            continue
        correct_id = prereqs[0]
        correct = id_map[correct_id]
        forbidden = ancestors[d["id"]] | {d["id"]}

        # Hard distractors: same category non-ancestors first, then any non-ancestor
        same_cat = [x for x in by_cat[d["category"]] if x["id"] not in forbidden]
        if len(same_cat) < 3:
            others = [x for x in defs if x["id"] not in forbidden and x["category"] != d["category"]]
            pool = same_cat + others
        else:
            pool = same_cat
        if len(pool) < 3:
            continue

        distractors = rng.sample(pool, 3)
        choices = [correct] + distractors
        rng.shuffle(choices)
        answer_idx = next(i for i, c in enumerate(choices) if c["id"] == correct_id)
        labels = ["A", "B", "C", "D"]

        items.append({
            "task": "dag_prerequisite_mcq",
            "id": d["id"],
            "category": d["category"],
            "level": d["level"],
            "question": f"Quale dei seguenti concetti è un prerequisito diretto di '{d['concept']}' ({d['year_display']})?",
            "choices": {labels[i]: f"{choices[i]['concept']} ({choices[i]['year_display']})" for i in range(4)},
            "answer_label": labels[answer_idx],
            "answer_id": correct_id,
        })
    return items


def build_temporal_ordering(defs, max_items=300, seed=42):
    """Build 3-concept chronological ordering tasks within the same category."""
    rng = random.Random(seed + 1)
    by_cat = defaultdict(list)
    for d in defs:
        by_cat[d["category"]].append(d)

    items = []
    cats = sorted(by_cat.keys())
    per_cat = max(1, max_items // len(cats))
    for cat in cats:
        pool = by_cat[cat]
        generated = 0
        attempts = 0
        seen = set()
        while generated < per_cat and attempts < per_cat * 15:
            attempts += 1
            triple = rng.sample(pool, 3)
            years = [x["year"] for x in triple]
            if len(set(years)) < 3:
                continue
            key = tuple(sorted(x["id"] for x in triple))
            if key in seen:
                continue
            seen.add(key)
            ordered = sorted(triple, key=lambda x: (x["year"], x["id"]))
            presented = list(triple)
            rng.shuffle(presented)
            items.append({
                "task": "temporal_ordering",
                "category": cat,
                "question": "Ordina cronologicamente dal più antico al più recente i seguenti concetti:",
                "concepts": [{"id": x["id"], "concept": x["concept"]} for x in presented],
                "answer_order": [x["id"] for x in ordered],
                "answer_years": [x["year"] for x in ordered],
            })
            generated += 1
    return items


def build_multihop_chains(defs):
    """Extract verified 3-node causal prerequisite chains A -> B -> C (predict bridge concept B)."""
    id_map = {d["id"]: d for d in defs}
    items = []
    for c in defs:
        for b_id in c.get("prerequisites", []):
            b = id_map.get(b_id)
            if not b:
                continue
            b_prereqs = [a_id for a_id in b.get("prerequisites", []) if a_id in id_map]
            if not b_prereqs:
                continue
            a = id_map[b_prereqs[0]]
            items.append({
                "task": "multihop_dag_bridge",
                "chain_ids": [a["id"], b["id"], c["id"]],
                "category": c["category"],
                "question": (
                    f"Quale concetto funge da ponte propedeutico tra '{a['concept']}' ({a['year_display']}) "
                    f"e '{c['concept']}' ({c['year_display']})?"
                ),
                "answer_id": b["id"],
                "answer_concept": b["concept"],
                "answer_text": b["answer"],
            })
            break
    return items


def build_atomic_qa(defs):
    """Export strict <=255 UTF-8 byte Italian Q&A benchmark ground truth."""
    return [
        {
            "task": "atomic_qa_255b",
            "id": d["id"],
            "slug": d["slug"],
            "category": d["category"],
            "discipline": d["discipline"],
            "era": d["era"],
            "level": d["level"],
            "question": d["question"],
            "reference_answer": d["answer"],
            "max_utf8_bytes": 255,
        }
        for d in defs
    ]


def write_jsonl(path, items):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description="Export DAG-grounded LLM evaluation benchmarks.")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    args = parser.parse_args()

    defs = load_definitions()
    ancestors = compute_ancestors(defs)

    mcq = build_prerequisite_mcq(defs, ancestors, seed=args.seed)
    temporal = build_temporal_ordering(defs, max_items=300, seed=args.seed)
    chains = build_multihop_chains(defs)
    atomic = build_atomic_qa(defs)

    write_jsonl(BENCH_OUT_DIR / "dag_prerequisite_mcq.jsonl", mcq)
    write_jsonl(BENCH_OUT_DIR / "temporal_ordering.jsonl", temporal)
    write_jsonl(BENCH_OUT_DIR / "multihop_chain.jsonl", chains)
    write_jsonl(BENCH_OUT_DIR / "atomic_qa_255b.jsonl", atomic)

    print("=" * 64)
    print("Small Worlds - DAG Benchmark Suite Exporter")
    print("=" * 64)
    print(f"  dag_prerequisite_mcq.jsonl : {len(mcq):4d} items (4-way MMLU-style)")
    print(f"  temporal_ordering.jsonl    : {len(temporal):4d} items (3-concept chronology)")
    print(f"  multihop_chain.jsonl       : {len(chains):4d} items (3-hop DAG bridges)")
    print(f"  atomic_qa_255b.jsonl       : {len(atomic):4d} items (<=255B Italian Q&A)")
    print(f"  TOTAL                      : {len(mcq) + len(temporal) + len(chains) + len(atomic):4d} eval items")


if __name__ == "__main__":
    main()
