#!/usr/bin/env python3
"""Generate Italian-native training formats from Small Worlds Q&A definitions."""

import argparse
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
OUT_DIR = ROOT / "data" / "training"


def load_v4_definitions(files=None):
    paths = [Path(p) for p in files] if files else sorted(SEEDS_DIR.glob("*.jsonl"))
    defs = []
    for fpath in paths:
        with open(fpath, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if "question" in obj and "answer" in obj:
                    defs.append(obj)
    return defs


def format_qa(d):
    return {
        "format": "qa_it",
        "text": f"D: {d['question']}\nR: {d['answer']}",
        "id": d["id"],
        "slug": d["slug"],
    }


def format_definition(d):
    return {
        "format": "definition_it",
        "text": f"{d['concept']}: {d['answer']}",
        "id": d["id"],
    }


def format_temporal(d):
    author_str = f" ({d['author']})" if d.get("author") else ""
    return {
        "format": "temporal_it",
        "text": f"{d['year_display']}{author_str} - {d['concept']}: {d['answer']}",
        "id": d["id"],
    }


def format_cloze(d):
    concept = d["concept"]
    masked = d["answer"]
    if concept.lower() in masked.lower():
        idx = masked.lower().find(concept.lower())
        masked = masked[:idx] + "_____" + masked[idx + len(concept) :]
    return {
        "format": "cloze_it",
        "text": f"_____: {masked}",
        "answer": concept,
        "id": d["id"],
    }


def format_categorization(d):
    return {
        "format": "categorization_it",
        "text": (
            f"Classifica il concetto:\n\"{d['concept']}: {d['answer']}\"\n\n"
            f"Categoria: {d['category']}\nDisciplina: {d['discipline']}\n"
            f"Era: {d['era']}\nLivello: {d['level']}"
        ),
        "id": d["id"],
    }


def format_anchored_def(d):
    anchors = d.get("anchors", [])
    if not anchors:
        return None
    prefix = " ".join(anchors)
    return {
        "format": "anchored_it",
        "text": f"{prefix} {d['concept']}: {d['answer']}",
        "id": d["id"],
    }


def format_anchored_qa(d):
    anchors = d.get("anchors", [])
    if not anchors:
        return None
    prefix = " ".join(anchors)
    return {
        "format": "anchored_qa_it",
        "text": f"{prefix} D: {d['question']}\nR: {d['answer']}",
        "id": d["id"],
    }


def format_prerequisite_chain(d, id_map):
    if not d.get("prerequisites"):
        return None
    prereq_names = [id_map[pid]["concept"] for pid in d["prerequisites"] if pid in id_map]
    if not prereq_names:
        return None
    return {
        "format": "prerequisite_it",
        "text": f"{d['concept']} presuppone: {', '.join(prereq_names)}.\n{d['answer']}",
        "id": d["id"],
    }


def main():
    parser = argparse.ArgumentParser(description="Generate Italian Q&A training files.")
    parser.add_argument("--file", action="append", dest="files", help="Specific seed file(s).")
    args = parser.parse_args()

    defs = load_v4_definitions(args.files)
    id_map = {d["id"]: d for d in defs}
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    for stale in OUT_DIR.glob("*.jsonl"):
        stale.unlink()

    formatters = [
        ("qa_it", format_qa),
        ("definition_it", format_definition),
        ("temporal", format_temporal),
        ("cloze", format_cloze),
        ("categorization", format_categorization),
        ("anchored_it", format_anchored_def),
        ("anchored_qa", format_anchored_qa),
    ]

    all_examples = []
    for name, fn in formatters:
        examples = [res for d in defs for res in [fn(d)] if res]
        all_examples.extend(examples)
        outpath = OUT_DIR / f"{name}.jsonl"
        with open(outpath, "w", encoding="utf-8") as f:
            for ex in examples:
                f.write(json.dumps(ex, ensure_ascii=False) + "\n")
        print(f"  {name:20s} -> {len(examples):4d} examples -> {outpath.name}")

    prereq_examples = [res for d in defs for res in [format_prerequisite_chain(d, id_map)] if res]
    all_examples.extend(prereq_examples)
    with open(OUT_DIR / "prerequisite.jsonl", "w", encoding="utf-8") as f:
        for ex in prereq_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"  {'prerequisite':20s} -> {len(prereq_examples):4d} examples -> prerequisite.jsonl")

    random.seed(42)
    random.shuffle(all_examples)
    with open(OUT_DIR / "all_training.jsonl", "w", encoding="utf-8") as f:
        for ex in all_examples:
            f.write(json.dumps(ex, ensure_ascii=False) + "\n")
    print(f"\n  {'TOTAL':20s} -> {len(all_examples):4d} examples -> all_training.jsonl")


if __name__ == "__main__":
    main()
