#!/usr/bin/env python3
"""Evaluate Small Worlds Italian Q&A DNS dataset quality metrics and check for regressions."""

import argparse
import json
import re
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
HISTORY_PATH = ROOT / "data" / "metrics_history.json"
DNS_TXT_MAX_BYTES = 255


def load_definitions(files=None):
    paths = [Path(p) for p in files] if files else sorted(SEEDS_DIR.glob("*.jsonl"))
    defs = []
    for fpath in paths:
        with open(fpath, "r", encoding="utf-8") as f:
            for raw in f:
                line = raw.strip()
                if line:
                    defs.append(json.loads(line))
    return defs


def get_tokens(text):
    if not text:
        return []
    return re.findall(r"\b\w+\b", text.lower())


def compute_gulpease(text):
    """Compute the Italian Gulpease readability index (Lucisano & Piemontese, 1988)."""
    words = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ0-9]+", text)
    if not words:
        return 0.0
    letters = sum(1 for ch in text if ch.isalpha())
    sentences = max(1, len([s for s in re.split(r"[.!?]+", text) if s.strip()]))
    return 89.0 + (300.0 * sentences - 10.0 * letters) / len(words)


def compute_metrics(defs):
    if not defs:
        return {}

    num_defs = len(defs)
    total_prereqs = 0
    cross_cat = 0
    roots_count = 0

    adj = {d["id"]: d.get("prerequisites", []) for d in defs}
    all_ids = set(adj.keys())
    dependents = {id_val: set() for id_val in all_ids}

    for id_val, prereqs in adj.items():
        total_prereqs += len(prereqs)
        if not prereqs:
            roots_count += 1
        for p in prereqs:
            if p in dependents:
                dependents[p].add(id_val)
            if p.split("-")[0] != id_val.split("-")[0]:
                cross_cat += 1

    hubs_count = sum(1 for deps in dependents.values() if len(deps) >= 5)
    leaves_count = sum(1 for deps in dependents.values() if len(deps) == 0)

    dp = {}

    def get_depth(node):
        if node not in dp:
            prereqs = adj.get(node, [])
            if not prereqs:
                dp[node] = 1
            else:
                dp[node] = 1 + max((get_depth(p) for p in prereqs if p in all_ids), default=0)
        return dp[node]

    for id_val in all_ids:
        get_depth(id_val)
    dag_depth = max(dp.values()) if dp else 0

    all_it_tokens = []
    answer_tokens = []
    answer_bytes = []
    accent_overheads = []
    gulpease_scores = []
    dns_compliant = 0
    v4_migrated = 0

    for d in defs:
        answer = d.get("answer")
        question = d.get("question", "")
        if isinstance(answer, str) and "slug" in d:
            v4_migrated += 1
            b_len = len(answer.encode("utf-8"))
            answer_bytes.append(b_len)
            accent_overheads.append(b_len - len(answer))
            gulpease_scores.append(compute_gulpease(answer))
            if 40 <= b_len <= DNS_TXT_MAX_BYTES and len(question.encode("utf-8")) <= DNS_TXT_MAX_BYTES:
                dns_compliant += 1
            a_toks = get_tokens(answer)
            answer_tokens.extend(a_toks)
            all_it_tokens.extend(get_tokens(question))
            all_it_tokens.extend(a_toks)
        else:
            legacy_it = d.get("def_it", "")
            b_len = len(legacy_it.encode("utf-8"))
            answer_bytes.append(b_len)
            accent_overheads.append(b_len - len(legacy_it))
            gulpease_scores.append(compute_gulpease(legacy_it))
            if 40 <= b_len <= DNS_TXT_MAX_BYTES:
                dns_compliant += 1
            a_toks = get_tokens(legacy_it)
            answer_tokens.extend(a_toks)
            all_it_tokens.extend(a_toks)

    it_ttr = len(set(all_it_tokens)) / len(all_it_tokens) if all_it_tokens else 0.0
    answer_ttr = len(set(answer_tokens)) / len(answer_tokens) if answer_tokens else 0.0
    total_anchors = sum(len(d.get("anchors", [])) for d in defs)
    unique_anchors = {a for d in defs for a in d.get("anchors", [])}

    return {
        "total_definitions": num_defs,
        "v4_migrated_definitions": v4_migrated,
        "dns_255b_compliance_ratio": round(dns_compliant / num_defs, 4),
        "answer_utf8_bytes_min": min(answer_bytes) if answer_bytes else 0,
        "answer_utf8_bytes_mean": round(sum(answer_bytes) / len(answer_bytes), 1) if answer_bytes else 0.0,
        "answer_utf8_bytes_max": max(answer_bytes) if answer_bytes else 0,
        "utf8_accent_overhead_max": max(accent_overheads) if accent_overheads else 0,
        "gulpease_mean": round(statistics.mean(gulpease_scores), 1) if gulpease_scores else 0.0,
        "gulpease_median": round(statistics.median(gulpease_scores), 1) if gulpease_scores else 0.0,
        "dag_depth": dag_depth,
        "edges_per_node": round(total_prereqs / num_defs, 4),
        "roots_count": roots_count,
        "hubs_count": hubs_count,
        "leaves_count": leaves_count,
        "cross_category_ratio": round(cross_cat / total_prereqs, 4) if total_prereqs > 0 else 0.0,
        "it_ttr": round(it_ttr, 4),
        "answer_ttr": round(answer_ttr, 4),
        "unique_anchor_tokens": len(unique_anchors),
        "average_anchors_per_def": round(total_anchors / num_defs, 4),
    }


def check_regressions(current, baseline):
    regressions = []
    if current["dns_255b_compliance_ratio"] < baseline.get("dns_255b_compliance_ratio", 0.0):
        regressions.append(
            f"DNS <=255B compliance dropped: {current['dns_255b_compliance_ratio']:.4f} vs {baseline.get('dns_255b_compliance_ratio', 0.0):.4f}"
        )
    if current["it_ttr"] < baseline.get("it_ttr", 0.0) - 0.02:
        regressions.append(
            f"Italian lexical richness (it_ttr) dropped: {current['it_ttr']:.4f} vs {baseline.get('it_ttr', 0.0):.4f}"
        )
    if "gulpease_mean" in baseline and current["gulpease_mean"] < baseline["gulpease_mean"] - 5.0:
        regressions.append(
            f"Italian readability (gulpease_mean) dropped: {current['gulpease_mean']:.1f} vs {baseline['gulpease_mean']:.1f}"
        )
    if current["dag_depth"] < baseline.get("dag_depth", 0) - 2:
        regressions.append(
            f"DAG depth dropped: {current['dag_depth']} vs {baseline.get('dag_depth', 0)}"
        )
    if current["edges_per_node"] < baseline.get("edges_per_node", 0.0) - 0.1:
        regressions.append(
            f"Graph connectivity dropped: {current['edges_per_node']:.4f} vs {baseline.get('edges_per_node', 0.0):.4f}"
        )
    return regressions


def main():
    parser = argparse.ArgumentParser(description="Evaluate Small Worlds Italian Q&A DNS dataset metrics.")
    parser.add_argument("--file", action="append", dest="files", help="Evaluate specific seed file(s).")
    parser.add_argument("--update", action="store_true", help="Update the baseline metrics history file.")
    parser.add_argument("--version-tag", type=str, default="v1.0.0", help="Version tag when using --update.")
    args = parser.parse_args()

    defs = load_definitions(args.files)
    if not defs:
        print("✗ No definitions found to evaluate.")
        sys.exit(1)

    print(f"Loaded {len(defs)} definitions.")
    current_metrics = compute_metrics(defs)

    print("\n" + "=" * 56)
    print("CURRENT DATASET METRICS")
    print("=" * 56)
    for k, v in current_metrics.items():
        print(f"  {k:<30s}: {v}")
    print("=" * 56)

    if args.files and not args.update:
        sys.exit(0)

    history = {}
    if HISTORY_PATH.exists():
        try:
            history = json.loads(HISTORY_PATH.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            history = {}

    if args.update:
        history.setdefault("dataset_versions", {})[args.version_tag] = {
            "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            "metrics": current_metrics,
        }
        HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
        HISTORY_PATH.write_text(json.dumps(history, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\n✓ Updated {HISTORY_PATH.name} for {args.version_tag}.")
        sys.exit(0)

    versions = history.get("dataset_versions", {})
    if not versions:
        sys.exit(0)

    latest_ver, latest_data = max(versions.items(), key=lambda item: item[1]["timestamp"])
    print(f"\nComparing with baseline: {latest_ver} ({latest_data['timestamp']})")
    regressions = check_regressions(current_metrics, latest_data["metrics"])
    if regressions:
        print("\n✗ REGRESSION(S) DETECTED:")
        for r in regressions:
            print(f"  - {r}")
        sys.exit(1)

    print("\n✓ No regressions detected.")


if __name__ == "__main__":
    main()
