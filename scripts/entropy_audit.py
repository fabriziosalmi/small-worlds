#!/usr/bin/env python3
"""Information-theoretic entropy, compression density, and redundancy audit for Small Worlds."""

import argparse
import json
import math
import re
import statistics
import zlib
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"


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


def tokenize(text):
    return re.findall(r"[a-zàèéìòù0-9]+", text.lower())


def shannon_entropy(counts):
    """Shannon entropy H = -sum(p * log2(p)) in bits."""
    total = sum(counts.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log2(c / total) for c in counts.values() if c > 0)


def normalized_entropy(counts):
    """Normalized balance entropy H / log2(K) in [0, 1]; 1.0 = perfectly uniform."""
    k = len(counts)
    if k <= 1:
        return 1.0
    return shannon_entropy(counts) / math.log2(k)


def question_type(q):
    s = q.strip()
    if re.match(r"^(Che cos|Cos|Cosa )", s, re.I):
        return "che_cose"
    if re.match(r"^Qual[ei] ", s, re.I):
        return "quale"
    if re.match(r"^Come ", s, re.I):
        return "come"
    if re.match(r"^Perché ", s, re.I):
        return "perche"
    if re.match(r"^In che ", s, re.I):
        return "in_che"
    return "altro"


def compute_entropy_report(defs):
    """Compute information-theoretic entropy and density metrics across definitions."""
    unigrams = Counter()
    bigrams = Counter()
    incipits = Counter()
    q_types = Counter()
    cat_counts = Counter()
    era_counts = Counter()
    lvl_counts = Counter()

    per_record_density = []
    concat_raw = bytearray()

    for d in defs:
        ans = d["answer"]
        raw = ans.encode("utf-8")
        concat_raw.extend(raw)
        concat_raw.append(10)

        toks = tokenize(ans)
        unigrams.update(toks)
        for i in range(len(toks) - 1):
            bigrams[(toks[i], toks[i + 1])] += 1
        if len(toks) >= 3:
            incipits[" ".join(toks[:3])] += 1

        q_types[question_type(d["question"])] += 1
        cat_counts[d["category"]] += 1
        era_counts[d["era"]] += 1
        lvl_counts[d["level"]] += 1

        comp_len = len(zlib.compress(raw, level=9))
        # Compression ratio on single short string + unique token ratio per answer
        unique_ratio = len(set(toks)) / len(toks) if toks else 0.0
        per_record_density.append({
            "id": d["id"],
            "concept": d["concept"],
            "utf8_bytes": len(raw),
            "zlib_ratio": round(comp_len / len(raw), 4),
            "unique_token_ratio": round(unique_ratio, 4),
        })

    h1 = shannon_entropy(unigrams)
    h2_joint = shannon_entropy(bigrams)
    h2_cond = max(0.0, h2_joint - h1)

    corpus_comp_ratio = len(zlib.compress(bytes(concat_raw), level=9)) / len(concat_raw) if concat_raw else 0.0
    ratios = [r["zlib_ratio"] for r in per_record_density]
    uniq_ratios = [r["unique_token_ratio"] for r in per_record_density]

    repeated_incipits = [(inc, cnt) for inc, cnt in incipits.most_common(10) if cnt >= 4]
    shortest_bytes = sorted(per_record_density, key=lambda r: (r["utf8_bytes"], r["zlib_ratio"]))[:10]
    most_repetitive = sorted(per_record_density, key=lambda r: (r["unique_token_ratio"], r["zlib_ratio"]))[:10]

    return {
        "total_definitions": len(defs),
        "unigram_entropy_bits": round(h1, 4),
        "bigram_joint_entropy_bits": round(h2_joint, 4),
        "bigram_conditional_entropy_bits": round(h2_cond, 4),
        "corpus_zlib_ratio": round(corpus_comp_ratio, 4),
        "answer_zlib_ratio_mean": round(statistics.mean(ratios), 4) if ratios else 0.0,
        "answer_unique_token_ratio_mean": round(statistics.mean(uniq_ratios), 4) if uniq_ratios else 0.0,
        "balance_entropy": {
            "categories_norm_h": round(normalized_entropy(cat_counts), 4),
            "eras_norm_h": round(normalized_entropy(era_counts), 4),
            "levels_norm_h": round(normalized_entropy(lvl_counts), 4),
            "question_types_norm_h": round(normalized_entropy(q_types), 4),
        },
        "repeated_incipits": repeated_incipits,
        "shortest_answers": shortest_bytes,
        "most_repetitive_answers": most_repetitive,
    }


def main():
    parser = argparse.ArgumentParser(description="Run information-theoretic entropy audit on Small Worlds.")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Emit JSON report.")
    args = parser.parse_args()

    defs = load_definitions()
    report = compute_entropy_report(defs)

    if args.as_json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return

    print("=" * 64)
    print(f"Small Worlds - Entropy & Information Density Audit ({report['total_definitions']} items)")
    print("=" * 64)
    print(f"  Unigram Shannon entropy H1     : {report['unigram_entropy_bits']:.4f} bits/token")
    print(f"  Bigram joint entropy H2        : {report['bigram_joint_entropy_bits']:.4f} bits")
    print(f"  Conditional entropy H(w2|w1)   : {report['bigram_conditional_entropy_bits']:.4f} bits")
    print(f"  Corpus zlib compression ratio  : {report['corpus_zlib_ratio']:.4f} (higher = less redundant)")
    print(f"  Per-answer unique token ratio  : {report['answer_unique_token_ratio_mean']:.4f}")
    print("\n▸ Structural Balance Entropy (H / log2(K), 1.0 = uniform):")
    for k, v in report["balance_entropy"].items():
        print(f"  {k:<28s} : {v:.4f}")
    print("\n▸ Most repeated 3-token answer incipits (>= 4 occurrences):")
    if report["repeated_incipits"]:
        for inc, cnt in report["repeated_incipits"]:
            print(f"  {cnt:3d}x  \"{inc} ...\"")
    else:
        print("  ✓ None (>= 4)")
    print("\n▸ Lowest UTF-8 byte utilization (bottom 5):")
    for item in report["shortest_answers"][:5]:
        print(f"  {item['id']:<8s} {item['utf8_bytes']}B (uniq={item['unique_token_ratio']:.2f}) | {item['concept']}")
    print("\n▸ Most internally repetitive answers (bottom 5 unique_token_ratio):")
    for item in report["most_repetitive_answers"][:5]:
        print(f"  {item['id']:<8s} uniq={item['unique_token_ratio']:.2f} ({item['utf8_bytes']}B) | {item['concept']}")


if __name__ == "__main__":
    main()
