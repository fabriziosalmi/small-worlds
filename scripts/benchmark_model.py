#!/usr/bin/env python3
"""Benchmark model predictions against Small Worlds ground truth data."""

import json
import re
import sys
import math
import argparse
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
HISTORY_PATH = ROOT / "data" / "metrics_history.json"


def get_tokens(text):
    if not text:
        return []
    return re.findall(r'\b\w+\b', text.lower())


# --- Pure Python Metrics ---

def ngrams(tokens, n):
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


def count_ngrams(tokens, n):
    counts = {}
    for ng in ngrams(tokens, n):
        counts[ng] = counts.get(ng, 0) + 1
    return counts


def calculate_bleu(reference, candidate):
    ref_tokens = get_tokens(reference)
    cand_tokens = get_tokens(candidate)
    
    if not cand_tokens:
        return 0.0
    
    p_ns = []
    for n in range(1, 5):
        ref_counts = count_ngrams(ref_tokens, n)
        cand_counts = count_ngrams(cand_tokens, n)
        
        if not cand_counts:
            p_ns.append(0.0)
            continue
            
        intersection = sum(min(cand_counts[ng], ref_counts.get(ng, 0)) for ng in cand_counts)
        total = sum(cand_counts.values())
        p_ns.append(intersection / total)
        
    # Brevity penalty
    c = len(cand_tokens)
    r = len(ref_tokens)
    if c > r:
        bp = 1.0
    else:
        bp = math.exp(1 - r / c) if c > 0 else 0.0
        
    # Geometric mean
    if min(p_ns) == 0:
        weight = 0.25
        s = sum(weight * math.log(p) for p in p_ns if p > 0)
        score = bp * math.exp(s) * (sum(1 for p in p_ns if p > 0) / 4.0)
    else:
        score = bp * math.exp(0.25 * sum(math.log(p) for p in p_ns))
        
    return score


def lcs(x, y):
    m = len(x)
    n = len(y)
    L = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        for j in range(n + 1):
            if i == 0 or j == 0:
                L[i][j] = 0
            elif x[i-1] == y[j-1]:
                L[i][j] = L[i-1][j-1] + 1
            else:
                L[i][j] = max(L[i-1][j], L[i][j-1])
    return L[m][n]


def calculate_rouge_l(reference, candidate):
    ref_tokens = get_tokens(reference)
    cand_tokens = get_tokens(candidate)
    
    if not ref_tokens or not cand_tokens:
        return 0.0
        
    lcs_len = lcs(ref_tokens, cand_tokens)
    r_lcs = lcs_len / len(ref_tokens)
    p_lcs = lcs_len / len(cand_tokens)
    
    if r_lcs == 0 or p_lcs == 0:
        return 0.0
    return (2 * r_lcs * p_lcs) / (r_lcs + p_lcs)


def calculate_kendall_tau(y_true, y_pred):
    n = len(y_true)
    if n <= 1:
        return 0.0
    
    concordant = 0
    discordant = 0
    
    for i in range(n):
        for j in range(i + 1, n):
            true_diff = y_true[i] - y_true[j]
            pred_diff = y_pred[i] - y_pred[j]
            
            if true_diff == 0 and pred_diff == 0:
                continue
            elif (true_diff > 0 and pred_diff > 0) or (true_diff < 0 and pred_diff < 0):
                concordant += 1
            elif true_diff != 0 and pred_diff != 0:
                discordant += 1
                
    denominator = (n * (n - 1)) / 2
    if denominator == 0:
        return 0.0
    return (concordant - discordant) / denominator


# --- Main Benchmarking Logic ---

def load_ground_truth():
    defs = {}
    for fpath in sorted(SEEDS_DIR.glob("*.jsonl")):
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    d = json.loads(line.strip())
                    defs[d["id"]] = d
    return defs


def evaluate_predictions(predictions, gt):
    results = {
        "qa": {},
        "prerequisites": {},
        "temporal": {},
        "anchor_effectiveness": {}
    }

    # Task containers
    qa_bleu = []
    qa_rouge = []
    qa_len_ratio = []
    
    prereq_tp = 0
    prereq_fp = 0
    prereq_fn = 0
    
    temp_true_years = []
    temp_pred_years = []
    temp_errors = []
    
    anchored_bleus = []
    unanchored_bleus = []

    for pred in predictions:
        id_val = pred.get("id")
        if id_val not in gt:
            continue
            
        task = pred.get("task")
        item = gt[id_val]

        if task == "qa":
            pred_text = pred.get("predicted", "")
            target_text = item.get("answer", "")
            
            bleu = calculate_bleu(target_text, pred_text)
            rouge = calculate_rouge_l(target_text, pred_text)
            ratio = len(pred_text) / len(target_text) if len(target_text) > 0 else 1.0
            
            qa_bleu.append(bleu)
            qa_rouge.append(rouge)
            qa_len_ratio.append(ratio)

        elif task == "prerequisite":
            pred_prereqs = set(pred.get("predicted", []))
            true_prereqs = set(item.get("prerequisites", []))
            
            tp = len(pred_prereqs.intersection(true_prereqs))
            fp = len(pred_prereqs - true_prereqs)
            fn = len(true_prereqs - pred_prereqs)
            
            prereq_tp += tp
            prereq_fp += fp
            prereq_fn += fn

        elif task == "temporal":
            pred_year = pred.get("predicted_year")
            if pred_year is not None:
                true_year = item["year"]
                temp_true_years.append(true_year)
                temp_pred_years.append(pred_year)
                temp_errors.append(abs(true_year - pred_year))

        elif task == "anchor_comparison":
            pred_anchored = pred.get("predicted_anchored", "")
            pred_unanchored = pred.get("predicted_unanchored", "")
            target = item.get("answer", "")
            
            bleu_a = calculate_bleu(target, pred_anchored)
            bleu_u = calculate_bleu(target, pred_unanchored)
            
            anchored_bleus.append(bleu_a)
            unanchored_bleus.append(bleu_u)

    # 1. Compute Q&A metrics
    if qa_bleu:
        mean_ratio = sum(qa_len_ratio) / len(qa_len_ratio)
        results["qa"] = {
            "bleu": round(sum(qa_bleu) / len(qa_bleu), 4),
            "rouge_l": round(sum(qa_rouge) / len(qa_rouge), 4),
            "len_ratio_mean": round(mean_ratio, 4)
        }

    # 2. Compute Prerequisite metrics
    if (prereq_tp + prereq_fp + prereq_fn) > 0:
        precision = prereq_tp / (prereq_tp + prereq_fp) if (prereq_tp + prereq_fp) > 0 else 0.0
        recall = prereq_tp / (prereq_tp + prereq_fn) if (prereq_tp + prereq_fn) > 0 else 0.0
        f1 = (2 * precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
        results["prerequisites"] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4)
        }

    # 3. Compute Temporal metrics
    if temp_true_years:
        results["temporal"] = {
            "kendall_tau": round(calculate_kendall_tau(temp_true_years, temp_pred_years), 4),
            "mae_years": round(sum(temp_errors) / len(temp_errors), 1)
        }

    # 4. Compute Anchor effectiveness metrics
    if anchored_bleus:
        avg_a = sum(anchored_bleus) / len(anchored_bleus)
        avg_u = sum(unanchored_bleus) / len(unanchored_bleus)
        results["anchor_effectiveness"] = {
            "bleu_unanchored": round(avg_u, 4),
            "bleu_anchored": round(avg_a, 4),
            "delta_bleu": round(avg_a - avg_u, 4)
        }

    return results


def generate_mock_predictions(gt, output_path):
    # Generates a mock predictions file for testing the pipeline
    predictions = []
    # Mix of tasks
    for i, (id_val, item) in enumerate(gt.items()):
        # Task 1: Q&A
        if i % 4 == 0:
            pred_text = item.get("answer", "")
            if i % 12 == 0:
                pred_text += " (perturba)"
            predictions.append({
                "id": id_val,
                "task": "qa",
                "predicted": pred_text
            })
        # Task 2: Prerequisites
        elif i % 4 == 1:
            # mostly correct prerequisites
            prereqs = item.get("prerequisites", [])
            pred_prereqs = list(prereqs)
            if i % 8 == 1 and pred_prereqs:
                pred_prereqs.pop()  # drop one
            if i % 12 == 1:
                pred_prereqs.append("PHY-001")  # inject incorrect one
            predictions.append({
                "id": id_val,
                "task": "prerequisite",
                "predicted": pred_prereqs
            })
        # Task 3: Temporal
        elif i % 4 == 2:
            # year with small noise
            noise = (i % 7) - 3  # -3 to +3 years
            predictions.append({
                "id": id_val,
                "task": "temporal",
                "predicted_year": item["year"] + noise
            })
        # Task 4: Anchor comparison
        else:
            text = item.get("answer", "")
            predictions.append({
                "id": id_val,
                "task": "anchor_comparison",
                "predicted_anchored": text,
                "predicted_unanchored": text[:int(len(text)*0.9)]
            })

    with open(output_path, "w", encoding="utf-8") as f:
        for p in predictions:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    print(f"✓ Generated mock predictions in {output_path} ({len(predictions)} items).")


def main():
    parser = argparse.ArgumentParser(description="Evaluate model predictions against Small Worlds dataset.")
    parser.add_argument("--predictions", type=str, help="Path to predictions JSONL file.")
    parser.add_argument("--model-name", type=str, default="evaluation_run", help="Identifier of the evaluated model.")
    parser.add_argument("--dataset-version", type=str, default="v1.0.0", help="Dataset version target.")
    parser.add_argument("--generate-mock", type=str, help="Path to generate a mock predictions file for testing.")
    parser.add_argument("--dry-run", action="store_true", help="Print metrics without modifying data/metrics_history.json.")
    args = parser.parse_args()

    gt = load_ground_truth()
    if not gt:
        print("✗ No ground truth definitions found in seeds.")
        sys.exit(1)

    if args.generate_mock:
        generate_mock_predictions(gt, args.generate_mock)
        sys.exit(0)

    if not args.predictions:
        print("✗ Please provide the prediction file path using --predictions.")
        parser.print_help()
        sys.exit(1)

    predictions = []
    try:
        with open(args.predictions, "r", encoding="utf-8") as f:
            for i, line in enumerate(f, 1):
                if line.strip():
                    predictions.append(json.loads(line.strip()))
    except (FileNotFoundError, json.JSONDecodeError) as e:
        print(f"✗ Error reading predictions file: {e}")
        sys.exit(1)

    print(f"Loaded {len(predictions)} predictions.")
    results = evaluate_predictions(predictions, gt)

    print("\n" + "=" * 50)
    print("MODEL BENCHMARK RESULTS")
    print("=" * 50)
    print(f"  Model name     : {args.model_name}")
    print(f"  Dataset version: {args.dataset_version}")
    print("-" * 50)
    
    for task, metrics in results.items():
        if metrics:
            print(f"▸ Task: {task.upper()}")
            for k, v in metrics.items():
                print(f"  - {k:<20s}: {v}")
    print("=" * 50)

    if args.dry_run:
        return

    # Save to metrics history under benchmarks
    history = {}
    if HISTORY_PATH.exists():
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                history = json.load(f)
        except json.JSONDecodeError:
            pass

    if "model_benchmarks" not in history:
        history["model_benchmarks"] = {}

    history["model_benchmarks"][args.model_name] = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version": args.dataset_version,
        "results": results
    }

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Appended benchmark to {HISTORY_PATH.name} under '{args.model_name}'.")


if __name__ == "__main__":
    main()
