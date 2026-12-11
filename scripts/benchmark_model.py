#!/usr/bin/env python3
"""Benchmark model predictions against Small Worlds ground truth data."""

import json
import os
import random
import re
import statistics
import sys
import math
import time
import argparse
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent.parent
SEEDS_DIR = ROOT / "seeds"
BENCHMARK_DIR = ROOT / "data" / "benchmark"
HISTORY_PATH = ROOT / "data" / "metrics_history.json"

BENCHMARK_FILES = {
    "dag_prerequisite_mcq": BENCHMARK_DIR / "dag_prerequisite_mcq.jsonl",
    "temporal_ordering": BENCHMARK_DIR / "temporal_ordering.jsonl",
    "multihop_chain": BENCHMARK_DIR / "multihop_chain.jsonl",
    "atomic_qa_255b": BENCHMARK_DIR / "atomic_qa_255b.jsonl",
}

ITALIAN_STOPWORDS = {
    "il", "lo", "la", "i", "gli", "le", "un", "uno", "una", "di", "del", "dello",
    "della", "dei", "degli", "delle", "a", "al", "allo", "alla", "ai", "agli",
    "alle", "da", "dal", "dallo", "dalla", "in", "nel", "nello", "nella", "nei",
    "negli", "nelle", "su", "sul", "sulla", "con", "per", "tra", "fra", "e", "ed",
    "o", "od", "che", "di", "e", "nel", "dei", "delle", "degli",
}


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


# --- Live OpenAI-Compatible Suite Runner (data/benchmark/*.jsonl) ---

def _content_tokens(text):
    return [t for t in get_tokens(text) if len(t) > 2 and t not in ITALIAN_STOPWORDS]


def parse_mcq_label(text):
    if not text:
        return None
    cleaned = text.strip()
    m = re.match(r"^(?:risposta\s*[:\-]\s*)?\(?([ABCD])\)?(?:\b|[\.\:\)\s])", cleaned, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b([ABCD])\b", cleaned)
    return m2.group(1).upper() if m2 else None


def parse_order_indices(text, expected_len):
    if not text:
        return None
    nums = [int(n) for n in re.findall(r"\b([1-9])\b", text)]
    seen = []
    for n in nums:
        if 1 <= n <= expected_len and n not in seen:
            seen.append(n)
    return seen if len(seen) == expected_len else None


def score_multihop_response(answer_concept, response_text):
    if not response_text:
        return False, 0.0
    ref_norm = " ".join(get_tokens(answer_concept))
    resp_norm = " ".join(get_tokens(response_text))
    ref_ct = set(_content_tokens(answer_concept))
    resp_ct = set(_content_tokens(response_text))
    if not ref_ct:
        hit = bool(ref_norm and ref_norm in resp_norm)
        return hit, 1.0 if hit else 0.0
    overlap = len(ref_ct & resp_ct)
    recall = overlap / len(ref_ct)
    prec = overlap / len(resp_ct) if resp_ct else 0.0
    f1 = (2 * prec * recall / (prec + recall)) if (prec + recall) > 0 else 0.0
    hit = (ref_norm in resp_norm) or (recall >= 0.5)
    return hit, f1


def is_dns_255b_compliant(text):
    if not text:
        return False
    stripped = text.strip()
    if any(c in stripped for c in ('\n', '\r', '"', '\\')):
        return False
    byte_len = len(stripped.encode("utf-8"))
    return 40 <= byte_len <= 255


def build_task_prompt(task_name, item, item_index):
    if task_name == "dag_prerequisite_mcq":
        choices = "\n".join(f"{k}) {v}" for k, v in sorted(item["choices"].items()))
        system = "Rispondi solo con una singola lettera maiuscola (A, B, C oppure D) senza spiegazioni."
        user = f"{item['question']}\n\n{choices}\n\nRisposta:"
        return system, user, {"gold_label": item["answer_label"]}

    if task_name == "temporal_ordering":
        concepts = list(item["concepts"])
        rng = random.Random(f"temporal_ordering:{item_index}:{','.join(item['answer_order'])}")
        shuffled = list(concepts)
        rng.shuffle(shuffled)
        if [c["id"] for c in shuffled] == item["answer_order"] and len(shuffled) > 1:
            shuffled.reverse()
        lines = "\n".join(f"{i}. {c['concept']}" for i, c in enumerate(shuffled, 1))
        id_to_pos = {c["id"]: i for i, c in enumerate(shuffled, 1)}
        gold_order = [id_to_pos[cid] for cid in item["answer_order"]]
        system = (
            "Ordina i concetti dal più antico al più recente. "
            "Rispondi solo con i numeri separati da virgola (esempio: 2, 1, 3)."
        )
        user = f"{item['question']}\n\n{lines}\n\nOrdine:"
        return system, user, {"gold_order": gold_order}

    if task_name == "multihop_chain":
        system = (
            "Rispondi in italiano indicando il nome esatto del concetto ponte "
            "in modo conciso (massimo una frase breve)."
        )
        user = item["question"]
        return system, user, {"answer_concept": item["answer_concept"]}

    if task_name == "atomic_qa_255b":
        system = (
            "Sei un'enciclopedia italiana rigorosa. Rispondi in italiano con una singola "
            "definizione densa e autocontenuta, lunga tra 40 e 255 byte UTF-8 "
            "(massimo ~235 caratteri), senza a capo e senza virgolette doppie."
        )
        user = item["question"]
        return system, user, {"reference_answer": item["reference_answer"]}

    raise ValueError(f"Unsupported benchmark task: {task_name}")


def call_openai_chat(base_url, model, system_prompt, user_prompt, api_key="", timeout=45, temperature=0.0, max_tokens=160):
    url = base_url.rstrip("/")
    if not url.endswith("/chat/completions"):
        url = f"{url}/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    content = body["choices"][0]["message"]["content"]
    return (content or "").strip(), elapsed_ms


def run_benchmark_suite(
    base_url,
    model,
    tasks=None,
    limit=None,
    concurrency=2,
    timeout=45,
    temperature=0.0,
    api_key="",
    benchmark_dir=None,
):
    bdir = Path(benchmark_dir) if benchmark_dir else BENCHMARK_DIR
    selected_tasks = tasks or list(BENCHMARK_FILES.keys())
    suite_results = {}
    raw_records = []

    for task_name in selected_tasks:
        fpath = bdir / f"{task_name}.jsonl"
        if not fpath.exists():
            raise FileNotFoundError(f"Benchmark file not found: {fpath}")
        items = [json.loads(line) for line in fpath.read_text(encoding="utf-8").splitlines() if line.strip()]
        if limit is not None and limit > 0:
            items = items[:limit]

        def _eval_one(idx_item):
            idx, item = idx_item
            sys_p, usr_p, meta = build_task_prompt(task_name, item, idx)
            max_toks = 16 if task_name in ("dag_prerequisite_mcq", "temporal_ordering") else 160
            try:
                reply, latency_ms = call_openai_chat(
                    base_url=base_url,
                    model=model,
                    system_prompt=sys_p,
                    user_prompt=usr_p,
                    api_key=api_key,
                    timeout=timeout,
                    temperature=temperature,
                    max_tokens=max_toks,
                )
                return idx, item, meta, reply, latency_ms, None
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError, OSError) as exc:
                return idx, item, meta, "", 0.0, str(exc)

        latencies = []
        errors = 0
        task_rows = []
        max_workers = max(1, int(concurrency))
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [pool.submit(_eval_one, pair) for pair in enumerate(items)]
            for fut in as_completed(futs):
                task_rows.append(fut.result())
        task_rows.sort(key=lambda r: r[0])

        if task_name == "dag_prerequisite_mcq":
            correct = 0
            valid_fmt = 0
            for idx, item, meta, reply, lat, err in task_rows:
                if err:
                    errors += 1
                    pred = None
                else:
                    latencies.append(lat)
                    pred = parse_mcq_label(reply)
                    if pred is not None:
                        valid_fmt += 1
                    if pred == meta["gold_label"]:
                        correct += 1
                raw_records.append({"task": task_name, "id": item.get("id"), "gold": meta["gold_label"], "pred": pred, "reply": reply, "error": err})
            n = len(task_rows)
            suite_results[task_name] = {
                "evaluated": n,
                "errors": errors,
                "accuracy": round(correct / n, 4) if n else 0.0,
                "format_ok_rate": round(valid_fmt / n, 4) if n else 0.0,
                "latency_ms_median": round(statistics.median(latencies), 1) if latencies else 0.0,
            }

        elif task_name == "temporal_ordering":
            exact = 0
            valid_fmt = 0
            taus = []
            for idx, item, meta, reply, lat, err in task_rows:
                gold = meta["gold_order"]
                if err:
                    errors += 1
                    pred = None
                else:
                    latencies.append(lat)
                    pred = parse_order_indices(reply, len(gold))
                    if pred is not None:
                        valid_fmt += 1
                        if pred == gold:
                            exact += 1
                        # Compare rank positions of each item
                        gold_rank = [gold.index(i) for i in range(1, len(gold) + 1)]
                        pred_rank = [pred.index(i) for i in range(1, len(gold) + 1)]
                        taus.append(calculate_kendall_tau(gold_rank, pred_rank))
                raw_records.append({"task": task_name, "gold": gold, "pred": pred, "reply": reply, "error": err})
            n = len(task_rows)
            suite_results[task_name] = {
                "evaluated": n,
                "errors": errors,
                "exact_match": round(exact / n, 4) if n else 0.0,
                "kendall_tau_mean": round(sum(taus) / len(taus), 4) if taus else 0.0,
                "format_ok_rate": round(valid_fmt / n, 4) if n else 0.0,
                "latency_ms_median": round(statistics.median(latencies), 1) if latencies else 0.0,
            }

        elif task_name == "multihop_chain":
            hits = 0
            f1s = []
            for idx, item, meta, reply, lat, err in task_rows:
                if err:
                    errors += 1
                    hit, f1 = False, 0.0
                else:
                    latencies.append(lat)
                    hit, f1 = score_multihop_response(meta["answer_concept"], reply)
                    if hit:
                        hits += 1
                    f1s.append(f1)
                raw_records.append({"task": task_name, "id": item.get("answer_id"), "gold": meta["answer_concept"], "hit": hit, "f1": round(f1, 4), "reply": reply, "error": err})
            n = len(task_rows)
            suite_results[task_name] = {
                "evaluated": n,
                "errors": errors,
                "concept_hit_rate": round(hits / n, 4) if n else 0.0,
                "token_f1_mean": round(sum(f1s) / len(f1s), 4) if f1s else 0.0,
                "latency_ms_median": round(statistics.median(latencies), 1) if latencies else 0.0,
            }

        elif task_name == "atomic_qa_255b":
            compliant = 0
            rouges = []
            bleus = []
            byte_lens = []
            for idx, item, meta, reply, lat, err in task_rows:
                if err:
                    errors += 1
                    ok = False
                else:
                    latencies.append(lat)
                    ok = is_dns_255b_compliant(reply)
                    if ok:
                        compliant += 1
                    byte_lens.append(len(reply.encode("utf-8")))
                    rouges.append(calculate_rouge_l(meta["reference_answer"], reply))
                    bleus.append(calculate_bleu(meta["reference_answer"], reply))
                raw_records.append({"task": task_name, "id": item.get("id"), "dns_255b_ok": ok, "utf8_bytes": len(reply.encode("utf-8")), "reply": reply, "error": err})
            n = len(task_rows)
            suite_results[task_name] = {
                "evaluated": n,
                "errors": errors,
                "dns_255b_compliance": round(compliant / n, 4) if n else 0.0,
                "rouge_l": round(sum(rouges) / len(rouges), 4) if rouges else 0.0,
                "bleu": round(sum(bleus) / len(bleus), 4) if bleus else 0.0,
                "mean_utf8_bytes": round(sum(byte_lens) / len(byte_lens), 1) if byte_lens else 0.0,
                "latency_ms_median": round(statistics.median(latencies), 1) if latencies else 0.0,
            }

    return suite_results, raw_records


def render_leaderboard_markdown(history):
    benchmarks = history.get("model_benchmarks", {})
    if not benchmarks:
        return "_No model benchmark runs recorded yet._"
    lines = [
        "| Model | Dataset | DAG MCQ Acc | Temporal Exact | Multi-hop Hit | Atomic QA <=255B | Atomic ROUGE-L |",
        "|-------|---------|-------------|----------------|---------------|------------------|----------------|",
    ]
    for model_name, entry in benchmarks.items():
        res = entry.get("results", {})
        ds_ver = entry.get("dataset_version", "-")
        mcq = res.get("dag_prerequisite_mcq", {}).get("accuracy")
        tmp = res.get("temporal_ordering", {}).get("exact_match")
        mhp = res.get("multihop_chain", {}).get("concept_hit_rate")
        dns = res.get("atomic_qa_255b", {}).get("dns_255b_compliance")
        rgl = res.get("atomic_qa_255b", {}).get("rouge_l")
        fmt = lambda v: f"{v*100:.1f}%" if isinstance(v, (int, float)) else "-"
        fmt_f = lambda v: f"{v:.3f}" if isinstance(v, (int, float)) else "-"
        lines.append(
            f"| `{model_name}` | `{ds_ver}` | {fmt(mcq)} | {fmt(tmp)} | {fmt(mhp)} | {fmt(dns)} | {fmt_f(rgl)} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Evaluate model predictions or live OpenAI-compatible models against Small Worlds.")
    parser.add_argument("--predictions", type=str, help="Path to offline predictions JSONL file.")
    parser.add_argument("--base-url", type=str, help="OpenAI-compatible API base URL (e.g. http://127.0.0.1:11434/v1).")
    parser.add_argument("--model", type=str, help="Model identifier to send in OpenAI chat/completions requests.")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""), help="Optional API key (defaults to OPENAI_API_KEY env var).")
    parser.add_argument("--tasks", type=str, default=",".join(BENCHMARK_FILES.keys()), help="Comma-separated benchmark tasks to run in live mode.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on items per task (recommended for smoke runs).")
    parser.add_argument("--concurrency", type=int, default=2, help="Parallel requests for live mode (default: 2).")
    parser.add_argument("--timeout", type=int, default=45, help="Per-request HTTP timeout in seconds (default: 45).")
    parser.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature for live mode (default: 0.0).")
    parser.add_argument("--save-predictions", type=str, help="Optional JSONL path to save raw model responses.")
    parser.add_argument("--markdown-table", action="store_true", help="Print Markdown leaderboard from data/metrics_history.json and exit.")
    parser.add_argument("--model-name", type=str, default="evaluation_run", help="Identifier of the evaluated model in metrics_history.json.")
    parser.add_argument("--dataset-version", type=str, default="v1.0.0", help="Dataset version target.")
    parser.add_argument("--generate-mock", type=str, help="Path to generate a mock predictions file for testing.")
    parser.add_argument("--dry-run", action="store_true", help="Print metrics without modifying data/metrics_history.json.")
    args = parser.parse_args()

    if args.markdown_table:
        history = json.loads(HISTORY_PATH.read_text(encoding="utf-8")) if HISTORY_PATH.exists() else {}
        print(render_leaderboard_markdown(history))
        sys.exit(0)

    if args.base_url:
        if not args.model:
            print("✗ --model is required when using --base-url.")
            sys.exit(1)
        tasks = [t.strip() for t in args.tasks.split(",") if t.strip()]
        invalid = [t for t in tasks if t not in BENCHMARK_FILES]
        if invalid:
            print(f"✗ Unknown benchmark tasks: {', '.join(invalid)}")
            sys.exit(1)
        model_label = args.model_name if args.model_name != "evaluation_run" else args.model
        results, raw_records = run_benchmark_suite(
            base_url=args.base_url,
            model=args.model,
            tasks=tasks,
            limit=args.limit,
            concurrency=args.concurrency,
            timeout=args.timeout,
            temperature=args.temperature,
            api_key=args.api_key,
        )
        if args.save_predictions:
            out_p = Path(args.save_predictions)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(
                "\n".join(json.dumps(r, ensure_ascii=False) for r in raw_records) + "\n",
                encoding="utf-8",
            )
            print(f"✓ Saved {len(raw_records)} raw responses to {out_p}")
    else:
        gt = load_ground_truth()
        if not gt:
            print("✗ No ground truth definitions found in seeds.")
            sys.exit(1)

        if args.generate_mock:
            generate_mock_predictions(gt, args.generate_mock)
            sys.exit(0)

        if not args.predictions:
            print("✗ Please provide --predictions (offline) or --base-url + --model (live).")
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
        model_label = args.model_name

    print("\n" + "=" * 56)
    print("MODEL BENCHMARK RESULTS")
    print("=" * 56)
    print(f"  Model name     : {model_label}")
    print(f"  Dataset version: {args.dataset_version}")
    print("-" * 56)

    for task, metrics in results.items():
        if metrics:
            print(f"▸ Task: {task.upper()}")
            for k, v in metrics.items():
                print(f"  - {k:<22s}: {v}")
    print("=" * 56)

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

    history["model_benchmarks"][model_label] = {
        "timestamp": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "dataset_version": args.dataset_version,
        "limit_per_task": args.limit,
        "results": results,
    }

    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"\n✓ Appended benchmark to {HISTORY_PATH.name} under '{model_label}'.")


if __name__ == "__main__":
    main()
