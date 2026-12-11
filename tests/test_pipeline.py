#!/usr/bin/env python3
"""Unit tests for Small Worlds pipeline scripts: anchors, training formats, evaluation, graph, and benchmarks."""

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark_model  # noqa: E402
import entropy_audit  # noqa: E402
import evaluate_dataset  # noqa: E402
import export_benchmark  # noqa: E402
import export_graph  # noqa: E402
import format_training  # noqa: E402
import gen_anchors  # noqa: E402


def sample_records():
    return [
        {
            "id": "AST-901",
            "slug": "origine-prova",
            "year": -13800000000,
            "year_display": "~13,8 miliardi di anni fa",
            "era": "origins",
            "category": "AST",
            "discipline": "cosmology",
            "concept": "Origine prova",
            "question": "Che cos'è l'origine prova?",
            "answer": "L'origine prova descrive lo stato primordiale del cosmo usato come radice del grafo.",
            "author": None,
            "source_work": None,
            "prerequisites": [],
            "level": 1,
            "tags": ["cosmologia"],
            "anchors": ["<AST>", "<DISC:COSMOLOGY>", "<ERA:ORIGINS>", "<L1>", "<DEPTH:0>", "<ROOT>"],
        },
        {
            "id": "PHY-902",
            "slug": "forza-prova",
            "year": 1687,
            "year_display": "1687",
            "era": "scientific_rev",
            "category": "PHY",
            "discipline": "mechanics",
            "concept": "Forza prova",
            "question": "Che cos'è la forza prova?",
            "answer": "La forza prova è un'interazione meccanica che modifica lo stato di moto di un corpo.",
            "author": "Isaac Newton",
            "source_work": "Principia",
            "prerequisites": ["AST-901"],
            "level": 2,
            "tags": ["meccanica"],
            "anchors": ["<PHY>", "<DISC:MECHANICS>", "<ERA:SCIENTIFIC_REV>", "<L2>", "<DEPTH:SHALLOW>", "<CROSS>"],
        },
    ]


class TestPipelineScripts(unittest.TestCase):
    def test_gen_anchors_assigns_root_leaf_and_cross_category(self):
        recs = sample_records()
        # Add a third record with prerequisites from two different categories (AST and PHY)
        recs.append({
            "id": "MAT-903",
            "slug": "modello-prova",
            "year": 1800,
            "year_display": "1800",
            "era": "industrial",
            "category": "MAT",
            "discipline": "applied",
            "concept": "Modello prova",
            "question": "Che cos'è il modello prova?",
            "answer": "Il modello prova unisce cosmologia e meccanica in un sistema di equazioni.",
            "author": None,
            "source_work": None,
            "prerequisites": ["AST-901", "PHY-902"],
            "level": 3,
            "tags": ["modello"],
        })
        anchor_map = gen_anchors.compute_anchors(recs)
        self.assertIn("<ROOT>", anchor_map["AST-901"])
        self.assertIn("<AST>", anchor_map["AST-901"])
        self.assertIn("<HAS_AUTHOR>", anchor_map["PHY-902"])
        self.assertIn("<HAS_SOURCE>", anchor_map["PHY-902"])
        self.assertIn("<CROSS>", anchor_map["MAT-903"])
        self.assertIn("<LEAF>", anchor_map["MAT-903"])

    def test_format_training_generators(self):
        recs = sample_records()
        id_map = {r["id"]: r for r in recs}

        qa = format_training.format_qa(recs[0])
        self.assertEqual(qa["format"], "qa_it")
        self.assertTrue(qa["text"].startswith("D: "))

        defn = format_training.format_definition(recs[0])
        self.assertEqual(defn["format"], "definition_it")

        temp = format_training.format_temporal(recs[1])
        self.assertIn("Isaac Newton", temp["text"])

        cloze = format_training.format_cloze(recs[0])
        self.assertIn("_____", cloze["text"])

        cat = format_training.format_categorization(recs[1])
        self.assertIn("Categoria: PHY", cat["text"])

        anch = format_training.format_anchored_def(recs[0])
        self.assertIn("<ROOT>", anch["text"])

        anch_qa = format_training.format_anchored_qa(recs[0])
        self.assertIn("D: ", anch_qa["text"])

        self.assertIsNone(format_training.format_prerequisite_chain(recs[0], id_map))
        chain = format_training.format_prerequisite_chain(recs[1], id_map)
        self.assertIsNotNone(chain)
        self.assertIn("Origine prova", chain["text"])

    def test_evaluate_dataset_metrics_and_regression_detection(self):
        recs = sample_records()
        metrics = evaluate_dataset.compute_metrics(recs)
        self.assertEqual(metrics["total_definitions"], 2)
        self.assertEqual(metrics["dns_255b_compliance_ratio"], 1.0)
        self.assertEqual(metrics["roots_count"], 1)
        self.assertEqual(metrics["cross_category_ratio"], 1.0)
        self.assertGreater(metrics["gulpease_mean"], 20.0)
        self.assertGreater(metrics["answer_ttr"], 0.5)

        # Break-test: dropping compliance, DAG depth, or Gulpease readability must trigger regressions
        degraded = dict(metrics)
        degraded["dns_255b_compliance_ratio"] = 0.95
        degraded["dag_depth"] = 0
        degraded["gulpease_mean"] = metrics["gulpease_mean"] - 8.0
        regressions = evaluate_dataset.check_regressions(degraded, {**metrics, "dag_depth": 5})
        self.assertEqual(len(regressions), 3)

    def test_benchmark_model_qa_and_tasks(self):
        recs = sample_records()
        gt = {r["id"]: r for r in recs}
        preds = [
            {"id": "AST-901", "task": "qa", "predicted": recs[0]["answer"]},
            {"id": "PHY-902", "task": "prerequisite", "predicted": ["AST-901"]},
            {"id": "AST-901", "task": "temporal", "predicted_year": -13800000000},
            {"id": "PHY-902", "task": "temporal", "predicted_year": 1687},
            {
                "id": "PHY-902",
                "task": "anchor_comparison",
                "predicted_anchored": recs[1]["answer"],
                "predicted_unanchored": recs[1]["answer"][:40],
            },
        ]
        res = benchmark_model.evaluate_predictions(preds, gt)
        self.assertEqual(res["qa"]["bleu"], 1.0)
        self.assertEqual(res["qa"]["rouge_l"], 1.0)
        self.assertEqual(res["prerequisites"]["f1"], 1.0)
        self.assertEqual(res["temporal"]["mae_years"], 0.0)
        self.assertGreater(res["anchor_effectiveness"]["delta_bleu"], 0.0)

    def test_export_graph_stats_match_seed_count(self):
        recs = sample_records()
        stats = export_graph.compute_stats(recs)
        self.assertEqual(stats["total_nodes"], 2)
        self.assertEqual(stats["total_edges"], 1)
        self.assertEqual(stats["roots"], 1)
        self.assertEqual(stats["orphans"], 1)
        self.assertEqual(stats["max_depth"], 1)

    def test_export_benchmark_dag_mcq_and_multihop(self):
        recs = sample_records()
        # Add 3 more non-ancestor records in PHY so 4-way MCQ can draw 3 distractors
        for i in range(3):
            recs.append({
                "id": f"PHY-91{i}",
                "slug": f"distrattore-prova-{i}",
                "year": 1700 + i * 10,
                "year_display": str(1700 + i * 10),
                "era": "scientific_rev",
                "category": "PHY",
                "discipline": "mechanics",
                "concept": f"Distrattore prova {i}",
                "question": f"Che cos'è il distrattore prova {i}?",
                "answer": f"Il distrattore prova {i} serve a verificare la scelta multipla senza antenati nel grafo.",
                "author": None,
                "source_work": None,
                "prerequisites": [],
                "level": 2,
                "tags": ["meccanica"],
            })
        ancestors = export_benchmark.compute_ancestors(recs)
        mcq = export_benchmark.build_prerequisite_mcq(recs, ancestors, seed=42)
        self.assertEqual(len(mcq), 1)
        self.assertEqual(mcq[0]["answer_id"], "AST-901")
        self.assertEqual(len(mcq[0]["choices"]), 4)

    def test_entropy_audit_computes_information_metrics(self):
        recs = sample_records()
        rep = entropy_audit.compute_entropy_report(recs)
        self.assertEqual(rep["total_definitions"], 2)
        self.assertGreater(rep["unigram_entropy_bits"], 3.0)
        self.assertGreater(rep["corpus_zlib_ratio"], 0.4)
        self.assertAlmostEqual(rep["balance_entropy"]["categories_norm_h"], 1.0, places=4)

    def test_live_benchmark_runner_and_parsers(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

        self.assertEqual(benchmark_model.parse_mcq_label("Risposta: B."), "B")
        self.assertEqual(benchmark_model.parse_mcq_label("(D)"), "D")
        self.assertIsNone(benchmark_model.parse_mcq_label("nessuna lettera"))
        self.assertEqual(benchmark_model.parse_order_indices("Ordine: 3, 1, 2", 3), [3, 1, 2])
        self.assertIsNone(benchmark_model.parse_order_indices("1, 1, 2", 3))
        self.assertTrue(benchmark_model.is_dns_255b_compliant("A" * 120))
        self.assertFalse(benchmark_model.is_dns_255b_compliant("A" * 256))
        self.assertFalse(benchmark_model.is_dns_255b_compliant('Contiene "virgolette" ' + "a" * 50))
        hit, f1 = benchmark_model.score_multihop_response(
            "Interazioni fondamentali",
            "Il concetto ponte sono le interazioni fondamentali della fisica.",
        )
        self.assertTrue(hit)
        self.assertGreater(f1, 0.3)

        class _StubHandler(BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(length).decode("utf-8"))
                sys_msg = req["messages"][0]["content"]
                if "singola lettera" in sys_msg:
                    reply = "C"
                elif "dal più antico al più recente" in sys_msg:
                    reply = "3, 2, 1"
                elif "concetto ponte" in sys_msg:
                    reply = "Interazioni fondamentali"
                else:
                    reply = (
                        "Il Big Bang è l'origine cosmologica dell'universo da uno stato di "
                        "estrema densità e temperatura circa 13,8 miliardi di anni fa."
                    )
                body = json.dumps({"choices": [{"message": {"content": reply}}]}).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        try:
            results, raw = benchmark_model.run_benchmark_suite(
                base_url=f"http://127.0.0.1:{port}/v1",
                model="stub-model",
                limit=2,
                concurrency=2,
                timeout=10,
            )
        finally:
            server.shutdown()
            server.server_close()

        self.assertEqual(len(raw), 8)
        self.assertEqual(results["dag_prerequisite_mcq"]["evaluated"], 2)
        self.assertEqual(results["dag_prerequisite_mcq"]["errors"], 0)
        self.assertEqual(results["temporal_ordering"]["format_ok_rate"], 1.0)
        self.assertEqual(results["multihop_chain"]["evaluated"], 2)
        self.assertEqual(results["atomic_qa_255b"]["dns_255b_compliance"], 1.0)

        md = benchmark_model.render_leaderboard_markdown({
            "model_benchmarks": {"stub-model": {"dataset_version": "v1.0.0", "results": results}}
        })
        self.assertIn("| `stub-model` |", md)

    def test_metadata_and_metrics_history_cleanliness(self):
        meta = json.loads((ROOT / "metadata.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(meta["total_definitions"], 1083)
        self.assertIn("dataset_sha256", meta)
        self.assertNotIn("generated_at", meta)
        self.assertNotIn("INF_networks", meta["disciplines"])
        self.assertNotIn("MUS_composer", meta["disciplines"])

        history = json.loads((ROOT / "data" / "metrics_history.json").read_text(encoding="utf-8"))
        self.assertNotIn("mock_llm_v1", history.get("model_benchmarks", {}))


if __name__ == "__main__":
    unittest.main(verbosity=2)
