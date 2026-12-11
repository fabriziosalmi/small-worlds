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

    def test_entropy_audit_computes_information_metrics(self):
        recs = sample_records()
        rep = entropy_audit.compute_entropy_report(recs)
        self.assertEqual(rep["total_definitions"], 2)
        self.assertGreater(rep["unigram_entropy_bits"], 3.0)
        self.assertGreater(rep["corpus_zlib_ratio"], 0.4)
        self.assertAlmostEqual(rep["balance_entropy"]["categories_norm_h"], 1.0, places=4)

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
