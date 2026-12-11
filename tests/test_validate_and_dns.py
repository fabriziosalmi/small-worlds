#!/usr/bin/env python3
"""Break-tests and structural integrity tests for Small Worlds v1.0 Q&A and DNS TXT export."""

import copy
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import export_dns  # noqa: E402
import validate  # noqa: E402


def make_valid_record():
    return {
        "id": "AST-901",
        "slug": "concetto-di-prova",
        "year": -13800000000,
        "year_display": "~13,8 miliardi di anni fa",
        "era": "origins",
        "category": "AST",
        "discipline": "cosmology",
        "concept": "Concetto di prova",
        "question": "Che cos'è il concetto di prova?",
        "answer": "Il concetto di prova descrive in modo rigoroso un fenomeno fisico misurabile con parametri verificati.",
        "author": None,
        "source_work": None,
        "prerequisites": [],
        "level": 1,
        "tags": ["cosmologia", "prova"],
    }


class TestValidateAndDnsBreakTests(unittest.TestCase):
    def test_valid_record_passes(self):
        rec = make_valid_record()
        self.assertEqual(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)
        wire = export_dns.encode_txt_wire_rdata(rec["answer"])
        self.assertEqual(wire[0], len(rec["answer"].encode("utf-8")))
        self.assertEqual(len(wire), 1 + wire[0])

    def test_exact_255_utf8_bytes_passes(self):
        rec = make_valid_record()
        # 'è' is 2 UTF-8 bytes: 'A' + 252*'a' + 'è' + '.' = 1 + 251 + 2 + 1 = 255 UTF-8 bytes (254 chars)
        ans = "A" + ("a" * 251) + "è."
        self.assertEqual(len(ans), 254)
        self.assertEqual(len(ans.encode("utf-8")), 255)
        rec["answer"] = ans
        self.assertEqual(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)
        wire = export_dns.encode_txt_wire_rdata(ans)
        self.assertEqual(wire[0], 255)
        self.assertEqual(len(wire), 256)

    def test_250_chars_but_256_utf8_bytes_fails_both_validator_and_wire_encoder(self):
        """Critical RFC 1035 break-test: <=255 Unicode chars that encode to >255 UTF-8 octets MUST fail."""
        rec = make_valid_record()
        # 1 + 242 + (6 * 2) + 1 = 256 UTF-8 bytes, yet only 250 Unicode code points!
        ans = "A" + ("a" * 242) + "àèéìòù."
        self.assertEqual(len(ans), 250)
        self.assertEqual(len(ans.encode("utf-8")), 256)
        rec["answer"] = ans
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)
        with self.assertRaises(ValueError):
            export_dns.encode_txt_wire_rdata(ans)

    def test_legacy_english_fields_rejected(self):
        rec = make_valid_record()
        rec["concept_en"] = "Test Concept"
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)

    def test_em_dash_and_en_dash_rejected(self):
        for dash in ("\u2014", "\u2013"):
            rec = make_valid_record()
            rec["answer"] = f"Il concetto {dash} con trattino lungo non ammesso."
            self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)

    def test_english_decimal_in_year_display_rejected(self):
        rec = make_valid_record()
        rec["year_display"] = "~13.8 miliardi di anni fa"
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)

    def test_bce_confused_with_bp_rejected(self):
        rec = make_valid_record()
        rec["year"] = -10000
        rec["year_display"] = "~10.000 anni fa"
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()), 0)

    def test_invalid_dns_slug_and_cname_collision_rejected(self):
        for bad_slug in ("Big-Bang", "-inizio", "fine-", "a" * 64, "ast-901", "spazio qui"):
            rec = make_valid_record()
            rec["slug"] = bad_slug
            self.assertGreater(
                validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids=set()),
                0,
                msg=f"Expected slug {bad_slug!r} to fail",
            )

    def test_quotes_newlines_or_missing_question_mark_rejected(self):
        rec1 = make_valid_record()
        rec1["question"] = "Che cos'è il concetto senza punto interrogativo."
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec1)], retired_ids=set()), 0)

        rec2 = make_valid_record()
        rec2["answer"] = 'Il concetto contiene "virgolette doppie" che spezzano il TXT.'
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec2)], retired_ids=set()), 0)
        with self.assertRaises(ValueError):
            export_dns.encode_txt_wire_rdata(rec2["answer"])

    def test_retired_id_and_forward_prerequisite_rejected(self):
        rec = make_valid_record()
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec)], retired_ids={"AST-901"}), 0)

        rec_a = copy.deepcopy(rec)
        rec_b = make_valid_record()
        rec_b["id"] = "AST-902"
        rec_b["slug"] = "secondo-concetto"
        rec_b["concept"] = "Secondo concetto"
        rec_a["prerequisites"] = ["AST-902"]  # Forward reference!
        self.assertGreater(
            validate.validate_definitions([("test.jsonl", 1, rec_a), ("test.jsonl", 2, rec_b)], retired_ids=set()),
            0,
        )

    def test_near_duplicate_answer_rejected(self):
        rec1 = make_valid_record()
        rec2 = make_valid_record()
        rec2["id"] = "AST-902"
        rec2["slug"] = "secondo-concetto-prova"
        rec2["concept"] = "Secondo concetto di prova"
        rec2["question"] = "Qual è il secondo concetto di prova?"
        # Paraphrased near-duplicate sharing almost all content tokens
        rec2["answer"] = "Il secondo concetto di prova descrive in modo rigoroso un fenomeno fisico misurabile con parametri verificati."
        self.assertGreater(
            validate.validate_definitions([("test.jsonl", 1, rec1), ("test.jsonl", 2, rec2)], retired_ids=set()),
            0,
        )

    def test_non_canonical_discipline_alias_rejected(self):
        rec_inf = make_valid_record()
        rec_inf["id"] = "INF-901"
        rec_inf["category"] = "INF"
        rec_inf["discipline"] = "networks"
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec_inf)], retired_ids=set()), 0)

        rec_mus = make_valid_record()
        rec_mus["id"] = "MUS-901"
        rec_mus["category"] = "MUS"
        rec_mus["discipline"] = "composer"
        self.assertGreater(validate.validate_definitions([("test.jsonl", 1, rec_mus)], retired_ids=set()), 0)

    def test_dns_zone_has_glue_deterministic_serial_and_rejects_ns1_slug(self):
        rec1 = make_valid_record()
        rec2 = make_valid_record()
        rec2["id"] = "PHY-902"
        rec2["slug"] = "concetto-derivato"
        rec2["category"] = "PHY"
        rec2["discipline"] = "mechanics"
        rec2["concept"] = "Concetto derivato"
        rec2["prerequisites"] = ["AST-901"]
        records1, zone1 = export_dns.build_dns_records([rec1, rec2])
        _, zone2 = export_dns.build_dns_records([rec1, rec2])
        self.assertEqual(zone1, zone2)
        self.assertIn("ns1 IN A 127.0.0.1", zone1)
        self.assertIn('_prereq.concetto-derivato', zone1)
        self.assertTrue(any(r["owner"] == "_prereq.concetto-derivato" and r["rdata"] == "concetto-di-prova" for r in records1))

        bad_rec = make_valid_record()
        bad_rec["slug"] = "ns1"
        with self.assertRaises(ValueError):
            export_dns.build_dns_records([bad_rec])

    def test_full_dataset_and_dns_zone_integrity(self):
        all_defs, json_err = validate.load_seed_files()
        self.assertEqual(json_err, 0)
        self.assertGreaterEqual(len(all_defs), 1058)

        # Full v1.0 validation must pass with 0 errors across all items and all 9 eras
        self.assertEqual(validate.validate_definitions(all_defs), 0)

        objs = [o for _, _, o in all_defs]
        with_prereqs = sum(1 for o in objs if o.get("prerequisites"))
        records, zone_text = export_dns.build_dns_records(objs)
        self.assertEqual(len(records), len(objs) * 4 + with_prereqs)
        self.assertIn("$ORIGIN qa.small-worlds.example.", zone_text)
        self.assertIn("ns1 IN A 127.0.0.1", zone_text)
        self.assertIn("_prereq.interazioni-fondamentali", zone_text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
