from __future__ import annotations

import csv
import random
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from build_audit_pack import (
    DETERMINERS, SAMPLING_ALGORITHM_VERSION, build_audit_pack, build_items,
    make_balanced_sample, read_inventory, read_templates, validate_sample_constraints,
)


def fixture_inventory(path: Path) -> None:
    fields = ["noun", "semantic_stratum", *(f"{d}_example" for d in DETERMINERS)]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for i in range(51):
            row = {"noun": f"noun{i:02d}", "semantic_stratum": "test"}
            row.update({f"{d}_example": f"{d} noun{i:02d} is recorded." for d in DETERMINERS})
            writer.writerow(row)


def fixture_templates(path: Path) -> None:
    values = [f"Template {i:02d}, {{det}} {{noun}}" for i in range(30)]
    path.write_text("TEMPLATES = " + repr(values) + "\n", encoding="utf-8")


def sample_cells(seed: int = 0):
    nouns = [f"noun{i:02d}" for i in range(51)]
    templates = [(f"T{i:02d}", f"Template {i:02d}, {{det}} {{noun}}") for i in range(30)]
    return make_balanced_sample(nouns, templates, seed=seed)


class AuditPackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.inventory = self.root / "inventory.csv"
        self.templates = self.root / "templates.py"
        fixture_inventory(self.inventory)
        fixture_templates(self.templates)

    def tearDown(self):
        self.tmp.cleanup()

    def test_algorithm_version_is_explicit(self):
        self.assertEqual(SAMPLING_ALGORITHM_VERSION, "2.0.0")

    def test_all_required_constraints(self):
        rows = sample_cells(0)
        cells = [(r["noun"], r["template_id"], r["determiner"]) for r in rows]
        summary = validate_sample_constraints(cells)
        self.assertEqual(len(cells), 1020)
        self.assertEqual(len(set(cells)), 1020)
        self.assertEqual(set(summary["noun"].values()), {20})
        self.assertEqual(set(summary["template_id"].values()), {34})
        self.assertEqual(set(summary["determiner"].values()), {85})
        self.assertEqual((summary["template_determiner_min"], summary["template_determiner_max"]), (2, 3))
        self.assertEqual(summary["noun_template_count"], 1020)
        self.assertEqual((summary["noun_determiner_min"], summary["noun_determiner_max"]), (1, 2))

    def test_every_template_determiner_pair_is_covered(self):
        rows = sample_cells(0)
        counts = Counter((r["template_id"], r["determiner"]) for r in rows)
        self.assertEqual(len(counts), 360)
        self.assertEqual(set(counts.values()), {2, 3})

    def test_no_noun_repeats_a_template(self):
        rows = sample_cells(0)
        counts = Counter((r["noun"], r["template_id"]) for r in rows)
        self.assertEqual(len(counts), 51 * 20)
        self.assertEqual(set(counts.values()), {1})

    def test_noun_determiner_pairs_occur_once_or_twice(self):
        rows = sample_cells(0)
        counts = Counter((r["noun"], r["determiner"]) for r in rows)
        self.assertEqual(len(counts), 51 * 12)
        self.assertEqual(set(counts.values()), {1, 2})

    def test_axis_permutations_are_seeded_and_independent(self):
        a = sample_cells(0)
        b = sample_cells(0)
        c = sample_cells(1)
        self.assertEqual(a, b)
        self.assertNotEqual(
            {(r["noun"], r["template_id"], r["determiner"]) for r in a},
            {(r["noun"], r["template_id"], r["determiner"]) for r in c},
        )

    def test_identical_content_independent_reviewer_order_stable_ids(self):
        inventory = read_inventory(self.inventory)
        templates = read_templates(self.templates)
        items = build_items(inventory, templates)
        self.assertEqual(len(items), 1662)
        self.assertEqual(len({r["item_id"] for r in items}), 1662)
        a, b = list(items), list(items)
        random.Random(1701).shuffle(a)
        random.Random(2903).shuffle(b)
        self.assertEqual({r["item_id"] for r in a}, {r["item_id"] for r in b})
        self.assertNotEqual([r["item_id"] for r in a], [r["item_id"] for r in b])
        self.assertTrue(all("status" not in key and "reserve" not in key for row in items for key in row))

    def test_manifest_records_algorithm_and_seed(self):
        manifest = build_audit_pack(self.inventory, self.templates, self.root / "out")
        self.assertEqual(manifest["sampling_algorithm_version"], "2.0.0")
        self.assertEqual(manifest["sample_seed"], 0)
        self.assertEqual(manifest["sample_design"], "balanced_three_axis_permutation")

    def test_wrong_inventory_hash_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            build_audit_pack(self.inventory, self.templates, self.root / "out", "0" * 64)

    def test_missing_inventory_is_rejected(self):
        with self.assertRaises(FileNotFoundError):
            read_inventory(self.root / "missing.csv")

    def test_duplicate_noun_is_rejected(self):
        rows = list(csv.DictReader(self.inventory.open(encoding="utf-8")))
        rows[-1]["noun"] = rows[0]["noun"]
        with self.inventory.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "unique"):
            read_inventory(self.inventory)

    def test_missing_base_assessment_sentence_is_rejected(self):
        rows = list(csv.DictReader(self.inventory.open(encoding="utf-8")))
        rows[0]["this_example"] = ""
        with self.inventory.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        with self.assertRaisesRegex(ValueError, "Missing base example"):
            read_inventory(self.inventory)

    def test_wrong_template_quota_is_rejected(self):
        bad = self.root / "bad_templates.py"
        bad.write_text("TEMPLATES = ['only one, {det} {noun}']\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "30 templates"):
            read_templates(bad)


if __name__ == "__main__":
    unittest.main()
