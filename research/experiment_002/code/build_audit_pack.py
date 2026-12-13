#!/usr/bin/env python3
"""Build blinded, independently ordered lexical-audit workbooks for Experiment 002.

This script creates reviewer CSVs only. It does not approve nouns, adjudicate
ratings, create a final dataset, or alter the frozen experiment protocol.

The 1,020 full-grid sample uses a seeded, balanced systematic design. It selects
20 distinct noun/template/determiner cells per noun and guarantees the
pre-registered 20/34/85 margins. The exact selected IDs and all seeds are
recorded in the manifest. This is not claimed to be a uniform draw from all
possible balanced samples.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable

SINGULAR = ("this", "that", "one", "each", "every", "another")
PLURAL = ("these", "those", "two", "many", "several", "both")
DETERMINERS = SINGULAR + PLURAL
EXPECTED_NOUNS = 51
EXPECTED_TEMPLATES = 30
SAMPLE_SEED = 0
REVIEWER_ORDER_SEEDS = {"reviewer_A": 1701, "reviewer_B": 2903}
OUTPUT_FIELDS = ("item_id", "item_type", "text", "noun", "template_id", "determiner")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(*parts: str) -> str:
    payload = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def read_inventory(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"noun", "semantic_stratum", *(f"{d}_example" for d in DETERMINERS)}
    if not rows or not required.issubset(rows[0]):
        missing = sorted(required - set(rows[0] if rows else []))
        raise ValueError(f"Inventory is empty or missing columns: {missing}")
    nouns = [row["noun"].strip() for row in rows]
    if any(not noun for noun in nouns):
        raise ValueError("Inventory contains an empty noun.")
    if len(nouns) != EXPECTED_NOUNS or len(set(nouns)) != EXPECTED_NOUNS:
        raise ValueError(f"Expected exactly {EXPECTED_NOUNS} unique candidate/reserve nouns.")
    for row in rows:
        for det in DETERMINERS:
            if not row[f"{det}_example"].strip():
                raise ValueError(f"Missing base example: {row['noun']} / {det}")
    return rows


def read_templates(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    values = None
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "TEMPLATES"
            for target in node.targets
        ):
            values = ast.literal_eval(node.value)
            break
    if not isinstance(values, list) or len(values) != EXPECTED_TEMPLATES:
        raise ValueError(f"Expected {EXPECTED_TEMPLATES} templates in {path}.")
    if len(set(values)) != EXPECTED_TEMPLATES:
        raise ValueError("Template list contains duplicates.")
    for template in values:
        if template.count("{det}") != 1 or template.count("{noun}") != 1:
            raise ValueError(f"Template must contain one {{det}} and one {{noun}}: {template}")
    return [(f"T{i:02d}", template) for i, template in enumerate(values)]


def make_balanced_sample(
    nouns: list[str],
    templates: list[tuple[str, str]],
    determiners: tuple[str, ...] = DETERMINERS,
    seed: int = SAMPLE_SEED,
) -> list[dict[str, str]]:
    """Seeded systematic sample with exact three-way margins and no duplicate cells."""
    if len(nouns) != 51 or len(templates) != 30 or len(determiners) != 12:
        raise ValueError("Balanced sample requires 51 nouns, 30 templates and 12 determiners.")
    rng = random.Random(seed)
    noun_order = list(nouns)
    template_order = list(templates)
    determiner_order = list(determiners)
    rng.shuffle(noun_order)
    rng.shuffle(template_order)
    rng.shuffle(determiner_order)

    sampled: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()
    for k in range(51 * 20):
        noun = noun_order[k // 20]
        template_id, template = template_order[k % 30]
        determiner = determiner_order[k % 12]
        cell = (noun, template_id, determiner)
        if cell in seen:
            raise AssertionError(f"Duplicate sampled cell: {cell}")
        seen.add(cell)
        sampled.append({
            "item_id": stable_id("full_grid_sample", noun, template_id, determiner),
            "item_type": "full_grid_sample",
            "text": template.format(det=determiner, noun=noun),
            "noun": noun,
            "template_id": template_id,
            "determiner": determiner,
        })

    noun_counts = Counter(row["noun"] for row in sampled)
    template_counts = Counter(row["template_id"] for row in sampled)
    determiner_counts = Counter(row["determiner"] for row in sampled)
    if set(noun_counts.values()) != {20}:
        raise AssertionError(f"Noun margin failed: {noun_counts}")
    if set(template_counts.values()) != {34}:
        raise AssertionError(f"Template margin failed: {template_counts}")
    if set(determiner_counts.values()) != {85}:
        raise AssertionError(f"Determiner margin failed: {determiner_counts}")
    return sampled


def build_items(
    inventory: list[dict[str, str]],
    templates: list[tuple[str, str]],
    sample_seed: int = SAMPLE_SEED,
) -> list[dict[str, str]]:
    items: list[dict[str, str]] = []
    for row in inventory:
        noun = row["noun"].strip()
        for det in DETERMINERS:
            items.append({
                "item_id": stable_id("noun_base", noun, det),
                "item_type": "noun_base",
                "text": row[f"{det}_example"].strip(),
                "noun": noun,
                "template_id": "",
                "determiner": det,
            })
    for template_id, template in templates:
        items.append({
            "item_id": stable_id("template", template_id),
            "item_type": "template",
            "text": template,
            "noun": "",
            "template_id": template_id,
            "determiner": "",
        })
    items.extend(make_balanced_sample(
        [row["noun"].strip() for row in inventory], templates, seed=sample_seed
    ))
    if len(items) != 1662 or len({row["item_id"] for row in items}) != 1662:
        raise AssertionError("Expected 1,662 unique audit items (612 + 30 + 1,020).")
    return items


def write_reviewer_csv(path: Path, items: list[dict[str, str]], seed: int) -> str:
    ordered = list(items)
    random.Random(seed).shuffle(ordered)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_FIELDS)
        writer.writeheader()
        writer.writerows({key: row[key] for key in OUTPUT_FIELDS} for row in ordered)
    return sha256_bytes(path.read_bytes())


def build_audit_pack(
    inventory_path: Path,
    templates_path: Path,
    out_dir: Path,
    expected_inventory_sha256: str | None = None,
) -> dict:
    inventory_bytes = inventory_path.read_bytes()
    inventory_hash = sha256_bytes(inventory_bytes)
    if expected_inventory_sha256 and inventory_hash != expected_inventory_sha256:
        raise ValueError("Inventory SHA-256 does not match the expected hash.")
    templates_bytes = templates_path.read_bytes()
    templates_hash = sha256_bytes(templates_bytes)

    inventory = read_inventory(inventory_path)
    templates = read_templates(templates_path)
    items = build_items(inventory, templates)
    out_dir.mkdir(parents=True, exist_ok=True)

    reviewer_hashes = {}
    for reviewer, seed in REVIEWER_ORDER_SEEDS.items():
        reviewer_hashes[reviewer] = write_reviewer_csv(
            out_dir / f"{reviewer}_audit.csv", items, seed
        )

    manifest = {
        "experiment": "002",
        "status": "PILOT_AND_INSTRUCTION_FREEZE_REQUIRED_BEFORE_FORMAL_DISTRIBUTION",
        "item_count": len(items),
        "item_type_counts": dict(Counter(row["item_type"] for row in items)),
        "sample_design": "seeded_balanced_systematic_without_replacement",
        "sample_seed": SAMPLE_SEED,
        "reviewer_order_seeds": REVIEWER_ORDER_SEEDS,
        "inventory_sha256": inventory_hash,
        "templates_source_sha256": templates_hash,
        "reviewer_file_sha256": reviewer_hashes,
        "sample_margins": {
            "noun": dict(sorted(Counter(r["noun"] for r in items if r["item_type"] == "full_grid_sample").items())),
            "template_id": dict(sorted(Counter(r["template_id"] for r in items if r["item_type"] == "full_grid_sample").items())),
            "determiner": dict(sorted(Counter(r["determiner"] for r in items if r["item_type"] == "full_grid_sample").items())),
        },
        "item_ids": sorted(row["item_id"] for row in items),
        "notes": [
            "Reviewer files contain no primary/reserve status or reserve rank.",
            "Reviewer A and B receive identical item content with independently shuffled order.",
            "Do not distribute formal reviewer files until pilot completion and instruction freeze.",
            "The public repository contains the inventory and may reveal candidate/reserve status; reviewers must not receive repository access or links before submitting ratings.",
            "The sample is a seeded balanced systematic design, not a uniform random draw over all possible balanced samples.",
        ],
    }
    manifest_path = out_dir / "audit_pack_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("research/experiment_002/lexical_audit.csv"))
    parser.add_argument("--templates-source", type=Path, default=Path("research/experiment_002/code/gen_dataset.py"))
    parser.add_argument("--out-dir", type=Path, default=Path.home() / ".neural-enigma" / "experiment_002" / "audit_pack_private")
    parser.add_argument("--expected-inventory-sha256")
    args = parser.parse_args()
    manifest = build_audit_pack(
        args.inventory, args.templates_source, args.out_dir, args.expected_inventory_sha256
    )
    print(json.dumps({
        "items": manifest["item_count"],
        "reviewer_files": sorted(manifest["reviewer_file_sha256"]),
        "manifest": str(args.out_dir / "audit_pack_manifest.json"),
        "status": manifest["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
