#!/usr/bin/env python3
"""Build blinded, independently ordered lexical-audit packs for Experiment 002.

Sampling design v2.0.0:
1. Construct a fixed 51 x 30 x 12 base incidence layout satisfying all
   pre-registered margins and pairwise coverage constraints.
2. Independently permute noun, template, and determiner labels using
   SHA-256-derived PRNG streams from the recorded sample seed.
3. Map the base incidence layout through those three permutations.

The design is balanced and randomized over axis labels. It is not a uniform
draw from all possible 1,020-cell samples satisfying the constraints.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

SINGULAR = ("this", "that", "one", "each", "every", "another")
PLURAL = ("these", "those", "two", "many", "several", "both")
DETERMINERS = SINGULAR + PLURAL
EXPECTED_NOUNS = 51
EXPECTED_TEMPLATES = 30
SAMPLE_SEED = 0
SAMPLING_ALGORITHM_VERSION = "2.0.0"
REVIEWER_ORDER_SEEDS = {"reviewer_A": 1701, "reviewer_B": 2903}
OUTPUT_FIELDS = ("item_id", "item_type", "text", "noun", "template_id", "determiner")

# Fixed base-layout offsets. The resulting incidence structure is checked
# against every margin and pairwise constraint before labels are permuted.
_BASE_DETERMINER_OFFSETS = (
    5, 10, 9, 0, 0, 8, 7, 0, 7, 2, 1, 4, 4, 9, 3, 10, 6,
    10, 6, 2, 6, 11, 3, 3, 3, 4, 0, 3, 7, 7, 9, 8, 8, 11,
    8, 6, 0, 10, 1, 2, 7, 4, 8, 11, 11, 4, 5, 2, 1, 11, 5,
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def stable_id(*parts: str) -> str:
    payload = "\x1f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def _axis_rng(seed: int, axis: str) -> random.Random:
    digest = hashlib.sha256(f"neural-enigma-audit-v2:{seed}:{axis}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _permute_axis(values: list, seed: int, axis: str) -> list:
    result = list(values)
    _axis_rng(seed, axis).shuffle(result)
    return result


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


def _base_index_cells() -> list[tuple[int, int, int]]:
    if len(_BASE_DETERMINER_OFFSETS) != EXPECTED_NOUNS:
        raise AssertionError("Base offset vector must contain 51 entries.")
    cells = []
    for noun_index, offset in enumerate(_BASE_DETERMINER_OFFSETS):
        for j in range(20):
            template_index = (20 * noun_index + j) % EXPECTED_TEMPLATES
            determiner_index = (j + offset) % len(DETERMINERS)
            cells.append((noun_index, template_index, determiner_index))
    return cells


def validate_sample_constraints(cells: list[tuple[str, str, str]]) -> dict:
    if len(cells) != 1020:
        raise AssertionError(f"Expected 1,020 cells, got {len(cells)}.")
    if len(set(cells)) != 1020:
        raise AssertionError("Sample contains duplicate noun/template/determiner cells.")

    noun_counts = Counter(n for n, _, _ in cells)
    template_counts = Counter(t for _, t, _ in cells)
    determiner_counts = Counter(d for _, _, d in cells)
    noun_template_counts = Counter((n, t) for n, t, _ in cells)
    noun_determiner_counts = Counter((n, d) for n, _, d in cells)
    template_determiner_counts = Counter((t, d) for _, t, d in cells)

    if len(noun_counts) != 51 or set(noun_counts.values()) != {20}:
        raise AssertionError(f"Noun margin must be 20 each: {noun_counts}")
    if len(template_counts) != 30 or set(template_counts.values()) != {34}:
        raise AssertionError(f"Template margin must be 34 each: {template_counts}")
    if len(determiner_counts) != 12 or set(determiner_counts.values()) != {85}:
        raise AssertionError(f"Determiner margin must be 85 each: {determiner_counts}")
    if len(template_determiner_counts) != 360 or not set(template_determiner_counts.values()).issubset({2, 3}):
        raise AssertionError("Every template/determiner pair must occur 2 or 3 times.")
    if len(noun_template_counts) != 1020 or set(noun_template_counts.values()) != {1}:
        raise AssertionError("A noun may occur at most once with a given template.")
    if len(noun_determiner_counts) != 612 or not set(noun_determiner_counts.values()).issubset({1, 2}):
        raise AssertionError("Every noun/determiner pair must occur 1 or 2 times.")

    return {
        "noun": dict(sorted(noun_counts.items())),
        "template_id": dict(sorted(template_counts.items())),
        "determiner": dict(sorted(determiner_counts.items())),
        "template_determiner_min": min(template_determiner_counts.values()),
        "template_determiner_max": max(template_determiner_counts.values()),
        "noun_template_count": len(noun_template_counts),
        "noun_determiner_min": min(noun_determiner_counts.values()),
        "noun_determiner_max": max(noun_determiner_counts.values()),
    }


def make_balanced_sample(
    nouns: list[str],
    templates: list[tuple[str, str]],
    determiners: tuple[str, ...] = DETERMINERS,
    seed: int = SAMPLE_SEED,
) -> list[dict[str, str]]:
    """Build v2.0.0 balanced incidence layout, then independently permute labels."""
    if len(nouns) != 51 or len(set(nouns)) != 51:
        raise ValueError("Balanced sample requires 51 unique nouns.")
    if len(templates) != 30 or len({x[0] for x in templates}) != 30:
        raise ValueError("Balanced sample requires 30 unique templates.")
    if len(determiners) != 12 or len(set(determiners)) != 12:
        raise ValueError("Balanced sample requires 12 unique determiners.")

    base_cells = _base_index_cells()
    # Validate the index-level design before mapping labels.
    validate_sample_constraints([
        (f"N{n:02d}", f"T{t:02d}", f"D{d:02d}") for n, t, d in base_cells
    ])

    noun_labels = _permute_axis(nouns, seed, "noun")
    template_labels = _permute_axis(templates, seed, "template")
    determiner_labels = _permute_axis(list(determiners), seed, "determiner")

    sampled = []
    for n, t, d in base_cells:
        noun = noun_labels[n]
        template_id, template = template_labels[t]
        determiner = determiner_labels[d]
        sampled.append({
            "item_id": stable_id("full_grid_sample", noun, template_id, determiner),
            "item_type": "full_grid_sample",
            "text": template.format(det=determiner, noun=noun),
            "noun": noun,
            "template_id": template_id,
            "determiner": determiner,
        })
    validate_sample_constraints([
        (r["noun"], r["template_id"], r["determiner"]) for r in sampled
    ])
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
    items = build_items(inventory, templates, sample_seed=SAMPLE_SEED)
    out_dir.mkdir(parents=True, exist_ok=True)

    reviewer_hashes = {}
    for reviewer, seed in REVIEWER_ORDER_SEEDS.items():
        reviewer_hashes[reviewer] = write_reviewer_csv(
            out_dir / f"{reviewer}_audit.csv", items, seed
        )

    sample_rows = [r for r in items if r["item_type"] == "full_grid_sample"]
    constraint_summary = validate_sample_constraints([
        (r["noun"], r["template_id"], r["determiner"]) for r in sample_rows
    ])
    manifest = {
        "experiment": "002",
        "status": "PILOT_AND_INSTRUCTION_FREEZE_REQUIRED_BEFORE_FORMAL_DISTRIBUTION",
        "item_count": len(items),
        "item_type_counts": dict(Counter(row["item_type"] for row in items)),
        "sample_design": "balanced_three_axis_permutation",
        "sampling_algorithm_version": SAMPLING_ALGORITHM_VERSION,
        "sample_seed": SAMPLE_SEED,
        "axis_permutation_method": "independent_sha256_derived_prng_streams",
        "reviewer_order_seeds": REVIEWER_ORDER_SEEDS,
        "inventory_sha256": inventory_hash,
        "templates_source_sha256": templates_hash,
        "reviewer_file_sha256": reviewer_hashes,
        "sample_constraint_summary": constraint_summary,
        "item_ids": sorted(row["item_id"] for row in items),
        "notes": [
            "Reviewer files contain no primary/reserve status or reserve rank.",
            "Reviewer A and B receive identical item content with independently shuffled order.",
            "Do not distribute formal reviewer files until pilot completion and instruction freeze.",
            "The public repository contains the inventory and may reveal candidate/reserve status; reviewers must not receive repository access or links before submitting ratings.",
            "Sampling algorithm v2.0.0 constructs a fixed balanced incidence layout and then independently permutes noun, template, and determiner labels.",
            "Every template/determiner pair occurs 2 or 3 times; every noun/template pair occurs once; every noun/determiner pair occurs 1 or 2 times.",
            "The design has equal marginal inclusion probability 1/18 for every cell under independent uniform axis-label permutations, but is not uniform over all feasible 1,020-cell samples.",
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
        args.inventory, args.templates_source, args.out_dir,
        args.expected_inventory_sha256,
    )
    print(json.dumps({
        "items": manifest["item_count"],
        "reviewer_files": sorted(manifest["reviewer_file_sha256"]),
        "manifest": str(args.out_dir / "audit_pack_manifest.json"),
        "sampling_algorithm_version": manifest["sampling_algorithm_version"],
        "sample_seed": manifest["sample_seed"],
        "status": manifest["status"],
    }, indent=2))


if __name__ == "__main__":
    main()
