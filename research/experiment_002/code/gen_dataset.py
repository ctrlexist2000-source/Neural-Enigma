#!/usr/bin/env python3
"""Generate the fresh, three-way-disjoint dataset for Experiment 002.

Each split has disjoint noun types, sentence templates, and determiner forms.
The primary examples are number-ambiguous count nouns. Inputs end at the final
subject-noun token; no verb or post-subject material is included.

Usage:
    python gen_dataset.py --seed 0 --out-dir data

The noun list is a candidate inventory. Before a full run, review the lexical
inventory for dialect/register suitability and verify each item in context.
The script deliberately fails if fewer than MIN_NOUN_TYPES are supplied.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

MIN_NOUN_TYPES = 30
MIN_PER_SPLIT = 10

# Same written form in singular and plural. Some entries also have alternate
# plural forms; the generated examples use the invariant form shown here.
# Candidate forms below are deliberately absent from Experiment 001.
# The final lexical list must still receive a human linguistic review.
AMBIGUOUS_NOUNS = [
    "trout", "cod", "tuna", "squid", "shrimp", "bison", "elk", "reindeer",
    "caribou", "offspring", "spacecraft", "hovercraft", "watercraft",
    "means", "headquarters", "crossroads", "barracks", "corps", "chassis",
    "innings", "grouse", "quail", "antelope", "buffalo", "swine", "gallows",
    "pike", "perch", "mackerel", "flounder", "shad", "smelt", "carp", "haddock",
]

EXPERIMENT_001_NOUNS = {
    "dog", "dogs", "key", "keys", "window", "windows", "signal", "signals",
    "machine", "machines", "river", "rivers", "camera", "cameras", "letter",
    "letters", "shadow", "shadows", "screen", "screens", "lamp", "lamps",
    "door", "doors", "train", "trains", "stranger", "strangers", "server",
    "servers", "mirror", "mirrors", "child", "children", "man", "men",
    "mouse", "mice", "woman", "women", "sheep", "fish", "deer", "aircraft",
    "series", "species", "moose", "salmon", "wall", "walls", "gate", "gates",
}

# All are singular determiners and plural determiners respectively. The
# inventory is partitioned into three disjoint pairs per class on every seed.
SINGULAR_DETERMINERS = ["this", "that", "one", "each", "every", "another"]
PLURAL_DETERMINERS = ["these", "those", "two", "many", "several", "both"]

# Each template places the noun phrase in subject position after a fronted
# adjunct (or at sentence onset). The input is truncated at the noun.
TEMPLATES = [
    "Across the northern ridge, {det} {noun}",
    "Near the gate, {det} {noun}",
    "According to the report, {det} {noun}",
    "During the inspection, {det} {noun}",
    "Without warning, {det} {noun}",
    "At first glance, {det} {noun}",
    "Along the coast, {det} {noun}",
    "Behind the old building, {det} {noun}",
    "At the edge of the field, {det} {noun}",
    "Within the enclosure, {det} {noun}",
    "Beyond the entrance, {det} {noun}",
    "At dawn, {det} {noun}",
    "On the far side of the valley, {det} {noun}",
    "Under the old bridge, {det} {noun}",
    "At the centre of the room, {det} {noun}",
    "Along the eastern path, {det} {noun}",
    "Outside the old station, {det} {noun}",
    "Far from the village, {det} {noun}",
    "At the end of the corridor, {det} {noun}",
    "Across the open plain, {det} {noun}",
    "Beside the northern wall, {det} {noun}",
    "Near the abandoned mill, {det} {noun}",
    "Inside the research facility, {det} {noun}",
    "At the bottom of the slope, {det} {noun}",
    "Beyond the tree line, {det} {noun}",
    "After several hours, {det} {noun}",
    "At the boundary of the reserve, {det} {noun}",
    "On the opposite side of the road, {det} {noun}",
    "From the observation tower, {det} {noun}",
    "At the entrance to the valley, {det} {noun}",
]


def partition(items: list[str], n_groups: int, rng: random.Random) -> list[list[str]]:
    shuffled = list(items)
    rng.shuffle(shuffled)
    if len(shuffled) % n_groups:
        raise ValueError(f"{len(shuffled)} items cannot be split evenly into {n_groups} groups")
    width = len(shuffled) // n_groups
    return [shuffled[i * width:(i + 1) * width] for i in range(n_groups)]


def make_inventory(seed: int) -> dict[str, dict[str, list[str]]]:
    rng = random.Random(20_260_212 + seed)
    if len(set(AMBIGUOUS_NOUNS)) != len(AMBIGUOUS_NOUNS):
        raise ValueError("Duplicate noun forms in AMBIGUOUS_NOUNS")
    overlap_with_exp001 = set(AMBIGUOUS_NOUNS) & EXPERIMENT_001_NOUNS
    if overlap_with_exp001:
        raise ValueError(
            "Experiment 002 noun inventory reuses Experiment 001 forms: "
            + ", ".join(sorted(overlap_with_exp001))
        )
    if len(AMBIGUOUS_NOUNS) < MIN_NOUN_TYPES:
        raise ValueError(
            f"Need at least {MIN_NOUN_TYPES} distinct ambiguous noun forms; "
            f"inventory has {len(AMBIGUOUS_NOUNS)}"
        )
    if len(TEMPLATES) < 3 * MIN_PER_SPLIT:
        raise ValueError("Need at least 3 * MIN_PER_SPLIT distinct templates")
    if len(SINGULAR_DETERMINERS) != 6 or len(PLURAL_DETERMINERS) != 6:
        raise ValueError("Expected exactly six determiners per grammatical-number class")
    if set(SINGULAR_DETERMINERS) & set(PLURAL_DETERMINERS):
        raise ValueError("A determiner cannot belong to both number classes")

    nouns = list(AMBIGUOUS_NOUNS)
    templates = [f"T{i:02d}:{t}" for i, t in enumerate(TEMPLATES)]
    rng.shuffle(nouns)
    rng.shuffle(templates)

    # Allocate all noun and template types across three mutually exclusive sets.
    noun_groups = [nouns[i::3] for i in range(3)]
    template_groups = [templates[i::3] for i in range(3)]

    # Rotate determiner membership between seeds while keeping each split
    # disjoint and each class balanced (two forms per split).
    sg_groups = partition(SINGULAR_DETERMINERS, 3, rng)
    pl_groups = partition(PLURAL_DETERMINERS, 3, rng)

    names = ["train", "validation", "test"]
    return {
        name: {
            "nouns": sorted(noun_groups[i]),
            "templates": sorted(template_groups[i]),
            "singular_determiners": sorted(sg_groups[i]),
            "plural_determiners": sorted(pl_groups[i]),
        }
        for i, name in enumerate(names)
    }


def validate_inventory(groups: dict[str, dict[str, list[str]]]) -> None:
    names = ["train", "validation", "test"]
    fields = ["nouns", "templates", "singular_determiners", "plural_determiners"]
    for field in fields:
        sets = {name: set(groups[name][field]) for name in names}
        for name in names:
            if len(sets[name]) != len(groups[name][field]):
                raise AssertionError(f"Duplicate {field} in {name}")
        for i, left in enumerate(names):
            for right in names[i + 1:]:
                overlap = sets[left] & sets[right]
                if overlap:
                    raise AssertionError(f"{field} overlap between {left} and {right}: {sorted(overlap)}")

    for name in names:
        if len(groups[name]["nouns"]) < MIN_PER_SPLIT:
            raise AssertionError(f"{name} has fewer than {MIN_PER_SPLIT} noun types")
        if len(groups[name]["templates"]) < 10:
            raise AssertionError(f"{name} has fewer than ten templates")
        if len(groups[name]["singular_determiners"]) != 2:
            raise AssertionError(f"{name} must have two singular determiners")
        if len(groups[name]["plural_determiners"]) != 2:
            raise AssertionError(f"{name} must have two plural determiners")


def generate(seed: int) -> tuple[list[dict], dict]:
    groups = make_inventory(seed)
    validate_inventory(groups)
    rows: list[dict] = []
    row_id = 0

    for split_name, inventory in groups.items():
        template_lookup = {
            item.split(":", 1)[0]: item.split(":", 1)[1]
            for item in inventory["templates"]
        }
        for noun in inventory["nouns"]:
            for template_id, template in template_lookup.items():
                for label, determiners in (
                    (0, inventory["singular_determiners"]),
                    (1, inventory["plural_determiners"]),
                ):
                    for det in determiners:
                        prefix = template.format(det=det, noun=noun)
                        if not prefix.endswith(noun):
                            raise AssertionError(f"Subject span does not end in noun: {prefix}")
                        rows.append({
                            "id": row_id,
                            "split": split_name,
                            "prefix": prefix,
                            "subject_text": f"{det} {noun}",
                            "subject_end_char": len(prefix),
                            "noun": noun,
                            "noun_type": "ambiguous",
                            "determiner": det,
                            "label": label,
                            "template_id": template_id,
                            "template": template,
                            "position": "subject_last_token",
                            "input_ends_at_subject": True,
                        })
                        row_id += 1

    # Verify no exact prefix duplicates and balanced labels within every split.
    prefixes = [r["prefix"] for r in rows]
    if len(prefixes) != len(set(prefixes)):
        raise AssertionError("Duplicate generated prefixes")
    for split_name in ("train", "validation", "test"):
        counts = Counter(r["label"] for r in rows if r["split"] == split_name)
        if counts[0] != counts[1]:
            raise AssertionError(f"Unbalanced labels in {split_name}: {dict(counts)}")

    manifest = {
        "seed": seed,
        "minimum_noun_types": MIN_NOUN_TYPES,
        "total_noun_types": len(AMBIGUOUS_NOUNS),
        "groups": groups,
        "checks": {
            "noun_sets_disjoint": True,
            "template_sets_disjoint": True,
            "determiner_sets_disjoint_within_each_class": True,
            "singular_plural_determiners_disjoint": True,
            "labels_balanced_per_split": True,
            "duplicate_prefixes": False,
            "input_truncated_at_subject_noun": True,
        },
        "notes": [
            "All three splits are disjoint in noun forms, templates, and determiner forms.",
            "Determiner assignments are re-randomized by seed.",
            "The noun inventory is a candidate list and requires linguistic review before a full run.",
            "No verb or post-subject context is included in model input.",
        ],
    }
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", default="data")
    args = parser.parse_args()

    rows, manifest = generate(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = out_dir / "dataset.jsonl"
    with dataset_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"seed={args.seed} rows={len(rows)} nouns={len(AMBIGUOUS_NOUNS)}")
    for split_name in ("train", "validation", "test"):
        subset = [r for r in rows if r["split"] == split_name]
        labels = Counter(r["label"] for r in subset)
        print(
            f"{split_name}: rows={len(subset)} nouns={len(manifest['groups'][split_name]['nouns'])} "
            f"templates={len(manifest['groups'][split_name]['templates'])} "
            f"determiners={len(manifest['groups'][split_name]['singular_determiners'])} sg + "
            f"{len(manifest['groups'][split_name]['plural_determiners'])} pl "
            f"labels={dict(labels)}"
        )
    print(f"wrote {dataset_path} and {manifest_path}")


if __name__ == "__main__":
    main()
