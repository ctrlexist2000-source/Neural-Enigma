#!/usr/bin/env python3
"""Generate the complete factorial dataset for Experiment 002.

The generated grid contains every noun x template x determiner combination.
Noun and template split membership are stored separately. For each determiner
assignment, the analysis maps determiner forms to train/validation/test and
selects rows where noun_split, template_split, and that determiner assignment
all identify the same split.

Usage:
    python research/experiment_002/code/gen_dataset.py \
        --out-dir research/experiment_002/data

The registered noun/template split seed is fixed at 0.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Iterable

SPLIT_SEED = 0
SPLIT_NAMES = ("train", "validation", "test")
# Proposed 31-form candidate inventory; final contextual naturalness audit is still required.
# Each written form is used in singular and plural contexts.
AMBIGUOUS_NOUNS = [
    "trout", "cod", "tuna", "squid", "shrimp", "bison", "elk", "reindeer",
    "caribou", "offspring", "spacecraft", "hovercraft", "watercraft",
    "headquarters", "crossroads", "barracks", "corps", "chassis", "grouse",
    "quail", "antelope", "buffalo", "halibut", "pike", "perch", "mackerel",
    "flounder", "shad", "smelt", "carp", "haddock",
]

# Pre-registered semantic strata for the current candidate inventory.
# Any replacement must come from the same stratum and update this mapping.
NOUN_STRATA = {
    "aquatic_animals": {
        "trout", "cod", "tuna", "squid", "shrimp", "halibut", "pike",
        "perch", "mackerel", "flounder", "shad", "smelt", "carp", "haddock",
    },
    "terrestrial_animals_and_organisms": {
        "bison", "elk", "reindeer", "caribou", "offspring", "grouse",
        "quail", "antelope", "buffalo",
    },
    "other_count_nouns": {
        "spacecraft", "hovercraft", "watercraft", "headquarters",
        "crossroads", "barracks", "corps", "chassis",
    },
}
STRATUM_SPLIT_QUOTAS = {
    "aquatic_animals": (5, 5, 4),
    "terrestrial_animals_and_organisms": (3, 3, 3),
    "other_count_nouns": (3, 2, 3),
}

EXCLUDED_NOUNS = {
    "innings": "Usage is dialect-sensitive: baseball uses singular 'inning', while British cricket uses 'innings' for both singular and plural.",
    "means": "The sequence 'that means' is readily parsed as a verb phrase, creating a lexical-category ambiguity.",
    "gallows": "Although formally invariant, plural count use such as 'two gallows' is atypical for this controlled dataset.",
    "swine": "In the animal sense, singular 'this swine' is pragmatically marked and can be read as an insult; replaced by 'halibut', whose invariant plural 'two halibut' is natural.",
}

EXPERIMENT_001_NOUNS = {
    "dog", "dogs", "key", "keys", "window", "windows", "signal", "signals",
    "machine", "machines", "river", "rivers", "camera", "cameras", "letter",
    "letters", "shadow", "shadows", "screen", "screens", "lamp", "lamps",
    "door", "doors", "train", "trains", "stranger", "strangers", "server",
    "servers", "mirror", "mirrors", "child", "children", "man", "men",
    "mouse", "mice", "woman", "women", "sheep", "fish", "deer", "aircraft",
    "series", "species", "moose", "salmon", "wall", "walls", "gate", "gates",
}

SINGULAR_DETERMINERS = ["this", "that", "one", "each", "every", "another"]
PLURAL_DETERMINERS = ["these", "those", "two", "many", "several", "both"]
DETERMINER_LABELS = {
    **{word: 0 for word in SINGULAR_DETERMINERS},
    **{word: 1 for word in PLURAL_DETERMINERS},
}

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
    "After a long wait, {det} {noun}",
    "At the boundary of the reserve, {det} {noun}",
    "On the opposite side of the road, {det} {noun}",
    "From the observation tower, {det} {noun}",
    "At the entrance to the valley, {det} {noun}",
]


def split_counts(n_items: int) -> tuple[int, int, int]:
    """Balanced deterministic sizes, assigning any remainder from the front."""
    base, remainder = divmod(n_items, 3)
    return tuple(base + (i < remainder) for i in range(3))


def allocate_three_way(items: Iterable[str], seed: int) -> dict[str, list[str]]:
    values = list(items)
    import random

    rng = random.Random(seed)
    rng.shuffle(values)
    counts = split_counts(len(values))
    result: dict[str, list[str]] = {}
    cursor = 0
    for name, count in zip(SPLIT_NAMES, counts):
        result[name] = sorted(values[cursor:cursor + count])
        cursor += count
    return result

def allocate_stratified(
    items: Iterable[str], quotas: tuple[int, int, int], seed: int
) -> dict[str, list[str]]:
    """Shuffle within one semantic stratum and apply its fixed split quotas."""
    values = list(items)
    if len(values) != sum(quotas):
        raise ValueError(
            f"Stratum has {len(values)} nouns but registered quotas require {sum(quotas)}."
        )
    import random

    rng = random.Random(seed)
    rng.shuffle(values)
    result: dict[str, list[str]] = {}
    cursor = 0
    for name, count in zip(SPLIT_NAMES, quotas):
        result[name] = sorted(values[cursor:cursor + count])
        cursor += count
    return result



def validate_static_inventory() -> None:
    if len(AMBIGUOUS_NOUNS) != 31 or len(set(AMBIGUOUS_NOUNS)) != 31:
        raise ValueError("Expected exactly 31 unique reviewed noun forms.")
    overlap = set(AMBIGUOUS_NOUNS) & EXPERIMENT_001_NOUNS
    if overlap:
        raise ValueError("Noun overlap with Experiment 001: " + ", ".join(sorted(overlap)))
    if set(AMBIGUOUS_NOUNS) & set(EXCLUDED_NOUNS):
        raise ValueError("An excluded noun remains in the active noun inventory.")
    stratum_members = set().union(*NOUN_STRATA.values())
    if stratum_members != set(AMBIGUOUS_NOUNS):
        raise ValueError("NOUN_STRATA must partition the active noun inventory exactly.")
    if sum(len(values) for values in NOUN_STRATA.values()) != len(stratum_members):
        raise ValueError("NOUN_STRATA contains duplicate noun membership.")
    for stratum, nouns in NOUN_STRATA.items():
        if len(nouns) != sum(STRATUM_SPLIT_QUOTAS[stratum]):
            raise ValueError(f"Stratum size and split quotas disagree for {stratum}.")
    if len(TEMPLATES) != 30 or len(set(TEMPLATES)) != 30:
        raise ValueError("Expected exactly 30 unique templates.")
    if len(SINGULAR_DETERMINERS) != 6 or len(PLURAL_DETERMINERS) != 6:
        raise ValueError("Expected six determiners per grammatical-number class.")
    if set(SINGULAR_DETERMINERS) & set(PLURAL_DETERMINERS):
        raise ValueError("Singular and plural determiner inventories overlap.")

    all_determiners = set(SINGULAR_DETERMINERS + PLURAL_DETERMINERS)
    for template in TEMPLATES:
        if "{det}" not in template or "{noun}" not in template:
            raise ValueError(f"Template must contain {{det}} and {{noun}}: {template}")
        words = set(re.findall(r"[a-z]+", template.casefold()))
        collision = words & all_determiners
        if collision:
            raise ValueError(
                f"Template contains determiner inventory word(s) {sorted(collision)}: {template}"
            )


def make_split_manifest() -> dict:
    # Each semantic stratum has an independent deterministic RNG stream.
    # Replacements must remain within stratum so the registered quotas hold.
    stratum_seed_offsets = {
        "aquatic_animals": 1009,
        "terrestrial_animals_and_organisms": 2017,
        "other_count_nouns": 3011,
    }
    noun_groups = {name: [] for name in SPLIT_NAMES}
    stratum_allocations = {}
    for stratum, nouns in NOUN_STRATA.items():
        allocation = allocate_stratified(
            nouns,
            STRATUM_SPLIT_QUOTAS[stratum],
            SPLIT_SEED + stratum_seed_offsets[stratum],
        )
        stratum_allocations[stratum] = allocation
        for split in SPLIT_NAMES:
            noun_groups[split].extend(allocation[split])
            noun_groups[split].sort()

    template_ids = [f"T{i:02d}" for i in range(len(TEMPLATES))]
    template_groups = allocate_three_way(template_ids, SPLIT_SEED + 2027)

    return {
        "split_seed": SPLIT_SEED,
        "noun_rng_seed_offsets": {
            key: SPLIT_SEED + value for key, value in stratum_seed_offsets.items()
        },
        "noun_strata": {key: sorted(value) for key, value in NOUN_STRATA.items()},
        "noun_stratum_split_quotas": {
            key: dict(zip(SPLIT_NAMES, value))
            for key, value in STRATUM_SPLIT_QUOTAS.items()
        },
        "noun_stratum_split_assignments": stratum_allocations,
        "template_rng_seed": SPLIT_SEED + 2027,
        "noun_split": noun_groups,
        "template_split": template_groups,
        "noun_split_counts": {k: len(v) for k, v in noun_groups.items()},
        "template_split_counts": {k: len(v) for k, v in template_groups.items()},
        "noun_inventory": AMBIGUOUS_NOUNS,
        "excluded_nouns": EXCLUDED_NOUNS,
        "determiners": {
            "singular": SINGULAR_DETERMINERS,
            "plural": PLURAL_DETERMINERS,
        },
        "notes": [
            "The dataset is the complete noun x template x determiner factorial grid.",
            "Each row has separate noun_split and template_split fields; no single split is assigned at generation time.",
            "For a determiner assignment, a row is eligible for a split only when noun_split, template_split, and determiner split all match.",
            "Determiner assignments are enumerated by the analysis pipeline, not generated as separate datasets.",
            "The 31 noun forms are split 11/10/10 using pre-registered semantic-stratum quotas: aquatic 5/5/4, terrestrial/organism 3/3/3, other count nouns 3/2/3.",
            "The 30 templates are split 10/10/10.",
            "The candidate inventory replaces swine with halibut; the dual-rater lexical audit remains pending and the dataset is not frozen.",
        ],
    }


def validate_manifest(manifest: dict) -> dict[str, bool]:
    noun_groups = manifest["noun_split"]
    template_groups = manifest["template_split"]

    noun_flat = [item for group in noun_groups.values() for item in group]
    template_flat = [item for group in template_groups.values() for item in group]
    checks = {
        "noun_inventory_unique": len(noun_flat) == len(set(noun_flat)) == 31,
        "template_inventory_unique": len(template_flat) == len(set(template_flat)) == 30,
        "noun_splits_disjoint": all(
            not (set(noun_groups[a]) & set(noun_groups[b]))
            for i, a in enumerate(SPLIT_NAMES) for b in SPLIT_NAMES[i + 1:]
        ),
        "template_splits_disjoint": all(
            not (set(template_groups[a]) & set(template_groups[b]))
            for i, a in enumerate(SPLIT_NAMES) for b in SPLIT_NAMES[i + 1:]
        ),
        "noun_split_sizes_11_10_10": [len(noun_groups[s]) for s in SPLIT_NAMES] == [11, 10, 10],
        "noun_stratum_split_quotas": all(
            [len(manifest["noun_stratum_split_assignments"][stratum][split])
             for split in SPLIT_NAMES] == list(STRATUM_SPLIT_QUOTAS[stratum])
            for stratum in NOUN_STRATA
        ),
        "noun_strata_partition_inventory": set().union(*manifest["noun_strata"].values())
            == set(AMBIGUOUS_NOUNS),
        "template_split_sizes_10_10_10": [len(template_groups[s]) for s in SPLIT_NAMES] == [10, 10, 10],
    }
    if not all(checks.values()):
        raise AssertionError(f"Split manifest validation failed: {checks}")
    return checks


def generate() -> tuple[list[dict], dict]:
    validate_static_inventory()
    manifest = make_split_manifest()
    manifest["checks"] = validate_manifest(manifest)

    noun_to_split = {
        noun: split for split, nouns in manifest["noun_split"].items() for noun in nouns
    }
    template_to_split = {
        template_id: split
        for split, template_ids in manifest["template_split"].items()
        for template_id in template_ids
    }

    rows: list[dict] = []
    row_id = 0
    for noun in AMBIGUOUS_NOUNS:
        for template_index, template in enumerate(TEMPLATES):
            template_id = f"T{template_index:02d}"
            for determiner in SINGULAR_DETERMINERS + PLURAL_DETERMINERS:
                label = DETERMINER_LABELS[determiner]
                prefix = template.format(det=determiner, noun=noun)
                subject_text = f"{determiner} {noun}"
                if not prefix.endswith(noun):
                    raise AssertionError(f"Subject does not end in noun: {prefix}")
                subject_start = prefix.rfind(subject_text)
                if subject_start < 0:
                    raise AssertionError(f"Could not locate subject span in prefix: {prefix}")

                rows.append({
                    "id": row_id,
                    "prefix": prefix,
                    "subject_text": subject_text,
                    "subject_start_char": subject_start,
                    "subject_end_char": len(prefix),
                    "noun": noun,
                    "noun_type": "ambiguous",
                    "noun_split": noun_to_split[noun],
                    "determiner": determiner,
                    "label": label,
                    "template_id": template_id,
                    "template": template,
                    "template_split": template_to_split[template_id],
                    "position": "subject_last_token",
                    "input_ends_at_subject": True,
                })
                row_id += 1

    expected_rows = len(AMBIGUOUS_NOUNS) * len(TEMPLATES) * (
        len(SINGULAR_DETERMINERS) + len(PLURAL_DETERMINERS)
    )
    if len(rows) != expected_rows:
        raise AssertionError(f"Expected {expected_rows} rows, generated {len(rows)}")

    prefixes = [row["prefix"] for row in rows]
    if len(prefixes) != len(set(prefixes)):
        raise AssertionError("Duplicate generated prefixes.")

    per_pair = Counter((row["noun"], row["template_id"]) for row in rows)
    if len(per_pair) != len(AMBIGUOUS_NOUNS) * len(TEMPLATES):
        raise AssertionError("Missing noun/template pair(s).")
    if any(count != 12 for count in per_pair.values()):
        raise AssertionError("Every noun/template pair must have all 12 determiners.")

    manifest["grid"] = {
        "noun_count": len(AMBIGUOUS_NOUNS),
        "template_count": len(TEMPLATES),
        "determiner_count": 12,
        "expected_rows": expected_rows,
        "actual_rows": len(rows),
    }
    manifest["checks"].update({
        "all_noun_template_pairs_present": True,
        "all_12_determiners_per_pair": True,
        "prefixes_unique": True,
        "template_determiner_collision_check": True,
        "all_inputs_end_at_subject_noun": all(r["input_ends_at_subject"] for r in rows),
    })
    return rows, manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="research/experiment_002/data")
    args = parser.parse_args()

    rows, manifest = generate()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = out_dir / "dataset.jsonl"
    with dataset_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest_path = out_dir / "split_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print(
        f"rows={len(rows)} nouns={len(AMBIGUOUS_NOUNS)} "
        f"templates={len(TEMPLATES)} determiners=12"
    )
    for split in SPLIT_NAMES:
        print(
            f"{split}: nouns={len(manifest['noun_split'][split])}, "
            f"templates={len(manifest['template_split'][split])}"
        )
    print(f"wrote {dataset_path} and {manifest_path}")


if __name__ == "__main__":
    main()
