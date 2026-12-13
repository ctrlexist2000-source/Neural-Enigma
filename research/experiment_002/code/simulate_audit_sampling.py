#!/usr/bin/env python3
"""Monte Carlo diagnostics for Experiment 002 audit sampling v2.0.0.

This script does not choose the formal sample seed. It evaluates the frozen
sampling construction under many diagnostic seeds and reports:
- empirical marginal inclusion frequencies across all 18,360 cells;
- detection rates for sparse and clustered error patterns.

Run from this directory:
    python simulate_audit_sampling.py --seeds 10000
"""
from __future__ import annotations

import argparse
import json
import math
from collections import Counter

from build_audit_pack import (
    DETERMINERS, EXPECTED_NOUNS, EXPECTED_TEMPLATES,
    _axis_rng, _base_index_cells,
)

BASE_CELLS = _base_index_cells()
BASE_SET = set(BASE_CELLS)
GRID_SIZE = EXPECTED_NOUNS * EXPECTED_TEMPLATES * len(DETERMINERS)


def permutation_and_inverse(seed: int, axis: str, size: int):
    values = list(range(size))
    _axis_rng(seed, axis).shuffle(values)
    inverse = [0] * size
    for base_index, actual_index in enumerate(values):
        inverse[actual_index] = base_index
    return values, inverse


def run_simulation(seeds: int) -> dict:
    inclusion_counts = [0] * GRID_SIZE
    detections = Counter()
    patterns = {
        "single_cell": None,
        "five_sparse_cells": [(0, 0, 0), (1, 3, 5), (7, 11, 2), (20, 17, 9), (50, 29, 11)],
        "one_template_determiner_pair": None,
        "one_determiner_cluster": None,
        "one_template_cluster": None,
        "one_noun_cluster": None,
    }

    for seed in range(seeds):
        n_perm, n_inv = permutation_and_inverse(seed, "noun", EXPECTED_NOUNS)
        t_perm, t_inv = permutation_and_inverse(seed, "template", EXPECTED_TEMPLATES)
        d_perm, d_inv = permutation_and_inverse(seed, "determiner", len(DETERMINERS))

        for n, t, d in BASE_CELLS:
            actual_n, actual_t, actual_d = n_perm[n], t_perm[t], d_perm[d]
            inclusion_counts[(actual_n * EXPECTED_TEMPLATES + actual_t) * len(DETERMINERS) + actual_d] += 1

        # Each pattern is specified in actual-label space. Inverse permutations
        # map its cells back to the fixed base incidence design.
        n0, t0, d0 = n_inv[0], t_inv[0], d_inv[0]
        if (n0, t0, d0) in BASE_SET:
            detections["single_cell"] += 1
        sparse_detected = any(
            (n_inv[n], t_inv[t], d_inv[d]) in BASE_SET
            for n, t, d in patterns["five_sparse_cells"]
        )
        if sparse_detected:
            detections["five_sparse_cells"] += 1

        pair_count = sum(1 for _, t, d in BASE_CELLS if t == t0 and d == d0)
        det_count = sum(1 for _, _, d in BASE_CELLS if d == d0)
        template_count = sum(1 for _, t, _ in BASE_CELLS if t == t0)
        noun_count = sum(1 for n, _, _ in BASE_CELLS if n == n0)

        if pair_count:
            detections["one_template_determiner_pair"] += 1
        if det_count:
            detections["one_determiner_cluster"] += 1
        if template_count:
            detections["one_template_cluster"] += 1
        if noun_count:
            detections["one_noun_cluster"] += 1

    expected = seeds / 18
    sd = math.sqrt(seeds * (1 / 18) * (17 / 18))
    max_z = max(abs(count - expected) / sd for count in inclusion_counts)
    empirical = {
        "expected_inclusions_per_cell": expected,
        "minimum_cell_inclusions": min(inclusion_counts),
        "maximum_cell_inclusions": max(inclusion_counts),
        "maximum_absolute_z_from_1_over_18": max_z,
        "all_cells_observed": sum(count > 0 for count in inclusion_counts),
    }
    detection_rates = {
        name: {"detected": detections[name], "seeds": seeds, "rate": detections[name] / seeds}
        for name in patterns
    }
    if max_z > 7:
        raise AssertionError(
            f"Empirical inclusion frequencies deviate too far from 1/18 (max |z|={max_z:.2f})."
        )
    if detection_rates["one_template_determiner_pair"]["rate"] != 1.0:
        raise AssertionError("A full error cluster in any one template/determiner pair must always be sampled.")
    if any(detection_rates[name]["rate"] != 1.0 for name in (
        "one_determiner_cluster", "one_template_cluster", "one_noun_cluster"
    )):
        raise AssertionError("A full single-axis error cluster must always be sampled.")

    return {
        "sampling_algorithm_version": "2.0.0",
        "diagnostic_seeds": seeds,
        "formal_sample_seed": 0,
        "grid_cells": GRID_SIZE,
        "sample_cells_per_seed": len(BASE_CELLS),
        "theoretical_marginal_inclusion_probability": 1 / 18,
        "empirical_marginal_inclusion": empirical,
        "error_pattern_detection": detection_rates,
        "interpretation": (
            "Monte Carlo diagnostics only. Equal marginal inclusion probability follows "
            "from independent uniform permutations of all three label axes. The design "
            "is not uniform over all feasible balanced samples."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=10000)
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.seeds < 100:
        parser.error("--seeds must be at least 100 for a useful diagnostic.")
    result = run_simulation(args.seeds)
    rendered = json.dumps(result, indent=2)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
