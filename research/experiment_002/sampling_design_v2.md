# Experiment 002 audit sampling design

**Sampling algorithm:** `2.0.0`  
**Status:** implementation specification; not authorization to distribute formal reviewer packs  
**Formal sample seed:** `0` (fixed before formal pack construction)

## 1. Purpose and scope

This specification replaces the v1 systematic `k % 30` / `k % 12` construction. Version 1 is rejected because it includes only 60 of the 360 possible template/determiner pairs in any one sample.

Version 2 constructs 1,020 unique noun × template × determiner cells and satisfies all of the following constraints:

| Constraint | Required result |
|---|---:|
| Total sampled cells | 1,020 |
| Each noun | 20 |
| Each template | 34 |
| Each determiner | 85 |
| Each template × determiner pair | 2 or 3 |
| Each noun × template pair | exactly 1 |
| Each noun × determiner pair | 1 or 2 |

The design is balanced and randomized over labels. It is **not** a uniform draw from all feasible samples satisfying these constraints.

## 2. Construction

The implementation first constructs a fixed index-level incidence layout. For noun index `i` in `0..50`, and local position `j` in `0..19`:

```python
template_index = (20 * i + j) % 30
determiner_index = (j + BASE_DETERMINER_OFFSETS[i]) % 12
```

`BASE_DETERMINER_OFFSETS` is the 51-element tuple stored in `build_audit_pack.py`. The complete base layout is validated before any real labels are assigned.

The implementation then independently permutes the 51 noun labels, 30 template labels, and 12 determiner labels. Each axis uses a separate pseudorandom stream whose seed is derived from SHA-256 of:

```text
neural-enigma-audit-v2:<sample_seed>:<axis_name>
```

The formal sample seed is `0`. The exact axis names are `noun`, `template`, and `determiner`. The same version, seed, and input labels therefore reproduce the same sample. The three independent permutations preserve every incidence and margin in the base layout.

Reviewer A and Reviewer B receive the same item set in separate independently shuffled orders, using reviewer-order seeds `1701` and `2903`.

## 3. Marginal inclusion probability

The full grid contains:

\[
51 \times 30 \times 12 = 18{,}360
\]

cells, and each constructed sample contains exactly 1,020 cells.

Under independent uniform permutations of the three label axes, every particular noun × template × determiner cell is exchangeable with every other cell. The probability that a particular cell maps to one of the 1,020 base-layout positions is therefore:

\[
\frac{1{,}020}{18{,}360} = \frac{1}{18}.
\]

This is an equal **marginal cell-inclusion probability**. It does not imply that all feasible 1,020-cell samples are equally likely. The construction deliberately retains its fixed incidence structure after labels are permuted.

Every template/determiner pair is represented 2 or 3 times in every sample. Thus a complete error cluster covering all nouns for one particular template/determiner pair cannot be entirely omitted. This is different from the rejected v1 design, where 300 of 360 such pairs were absent from each sample.

## 4. Validation and simulation

`validate_sample_constraints()` checks the following before a sample is returned:

- exactly 1,020 cells and no duplicate triples;
- noun, template, and determiner margins of 20, 34, and 85;
- all 360 template/determiner pairs represented 2 or 3 times;
- all 1,020 noun/template pairs represented exactly once;
- all 612 noun/determiner pairs represented 1 or 2 times.

Unit tests exercise each condition separately. The Monte Carlo diagnostic is implemented in `simulate_audit_sampling.py`. It does not select or alter the formal sample seed.

A 10,000-seed diagnostic run (seeds `0` through `9999`) produced:

- all 18,360 cells observed at least once;
- expected inclusion count per cell: 555.56;
- observed minimum/maximum inclusion counts: 468 / 674;
- maximum absolute standardized deviation from the expected count: 5.17;
- one fixed cell detected in 575/10,000 samples (5.75%), consistent with the theoretical 1/18 marginal probability;
- five sparse fixed error cells detected in 2,476/10,000 samples (24.76%);
- a full error cluster covering one template/determiner pair detected in 10,000/10,000 samples;
- a full single-determiner, single-template, or single-noun error cluster detected in 10,000/10,000 samples.

These are Monte Carlo diagnostics for the specified error patterns, not a guarantee of power for every possible error distribution. In particular, detection of a single erroneous cell remains probabilistic.

To reproduce the diagnostic:

```bash
python research/experiment_002/code/simulate_audit_sampling.py --seeds 10000
```

## 5. Formal-run controls

- The formal sample seed is fixed at `0`.
- Do not change the seed after inspecting any sample or reviewer result.
- Do not run or distribute formal reviewer packs until the pilot is complete, instructions are frozen, and the author has approved the applicable annexes.
- The manifest records algorithm version, seed, axis-permutation method, input hashes, item IDs, reviewer-file hashes, and constraint summaries.
- A change to the construction, constraints, permutation method, or formal seed requires a new recorded algorithm version and review before formal pack construction.
- `hypothesis.md` is not modified by this implementation specification.
