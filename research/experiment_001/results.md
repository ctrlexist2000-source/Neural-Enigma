# Experiment 001: Results

**Status:** Completed (protocol version v3), 11 Dec 2026
**Question (RQ1–RQ4):** Can a linear probe recover the grammatical number of a sentence's subject from GPT-2 small hidden states, beyond surface features, and does this hold on held-out templates, nouns and determiners?

## Summary

H1 is supported for this dataset, model and probe family: subject number is linearly decodable from GPT-2 small activations above the majority-class, shuffled-label and surface-feature baselines, including on held-out templates, nouns and determiners. H0 is rejected under these conditions.

This is a statement about decodability. It does not show that GPT-2 uses this information causally, that the representation is shared with other models, or that it is a language.

## Setup

| Item | Value |
|---|---|
| Model | `gpt2` (124M), revision `607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| Data | 1,407 generated prefixes, cut before the verb (dataset seed 42): 681 regular, 172 irregular, 554 number-ambiguous nouns (*sheep, fish, deer, aircraft, series, species, moose, salmon*); 1,010 with an attractor noun (506 with mismatching number) |
| Positions (fixed in advance) | `subject`: last token of the subject noun. `final`: last token before the verb (the attractor noun in attractor templates; attractor rows only) |
| Layers | all 13 hidden states (0 = embeddings … 12) |
| Probe | StandardScaler + LogisticRegression (C=1.0, max_iter=3000), trained on the train split only, one per layer |
| Splits | By template and by noun; 5 split seeds (0–4), each re-drawing test nouns, test templates and training determiners. Ambiguous nouns use only two training determiners (one singular, one plural); every OOD row uses held-out determiners (`ood_det` = train templates × train nouns × held-out determiners) |
| Baselines | majority class; shuffled training labels; `surface_last_word` and `surface_prefix` (character n-gram logistic regression on the word at the probed position / on the whole visible prefix) |
| Uncertainty | min–max over 5 seeds; 95% bootstrap CI resampling **nouns** (clusters), pooled over seeds, 2,000 resamples |
| Metrics | accuracy, balanced accuracy, precision, recall, F1, confusion counts per seed/position/layer/model/subset/split in `results.csv` |

Design controls: the model never sees the verb; ambiguous nouns carry number only through the determiner; in attractor templates the attractor's number is independent of the subject's, and the `attr_mismatch` subset keeps only rows where they differ.

## Results

Balanced accuracy. "Δ vs surface_prefix" is probe minus `surface_prefix` with a noun-clustered 95% CI.

![Balanced accuracy by layer](layers.png)

### Attractor mismatch, position `final` (subject number read at the attractor token)

| split | layer | probe bal. acc. [95% CI] | seeds min–max | surface_prefix | surface_last_word | shuffled | Δ vs surface_prefix [95% CI] | n (mean) |
|---|---|---|---|---|---|---|---|---|
| ood_lexical | 3 | 0.815 [0.726, 0.899] | 0.782–0.846 | 0.477 | 0.464 | 0.527 | [+0.235, +0.445] | 79 |
| ood_lexical | 6 | 0.916 [0.859, 0.968] | 0.885–0.974 | 0.477 | 0.464 | 0.475 | [+0.332, +0.545] | 79 |
| ood_lexical | 9 | 0.977 [0.950, 0.997] | 0.949–1.000 | 0.477 | 0.464 | 0.542 | [+0.382, +0.611] | 79 |
| ood_lexical | 12 | 0.982 [0.960, 0.997] | 0.974–1.000 | 0.477 | 0.464 | 0.454 | [+0.390, +0.604] | 79 |
| ood_template | 3 | 0.819 [0.765, 0.867] | 0.729–0.860 | 0.641 | 0.489 | 0.525 | [+0.141, +0.216] | 143 |
| ood_template | 6 | 0.911 [0.857, 0.957] | 0.833–0.958 | 0.641 | 0.489 | 0.486 | [+0.225, +0.311] | 143 |
| ood_template | 9 | 0.961 [0.932, 0.985] | 0.937–0.979 | 0.641 | 0.489 | 0.557 | [+0.267, +0.376] | 143 |
| ood_template | 12 | 0.977 [0.959, 0.993] | 0.944–1.000 | 0.641 | 0.489 | 0.487 | [+0.274, +0.401] | 143 |
| ood_both | 3 | 0.779 [0.707, 0.851] | 0.712–0.809 | 0.503 | 0.460 | 0.485 | [+0.203, +0.354] | 79 |
| ood_both | 6 | 0.896 [0.840, 0.945] | 0.849–0.925 | 0.503 | 0.460 | 0.480 | [+0.337, +0.446] | 79 |
| ood_both | 9 | 0.959 [0.927, 0.987] | 0.911–0.988 | 0.503 | 0.460 | 0.524 | [+0.399, +0.508] | 79 |
| ood_both | 12 | 0.969 [0.942, 0.992] | 0.948–1.000 | 0.503 | 0.460 | 0.478 | [+0.414, +0.520] | 79 |

### Clarification: what the `ood_det` result evaluates

The `ood_det` split contains **only number-ambiguous nouns**, not a mixture of all noun types. This follows directly from `probe.py`: rows are assigned to `ood_det` only inside the `ambiguous` branch, when the determiner is held out and the template/noun combination otherwise belongs to the training cell. The `all` and `ambiguous` rows in `results.csv` therefore have identical example counts and metrics for `ood_det`; `all` is not a broader evaluation set in this split.

The headline layer-12 result (balanced accuracy 0.979, 95% bootstrap CI 0.956–0.997) should consequently be read as a result for **ambiguous noun forms only**. The dataset contains eight such noun types (*sheep, fish, deer, aircraft, series, species, moose, salmon*). However, each individual seed holds out three of those noun types for the lexical/template OOD splits; `ood_det` evaluates the remaining five training noun types with held-out determiners. Across the five seeds, the held-out noun identities vary. This is not evidence for performance on eight simultaneously unseen noun types.

### Number-ambiguous nouns, position `subject` (number only via the determiner)

| split | layer | probe bal. acc. [95% CI] | seeds min–max | surface_prefix | surface_last_word | shuffled | Δ vs surface_prefix [95% CI] | n (mean) |
|---|---|---|---|---|---|---|---|---|
| ood_det | 3 | 0.632 [0.575, 0.689] | 0.378–0.931 | 0.383 | 0.495 | 0.526 | [+0.193, +0.302] | 115 |
| ood_det | 6 | 0.683 [0.624, 0.754] | 0.317–0.982 | 0.383 | 0.495 | 0.571 | [+0.266, +0.344] | 115 |
| ood_det | 9 | 0.912 [0.879, 0.942] | 0.754–1.000 | 0.383 | 0.495 | 0.494 | [+0.486, +0.576] | 115 |
| ood_det | 12 | 0.979 [0.956, 0.997] | 0.929–1.000 | 0.383 | 0.495 | 0.464 | [+0.561, +0.631] | 115 |
| ood_lexical | 3 | 0.625 [0.559, 0.687] | 0.520–0.809 | 0.427 | 0.508 | 0.470 | [+0.133, +0.277] | 71 |
| ood_lexical | 6 | 0.719 [0.587, 0.821] | 0.507–0.897 | 0.427 | 0.508 | 0.550 | [+0.176, +0.422] | 71 |
| ood_lexical | 9 | 0.879 [0.824, 0.942] | 0.748–1.000 | 0.427 | 0.508 | 0.520 | [+0.380, +0.556] | 71 |
| ood_lexical | 12 | 0.966 [0.935, 0.991] | 0.926–0.986 | 0.427 | 0.508 | 0.476 | [+0.478, +0.621] | 71 |
| ood_template | 3 | 0.614 [0.563, 0.667] | 0.345–0.922 | 0.469 | 0.498 | 0.488 | [+0.070, +0.225] | 116 |
| ood_template | 6 | 0.672 [0.610, 0.746] | 0.346–1.000 | 0.469 | 0.498 | 0.518 | [+0.129, +0.279] | 116 |
| ood_template | 9 | 0.860 [0.802, 0.919] | 0.672–0.992 | 0.469 | 0.498 | 0.490 | [+0.314, +0.460] | 116 |
| ood_template | 12 | 0.964 [0.922, 0.996] | 0.908–1.000 | 0.469 | 0.498 | 0.528 | [+0.430, +0.552] | 116 |
| ood_both | 3 | 0.608 [0.543, 0.659] | 0.512–0.727 | 0.490 | 0.489 | 0.490 | [+0.046, +0.176] | 68 |
| ood_both | 6 | 0.682 [0.533, 0.818] | 0.379–0.955 | 0.490 | 0.489 | 0.506 | [+0.052, +0.324] | 68 |
| ood_both | 9 | 0.851 [0.786, 0.923] | 0.697–1.000 | 0.490 | 0.489 | 0.510 | [+0.291, +0.428] | 68 |
| ood_both | 12 | 0.942 [0.905, 0.969] | 0.912–0.971 | 0.490 | 0.489 | 0.506 | [+0.389, +0.506] | 68 |

Full cell list: `key_results.csv`; all raw cells: `results.csv`; per-example predictions: `preds.csv.gz`.

## What the evidence supports

- Subject number is decodable from the last pre-verb token even when that token is an attractor noun of the opposite number. This reaches 0.97–0.98 balanced accuracy in layer 12 on all OOD splits, with the seed minimum at 0.944.
- For ambiguous nouns, number information from the determiner is available at the noun token. In layer 12 the probe reaches 0.979 (CI 0.956–0.997) on held-out determiners, where `surface_prefix` is 0.383 and shuffled labels 0.464. Generalisation across determiner identity argues against the probe merely memorising determiner words.
- For the all-nouns subject position, the probe exceeds `surface_last_word` (the "-s" rule) in layers 9–12 on OOD splits (layer 12: +0.14 to +0.23, CIs above zero).

## Observations

- Early layers do not generalise across determiners. In layers 3–6 per-seed `ood_det` results range from 0.32 to 0.98. Seed 2 (training determiners *one*, *these*) is below chance in layers 3 and 6 (0.38, 0.32), predicting "plural" for most held-out singular determiners. Generalisation appears from about layer 9 and holds in layer 12 for all seeds (0.929–1.000).
- Ambiguous nouns are harder in the attractor-mismatch setting: layer-12 accuracy 0.92 vs 1.00 for regular and irregular nouns (weakest: *species, series, fish*).
- In-distribution (`id_test`) results are saturated and small (n = 13–67), and `surface_prefix` is also near ceiling (0.92–1.00). They carry no evidence for the hypothesis. The advantage appears only out of distribution.

## What this does not establish

- Causal use of the feature by the model (would need activation patching or ablation with controls).
- That the representation is the same in other models, sizes or layers beyond those tested.
- Any claim about natural text: the data are templated and lexically small.
- Full uncertainty: the bootstrap resamples nouns but not templates (3 test templates per seed), and five seeds give a range, not an interval.

## Deviations from the protocol and record of earlier versions

- v1/v2 (single seed, no determiner control) were superseded. In v2 the `subject` position was dominated by a surface shortcut (the "-s" ending), and my first reading overstated the advantage over `surface_prefix` on ambiguous nouns. v3 adds the determiner holdout, five split seeds and noun-clustered intervals.
- The protocol lists a probe trained on shuffled representations "where practical". Not done; only shuffled labels were used.
- Library versions for scikit-learn, pandas and numpy were not saved in `acts_meta.json`; torch, transformers and Python versions were. Record them in the next run.

## Reproducibility

- Code: `code/` (`gen_dataset.py`, `extract_activations.py`, `probe.py`, `analyze.py`) or `experiment_001_v3.ipynb` (self-contained, Colab, CPU, about 10 minutes).
- Order: `gen_dataset.py --seed 42` → `extract_activations.py` → `probe.py --seeds 5` → `analyze.py --layers 3,6,9,12`.
- Saved: `data/dataset.jsonl`, `data/acts_meta.json`, `splits.json`, `results.csv`, `key_results.csv`, `preds.csv.gz`, `layers.png`. Activations (`acts.npz`) are regenerated by the extraction script.

## Next steps (proposed)

1. Control-task selectivity check (probe on random labels assigned per word type) to bound probe expressiveness.
2. Replicate on naturally occurring agreement examples (e.g. BLiMP-style minimal pairs) and a second model size.
3. Only then a causal protocol (patching/ablation) with its own controls.
