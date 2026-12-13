# Experiment 002

## Purpose

Test whether grammatical-number information for an ambiguous noun is more decodable from pretrained GPT-2 activations than from an architecture-matched GPT-2 with random weights.

The experiment tests decodability only. It does not test causal use of the information.

## Dataset design

The primary dataset is generated independently of Experiment 001.

- **Nouns:** 34 candidate invariant-form noun types, with a pre-set minimum of 30. They are checked against the Experiment 001 noun inventory and divided across train, validation, and test (12/11/11 at the current inventory size).
- **Templates:** 30 distinct sentence-prefix templates, divided 10/10/10 across the three splits.
- **Determiners:** six singular and six plural forms. Each split receives two singular and two plural forms. Assignment is re-randomized by seed.
- **Split rule:** noun forms, template IDs, and determiner forms are pairwise disjoint across train, validation, and test.
- **Input position:** the prefix ends at the final token of the subject noun. No verb or post-subject material is included.
- **Labels:** singular = 0; plural = 1. Each split is balanced.

Determiners currently used:

- Singular: `this`, `that`, `one`, `each`, `every`, `another`.
- Plural: `these`, `those`, `two`, `many`, `several`, `both`.

The articles `a/an` are omitted from this version to avoid introducing an article-allomorph/initial-sound cue into a small held-out determiner inventory.

The noun inventory is a candidate list. Some nouns permit alternative plural forms, and usage can vary by register or dialect. Review the lexical items in natural contexts before treating all 34 as confirmed experimental items. The generator stops if the inventory falls below 30.

## Generate the dataset

From the repository root:

```bash
python research/experiment_002/code/gen_dataset.py --seed 0 --out-dir research/experiment_002/data
```

The script writes:

- `data/dataset.jsonl`
- `data/split_manifest.json`

At the current inventory sizes, one seed produces 1,360 prefixes: 480 train, 440 validation, and 440 test.

## Automatic checks

The generator validates before writing:

- no repeated noun types within or across splits;
- no shared template IDs across splits;
- no shared singular determiner forms across splits;
- no shared plural determiner forms across splits;
- singular and plural determiner inventories do not overlap;
- no reuse of noun forms from Experiment 001;
- at least 10 noun types and 10 templates in each split;
- exactly two singular and two plural determiners per split;
- no duplicate generated prefixes;
- balanced singular/plural labels in each split.

The split allocation logic was additionally checked over 100 seeds. The full dataset has not yet been generated; run the command above after the lexical inventory has been reviewed.

## Next implementation steps

1. Review and freeze the 34 candidate noun forms.
2. Generate and preserve the dataset and split manifest for each pre-registered seed.
3. Run GPT-2 tokenizer alignment checks on the subject spans.
4. Extract activations from pretrained and random-weight models using the same inputs.
5. Select layers and probe hyperparameters using validation only.
6. Evaluate the held-out test set once under the frozen analysis plan.
