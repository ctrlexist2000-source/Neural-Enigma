# Experiment 002

**Status:** Protocol draft

## Purpose

Test whether grammatical-number information for an ambiguous noun is more decodable from pretrained GPT-2 activations than from architecture-matched GPT-2 models with random weights.

The experiment tests decodability only. It does not test causal use of the information.

## Primary dataset

The dataset is independent of Experiment 001 and contains the complete factorial grid:

- **Nouns:** 31 proposed number-ambiguous written forms: \`trout\`, \`cod\`, \`tuna\`, \`squid\`, \`shrimp\`, \`bison\`, \`elk\`, \`reindeer\`, \`caribou\`, \`offspring\`, \`spacecraft\`, \`hovercraft\`, \`watercraft\`, \`headquarters\`, \`crossroads\`, \`barracks\`, \`corps\`, \`chassis\`, \`grouse\`, \`quail\`, \`antelope\`, \`buffalo\`, \`halibut\`, \`pike\`, \`perch\`, \`mackerel\`, \`flounder\`, \`shad\`, \`smelt\`, \`carp\`, and \`haddock\`.
- **Excluded candidates:** `swine` (animal singular `this swine` is pragmatically marked and can be read as an insult; replaced by `halibut`, whose plural `two halibut` is natural),  \`innings\` (dialect-sensitive: baseball uses singular \`inning\`, while British cricket uses \`innings\` for both numbers), \`means\` (the string \`that means\` is readily parsed as a verb phrase), and \`gallows\` (plural count use such as \`two gallows\` is atypical). \`corps\` is retained because \`this corps\` and \`these corps\` are acceptable written forms.
- **Lexical review:** the revised 31 forms, including `halibut` in place of `swine`, still require a final item-by-item naturalness audit in singular and plural determiner contexts. Record the audit before generating the final dataset; do not silently treat a candidate list as a validated linguistic inventory.
- **Templates:** 30 distinct sentence-prefix templates, split 10/10/10 across train, validation, and test.
- **Noun split:** 11/10/10 across train, validation, and test, with registered seed 0.
- **Determiners:** six singular (\`this\`, \`that\`, \`one\`, \`each\`, \`every\`, \`another\`) and six plural (\`these\`, \`those\`, \`two\`, \`many\`, \`several\`, \`both\`).
- **Input position:** each prefix ends at the final token of the subject noun. No verb or post-subject material is included.

The full grid contains **31 × 30 × 12 = 11,160 prefixes**. Each row records \`noun_split\` and \`template_split\` separately. There is intentionally no single split column. For a given determiner assignment, a row is eligible for a split only when its noun, template, and determiner are all assigned to that same split.

The noun and template allocations use independent deterministic random-number streams derived from split seed 0. The exact assignments are saved in \`split_manifest.json\`.

Every template is checked against the full determiner inventory using alphabetic word tokens, so punctuation-adjacent collisions are also rejected. The previous \`After several hours\` template is replaced by \`After a long wait\`.

## Determiner assignment enumeration and cached probe fitting

For each grammatical-number class, choose two of its six determiner forms for training. There are 15 choices per class, hence **15 × 15 = 225 unique training-determiner sets**.

For each training set, the four remaining forms in each class can be divided between validation and test in six ways per class. This gives **6 × 6 = 36 validation/test completions** per training set and **225 × 36 = 8,100 complete assignments**.

The analysis pipeline should enumerate the assignments without creating 8,100 dataset files. It should:

1. Fit each candidate probe once per unique training-determiner set, model instance, candidate layer, and regularisation value.
2. Reuse those fitted candidates for the 36 validation/test completions associated with that training set.
3. Select the layer and hyperparameters separately for each complete assignment using only that assignment's validation data.
4. Evaluate the selected candidate on that assignment's test data once and save its predictions.
5. Never refit on train + validation.

The same assignments and selection procedure are used for pretrained GPT-2 and all random-weight initializations.

## Model conditions

- Pretrained GPT-2 small (124M).
- Five independently randomly initialized GPT-2 small models, with registered initialization seeds **0, 1, 2, 3, and 4**.

Record the exact initialization procedure and software versions. Report each random initialization separately and the aggregate random-weight condition.

## Primary analysis

The primary endpoint is mean balanced accuracy across the 8,100 assignment-level test results. The model comparison is the mean paired pretrained-minus-random difference, pairing the same determiner assignment across conditions.

The pre-registered H1 requires both:
- the lower bound of the 95% confidence interval for pretrained mean balanced accuracy to exceed 50%; and
- the mean paired difference to be at least 5 percentage points, with its 95% confidence interval entirely above zero.

The 8,100 assignments are enumerated conditions, not independent observations.

## Bootstrap

Use a two-way crossed-cluster (pigeonhole) bootstrap over test noun identity and template identity, with 10,000 replicates and seed 0. Resample the **saved test predictions and labels**. Do not retrain probes, refit preprocessing, reselect hyperparameters, or regenerate activations during bootstrap.

For the aggregate random-weight comparison, additionally resample the five random-initialization seeds with replacement, using the same resampled initialization indices across assignments. The resulting intervals are conditional on the fixed split, fitted probes, model instances, and 12 determiner forms.

## Generate the dataset

After the lexical audit is complete, run from the repository root:

\`\`\`bash
python research/experiment_002/code/gen_dataset.py \\
  --out-dir research/experiment_002/data
\`\`\`

The script writes:

- \`dataset.jsonl\`: 11,160 rows, each with \`noun_split\` and \`template_split\`;
- \`split_manifest.json\`: inventories, exclusions, deterministic split assignments, and generated checks.

The generator does not enumerate determiner assignments and does not create split-specific dataset copies.

## Not yet implemented

- The analysis script that enumerates the 8,100 assignments and caches the 225 training-set fits.
- Activation extraction for pretrained and random-weight models.
- Saved prediction format and crossed-cluster bootstrap implementation.
- Separate control-task dataset and its fixed context split/random-label seed.
- Tokenizer subject-span alignment checks and end-to-end timing run.

Do not generate the final dataset or run the primary evaluation until the remaining noun inventory has passed the lexical audit and the control-task split/seed have been specified.
