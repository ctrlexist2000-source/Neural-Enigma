# Experiment 002: Probe Selectivity and Contextual Number Representations

**Status:** Protocol frozen (pre-execution; audit and implementation validation remain pending)  
**Models:** Pretrained GPT-2 small (124M) and architecture-matched randomly initialized GPT-2 small  
**Primary task:** Decode grammatical number (singular vs plural) from activations at the final subject token.  
**Primary evaluation:** Mean balanced accuracy across every possible assignment of the 12 pre-registered determiner forms to train, validation, and test.

## Research question

Does pretrained GPT-2 contain contextual information about the grammatical number of an ambiguous subject that is more decodable from its hidden-state activations than from an architecture-matched model with randomly initialized weights?

This experiment tests decodability. It does not test whether GPT-2 causally uses the decoded information to predict a verb.

## Hypothesis

**H1:** Across the complete set of determiner assignments defined below, a linear probe trained on activations from pretrained GPT-2 will:

1. achieve mean balanced accuracy whose lower bound of the 95% confidence interval is above 50%; and
2. outperform the corresponding random-weight condition by at least **5 percentage points** in mean paired balanced accuracy, with the 95% confidence interval for the paired difference entirely above zero.

The 5-percentage-point margin is a pre-registered practical effect threshold for this experiment, not a universal scientific boundary.

**H0 / insufficient support:** The result will not support H1 if either condition is not met. This includes a result where the mean score is above 50% but its 95% confidence interval includes 50%, or where pretrained GPT-2 does not exceed the random-weight model by the specified margin with uncertainty accounted for.

The hypothesis concerns information decodability in the measured activations. It does not imply consciousness, a separate language, model-to-model communication, or causal use of the information.

## Primary experimental design

### 1. Dataset and lexical review

Construct a new dataset that is independent of Experiment 001.

- Use number-ambiguous noun forms: the same written noun form must occur in singular and plural contexts.
- Use noun forms not present in Experiment 001.
- Use sentence templates not present in Experiment 001.
- The 31-form primary candidate inventory, subject to the lexical audit and final selection rules below, contains: `trout`, `cod`, `tuna`, `squid`, `shrimp`, `bison`, `elk`, `reindeer`, `caribou`, `offspring`, `spacecraft`, `hovercraft`, `watercraft`, `headquarters`, `crossroads`, `barracks`, `corps`, `chassis`, `grouse`, `quail`, `antelope`, `buffalo`, `halibut`, `pike`, `perch`, `mackerel`, `flounder`, `shad`, `smelt`, `carp`, and `haddock`. Exclude `swine` because singular `this swine` in the animal sense is pragmatically marked and can be read as an insult; replace it with `halibut`, whose invariant plural `two halibut` is natural. Exclude `innings` because usage is dialect-sensitive: baseball uses singular `inning`, while British cricket uses `innings` for both singular and plural; exclude `means` because `that means` is readily parsed as a verb phrase; exclude `gallows` because the plural count use is atypical for this controlled dataset. Retain `corps`: `this corps` and `these corps` are acceptable written forms for a text-only model. Record these decisions in the lexical review manifest. The revised 31-form inventory, including the `swine` → `halibut` substitution, must still be checked for natural singular and plural count-noun readings in the generated determiner contexts; do not generate the final dataset until that audit is recorded.
- The 31 noun forms are allocated by semantic stratum using fixed seed `0` and independent deterministic RNG streams per stratum. The pre-registered quotas are: aquatic animals 5/5/4, terrestrial animals and organisms 3/3/3, and other count nouns 3/2/3 across train/validation/test. See `research/experiment_002/reserve_inventory.md`. Each split contains 11/10/10 nouns overall.
- Conduct two independent lexical reviews. Rater A is an AI-assisted linguistic review and must be labelled as such, with model/version, date, and exact review prompt recorded; it is not a substitute for a qualified human native-speaker judgement. Rater B is an independent human English reviewer, preferably a native speaker, whose English proficiency and linguistic background are recorded.
- Each rater reviews the same 1,662-item pack: 612 noun × determiner base sentences (51 candidates × 12 determiners), 30 templates, and 1,020 sampled full noun × template × determiner combinations. The pack is randomized and blinded: it contains no primary/reserve labels and no decisions or comments from the other rater. Rater B submits independently before being shown Rater A's decisions. Preserve both original reviews.
- For each noun, the 12 base-context judgements produce one noun-level rating: `Reject` if any base context is ungrammatical or forces a different lexical sense; otherwise `Conditional` if at least one context requires a specialized or marked register; otherwise `Accept` only if all 12 are natural in the intended count-noun sense. Inherent number ambiguity is not grounds for rejection. A noun enters the selected inventory only if both raters independently assign `Accept` and it passes tokenisation checks.
- The 1,020-item combination sample is drawn without replacement from the 51 × 30 × 12 candidate grid. It must contain exactly 20 combinations per noun, 34 per template, and 85 per determiner. Use pre-registered sample seed `0`; save the exact sampled rows, sampling implementation/version, seed, and manifest hash. Validate all marginal counts and uniqueness before review. This sample is designed primarily to detect frequent problems; it does not establish that unsampled combinations are natural.
- The candidate inventory is stratified into aquatic animals (14), terrestrial animals and organisms (9), and other count nouns (8). The ordered reserve list and within-stratum replacement rules are recorded in `research/experiment_002/reserve_inventory.md`.
- Select exactly 31 nouns using the pre-registered category quotas: aquatic animals 5/5/4, terrestrial animals and organisms 3/3/3, and other count nouns 3/2/3 across train/validation/test. If a category has more `Accept` candidates than its quota, select the required number by seeded stratified random selection (seed `0`) within that category and save the selected inventory manifest. If it has exactly the required number, select all. If any category has fewer than its required number, STOP and expand the candidate pool in that category only through a versioned protocol annex before further audit. Never compensate using another category. The final manifest must contain exactly 31 unique nouns and satisfy all category quotas.
- Validate duplicates on the raw lists loaded from the inventory file, before conversion to sets or sorting. Reject duplicates within a category and overlaps between categories. Sort validated values before any seeded shuffle. The final generator must consume the closed, approved 31-noun inventory manifest; it must not select from candidate or reserve lists itself.
- A blinded review pack is distributed separately and is not stored in the public repository, to avoid exposing reserve-status metadata. Record rater information, individual context decisions, noun-level decisions, template decisions, hard-error adjudications, and reasons for `Conditional` or `Reject` outcomes in the audit record. Pending entries are not evidence of acceptance.
- Pilot the instructions on examples outside the candidate inventory before the formal review. Include grammatical examples, ungrammatical examples, wrong-sense examples, marked-register examples, and ambiguous cases. Use the pilot only to clarify the definition and instructions; exclude pilot examples from the experimental audit. Freeze the instructions before the two formal reviews begin.

- Use 30 independently reviewed sentence templates, allocated as 10 per split. Review all templates for naturalness and determiner-inventory contamination before the combination sample is finalized.
- Record each example's full prefix, subject span, final subject-token position, grammatical-number label, noun identity, determiner form, template identifier, `noun_split`, and `template_split`. The dataset is the complete noun × template × determiner grid; there is no single fixed `split` column because split eligibility is determined by the intersection of noun, template, and determiner assignments.
- Balance singular and plural examples.
- The ordered reserve candidate list is fixed before the first lexical judgement and recorded in `research/experiment_002/reserve_inventory.md`. Reserve candidates undergo the same lexical and tokenisation checks as primary candidates; only `Accept` items may replace excluded nouns, following the recorded order.
- Record the 12 base-context judgements, the 1,020 sampled-combination judgements, template judgements, separate Rater A and Rater B decisions, and all adjudications in the audit records. The CSV is an audit record; pending entries are not evidence of acceptance.
- Verify token-span alignment with the GPT-2 tokenizer before extracting activations.
- The model input must end at the final subject token. Do not include the verb or any following material.

The primary analysis is restricted to the ambiguous-noun condition. Regularly inflected nouns must not be pooled into the primary endpoint because their surface morphology can reveal grammatical number without contextual processing.\n\nEvery template must be checked against the complete determiner inventory before generation. Tokenize template text into alphabetic words using the equivalent of `re.findall(r"[a-z]+", template.casefold())`; reject a template if any token matches any singular or plural determiner. This word-level check must catch punctuation-adjacent forms such as `each,`. Replace the current `After several hours` template with `After a long wait`.

### 2. Noun and template split; determiner enumeration

The noun and template split is fixed once, before model fitting and before final test evaluation. Use split seed `0`, with independent deterministic random-number streams for noun allocation and template allocation. Allocate nouns 11/10/10 and templates 10/10/10 across train/validation/test. Preserve the exact assignments in a committed split manifest; the final experiment reads this manifest and never re-runs allocation. Record the Python version, generator version/commit, seed, inventory-manifest hash, and split-manifest hash. Compute hashes from canonical JSON serialization with fixed key ordering and encoding. Python's shuffle output is not assumed to be stable across Python versions. Validate raw inventory duplicates within and across strata before sorting; then use sorted inputs for deterministic allocation. Add a regression test that runs the allocator in separate processes under multiple `PYTHONHASHSEED` values and compares exact manifests. These checks supplement, but do not replace, reading the frozen manifest during the experiment. The generator writes the complete 31 × 30 × 12 grid (11,160 prefixes), with separate `noun_split` and `template_split` fields. For a given determiner assignment, an example belongs to a split only when its noun and template are both assigned to that split and its determiner is assigned to that split.

The 12 determiner forms are divided into six singular forms and six plural forms. For each grammatical-number class, enumerate every possible partition of its six forms into three labelled groups of two forms (train, validation, and test). There are 90 such partitions per class, giving **90 × 90 = 8,100 complete determiner assignments**.

For every assignment:

- the train, validation, and test determiner groups are mutually disjoint;
- each split contains two singular and two plural determiners;
- noun forms and templates remain disjoint across the three splits;
- the same assignment is used for pretrained and random-weight models.

No determiner assignment is selected or discarded based on model performance. The full set of 8,100 assignments defines the primary estimand.

The determiner inventory and its singular/plural mapping must be specified before dataset generation. The inference is limited to these 12 determiner forms and the enumerated assignments. It does not establish generalization to other determiner forms.

### 3. Models and activation extraction

Run two model conditions with the same GPT-2 small architecture and tokenizer:

1. pretrained GPT-2 small;
2. GPT-2 small with randomly initialized weights and no pretrained checkpoint.

Use the same examples, token positions, extraction procedure, probe family, and evaluation pipeline for both conditions. Use five independent random initializations for the randomly initialized model, with exact seeds `0`, `1`, `2`, `3`, and `4`. Freeze these seeds and the initialization procedure before final test evaluation. Report results for each initialization as well as in aggregate.

Extract activations once for the complete selected 31-noun × 30-template × 12-determiner factorial dataset for each model instance. This is 31 × 30 × 12 = **11,160 prefixes per model instance**. Reuse these saved activations across the 8,100 determiner assignments. Also extract or construct the static `wte` representations for the same final subject-token spans, and evaluate them as a separate lexical baseline.

Measure runtime for one complete training-determiner set end-to-end: fit all candidate probes for that set, then run validation-based selection and test evaluation for all 36 validation/test completions. Record fitting time, selection/evaluation time, hardware, software versions, memory, and elapsed time. Use this to estimate the full 225-training-set run. Do not reduce the number of assignments after inspecting performance results.

Extract the hidden state at the final subject token. Evaluate candidate layers using the validation set only. Apply the same layer-selection rule to both model conditions. The final test set must not be used to select a layer. Add a lexical baseline using the same probe and split procedure on the static GPT-2 token embedding matrix (`wte`), separately from layer 0. Layer 0 includes positional information and must not be described as equivalent to `wte`.

### 4. Probe

Train a logistic-regression (linear) probe on the training activations. There are only 15 possible two-form training subsets for the six singular determiners and 15 for the six plural determiners, hence **225 unique training-determiner sets**. Each training set has 36 possible paired validation/test completions (six ways to choose two of the four remaining singular forms for validation, and six ways for plural forms), giving 225 × 36 = 8,100 complete assignments. Fit each candidate probe only once per unique training-determiner set, model instance, candidate layer, and regularisation value. Reuse those fitted candidates across the 36 completions. Select the layer and hyperparameters separately for each complete assignment using that assignment's validation data, then evaluate its selected candidate on test. Do not refit on train + validation.

- Fit preprocessing and scaling on training data only.
- Select regularisation and other probe hyperparameters using validation data only.
- Keep the probe architecture and selection procedure identical across pretrained and random-weight conditions.
- Save the selected configuration and random seeds before final test evaluation.
- Apply the selected probe to that assignment's test examples once, then preserve raw predictions and metrics.

### 5. Primary estimand, endpoint, and comparison

For each of the 8,100 determiner assignments, calculate balanced accuracy on its final test set for each model condition.

The **primary endpoint** is the arithmetic mean of the 8,100 assignment-level balanced-accuracy scores for pretrained GPT-2. Calculate the random-weight result in exactly the same way. For the model comparison, calculate the pretrained-minus-random balanced-accuracy difference within each assignment and take the arithmetic mean of those 8,100 paired differences.

The 5-percentage-point H1 margin applies to this mean paired difference. The same assignment-level results must be paired between model conditions; do not compare results from different assignment sets.

Report:

- mean balanced accuracy across all 8,100 assignments for pretrained GPT-2;
- mean balanced accuracy across all 8,100 assignments for each random-weight initialization and the aggregate random-weight condition;
- mean paired pretrained-minus-random difference across all assignments;
- the distribution of assignment-level balanced accuracies and paired differences, including median, interquartile range, and full observed range.

### 6. Confidence intervals and bootstrap

Use a two-way crossed-cluster (pigeonhole) bootstrap over noun identity and sentence-template identity in the fixed test split, with **10,000 bootstrap replicates**. Bootstrap calculations must resample the already-saved test predictions and labels; they must not retrain probes, refit preprocessing, reselect hyperparameters, or regenerate activations. The resulting intervals are conditional on the fitted probes and fixed training/validation/test assignment.

For each replicate:

1. Sample the test noun identities with replacement, drawing the same number of noun identities as in the original test split.
2. Independently sample test template identities with replacement, drawing the same number of template identities as in the original test split.
3. Give each test example a weight equal to the product of the resampling multiplicity of its noun identity and the resampling multiplicity of its template identity.
4. For each of the 8,100 determiner assignments, recompute weighted balanced accuracy from the saved test predictions for pretrained GPT-2 and for each random-weight initialization.
5. Recompute the mean across all 8,100 assignments. For the model comparison, first calculate the paired pretrained-minus-random difference within each assignment, then recompute its mean across all assignments using the same bootstrap weights.

Use bootstrap random seed `0`. Use the 2.5th and 97.5th percentiles of the 10,000 bootstrap replicates as the two-sided 95% confidence interval. Use the same bootstrap samples and weights for both model conditions to preserve pairing. For each assignment, define the aggregate random-weight score as the arithmetic mean of balanced accuracy across the pre-registered random initializations; calculate the paired difference against that assignment's pretrained score. The bootstrap must resample random-initialization seeds as an additional cluster when estimating uncertainty in the aggregate random-weight comparison, using the same number of initialization seeds as in the original set, with replacement, and use the same resampled initialization indices across assignments.

These confidence intervals quantify test-set uncertainty across noun and template identities, conditional on the fixed noun/template partition, the fixed determiner training sets, the fitted probes, the specified model instances, and the 12-form determiner inventory. They do not quantify generalization to other determiner forms or variation across alternative noun/template partitions. The 8,100 determiner assignments are enumerated conditions, not 8,100 independent observations; they must not be treated as independent samples when calculating confidence intervals.

H1 is supported only if both pre-registered conditions are met: the lower 95% confidence bound for the mean pretrained score is above 50%, and the mean paired pretrained-minus-random difference is at least 5 percentage points with its 95% confidence interval entirely above zero.

### 7. Tokenisation checks

Tokenise each noun in its actual sentence context using the exact GPT-2 tokenizer and tokenizer revision used for the experiment.

For each noun, identify the token span corresponding to the noun in every one of its 360 records (30 templates × 12 determiners). A noun passes the tokenisation check only if the complete sequence of token IDs for its noun span is identical across all 360 records. Comparing only the final token ID is insufficient.

Use a consistent, recorded method to map the character-level subject span to tokenizer token positions. Preserve the token IDs, token spans, and alignment results in the reproducibility record.

Multi-token nouns are allowed. The probe reads the hidden state at the final token of the noun span. The final subject-token position recorded in the dataset must therefore refer to the last token of that span.

A noun that fails the tokenisation consistency check is excluded as a whole noun, not selectively by template or determiner. Any replacement must come from the pre-specified reserve list and must pass the same lexical and tokenisation checks. Replacement candidates must also complete the 12 base-context reviews and 20 full-combination sample reviews before selection.

### 8. Runtime feasibility check

Before the full enumeration, run one complete assignment end-to-end and measure:

- activation extraction time per model instance;
- logistic-regression fitting and validation-selection time per assignment, layer, and model instance;
- test evaluation time;
- memory requirements and total storage for activations and predictions.

Use this timing run only to estimate computational requirements and fix implementation settings. It must not be used to alter the hypothesis, endpoint, assignment set, or decision thresholds after seeing test performance.

## Lexical audit error rules, adjudication, and replacement

A hard error is a sentence judged ungrammatical in the intended construction or one that forces a different lexical sense. A marked or specialized register is not a hard error; it is recorded as `Conditional` at the noun level where applicable. Count errors by distinct sentence, not by number of raters. Two raters assessing the same sentence do not create two errors.

Each rater independently marks whether a hard error is present. If the raters disagree on the presence or classification of a hard error, a third reviewer adjudicates that sentence. **The third reviewer's decision is final.** Every disagreement concerning a hard error must be resolved before the audit can close. No unresolved case may remain when the final generator is run; final mode must stop if any adjudication is pending.

Apply exclusion rules in this order:

1. **Templates first.** A template is excluded when at least two distinct sentences using that template are confirmed hard errors. Errors in a template that is excluded are not attributed to nouns.
2. **Nouns second.** After excluded-template errors have been removed from noun-level counts, one confirmed hard error in any remaining template excludes the entire noun. Replace it only with the next eligible reserve candidate from the same semantic stratum.
3. **Recount after every replacement round.** Recalculate all template thresholds from all confirmed hard errors after each round of replacements. A replacement noun may provide a second distinct confirmed error for a template that previously had one. If the template then reaches its threshold, exclude it and reinstate any nouns that were excluded solely because of errors in that template. A noun with an independent confirmed error in a retained template remains excluded. Record every exclusion, reinstatement, and replacement with its reason and audit trail.

A replacement noun must pass the same 12 base-context reviews, 20 sampled full-combination reviews, and tokenisation checks. A replacement template must pass the full naturalness review and 34 sampled full-combination reviews. The same error definitions and thresholds apply to replacements. Replacement candidates and templates are selected strictly in the pre-registered reserve order; record the reserve identifier, rank, selection, and outcome. If a required reserve is exhausted, STOP. Further work requires a public, versioned protocol annex before any additional audit proceeds. Do not silently reduce the inventory, alter category quotas, or choose an unregistered substitute.

The final selected inventory and final template set must be revalidated for full grid completeness, number-class balance, category quotas, noun/template split sizes, and token-span consistency. Any template replacement requires rebuilding and revalidating the full dataset grid and split manifest. Any noun replacement requires rebuilding and revalidating the full dataset grid and noun split manifest.

## Secondary and diagnostic analyses

### Control task: random labels assigned to word forms

Run the control task as a separate diagnostic. It is not part of H1 and does not determine whether H1 is supported.

Use a separate control-task dataset and split manifest. Assign each surface word form a random label that remains fixed across all its occurrences. The same known word forms must appear in both training and test data, while sentence contexts are held out between those splits. The control-task split is therefore intentionally different from the primary task's noun-disjoint split.

Do not use unseen word forms to evaluate this control task: because labels are assigned independently to word forms, an unseen form has no learned label mapping, so chance performance is expected by construction.

Report the control-task result separately from the grammatical-number task. Preserve its random-label seed and context split.

### Determiner-position probe

As a diagnostic, train and evaluate a probe on activations at the determiner token position, using the same assignment structure and model conditions where applicable. Compare its results with the primary probe at the final subject-noun token.

If determiner-position decoding is similar to noun-position decoding, this is consistent with determiner information remaining accessible at the final subject token. It does not by itself establish that the model has integrated grammatical number into a distinct noun representation. These results are diagnostic and are not part of H1.

### Embedding-position diagnostic

Where useful, report a probe on the embedding-level representation at the final subject token. Interpret this result only after controlling for token position, because the GPT-2 embedding-level representation includes positional information. This analysis is diagnostic and is not part of H1.

### Attractor condition

Attractor mismatch examples may be reported as a secondary or exploratory analysis. They are not part of the primary endpoint. A probe at the subject position has access to the preceding attractor context, so successful decoding in this condition is not, by itself, evidence of a surprising mechanism.

### Additional reporting

Where useful, report results by noun and determiner form, confusion matrices, and variation across random initialisations. Clearly label analyses that were not pre-registered as exploratory.

## Scope and interpretation

A positive result would support the limited conclusion that, for the fixed noun and template split and across all possible train/validation/test assignments of the **12 specified determiner forms**, grammatical-number information for held-out ambiguous noun forms is more decodable from pretrained GPT-2 activations than from the corresponding random-weight model under this protocol.

It would not establish:

- that the result generalizes to determiner forms outside the 12-form inventory;
- that the result is invariant to alternative noun or template partitions;
- that GPT-2 relies causally on this information when generating a verb;
- that the probe has identified a unique or complete representation of grammatical number;
- that the same representation exists in other models;
- that the activations constitute a language;
- or that another model can interpret or use them.

Causal use, including whether the model uses subject-number information to select a verb form, is outside the scope of Experiment 002 and requires a separate intervention-based experiment.

## Reproducibility record

Record and preserve:

- exact pretrained model identifier and revision;
- random initialisation method, number of initializations (five), and exact seeds (`0`–`4`);
- Python, PyTorch, Transformers, and other relevant library versions;
- final reviewed determiner, noun, and template inventories;
- raw inventory files and duplicate-validation results within and across strata;
- both independent reviews, pilot instructions/results, context-level decisions, template decisions, hard-error adjudications, exclusions, reinstatements, and replacement history;
- exact 1,020-row combination sample, sampling seed `0`, sampling implementation/version, and sample-manifest hash;
- selected 31-noun manifest and its hash;
- reasons for lexical exclusions;
- Python version, generator version/commit, fixed noun/template split seed, canonical split manifest, and split-manifest hash;
- the complete list of 8,100 determiner assignments and the 225 unique training-determiner sets;
- train, validation, and test assignments for every determiner allocation;
- tokenizer version and token-span alignment checks;
- activation extraction positions and candidate layers;
- layer-selection rule and probe hyperparameters;
- bootstrap implementation, random seed, replicate count, and confidence-interval method;
- runtime and hardware measurements;
- all model and probe seeds;
- raw predictions, assignment-level metrics, aggregate metrics, and analysis code.

## Completion criteria

The protocol is frozen before formal audit. The experiment is complete when the pilot instructions are frozen, both independent reviews and all required adjudications are complete, the final 31-noun and 30-template manifests are approved, all replacements and reserve availability are documented, the dataset and split manifests are validated and preserved, activation extraction and the 8,100-assignment evaluation (using cached probe fits across the 225 unique training-determiner sets) have been completed for both model conditions, the primary confidence intervals and secondary control results are reported, and conclusions reflect the pre-registered criteria.

A negative or inconclusive result is a valid outcome. Do not reinterpret a failed criterion as support for H1 after seeing the results.
