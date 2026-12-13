# Experiment 002: execution readiness

**Status: Protocol frozen; pre-execution.**  
The frozen protocol is in [hypothesis.md](hypothesis.md).

This page records implementation readiness. It does not amend the protocol.

## Research question

Does pretrained GPT-2 Small contain contextual grammatical-number information that is more linearly decodable from its hidden-state activations than in an architecture-matched randomly initialized GPT-2 Small?

The primary task reads the activation at the final subject token. The experiment tests decodability, not causal use.

## Frozen design at a glance

- Pretrained GPT-2 Small (124M) compared with five random initialisations (seeds 0–4).
- New noun inventory and templates, independent of Experiment 001.
- 31 selected noun forms, 30 templates and 12 determiner forms, subject to the specified linguistic audit and tokenisation checks.
- Noun split 11/10/10 and template split 10/10/10.
- 8,100 complete train/validation/test determiner assignments, derived from 225 unique training-determiner sets and 36 completions per set.
- Linear logistic-regression probes, with preprocessing fitted on training data only.
- Static token embedding matrix `wte` as a separate baseline, not conflated with layer 0.
- Two-way crossed-cluster bootstrap over noun and template identities, with the additional random-initialisation resampling specified in the protocol.
- H1 requires both a lower 95% confidence bound above chance and a paired pretrained-minus-random advantage of at least five percentage points with its 95% interval above zero.

See [hypothesis.md](hypothesis.md) for the complete definitions, thresholds and procedures.

## Current implementation status

The existing [dataset generator](code/gen_dataset.py) is a legacy/pre-audit implementation. It currently hard-codes candidate nouns and strata, generates splits on each run and does not consume the approved review and split manifests required by the frozen protocol.

**Do not use the current generator output as the final Experiment 002 dataset.** The script has not been validated against the frozen protocol, and this documentation does not claim that it has been executed successfully.

The existing [lexical audit sheet](lexical_audit.csv) is also an earlier, incomplete audit format. Its pending noun-level fields do not represent the full 1,662-item review pack, the sampled combination decisions, template ratings or the full adjudication record.

## Work required before execution

- [ ] Pilot and freeze the rater instructions using examples outside the registered inventory.
- [ ] Produce blinded, independently completed review packs for both raters.
- [ ] Record all 612 base-context decisions per rater, all 30 template decisions and all 1,020 sampled-combination decisions per rater.
- [ ] Implement the deterministic 1,020-row sampler and test the exact 20/34/85 margins, uniqueness and replacement-template rebalancing.
- [ ] Complete third-reviewer adjudication of every hard-error disagreement.
- [ ] Finalise the 31-noun inventory under the frozen category quotas and reserve rules.
- [ ] Verify full noun token spans across all 360 contexts per selected noun using the exact tokenizer revision.
- [ ] Freeze and hash the selected noun, template, sample and split manifests.
- [ ] Replace hard-coded inventory selection and split generation with manifest-driven final mode.
- [ ] Add fail-fast checks for pending adjudications, invalid inventory, token alignment, split leakage, sample imbalance and incorrect assignment sizes.
- [ ] Validate each assignment's expected 440/400/400 train/validation/test rows and 50/50 class balance.
- [ ] Implement the 8,100-assignment analysis, caching probe fits for the 225 unique training-determiner sets.
- [ ] Implement the separate `wte` baseline and the preregistered bootstrap.
- [ ] Record environment, model/tokenizer revisions, seeds, hashes, runtime and hardware before the full run.

## Important sampling and dependence note

The 8,100 determiner assignments are not 8,100 independent experiments. They reuse nouns, templates and fitted probes. The primary analysis and uncertainty procedure must follow the frozen protocol; do not calculate confidence intervals by treating the assignment rows as independent observations.

For one complete assignment, the expected eligible dataset is 1,240 rows:

| Split | Nouns | Templates | Determiners | Rows | Class balance |
|---|---:|---:|---:|---:|---:|
| Train | 11 | 10 | 4 | 440 | 220 / 220 |
| Validation | 10 | 10 | 4 | 400 | 200 / 200 |
| Test | 10 | 10 | 4 | 400 | 200 / 200 |

These counts depend on all three split dimensions agreeing: noun, template and determiner. The analysis implementation must assert them rather than assume them.

## Completion rule

Experiment 002 has no result until the audit, manifests, implementation checks, activation extraction and full evaluation are complete. A negative or inconclusive result remains a valid outcome. Do not revise the decision thresholds after inspecting the results.
