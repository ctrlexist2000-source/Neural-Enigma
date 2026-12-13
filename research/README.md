# Research index

This directory contains the project's experiments and their associated protocols, code, data and reports.

## Experiments

| Experiment | Question | Status | Main document |
|---|---|---|---|
| 001 | Can grammatical number be decoded from GPT-2 Small hidden states under controlled out-of-distribution conditions? | Completed, protocol v3 | [Results](experiment_001/results.md) |
| 002 | Is grammatical-number information more decodable in pretrained GPT-2 Small than in an architecture-matched random-weight model? | Protocol frozen; pre-execution | [Frozen protocol](experiment_002/hypothesis.md) |

## Experiment 001

Experiment 001 evaluates linear-probe decodability of grammatical number from GPT-2 Small (124M) activations. Its report includes the dataset and split design, probe and baseline results, uncertainty estimates, limitations, protocol deviations and reproduction workflow.

The reported 0.979 balanced accuracy at layer 12 for the ambiguous-noun held-out-determiner condition is a result for the specified synthetic dataset and probe. It is not a claim about GPT-2's own grammatical accuracy or causal use of the feature.

Read: [Experiment 001 results](experiment_001/results.md).

## Experiment 002

Experiment 002 compares pretrained GPT-2 Small with five architecture-matched random initializations. The protocol specifies the primary hypothesis, lexical review, dataset design, determiner-assignment enumeration, probe selection, bootstrap procedure, baselines and completion criteria.

The protocol is frozen, but the experiment has not been executed. The linguistic audit and implementation validation remain pending. In particular, the current generator is not yet compliant with the frozen protocol and must not be used to create a dataset described as final or approved.

Read:
- [Frozen hypothesis and protocol](experiment_002/hypothesis.md)
- [Execution-readiness notes](experiment_002/README.md)

## Shared interpretation rules

- Report the model, dataset, representation, layer, probe, split and metric for every decoding claim.
- Compare probes against relevant baselines; do not interpret above-chance performance in isolation.
- Keep training, validation and test data separate, including during preprocessing and model-selection decisions.
- Treat repeated assignments that reuse the same nouns and templates as dependent evaluations, not independent trials.
- Distinguish decodability from causal use. Causal claims require intervention experiments with suitable controls.
- Report negative, null and inconclusive outcomes rather than changing the hypothesis after seeing results.
- Limit conclusions to the models, data and conditions actually tested.

For workflow and artifact guidance, see the [reproducibility guide](../docs/reproducibility.md).
