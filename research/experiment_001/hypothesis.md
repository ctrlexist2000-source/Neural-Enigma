# Experiment 001: Grammatical Number in Transformer Activations

**Status:** Proposed  
**Model:** GPT-2 small (124M), subject to environment and model availability  
**Primary task:** Decode grammatical number (singular vs plural) from hidden-state activations.

## Research question

Can a linear classifier recover the grammatical number of a sentence's subject from selected GPT-2 hidden-state representations?

## Hypothesis

H1: A logistic-regression probe trained on hidden-state activations will classify subject number on held-out examples at a score above the majority-class and shuffled-label baselines.

H0: The probe will not perform reliably above those baselines on held-out examples.

This is a hypothesis about decodability in the measured activations. It is not a claim that GPT-2 consciously represents grammatical number, uses the feature causally, or communicates in a separate language.

## Experimental design

1. Generate balanced, grammatical sentence examples with singular and plural subjects.
2. Record the exact sentence, subject span, subject token position, label, and template identifier for every example.
3. Tokenise with the model's own tokenizer and verify token-span alignment.
4. Run the model in evaluation mode and capture hidden states from each selected layer.
5. Extract representations at pre-registered token positions, initially the final subject token. A final sentence-token representation may be evaluated as a separate condition.
6. Train a logistic-regression probe on the training split only.
7. Evaluate on held-out templates and, where possible, held-out lexical items.
8. Compare performance with baselines and report uncertainty.

## Data split

Split by sentence template, not randomly by individual sentence. This reduces the risk that near-identical examples appear in both training and test sets.

Keep class counts balanced in each split. Store the random seed and the generated dataset.

## Baselines and controls

- Majority-class classifier.
- Shuffled-label classifier.
- Probe trained on shuffled representations, where practical.
- A simple lexical or surface-feature baseline to detect dataset shortcuts.

## Metrics

Report accuracy, balanced accuracy, precision, recall, F1, and the confusion matrix. Include the number of examples in each split and confidence intervals where feasible.

## Interpretation

A result above baseline supports the limited statement that subject number is decodable from the tested activations under this dataset and evaluation setup.

It does not establish:
- that the model relies on this information to generate its output;
- that the information is represented in the same way in other models;
- that the representation is a language;
- that another model can interpret the representation;
- or that the probe has discovered a unique semantic feature.

A causal claim would require additional interventions, such as carefully controlled activation patching or ablation, with their own controls.

## Reproducibility record

Record:
- model name and exact revision;
- library and Python versions;
- dataset-generation code and random seed;
- tokenisation and extraction positions;
- layer selection;
- probe hyperparameters and regularisation;
- train/validation/test split procedure;
- metrics and saved outputs.

## Exit criteria

The experiment is complete when the dataset and code are reproducible, baselines are reported, held-out evaluation is complete, and conclusions are written with limitations. A negative or inconclusive result is a valid outcome.
