# Experiment 002: Probe Selectivity and Contextual Number Representations

**Status:** Protocol draft  
**Model:** Pretrained GPT-2 small (124M) and architecture-matched randomly initialized GPT-2 small  
**Primary task:** Decode grammatical number (singular vs plural) from activations at the final subject token.  
**Primary evaluation:** A fresh test set containing unseen ambiguous noun forms, unseen sentence templates, and determiner forms excluded from training.

## Research question

Does pretrained GPT-2 contain contextual information about the grammatical number of an ambiguous subject that is more decodable from its hidden-state activations than from an architecture-matched model with randomly initialized weights?

This experiment tests decodability. It does not test whether GPT-2 causally uses the decoded information to predict a verb.

## Hypothesis

**H1:** On the pre-registered fresh test set, a linear probe trained on activations from pretrained GPT-2 will:

1. achieve balanced accuracy whose lower bound of the 95% confidence interval is above 50%; and
2. outperform the corresponding probe on randomly initialized GPT-2 by at least **5 percentage points** in point estimate, with the 95% confidence interval for the paired performance difference entirely above zero.

The 5-percentage-point margin is a pre-registered practical effect threshold for this experiment, not a universal scientific boundary.

**H0 / insufficient support:** The result will not support H1 if either condition is not met. This includes a result where the mean score is above 50% but its 95% confidence interval includes 50%, or where pretrained GPT-2 does not exceed the random-weight model by the specified margin with uncertainty accounted for.

The hypothesis concerns information decodability in the measured activations. It does not imply consciousness, a separate language, model-to-model communication, or causal use of the information.

## Primary experimental design

### 1. Dataset

Construct a new dataset that is independent of Experiment 001.

- Use number-ambiguous noun forms: the same written noun form must occur in singular and plural contexts (for example, *sheep*).
- Use noun forms not present in Experiment 001.
- Use sentence templates not present in Experiment 001.
- Record each example's full prefix, subject span, final subject-token position, grammatical-number label, noun identity, determiner form, template identifier, and split.
- Balance singular and plural examples.
- Verify token-span alignment with the GPT-2 tokenizer before extracting activations.
- The model input must end at the final subject token. Do not include the verb or any following material.

The primary analysis is restricted to the ambiguous-noun condition. Regularly inflected nouns must not be pooled into the primary endpoint because their surface morphology can reveal grammatical number without contextual processing.

### 2. Data separation

The final test set must be held out before model fitting, layer selection, hyperparameter selection, or exploratory analysis.

The test set must contain:

- noun forms absent from the training and validation sets;
- sentence templates absent from the training and validation sets;
- determiner forms absent from the training and validation sets.

Determiner forms must be disjoint between the development data (training and validation) and the final test set. This prevents the probe from succeeding merely by memorising the particular determiner forms used during training.

The determiner inventory and its singular/plural mapping must be specified before dataset generation. The inventory must provide enough distinct forms in each class to create a meaningful disjoint split. If this cannot be achieved with the planned inventory, expand the inventory before running the experiment; do not relax the disjointness requirement after seeing results.

Use the validation split only for model and probe selection. Do not inspect final test performance until the protocol, code, and analysis plan are frozen.

### 3. Models and activation extraction

Run two models with the same GPT-2 small architecture and tokenizer:

1. pretrained GPT-2 small;
2. GPT-2 small with randomly initialized weights and no pretrained checkpoint.

Use the same examples, token positions, extraction procedure, probe family, and evaluation pipeline for both models. Use multiple independent random initializations for the randomly initialized model and report their results separately as well as in aggregate.

Extract the hidden state at the final subject token. Evaluate candidate layers using the validation set only. Apply the same layer-selection rule to both model conditions. The final test set must not be used to select a layer.

### 4. Probe

Train a logistic-regression (linear) probe on the training activations only.

- Fit preprocessing and scaling on training data only.
- Select regularisation and other probe hyperparameters using validation data only.
- Keep the probe architecture and selection procedure identical across pretrained and random-weight conditions.
- Save the selected configuration and random seeds before final test evaluation.

### 5. Primary endpoint and comparison

The primary endpoint is balanced accuracy on the final test set for ambiguous nouns at the final subject-token position.

Report:

- balanced accuracy for pretrained GPT-2;
- balanced accuracy for each random-weight initialisation;
- the paired difference in balanced accuracy between pretrained GPT-2 and the random-weight condition;
- 95% confidence intervals for the pretrained score and the paired difference.

Calculate uncertainty with a procedure that respects the grouped structure of the data. At minimum, resampling must account for noun identity and sentence-template identity rather than treating every sentence as fully independent. State the exact resampling procedure and number of replicates in the analysis record before examining the final test results.

H1 is supported only if both pre-registered conditions are met: the lower 95% confidence bound for pretrained GPT-2 is above 50%, and the pretrained-minus-random point estimate is at least 5 percentage points with the 95% confidence interval for that difference entirely above zero.

## Secondary analyses

### Control task: random labels assigned to word forms

Run the control task as a separate diagnostic. It is not part of H1 and does not determine whether H1 is supported.

Assign each surface word form a random label that remains fixed across all its occurrences. Train and evaluate on the same known word forms appearing in new sentence contexts. This tests whether the probe can exploit stable word-form identity or other context-independent regularities.

Do not use unseen word forms to evaluate this control task: because labels are assigned independently to word forms, an unseen form has no learned label mapping, so chance performance is expected by construction.

Report the control-task result separately from the grammatical-number task.

### Attractor condition

Attractor mismatch examples may be reported as a secondary or exploratory analysis. They are not part of the primary endpoint. A probe at the subject position has access to the preceding attractor context, so successful decoding in this condition is not, by itself, evidence of a surprising mechanism.

### Additional reporting

Where useful, report results by noun and determiner form, confusion matrices, and variation across random initialisations. Clearly label analyses that were not pre-registered as exploratory.

## Scope and interpretation

A positive result would support the limited conclusion that grammatical-number information for unseen ambiguous noun forms, in unseen templates and with unseen determiner forms, is more decodable from pretrained GPT-2 activations than from the corresponding random-weight model under this protocol.

It would not establish:

- that GPT-2 relies causally on this information when generating a verb;
- that the probe has identified a unique or complete representation of grammatical number;
- that the same representation exists in other models;
- that the activations constitute a language;
- or that another model can interpret or use them.

Causal use, including whether the model uses subject-number information to select a verb form, is outside the scope of Experiment 002 and requires a separate intervention-based experiment.

## Reproducibility record

Record and preserve:

- exact pretrained model identifier and revision;
- random initialisation method and seeds;
- Python, PyTorch, Transformers, and other relevant library versions;
- dataset-generation code, complete determiner inventory, noun inventory, and template inventory;
- train, validation, and test assignments;
- tokenizer version and token-span alignment checks;
- activation extraction positions and candidate layers;
- layer-selection rule and probe hyperparameters;
- confidence-interval and resampling procedure;
- all model and probe seeds;
- raw predictions, metrics, and analysis code.

## Completion criteria

The experiment is complete when the fresh dataset and split assignments are preserved, both model conditions have been evaluated under the frozen protocol, the primary confidence intervals and secondary control results are reported, and conclusions reflect the pre-registered criteria.

A negative or inconclusive result is a valid outcome. Do not reinterpret a failed criterion as support for H1 after seeing the results.
