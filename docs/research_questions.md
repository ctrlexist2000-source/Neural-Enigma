# Research Questions

These questions define the initial scope of NEURAL ENIGMA. They are deliberately testable and avoid assuming that latent representations form a language.

## RQ1: Information in activations

Can a simple decoder recover a pre-defined linguistic property from the internal activations of a pretrained transformer?

**Initial test:** Can a linear probe distinguish singular from plural grammatical subjects from selected GPT-2 hidden states?

## RQ2: Where is information represented?

How does decoding performance vary across model layers and token positions?

**Initial test:** Compare the final subject-token representation and the final-token representation across layers.

## RQ3: Generalisation

Does a decoder recover the property on examples that differ from its training data?

**Initial test:** Hold out sentence templates and lexical items. Compare in-distribution and out-of-distribution performance.

## RQ4: What does successful decoding mean?

How much evidence does probe performance provide about the information available in a representation, and what additional tests are needed before making claims about model behaviour?

**Initial test:** Compare against majority-class and shuffled-label baselines; report limitations of probing and avoid causal claims.

## RQ5: Communication between models

Can one model communicate task-relevant information to another through a non-text representation that a separately trained decoder can recover?

This is a later research question. It requires a controlled sender/receiver setup and must not be inferred from single-model probing.

## Working rule

Every research question must have an operational definition, a baseline, a held-out evaluation, and an explicit statement of what a positive result would and would not establish.
