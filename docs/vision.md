# NEURAL ENIGMA: Project Vision

**Tagline:** Decode the Unknown.

## Mission

NEURAL ENIGMA is an independent research project investigating how information is represented inside neural networks, how representations can be decoded and tested, and whether machine-to-machine communication can use representations that are not ordinary human-readable language.

The project aims to build reproducible methods and tools that make selected model representations more observable and interpretable to people.

## Research scope

The project is organised into three stages:

1. **Observation:** capture and document internal activations from accessible neural network models.
2. **Decoding:** test whether specific, pre-defined information can be recovered from those activations using measurable methods.
3. **Communication:** investigate whether separate models or agents can exchange task-relevant information through non-text representations, and whether an independent decoder can recover that information.

## What the project does not assume

- That models are conscious or have intentions.
- That every latent representation is a language.
- That a successful probe proves a model uses a feature causally.
- That a decoded representation has one universal meaning across models, layers, prompts, or contexts.
- That opaque communication is automatically deceptive or unsafe.

## Research principles

- Evidence before interpretation.
- Reproducibility before claims.
- Baselines before conclusions.
- Distinguish correlation, decoding, and causal intervention.
- Record negative and inconclusive results.
- State limitations and uncertainty explicitly.

## Initial technical approach

Begin with a small, accessible pretrained transformer model and a controlled classification task. Capture selected activations, train a simple linear probe, compare against baselines, and test generalisation to held-out templates and vocabulary.

The initial work is a feasibility study in representation analysis. It is not yet a Neuralese translator.

## Success criterion

A result is useful when another person can reproduce the experiment, inspect the data-generation procedure, understand the evaluation, and see exactly what the evidence does and does not support.
