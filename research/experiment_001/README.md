# Experiment 001

## Grammatical Number in Transformer Activations

This experiment tests whether a simple linear probe can recover subject grammatical number (singular vs plural) from selected hidden-state activations of a small pretrained transformer.

It is a controlled first study of representation decodability. It does not, by itself, demonstrate Neuralese, model-to-model communication, or causal use of the decoded information.

## Files

- [Hypothesis and protocol](hypothesis.md)
- [Results](results.md)
- `code/`: dataset generation, activation extraction, probe, analysis
- `experiment_001_v3.ipynb`: self-contained Colab notebook running the whole pipeline
- `data/`: generated dataset and run metadata
- `results.csv`, `key_results.csv`, `preds.csv.gz`, `splits.json`, `layers.png`: outputs

## Current status

Completed (v3, 11 Dec 2026). H1 supported for this dataset, model (GPT-2 small) and linear probe; no causal claim. See [results](results.md) for limitations and deviations from the protocol.
