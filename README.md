# Neural Enigma

**Neural Enigma** is an independent research project studying information encoded in neural-network representations and the conditions under which that information can be decoded and interpreted.

The project uses controlled experiments, explicit baselines, reproducible analysis and conservative claims. A successful probe is evidence that information is *decodable* from a representation. It is not, by itself, evidence that the model causally uses that information, that the representation is a language, or that models communicate with one another.

> **Research principle:** Evidence before interpretation. No assumptions without verification.

## Research status

| Workstream | Status | What is established |
|---|---|---|
| Experiment 001: grammatical number in GPT-2 Small activations | **Completed (protocol v3)** | Subject-number information is linearly decodable in the tested synthetic constructions, including held-out determiner conditions for number-ambiguous nouns. See the [full results](research/experiment_001/results.md). |
| Experiment 002: probe selectivity and contextual number representations | **Protocol frozen; pre-execution** | The preregistered comparison is defined. Linguistic audit, implementation validation and execution remain pending. No Experiment 002 result is available. See the [protocol](research/experiment_002/hypothesis.md) and [readiness notes](research/experiment_002/README.md). |

## What Experiment 001 found

Experiment 001 tested whether a linear probe could recover grammatical number from GPT-2 Small (124M) hidden states in controlled sentence prefixes.

The headline result for number-ambiguous nouns was **97.9% balanced accuracy at layer 12** when evaluating held-out determiner forms. This is a probe score on the specified synthetic task, not GPT-2's own next-token or grammatical-agreement accuracy. The result supports contextual decodability in the measured activations. It does not establish causal use or generalisation to natural language, other models or unrestricted vocabulary.

**Scope of the ood_det split:** it holds out determiner forms, not noun identities. The ambiguous-noun inventory contains eight noun types; five noun types are present in training in each seed, with the identities varying by seed. This is not an unseen-noun generalisation test.

The [results report](research/experiment_001/results.md) contains the setup, baselines, uncertainty estimates, limitations and reproducibility notes.

## What Experiment 002 will test

Experiment 002 asks whether grammatical-number information in pretrained GPT-2 Small activations is more linearly decodable than in an architecture-matched randomly initialized GPT-2 Small.

The frozen design uses a new noun and template inventory, 12 determiner forms, a two-rater linguistic audit using independently shuffled packs with primary/reserve labels withheld, a complete set of 8,100 determiner assignments, and paired comparisons with preregistered uncertainty estimates. The protocol sets two conditions for supporting H1, including a minimum five-percentage-point mean advantage over the random-weight condition.

**The protocol is not the same thing as an executed experiment.** The current dataset generator still contains the earlier hard-coded inventory and split-generation workflow. It does not yet enforce the frozen audit and manifest requirements. Do not treat its output as the approved Experiment 002 dataset. See [Experiment 002 readiness](research/experiment_002/README.md).

## Repository map

```text
.
├── README.md
├── LICENSE
├── LICENSE-data.md
├── CITATION.cff
├── docs/
│   └── reproducibility.md
└── research/
    ├── README.md
    ├── experiment_001/
    │   ├── results.md
    │   ├── code/
    │   └── experiment_001_v3.ipynb
    └── experiment_002/
        ├── README.md
        ├── hypothesis.md
        ├── reserve_inventory.md
        ├── reviewer-request.md
        ├── lexical_audit.csv
        └── code/
            └── gen_dataset.py
```

This is a guide to the main research artifacts, not an exhaustive listing of every file. Check each experiment directory for its complete artifacts and data.

## Reproducibility

Start with the [reproducibility guide](docs/reproducibility.md). It explains the recorded Experiment 001 workflow, what artifacts are retained, and what is still missing before Experiment 002 can be run as preregistered.

## Interpretation boundaries

The project distinguishes four different claims:

1. **Decodability:** a specified method can recover information from a measured representation on a specified dataset.
2. **Generalisation:** the decoding result survives the exact held-out conditions tested.
3. **Causal use:** changing or removing the information changes the model's behaviour under controlled intervention.
4. **Communication or machine-native language:** a much stronger claim requiring independent operational definitions and evidence.

Evidence for an earlier claim does not automatically establish a later one. In particular, linear-probe performance alone does not demonstrate causal use, consciousness, intent, a hidden language, or inter-model communication.

## Licence and citation

- **Code** (Python scripts, notebooks and workflow files): MIT, see [LICENSE](LICENSE).
- **Data, protocols, documentation and results**: CC BY 4.0, see [LICENSE-data.md](LICENSE-data.md).
- Third-party components remain subject to their own licences. These repository licences do not change upstream terms.
- Citation metadata is provided in [CITATION.cff](CITATION.cff).

> **Experiment 002 reviewer blinding:** this repository is public and contains preregistered candidate and reserve information, including primary/reserve status and reserve order. Reviewers are asked not to consult the repository, the audit CSV or protocol candidate lists until they have submitted their independent decisions. This is a procedural restriction, not technical access control. The review pack omits primary/reserve labels and other reviewers' decisions, but the repository cannot prevent access. Any reviewer who has already consulted these materials must disclose that before proceeding. This limitation must be considered when describing the audit as blinded.

## Research documentation

- [Research index](research/README.md)
- [Experiment 001 results](research/experiment_001/results.md)
- [Experiment 002 frozen protocol](research/experiment_002/hypothesis.md)
- [Experiment 002 execution-readiness notes](research/experiment_002/README.md)
- [Reproducibility guide](docs/reproducibility.md)
