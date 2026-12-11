"""Experiment 001 (v3) - dataset generation.

One fixed sentence set; train/test splits are assigned LATER, per seed, in probe.py.
Model input = PREFIX cut right before the verb (no verb leakage).
Controls: number-ambiguous nouns (number only via determiner), attractor templates
(attractor number independent of subject number, 50% match / 50% mismatch).

Usage: python gen_dataset.py --seed 42 --out data/dataset.jsonl
"""
import argparse, json, random
from collections import Counter
from pathlib import Path

REGULAR = [("dog", "dogs"), ("key", "keys"), ("window", "windows"), ("signal", "signals"),
           ("machine", "machines"), ("river", "rivers"), ("camera", "cameras"), ("letter", "letters"),
           ("shadow", "shadows"), ("screen", "screens"), ("lamp", "lamps"), ("door", "doors"),
           ("train", "trains"), ("stranger", "strangers"), ("server", "servers"), ("mirror", "mirrors")]
IRREGULAR = [("child", "children"), ("man", "men"), ("mouse", "mice"), ("woman", "women")]
AMBIGUOUS = [("sheep", "sheep"), ("fish", "fish"), ("deer", "deer"), ("aircraft", "aircraft"),
             ("series", "series"), ("species", "species"), ("moose", "moose"), ("salmon", "salmon")]
NOUNS = [(s, p, "regular") for s, p in REGULAR] + [(s, p, "irregular") for s, p in IRREGULAR] \
      + [(s, p, "ambiguous") for s, p in AMBIGUOUS]
ATTRACTORS = [("window", "windows"), ("door", "doors"), ("wall", "walls"), ("screen", "screens"),
              ("gate", "gates")]
VERBS = [("waits", "wait"), ("hums", "hum"), ("sleeps", "sleep"), ("glows", "glow"),
         ("listens", "listen"), ("drifts", "drift"), ("hesitates", "hesitate"), ("watches", "watch")]
ADJS = ["", "old", "quiet", "broken", "distant"]
AMB_DET = {0: ["this", "that", "one"], 1: ["these", "those", "two"]}

TEMPLATES = {  # template -> (pattern, has_attractor)
    0: ("{subj}", False),
    1: ("Nobody noticed that {subj_lc}", False),
    2: ("{subj} near the {attr}", True),
    3: ("Somewhere in the system, {subj_lc} next to the {attr}", True),
    4: ("{subj} of the {attr}", True),
    5: ("Nobody noticed that {subj_lc} behind the {attr}", True),
}
PER_CELL = 4


def build(seed):
    rng = random.Random(seed)
    rows, seen = [], set()
    for tid, (tpl, has_attr) in TEMPLATES.items():
        for sg, pl, ntype in NOUNS:
            for label, noun in ((0, sg), (1, pl)):
                if ntype == "ambiguous":   # every determiner, each with a matching and a mismatching attractor
                    items = [(d, j) for d in AMB_DET[label] for j in range(2)]
                else:
                    items = [("the", k) for k in range(PER_CELL)]
                for det, j in items:
                    subj_lc = " ".join(w for w in (det, rng.choice(ADJS), noun) if w)
                    subj = subj_lc[0].upper() + subj_lc[1:]
                    match = (j % 2 == 0)
                    attr = rng.choice(ATTRACTORS)[label if match else 1 - label] if has_attr else ""
                    prefix = tpl.format(subj=subj, subj_lc=subj_lc, attr=attr)
                    if prefix in seen:
                        continue
                    seen.add(prefix)
                    st = subj if prefix.startswith(subj) else subj_lc
                    end = prefix.index(st) + len(st)
                    assert prefix[:end].endswith(noun)
                    verb = VERBS[rng.randrange(len(VERBS))][label]
                    rows.append(dict(prefix=prefix, sentence=f"{prefix} {verb} without a sound.",
                                     subject_end=end, label=label, template=tid, noun=sg, noun_type=ntype,
                                     det=det, has_attr=has_attr, attr_match=match if has_attr else None))
    for i, r in enumerate(rows):
        r["id"] = i
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/dataset.jsonl")
    a = ap.parse_args()
    rows = build(a.seed)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"seed={a.seed} total={len(rows)}", dict(Counter(r["noun_type"] for r in rows)),
          "| label", dict(Counter(r["label"] for r in rows)),
          "| attractor", sum(r["has_attr"] for r in rows),
          "| mismatch", sum(r["has_attr"] and not r["attr_match"] for r in rows))
