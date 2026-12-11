"""Experiment 001 (v3) - probe training and evaluation over several split seeds.

Per seed the held-out material is re-drawn: test nouns (5 regular, 2 irregular, 3 ambiguous),
test templates (1 without + 2 with attractor), and held-out determiners for ambiguous nouns.
Ambiguous nouns: train rows use only the 2 training determiners; every OOD row uses held-out
determiners, so number cannot be read off a memorised determiner identity.
Splits: train, id_test, ood_lexical, ood_template, ood_both, ood_det (train templates x train nouns,
ambiguous nouns, held-out determiners). Rows that would mix training determiners into OOD cells are dropped.

Positions: subject (last token of subject noun, all rows), final (last token before the verb, attractor rows).
Baselines: majority, shuffled_labels, surface_last_word, surface_prefix (char n-grams, trained like the probe).
Outputs: results.csv (per seed/position/layer/model/subset/split), preds.csv.gz (per-example predictions),
splits.json (what was held out per seed).

Usage: python probe.py --seeds 5
"""
import argparse, json, random
import numpy as np, pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SPLITS = ["id_test", "ood_lexical", "ood_template", "ood_both", "ood_det"]
ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/dataset.jsonl")
ap.add_argument("--acts", default="data/acts.npz")
ap.add_argument("--seeds", type=int, default=5)
ap.add_argument("--out", default="results.csv")
ap.add_argument("--preds", default="preds.csv.gz")
ap.add_argument("--C", type=float, default=1.0)
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.data)]
Z = np.load(a.acts)
y = Z["labels"]
N = len(rows)
assert N == len(y) and (y == np.array([r["label"] for r in rows])).all()
tmpl = np.array([r["template"] for r in rows]); noun = np.array([r["noun"] for r in rows])
ntype = np.array([r["noun_type"] for r in rows]); det = np.array([r["det"] for r in rows])
has_attr = np.array([r["has_attr"] for r in rows])
mismatch = np.array([bool(r["has_attr"]) and not r["attr_match"] for r in rows])
ambiguous = ntype == "ambiguous"
SUBSETS = {"all": np.ones(N, bool), "attr_mismatch": mismatch, "ambiguous": ambiguous}
SG_DET = sorted({r["det"] for r in rows if r["noun_type"] == "ambiguous" and r["label"] == 0})
PL_DET = sorted({r["det"] for r in rows if r["noun_type"] == "ambiguous" and r["label"] == 1})


def make_split(seed):
    r = random.Random(1000 + seed)
    names = lambda t: sorted(set(noun[ntype == t]))
    pick = lambda lst, k: set(r.sample(lst, k))
    test_nouns = pick(names("regular"), 5) | pick(names("irregular"), 2) | pick(names("ambiguous"), 3)
    attr_t = [2, 3, 4, 5]; r.shuffle(attr_t)
    train_t = {r.choice([0, 1]), attr_t[0], attr_t[1]}
    train_det = {r.choice(SG_DET), r.choice(PL_DET)}
    split = np.empty(N, dtype=object)
    for i in range(N):
        tt, tn = tmpl[i] in train_t, noun[i] not in test_nouns
        cell = ("train" if tt and tn else "ood_lexical" if tt else "ood_template" if tn else "ood_both")
        if ambiguous[i]:
            if det[i] in train_det:
                split[i] = "train" if cell == "train" else "drop"
            else:
                split[i] = "ood_det" if cell == "train" else cell
        else:
            split[i] = cell
    tr_idx = np.where(split == "train")[0]
    for i in r.sample(list(tr_idx), int(0.2 * len(tr_idx))):
        split[i] = "id_test"
    info = dict(seed=seed, test_nouns=sorted(map(str, test_nouns)), train_templates=sorted(map(int, train_t)),
                train_determiners=sorted(map(str, train_det)))
    return split, info


def summarize(p, name, pos, layer, seed, split, use):
    out = []
    for sub, smask in SUBSETS.items():
        for sp in SPLITS:
            m = (split == sp) & use & smask
            if m.sum() < 10 or len(set(y[m])) < 2:
                continue
            pm, ym = p[m], y[m]
            tn, fp, fn, tp = confusion_matrix(ym, pm, labels=[0, 1]).ravel()
            prec = tp / (tp + fp) if tp + fp else 0.0
            rec = tp / (tp + fn) if tp + fn else 0.0
            out.append(dict(seed=seed, position=pos, layer=layer, model=name, subset=sub, split=sp,
                            n=int(m.sum()), acc=float((pm == ym).mean()),
                            bal_acc=balanced_accuracy_score(ym, pm), precision=prec, recall=rec,
                            f1=2 * prec * rec / (prec + rec) if prec + rec else 0.0,
                            tn=tn, fp=fp, fn=fn, tp=tp))
    return out


res, preds, infos = [], [], []
for seed in range(a.seeds):
    split, info = make_split(seed)
    infos.append(info)
    print(f"seed {seed}: train templates {info['train_templates']}, test nouns {info['test_nouns']}, "
          f"train dets {info['train_determiners']}", flush=True)
    rng = np.random.default_rng(seed)
    for pos in ("subject", "final"):
        use = (split != "drop") & (np.ones(N, bool) if pos == "subject" else has_attr)
        tr = (split == "train") & use
        idx = np.where(np.isin(split, SPLITS) & use)[0]
        A = Z[pos]

        def run(model, X, name, layer, save):
            p = np.full(N, -1)
            p[idx] = model.predict(X[idx])
            res.extend(summarize(p, name, pos, layer, seed, split, use))
            if save:
                preds.append(pd.DataFrame(dict(seed=seed, position=pos, layer=layer, model=name,
                                               id=idx, split=split[idx], pred=p[idx])))

        maj = DummyClassifier(strategy="most_frequent").fit(np.zeros((tr.sum(), 1)), y[tr])
        run(maj, np.zeros((N, 1)), "majority", -1, False)
        last = np.array([(r["prefix"][: r["subject_end"]] if pos == "subject" else r["prefix"]).split()[-1]
                         for r in rows], dtype=object)
        full = np.array([r["prefix"] for r in rows], dtype=object)
        for name, T in (("surface_last_word", last), ("surface_prefix", full)):
            sm = make_pipeline(CountVectorizer(analyzer="char_wb", ngram_range=(2, 4)),
                               LogisticRegression(max_iter=2000, C=a.C, random_state=seed)).fit(T[tr], y[tr])
            run(sm, T, name, -1, True)
        for layer in range(A.shape[1]):
            X = A[:, layer]
            mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=a.C, random_state=seed))
            run(mk().fit(X[tr], y[tr]), X, "probe", layer, True)
            run(mk().fit(X[tr], rng.permutation(y[tr])), X, "shuffled_labels", layer, False)

pd.DataFrame(res).to_csv(a.out, index=False)
pd.concat(preds).to_csv(a.preds, index=False)
json.dump(infos, open("splits.json", "w"), indent=1)
print("saved", a.out, a.preds, "splits.json")
