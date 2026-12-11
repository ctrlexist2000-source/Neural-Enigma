"""Experiment 001 (v3) - analysis: variation across seeds + noun-clustered bootstrap.

For key cells (position x subset x split x layer) prints:
  probe bal_acc mean/min/max over seeds, baselines (mean over seeds), shuffled-label mean,
  probe 95% CI and (probe - surface_prefix) 95% CI from a bootstrap that resamples NOUNS (clusters),
  pooled over seeds (sentences sharing a noun are not independent).
Usage: python analyze.py --layers 3,6,9,12
"""
import argparse, json
import numpy as np, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/dataset.jsonl")
ap.add_argument("--results", default="results.csv")
ap.add_argument("--preds", default="preds.csv.gz")
ap.add_argument("--layers", default="3,6,9,12")
ap.add_argument("--boot", type=int, default=2000)
ap.add_argument("--out", default="key_results.csv")
a = ap.parse_args()
LAYERS = [int(x) for x in a.layers.split(",")]
rng = np.random.default_rng(0)

R = pd.read_csv(a.results)
P = pd.read_csv(a.preds)
D = pd.DataFrame([json.loads(l) for l in open(a.data)]).set_index("id")
D["mismatch"] = D.has_attr & (D.attr_match == False)
D["ambiguous"] = D.noun_type == "ambiguous"
SUBMASK = {"all": lambda d: np.ones(len(d), bool), "attr_mismatch": lambda d: d.mismatch.values,
           "ambiguous": lambda d: d.ambiguous.values}


def bal(c):  # c: (..., 4) = tp, fn, tn, fp
    tpr = c[..., 0] / np.maximum(c[..., 0] + c[..., 1], 1)
    tnr = c[..., 2] / np.maximum(c[..., 2] + c[..., 3], 1)
    return 0.5 * (tpr + tnr)


def cluster_counts(df, col):
    lab = df.label.values; p = df[col].values
    cnt = np.stack([(p == 1) & (lab == 1), (p == 0) & (lab == 1), (p == 0) & (lab == 0), (p == 1) & (lab == 0)], 1)
    return pd.DataFrame(cnt.astype(int)).groupby(df.noun.values).sum().values


def boot(pos, layer, sub, sp):
    pa = P[(P.model == "probe") & (P.position == pos) & (P.layer == layer) & (P.split == sp)][["seed", "id", "pred"]]
    pb = P[(P.model == "surface_prefix") & (P.position == pos) & (P.split == sp)][["seed", "id", "pred"]]
    m = pa.merge(pb, on=["seed", "id"], suffixes=("_a", "_b"))
    if m.empty:
        return None
    m = m.join(D[["label", "noun", "mismatch", "ambiguous"]], on="id")
    m = m[SUBMASK[sub](m)]
    if m.empty or m.label.nunique() < 2:
        return None
    ca, cb = cluster_counts(m, "pred_a"), cluster_counts(m, "pred_b")
    K = len(ca)
    idx = rng.integers(0, K, (a.boot, K))
    ba, bb = bal(ca[idx].sum(1)), bal(cb[idx].sum(1))
    q = lambda v: np.percentile(v, [2.5, 97.5])
    return K, q(ba), q(ba - bb)


rows = []
KEY = [("subject", "ambiguous"), ("final", "attr_mismatch"), ("subject", "all"), ("final", "all")]
for pos, sub in KEY:
    for sp in ["ood_det", "ood_lexical", "ood_template", "ood_both", "id_test"]:
        for L in LAYERS:
            g = lambda mod, lay: R[(R.position == pos) & (R.subset == sub) & (R.split == sp) &
                                   (R.model == mod) & (R.layer == lay)]
            pr = g("probe", L)
            if pr.empty:
                continue
            b = boot(pos, L, sub, sp)
            rows.append(dict(position=pos, subset=sub, split=sp, layer=L, seeds=len(pr), n_mean=round(pr.n.mean()),
                             probe_mean=pr.bal_acc.mean(), probe_min=pr.bal_acc.min(), probe_max=pr.bal_acc.max(),
                             prefix=g("surface_prefix", -1).bal_acc.mean(), lastword=g("surface_last_word", -1).bal_acc.mean(),
                             shuffled=g("shuffled_labels", L).bal_acc.mean(),
                             nouns=b[0] if b else np.nan,
                             probe_lo=b[1][0] if b else np.nan, probe_hi=b[1][1] if b else np.nan,
                             diff_vs_prefix_lo=b[2][0] if b else np.nan, diff_vs_prefix_hi=b[2][1] if b else np.nan))
K = pd.DataFrame(rows)
K.to_csv(a.out, index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print(K.round(3).to_string(index=False))
print("\nHow to read: diff_vs_prefix CI entirely > 0 means probe beats surface_prefix with noun-clustered uncertainty;"
      " CI containing 0 means no established advantage. Small n_mean/nouns => wide, fragile intervals."
      "\nNote: on ood_det the surface baselines see determiners never seen in training, so they can fall below 0.5;"
      " there compare the probe with 0.5 and shuffled, not with surface_prefix.")
