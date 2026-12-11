"""Experiment 001 - activation extraction.

Captures hidden states (embeddings + every layer) at two pre-registered positions:
  subject: last token of the subject noun
  final:   last token of the prefix (= last token before the verb; the attractor noun in attractor templates)
Verifies token-span alignment with the model's own tokenizer.

Usage: python extract_activations.py --data data/dataset.jsonl --out data/acts.npz
"""
import argparse, json, platform
import numpy as np, torch, transformers
from transformers import AutoTokenizer, GPT2Model

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/dataset.jsonl")
ap.add_argument("--out", default="data/acts.npz")
ap.add_argument("--model", default="gpt2")
ap.add_argument("--revision", default="607a30d783dfa663caf39e06633721c8d4cfcd7e", help="pin an exact HF revision for reproducibility")
a = ap.parse_args()

rows = [json.loads(l) for l in open(a.data)]
tok = AutoTokenizer.from_pretrained(a.model, revision=a.revision)
model = GPT2Model.from_pretrained(a.model, revision=a.revision).eval()

subj_acts, final_acts, n_subtok = [], [], []
with torch.no_grad():
    for r in rows:
        enc = tok(r["prefix"], return_offsets_mapping=True, return_tensors="pt")
        offs = enc.pop("offset_mapping")[0].tolist()
        last_char = r["subject_end"] - 1
        idx = [i for i, (s, e) in enumerate(offs) if s <= last_char < e]
        assert len(idx) == 1, f"alignment failed: {r['prefix']} {offs}"
        si = idx[0]
        # the token must actually end the subject noun (allowing trimmed leading space)
        assert offs[si][1] == r["subject_end"], f"span end mismatch: {r['prefix']}"
        hs = torch.stack(model(**enc, output_hidden_states=True).hidden_states)[:, 0]  # [L+1, T, D]
        subj_acts.append(hs[:, si].numpy()); final_acts.append(hs[:, -1].numpy())

np.savez_compressed(a.out, subject=np.stack(subj_acts).astype(np.float32),
                    final=np.stack(final_acts).astype(np.float32),
                    labels=np.array([r["label"] for r in rows]))
meta = dict(model=a.model, revision=a.revision or getattr(model.config, "_commit_hash", None),
            torch=torch.__version__, transformers=transformers.__version__,
            python=platform.python_version(), n=len(rows), positions=["subject", "final"])
json.dump(meta, open(a.out.replace(".npz", "_meta.json"), "w"), indent=2)
print("saved", a.out, meta)
