"""Rebuild missing `+pearfix-emb` val_tune predictions from cached probabilities.

`pear_classifier.postprocess` writes the pear-probability array for both the
tuning split and test, plus the relabelled test predictions. Older runs did not
persist the relabelled validation predictions, which made those variants
ineligible as ensemble members. The transformation is deterministic, so we can
recover them without running the crop classifier again.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
PREDS = RESULTS / "preds"


def relabel(preds, probs, thr):
    out = []
    for p, pr in zip(preds, probs):
        q = dict(p)
        if not np.isnan(pr):
            q["category_id"] = 3 if pr >= thr else 0
        out.append(q)
    return out


def main():
    for path in sorted(RESULTS.glob("*+pearfix-emb.json")):
        name = path.stem
        base = name.split("+")[0]
        val_out = PREDS / f"{name}_val_tune.json"
        if val_out.exists():
            continue
        prob = PREDS / f"{base}_val_tune_pearprob.npy"
        base_preds = PREDS / f"{base}_val_tune.json"
        if not prob.exists() or not base_preds.exists():
            print(f"{name}: missing probability array, skipped")
            continue
        row = json.load(open(path))["row"]
        thr = float(row["pear_threshold"])
        preds = json.load(open(base_preds))
        probs = np.load(prob)
        if len(preds) != len(probs):
            print(f"{name}: length mismatch {len(preds)} vs {len(probs)}, skipped")
            continue
        json.dump(relabel(preds, probs, thr), open(val_out, "w"))
        print(f"{name}: rebuilt {len(preds)} val predictions at thr={thr:.2f}")


if __name__ == "__main__":
    main()
