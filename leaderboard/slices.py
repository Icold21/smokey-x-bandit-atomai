"""Split the leaderboard into a hard-label table and an empty-scene table.

The main `leaderboard.csv` answers "how good is the model overall". The two files
written here answer two different product questions:

- `leaderboard_hard.csv`: full box metrics on the hard-labeled test slice;
- `leaderboard_empty.csv`: false-positive behaviour on scenes with no target fruit.

Keeping them separate avoids mixing a detection score with a false-positive rate.
"""
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"


def flatten(model, kind, conf, block, prefix):
    row = {"model": model, "kind": kind, "conf": conf}
    for key, value in block.items():
        if key in {"per_class", "per_class_ap", "conf"}:
            continue
        if isinstance(value, dict):
            continue
        row[f"{prefix}{key}"] = value
    return row


def main():
    hard_rows, empty_rows = [], []
    commercial = {}
    for path in sorted(RESULTS.glob("*.json")):
        data = json.load(open(path))
        if "row" not in data:
            continue
        row = data["row"]
        model = row.get("model")
        if not model:
            continue
        kind, conf = row.get("kind"), row.get("conf")
        commercial[model] = row.get("commercial", True)
        if data.get("hard3"):
            hard_rows.append(flatten(model, kind, conf, data["hard3"], "hard3_"))
        if data.get("hard4"):
            hard_rows.append(flatten(model, kind, conf, data["hard4"], "hard4_"))
        if data.get("empty"):
            flat = flatten(model, kind, conf, data["empty"], "")
            for name, count in data["empty"].get("empty_fp_by_class", {}).items():
                flat[f"fp_{name}"] = count
            empty_rows.append(flat)

    if hard_rows:
        # One row per model with both three-class and four-class hard metrics.
        hard = pd.DataFrame(hard_rows)
        keys = ["model", "kind", "conf"]
        merged = []
        for (model, kind, conf), group in hard.groupby(keys):
            out = {"model": model, "kind": kind, "conf": conf}
            for _, r in group.iterrows():
                out.update({k: v for k, v in r.items() if k not in keys and pd.notna(v)})
            merged.append(out)
        hard = pd.DataFrame(merged).sort_values("hard3_mAP50", ascending=False)
        hard["commercial"] = hard.model.map(commercial).fillna(True)
        hard.to_csv(RESULTS / "leaderboard_hard.csv", index=False)
        print(hard.round(3).to_string(index=False))

    if empty_rows:
        empty = pd.DataFrame(empty_rows).sort_values("empty_fp_per_image")
        empty["commercial"] = empty.model.map(commercial).fillna(True)
        empty.to_csv(RESULTS / "leaderboard_empty.csv", index=False)
        print()
        print(empty.round(3).to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
