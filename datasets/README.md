# Dataset pipeline

`download.py` fetches the public sources. `build.py` converts them to one COCO-style
benchmark. `build_submission.py` carves the 200-photo submission set from the
internal `train` pool only. `export_yolo.py` writes a legacy YOLO-format copy;
the current fine-tune uses `hard_mining.py`, `synthesize_hard.py`,
`extra_train.py`, `build_finetune.py` and `build_finetune_subset.py`. `qa.py`
makes the contact sheets used in the notebook.

Output:

```
data/fruitbench/
  images/<source>/...
  annotations/train.json
  annotations/val.json
  annotations/val_tune.json
  annotations/dev.json
  annotations/test.json
  annotations/hard.json
  annotations/empty.json
  annotations/occluded.json
  annotations/hard_train.json
  annotations/synthetic_train.json
  annotations/holdout_audit.json
  annotations/stats.json
  manifest.csv
```

The fine-tune trees are separate:

```
data/finetune/       full pool: benchmark train + extra sources + hard/synthetic copies
data/finetune_sub/   4.2k time-boxed subset used for the shipped RF-DETR-M run
data/submission/     200-photo required set (see below)
```

Category ids are fixed: 0 apple, 1 banana, 2 orange, 3 pear. Do not reorder them
between training and evaluation.

The submission set has its own output:

```
data/submission/
  images/{train,val}    # hardlinks, gitignored
  labels/{train,val}    # YOLO txt, class ids 0..3
  data.yaml
  manifest.csv          # source + licence per photo
  stats.json
```

## Sources

| Folder | Used for | Licence |
| --- | --- | --- |
| `mbkinaci` | apple, banana, orange; official train/test | CC0 |
| `gtekx9` | apple, pear; market and tabletop scenes | MIT |
| `pear640` | pear; orchard capture groups | CC BY 4.0 |
| `itsmeaman03` | apple, banana, orange; single-fruit photos | Apache 2.0 |
| `afsananadia` | apple, banana, orange; other fruits as negatives | CC0 |
| `lakshaytyagi01` | apple, banana, orange; other fruits as negatives | CC0 |
| `lvis_fruits` | apple, banana, orange, pear; other fruits as negatives | MIT annotations; LVIS images CC BY 4.0 |
| `coco` | optional apple/banana/orange slice | CC BY 4.0 |

`itsmeaman03` contains nine fruit classes. Only images whose labels are a subset of
apple/banana/orange are used; mixing other fruit in without boxes would create
false negatives. `afsananadia` labels apple/banana/orange and treats grapes, guava,
mango, papaya, etc. as negative scenes. `lakshaytyagi01` and `lvis_fruits` follow
the same rule: target-only images keep boxes, other-fruit-only images become
negatives, and mixed target/other images are dropped to avoid unlabeled target
fruit.

Fine-tuning adds permissively licensed sources that never enter the benchmark:

| Folder | Added to | Licence |
| --- | --- | --- |
| `abrars2` | apple/banana/orange boxes; guava/lime/pomegranate as negatives | Apache 2.0 |
| `andrewmvd` | banana boxes; other fruits as negatives | CC0 |
| `pfruitlet640` | small, partly hidden pear fruitlets | CC BY 4.0 |
| `james831` | other-fruit hard negatives only | CC BY 4.0 |

They are documented in [docs/hard_examples.md](../docs/hard_examples.md) and are
checked against the holdout by `build_finetune.py` (0 dHash hits at distance 8).

## Splits

- `train`, `val` and `dev` come from the training sources. `dev` is carved from the
  same pool and is reserved for ensemble weight fitting; the shipped fine-tune does
  not use it.
- `test` is frozen. It combines the official mbkinaci test split, target-only
  gtekx9 validation/test images, the afsananadia test folder, the itsmeaman03
  validation folder, the lakshaytyagi01 test folder, the lvis_fruits test folder,
  and a pear640 capture-group slice.
- pear640 is split by capture group, not by frame, so neighbouring orchard frames
  never land on both sides.
- `val_tune.json` is `val` without LVIS validation. LVIS validation is extremely
  banana-heavy and otherwise pulls the global threshold to 0.02. Threshold tuning
  uses `val_tune`; LVIS images still contribute to train and test.
- `fill_holdout.py` moves whole groups from train to test until every class has at
  least 1,200 boxes. Candidates are rejected if their 256-bit dHash is within 8
  bits of any image left in train/val/dev or another test image, so balancing
  cannot introduce a near-duplicate leak. No image or box is dropped.
- `holdout_audit.py` re-checks file-name, group and dHash overlap and writes
  `annotations/holdout_audit.json`. `tests/test_holdout.py` fails if the audit
  finds a near-duplicate at distance <= 8.
- `hard.json` and `empty.json` are fixed sub-views of `test`. They never influence
  threshold tuning.

## Duplicate policy

Public fruit datasets overlap: the same stock photo can appear in another source's
train split. Dropping the test copy would silently shrink the benchmark, so the
test image wins and the duplicate in train/val/dev is removed. dHash is 256-bit;
the build uses a distance of 8 bits. This is low enough not to merge different
product photos that happen to share a white background.

## Own photos

```
data/raw/own/images/*.jpg
data/raw/own/labels/*.txt   # YOLO, class ids 0..3
```

`build.py` picks them up as `train` automatically. Personal capture is optional:
the organisers allow public photos with source attribution for the 200-photo
submission set. Only files under `data/raw/own` may be called "our photos" and
"our annotation"; public images are never copied there.

No image or box in the current benchmark is ours. Original images and annotations
come from the public sources; the team built the selection, remapping, split and
evaluation. See `docs/data_provenance.md` for the per-source attribution and
`docs/organizer_notes.md` for the organiser wording rules.

Licences and attribution are stored in the `info.sources` field of every
annotation file and repeated in the top-level README.
