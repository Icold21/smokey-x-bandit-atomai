# Dataset pipeline

`download.py` fetches the public sources. `build.py` converts them to one COCO-style
benchmark. `qa.py` makes the contact sheets used in the notebook.

Output:

```
data/fruitbench/
  images/<source>/...
  annotations/train.json
  annotations/val.json
  annotations/dev.json
  annotations/test.json
  annotations/hard.json
  annotations/empty.json
  annotations/stats.json
  manifest.csv
```

Category ids are fixed: 0 apple, 1 banana, 2 orange, 3 pear. Do not reorder them
between training and evaluation.

## Sources

| Folder | Used for | Licence |
| --- | --- | --- |
| `mbkinaci` | apple, banana, orange; official train/test | CC0 |
| `gtekx9` | apple, pear; market and tabletop scenes | MIT |
| `pear640` | pear; orchard capture groups | CC BY 4.0 |
| `itsmeaman03` | apple, banana, orange; single-fruit photos | Apache 2.0 |
| `afsananadia` | apple, banana, orange; other fruits as negatives | CC0 |
| `coco` | optional apple/banana/orange slice | CC BY 4.0 |

`itsmeaman03` contains nine fruit classes. Only images whose labels are a subset of
apple/banana/orange are used; mixing other fruit in without boxes would create
false negatives. `afsananadia` labels apple/banana/orange and treats grapes, guava,
mango, papaya, etc. as negative scenes.

## Splits

- `train`, `val` and `dev` come from the training sources. `dev` is carved from the
  same pool and is used only to fit ensemble weights.
- `test` is frozen. It combines the official mbkinaci test split, target-only
  gtekx9 validation/test images, the afsananadia test folder, the itsmeaman03
  validation folder, and a pear640 capture-group slice.
- pear640 is split by capture group, not by frame, so neighbouring orchard frames
  never land on both sides.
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

`build.py` picks them up as `train` automatically. The hackathon requires 200 own
photos; they are not present yet. Only files under `data/raw/own` may be called
"our photos" and "our annotation"; public images are never copied there.

No image or box in the current benchmark is ours. Original images and annotations
come from the public sources; the team built the selection, remapping, split and
evaluation. See `docs/data_provenance.md` for the per-source attribution and
`docs/organizer_notes.md` for the organiser wording rules.

Licences and attribution are stored in the `info.sources` field of every
annotation file and repeated in the top-level README.
